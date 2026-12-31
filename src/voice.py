"""Local 16 kHz speech input, utterance detection and cancellable audio output.

No device is opened until listen() is explicitly invoked. In speaker mode, mic
frames during playback and its echo tail are discarded. With headphones the
listener can also interrupt playback by speaking.
"""

import asyncio
import os
import re
import sys
import threading
import time
from collections import deque
from functools import cached_property
from pathlib import Path

import numpy as np

if __name__ != "__main__":  # The pyttsx3 child process below runs this file directly.
    from .speech import speakable

# Must precede ONNX Runtime's initialization by Kokoro, Whisper or Silero.
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
RATE = 16_000
BLOCK = 512  # Silero's required 32 ms input window at 16 kHz
MODELS = Path(__file__).resolve().parents[1] / "models"


class Voice:
    def __init__(self, config: dict):
        self.cfg = config.get("voice", {})
        self.stt_ms: float | None = None
        # Example phrases teach Whisper the names and commands it should expect.
        self.phrases = " ".join(self.cfg.get("phrases") or []) or None
        # A cancelled to_thread task can finish after a new turn starts.
        self._stt_lock = threading.Lock()
        self._tts_lock = threading.Lock()
        self._echo_until = 0.0

    @cached_property
    def vad(self):
        return self.new_vad()

    def new_vad(self):
        """A fresh detector. Each browser connection needs its own state."""
        from pipecat.audio.vad.silero import SileroVADAnalyzer
        from pipecat.audio.vad.vad_analyzer import VADParams

        vad = SileroVADAnalyzer(params=VADParams(
            confidence=0.6, min_volume=0.45, start_secs=0.128, stop_secs=0.544,
        ))
        vad.set_sample_rate(RATE)
        return vad

    async def detect(self, samples: np.ndarray) -> bool:
        """Scan an isolated 16 kHz float32 clip for confirmed speech."""
        vad = await asyncio.to_thread(lambda: self.vad)
        from pipecat.audio.vad.vad_analyzer import VADState

        vad.set_sample_rate(RATE)
        pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2")
        found = False
        for i in range(0, len(pcm) - BLOCK + 1, BLOCK):
            state = await vad.analyze_audio(pcm[i:i + BLOCK].tobytes())
            found |= state == VADState.SPEAKING
        return found

    @cached_property
    def whisper(self):
        from faster_whisper import WhisperModel

        return WhisperModel(self.cfg.get("whisper_model", "base"), device="cpu",
                            compute_type="int8", cpu_threads=3, local_files_only=True)

    def transcribe(self, samples: np.ndarray) -> str:
        """Decode one finalized utterance. Run in a worker thread."""
        with self._stt_lock:
            segments, _ = self.whisper.transcribe(
                np.asarray(samples, dtype=np.float32), language="en",
                beam_size=1, condition_on_previous_text=False, temperature=0,
                initial_prompt=self.phrases,
            )
            # Whisper can repeat an example phrase for plain noise, even "Confirm". In tests speech
            # scored below 0.3 here and noise above 0.75.
            text = " ".join(s.text.strip() for s in segments if getattr(s, "no_speech_prob", 0) < 0.6)
            return re.sub(r"\b(\w+)(?:[,.!]? \1\b){3,}", r"\1", text, flags=re.I).strip()

    @cached_property
    def kokoro(self):
        from kokoro_onnx import Kokoro

        return Kokoro(str(MODELS / "kokoro-v1.0.int8.onnx"), str(MODELS / "voices-v1.0.bin"))

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        """Generate a Kokoro waveform without opening an audio device."""
        with self._tts_lock:
            return self.kokoro.create(speakable(text), voice=self.cfg.get("voice_id", "af_heart"),
                                      lang="en-us", speed=1.0)

    async def _system_speech(self, text: str):
        # The macOS pyttsx3 driver needs its own main run loop. Only standard
        # input carries user data. Terminate that loop on interruption.
        process = await asyncio.create_subprocess_exec(
            sys.executable, str(Path(__file__).resolve()), stdin=asyncio.subprocess.PIPE,
        )
        try:
            await process.communicate(text.encode("utf-8"))
            if process.returncode:
                raise RuntimeError("pyttsx3 playback failed")
        finally:
            if process.returncode is None:
                process.terminate()
                await process.wait()

    def _gated(self):
        return not self.cfg.get("headphones", False) and time.monotonic() < self._echo_until

    async def _speak(self, text: str):
        import sounddevice as sd

        text = speakable(text)
        if not text:
            return
        pending = None
        try:
            if self.cfg.get("tts", "kokoro") == "pyttsx3":
                self._echo_until = float("inf")
                await self._system_speech(text)
                return

            # Synthesize at most one sentence ahead of the active speaker.
            sentences = iter(re.split(r"(?<=[.!?])\s+", text))
            pending = asyncio.create_task(asyncio.to_thread(self.synthesize, next(sentences)))
            while pending:
                audio, rate = await pending
                phrase = next(sentences, None)
                pending = asyncio.create_task(asyncio.to_thread(self.synthesize, phrase)) if phrase else None
                self._echo_until = float("inf")
                sd.play(audio, rate)
                stream = sd.get_stream()
                while stream.active:
                    await asyncio.sleep(0.02)
        finally:
            if pending:
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)
            if self._echo_until == float("inf"):
                self._echo_until = time.monotonic() + 0.3
                sd.stop()

    async def listen(self, on_utterance, on_command):
        """Route speech and terminal lines to async callbacks returning reply text."""
        vad = await asyncio.to_thread(lambda: self.vad)
        import sounddevice as sd
        from pipecat.audio.vad.vad_analyzer import VADState

        loop = asyncio.get_running_loop()
        audio = deque(maxlen=32)
        lines = deque(maxlen=8)
        pre_roll = deque(maxlen=12)
        utterance = []
        muted = False
        active = None

        def capture(data, frames, timestamp, status):
            if not muted and not self._gated():
                audio.append(bytes(data))

        def keyboard():
            line = sys.stdin.readline()
            lines.append(line.strip() if line else "/quit")

        async def interrupt():
            if active and not active.done():
                active.cancel()
                await asyncio.gather(active, return_exceptions=True)

        async def reply(callback, value):
            try:
                answer = await callback(value)
                if answer:
                    await self._speak(answer)
            except Exception as exc:
                print(f"[voice] {type(exc).__name__}. Check local models and audio device.", flush=True)

        def clear():
            audio.clear()
            utterance.clear()
            pre_roll.clear()
            vad.set_sample_rate(RATE)

        stream = None
        try:
            loop.add_reader(sys.stdin, keyboard)
            stream = sd.RawInputStream(samplerate=RATE, blocksize=BLOCK, channels=1,
                                       dtype="int16", callback=capture)
            with stream:
                print("[mic ON] /mute   /unmute   /stop (interrupt)   /quit", flush=True)
                while True:
                    if lines:
                        line = lines.popleft()
                        if line.lower() in ("/quit", "/exit"):
                            break
                        if not line:
                            continue
                        await interrupt()
                        clear()
                        if line.lower() == "/mute":
                            if not muted:
                                muted = True
                                stream.stop()
                            print("[mic MUTED]", flush=True)
                        elif line.lower() == "/unmute":
                            if muted:
                                stream.start()
                            muted = False
                            print("[mic ON]", flush=True)
                        elif line.lower() != "/stop":
                            active = asyncio.create_task(reply(on_command, line))
                    elif muted or self._gated():
                        audio.clear()
                        await asyncio.sleep(0.01)
                    elif not audio:
                        await asyncio.sleep(0.01)
                    else:
                        block = audio.popleft()
                        state = await vad.analyze_audio(block)
                        if not utterance:
                            pre_roll.append(block)
                            if state != VADState.SPEAKING:
                                continue
                            await interrupt()
                            utterance.extend(pre_roll)
                            pre_roll.clear()
                        else:
                            utterance.append(block)
                        # Keep even uninterrupted dictation bounded at 25 s.
                        if len(utterance) * BLOCK >= RATE * 25:
                            clear()
                            print("[mic] Turn too long. Please use shorter phrases.", flush=True)
                        elif state == VADState.QUIET:
                            pcm = np.frombuffer(b"".join(utterance), dtype="<i2")
                            utterance.clear()
                            active = asyncio.create_task(reply(on_utterance, pcm.astype("f4") / 32768))
        except sd.PortAudioError as exc:
            raise RuntimeError("Microphone unavailable. Check the default input and "
                               "System Settings > Privacy & Security > Microphone.") from exc
        finally:
            loop.remove_reader(sys.stdin)
            if stream is not None and not stream.closed:
                stream.close()
            await interrupt()
            await vad.cleanup()
            self.__dict__.pop("vad", None)
            print("[mic OFF]", flush=True)


if __name__ == "__main__":
    import pyttsx3

    engine = pyttsx3.init()
    engine.say(sys.stdin.buffer.read().decode("utf-8"))
    engine.runAndWait()
