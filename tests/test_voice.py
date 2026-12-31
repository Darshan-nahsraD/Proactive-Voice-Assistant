"""No physical audio devices or network access needed."""
import asyncio
import os
import time
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import numpy as np

from src.voice import BLOCK, RATE, Voice


class VoiceTests(unittest.IsolatedAsyncioTestCase):
    def test_stt_timing_is_declared_and_resettable(self):
        voice = Voice({})
        self.assertIsNone(voice.stt_ms)
        voice.stt_ms = 12.5
        self.assertEqual(voice.stt_ms, 12.5)
        voice.stt_ms = None
        self.assertIsNone(voice.stt_ms)

    async def test_silero_rejects_silence(self):
        voice = Voice({})
        try:
            self.assertFalse(await voice.detect(np.zeros(RATE, dtype="f4")))
        finally:
            await voice.vad.cleanup()

    def test_transcribe_uses_final_segments(self):
        voice = Voice({})
        voice.whisper = Mock()
        segments = iter([SimpleNamespace(text=" Hello"), SimpleNamespace(text=" world.")])
        voice.whisper.transcribe.return_value = (segments, None)
        self.assertEqual(voice.transcribe(np.zeros(RATE)), "Hello world.")
        self.assertEqual(voice.whisper.transcribe.call_count, 1)

    def test_noise_cannot_become_a_confirmation(self):
        voice = Voice({"voice": {"phrases": ["Confirm.", "Okay."]}})
        voice.whisper = Mock()
        voice.whisper.transcribe.side_effect = [
            (iter([SimpleNamespace(text=" Confirm.", no_speech_prob=0.8)]), None),
            (iter([SimpleNamespace(text=" Confirm, confirm, confirm, confirm, confirm", no_speech_prob=0.1)]), None)]
        self.assertEqual(voice.transcribe(np.zeros(RATE)), "")
        self.assertEqual(voice.transcribe(np.zeros(RATE)), "Confirm")
        self.assertEqual(voice.whisper.transcribe.call_args.kwargs["initial_prompt"], "Confirm. Okay.")

    async def test_interruption_stops_playback_and_gates_echo(self):
        voice = Voice({})
        voice.synthesize = Mock(return_value=(np.zeros(1000, dtype="f4"), 24000))
        playing = asyncio.Event()
        with patch("sounddevice.play", side_effect=lambda *_: playing.set()), \
             patch("sounddevice.get_stream", return_value=SimpleNamespace(active=True)), \
             patch("sounddevice.stop") as stop:
            task = asyncio.create_task(voice._speak("Hello."))
            await asyncio.wait_for(playing.wait(), 2)
            self.assertTrue(voice._gated())
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            stop.assert_called_once()
            self.assertTrue(voice._gated())
            self.assertLess(voice._echo_until, time.monotonic() + 1)
            voice.cfg["headphones"] = True
            self.assertFalse(voice._gated())

    async def test_mute_prevents_input_and_only_complete_turns_dispatch(self):
        from pipecat.audio.vad.vad_analyzer import VADState

        voice = Voice({})
        vad = voice.vad = Mock()
        voice.vad.analyze_audio = AsyncMock(side_effect=[
            VADState.QUIET, VADState.SPEAKING, VADState.STOPPING, VADState.QUIET,
        ])
        voice.vad.cleanup = AsyncMock()
        on_utterance = AsyncMock(return_value="")
        loop = asyncio.get_running_loop()
        read = []
        with patch("builtins.print"), patch("sounddevice.RawInputStream") as stream, \
             patch.object(loop, "add_reader", side_effect=lambda _, cb: read.append(cb)), \
             patch.object(loop, "remove_reader"), \
             patch("sys.stdin.readline", side_effect=["/mute", "/unmute", "/quit"]):
            stream.return_value.closed = False
            async with asyncio.timeout(3):
                task = asyncio.create_task(voice.listen(on_utterance, AsyncMock()))
                while not read:
                    await asyncio.sleep(0.01)
                capture = stream.call_args.kwargs["callback"]
                read[0]()
                while not stream.return_value.stop.called:
                    await asyncio.sleep(0.01)
                capture(bytes(2 * BLOCK), BLOCK, None, None)
                read[0]()
                while not stream.return_value.start.called:
                    await asyncio.sleep(0.01)
                for _ in range(4):
                    capture(bytes(2 * BLOCK), BLOCK, None, None)
                while not on_utterance.called:
                    await asyncio.sleep(0.01)
                read[0]()
                await task
            on_utterance.assert_awaited_once()
            self.assertEqual(len(on_utterance.await_args.args[0]), 4 * BLOCK)
            self.assertEqual(vad.analyze_audio.await_count, 4)
            vad.cleanup.assert_awaited_once()
            stream.return_value.close.assert_called_once()

    @unittest.skipUnless(os.getenv("RUN_MODEL_TESTS") == "1", "requires cached speech models")
    async def test_local_audio_roundtrip(self):
        from scipy.signal import resample_poly

        voice = Voice({})
        audio, rate = await asyncio.to_thread(voice.synthesize, "My favorite sport is hockey.")
        self.assertEqual(rate, 24000)
        self.assertTrue(np.all(np.isfinite(audio)))
        samples = resample_poly(audio, RATE, rate)
        try:
            self.assertTrue(await voice.detect(samples))
            transcript = await asyncio.to_thread(voice.transcribe, samples)
            self.assertIn("hockey", transcript.lower())
        finally:
            await voice.vad.cleanup()
