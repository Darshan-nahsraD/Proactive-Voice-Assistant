"""Browser front end. Pipecat carries audio over WebRTC, the agent is unchanged.

Browser mic -> SmallWebRTC -> Silero -> Whisper -> Assistant -> Kokoro -> browser.
The page and signalling are served on this Mac only. Latest tab wins, because
memory, history and pending confirmations belong to one local user.
"""
import asyncio
import logging
import re
import time
import uuid
import webbrowser
from collections import deque
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path

import numpy as np
from pipecat.frames.frames import (
    DataFrame, InputAudioRawFrame, LLMMessagesAppendFrame, TTSAudioRawFrame,
    TTSSpeakFrame, UserStartedSpeakingFrame, UserStoppedSpeakingFrame, VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.audio.vad_processor import VADProcessor
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.processors.frameworks.rtvi.frames import RTVIClientMessageFrame, RTVIServerMessageFrame
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService
from pipecat.workers.runner import WorkerRunner

from .assistant import CONFIRM, STOP
from .nlp import direct_request, says_nothing
from .pipeline import transcript
from .speech import speakable
from .voice import RATE

PRE_ROLL = int(0.4 * RATE) * 2   # Bytes kept from before speech is confirmed
MAX_TURN = 25 * RATE * 2         # Same 25 s limit as terminal mode
Stats = Callable[[], dict]       # Returns the latest turn's details for the page
PAGE = Path(__file__).with_name("page.html")
PAGE_POLICY = ("default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; "
               "connect-src 'self'; media-src 'self' blob: mediastream:; frame-ancestors 'none'")


@dataclass
class UtteranceFrame(DataFrame):
    """One finished spoken turn, 16 kHz mono PCM. An interruption discards it."""
    audio: bytes = b""


@dataclass
class HeardFrame(DataFrame):
    """Whisper's text for one turn. Only the joined text becomes a transcript, so the page shows it once."""
    text: str = ""


class TurnCollector(FrameProcessor):
    """Cut the audio stream into turns, and stop the current reply when speech starts."""
    def __init__(self):
        super().__init__()
        self.recent, self.recent_bytes = deque(), 0
        self.turn = None

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if direction != FrameDirection.DOWNSTREAM:
            await self.push_frame(frame, direction)
        elif isinstance(frame, InputAudioRawFrame):
            if self.turn is None:
                self.recent.append(frame.audio)
                self.recent_bytes += len(frame.audio)
                while self.recent_bytes > PRE_ROLL:
                    self.recent_bytes -= len(self.recent.popleft())
            elif len(self.turn) < MAX_TURN:
                self.turn += frame.audio
        elif isinstance(frame, VADUserStartedSpeakingFrame):
            self.turn = bytearray(b"".join(self.recent))
            self.recent.clear()
            self.recent_bytes = 0
            await self.push_frame(frame, direction)
            await self.broadcast_frame(UserStartedSpeakingFrame)
            await self.broadcast_interruption()
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            audio, self.turn = self.turn, None
            await self.push_frame(frame, direction)
            await self.broadcast_frame(UserStoppedSpeakingFrame)
            if audio and len(audio) < MAX_TURN:
                await self.push_frame(UtteranceFrame(audio=bytes(audio)))
            elif audio:
                await self.push_frame(TTSSpeakFrame("That was too long. Please use shorter phrases."))
        else:
            await self.push_frame(frame, direction)


class WebWhisper(FrameProcessor):
    def __init__(self, voice):
        super().__init__()
        self.voice = voice
        self.unheard = b""  # Audio whose transcription was cut off because you kept talking

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if not isinstance(frame, UtteranceFrame):
            if isinstance(frame, LLMMessagesAppendFrame):
                self.unheard, self.voice.stt_ms = b"", None
            await self.push_frame(frame, direction)
            return
        self.unheard = (self.unheard + frame.audio)[-MAX_TURN:]
        samples = np.frombuffer(self.unheard, dtype="<i2").astype("f4") / 32768
        before = time.monotonic()
        text = await asyncio.to_thread(self.voice.transcribe, samples)
        self.unheard = b""
        self.voice.stt_ms = round(1000 * (time.monotonic() - before))
        if text:
            await self.push_frame(HeardFrame(text=text))
        else:
            await self.push_frame(RTVIServerMessageFrame(data={"event": "silence"}))


class AgentProcessor(FrameProcessor):
    """Send spoken and typed turns to the assistant. Pipecat cancels this on interruption."""
    def __init__(self, handler, stats: Stats = dict):
        super().__init__()
        self.handler = handler
        self.stats = stats
        self.unanswered, self.asked = "", 0.0

    def join(self, text):
        """A pause can split one question in two. Put the halves back together."""
        before, recent = self.unanswered, time.monotonic() - self.asked < 15
        if not before or not recent or direct_request(text) or STOP.fullmatch(text.casefold().strip(" .!")):
            return text
        if says_nothing(text):
            return before  # A "hmm" while it was thinking. Carry on with the question.
        return f"{before.rstrip(' .…')} {text}"[-1000:]

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if isinstance(frame, HeardFrame):
            text = self.join(frame.text)
            # A confirmation must never be glued to later words.
            control = CONFIRM.fullmatch(text.casefold().strip(" .!"))
            self.unanswered, self.asked = "" if control else text, time.monotonic()
            await self.push_frame(transcript(text), direction)  # Show the words before the answer is ready.
        elif isinstance(frame, LLMMessagesAppendFrame):  # The page's message box
            self.unanswered = ""
            contents = [m.get("content") for m in frame.messages if isinstance(m, dict)]
            text = " ".join(c for c in contents if isinstance(c, str))
        elif isinstance(frame, RTVIClientMessageFrame) and frame.type == "stop":
            self.unanswered = ""
            await self.broadcast_interruption()
            return
        else:
            await self.push_frame(frame, direction)
            return
        failed = {}
        try:
            answer = await self.handler(text)
        except Exception as exc:
            print(f"[web] {type(exc).__name__}. Check local models.", flush=True)
            answer = "Something went wrong. Please check the terminal."
            failed = {"error": True}
        self.unanswered = ""  # Only reached when nothing interrupted the answer.
        await self.push_frame(RTVIServerMessageFrame(data={**self.stats(), "event": "turn", "answer": answer, **failed}))
        if answer:
            await self.push_frame(TTSSpeakFrame(answer))


def speech_chunks(text):
    """Sentences, with a long first one split so the voice starts sooner."""
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", speakable(text)) if s]
    if sentences and len(sentences[0]) > 90:
        first = sentences[0]
        # Prefer a comma, then a joining word, between 35 and 90 characters in.
        cut = re.search(r"^.{35,90}?[,;:](?=\s)", first) or re.search(
            r"^.{35,90}?(?=\s(?:and|but|because|which|that|by|to|while|when|where|so)\s)", first)
        if cut:
            sentences[:1] = [cut[0].rstrip(",;:") + ",", first[cut.end():].strip()]
    return sentences


class KokoroSpeech(TTSService):
    """Reuse the terminal mode's Kokoro model and text cleaning, one sentence at a time."""
    def __init__(self, voice):
        super().__init__(sample_rate=24_000, push_start_frame=True, push_stop_frames=True,
                         settings=TTSSettings(model="kokoro", voice=voice.cfg.get("voice_id", "af_heart"),
                                              language=None))
        self.voice = voice

    async def run_tts(self, text, context_id):
        for sentence in speech_chunks(text):
            audio, rate = await asyncio.to_thread(self.voice.synthesize, sentence)
            pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()
            yield TTSAudioRawFrame(audio=pcm, sample_rate=rate, num_channels=1, context_id=context_id)


def build_worker(source, sink, voice, handler, stats: Stats = dict):
    """The web pipeline. source and sink are the transport, or test doubles."""
    return PipelineWorker(
        Pipeline([source, VADProcessor(vad_analyzer=voice.new_vad()), TurnCollector(), WebWhisper(voice),
                  AgentProcessor(handler, stats), KokoroSpeech(voice), sink]),
        params=PipelineParams(audio_in_sample_rate=RATE, audio_out_sample_rate=24_000),
        idle_timeout_secs=None, enable_rtvi=True, enable_turn_tracking=False)


def create_app(voice, handler, stats: Stats = dict):
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import FileResponse
    from pipecat.transports.base_transport import TransportParams
    from pipecat.transports.smallwebrtc.request_handler import (
        IceCandidate, SmallWebRTCPatchRequest, SmallWebRTCRequest, SmallWebRTCRequestHandler,
    )
    from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport
    from starlette.middleware.trustedhost import TrustedHostMiddleware

    peers = SmallWebRTCRequestHandler()
    current = {}  # The one live conversation
    tasks = set()

    async def hang_up():
        worker, connection = current.pop("worker", None), current.pop("connection", None)
        if worker:
            await worker.cancel()
        if connection:
            await connection.disconnect()

    @asynccontextmanager
    async def lifespan(_):
        yield
        await hang_up()
        await peers.close()
        if tasks:
            await asyncio.wait(tasks, timeout=5)

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    # Refuse other host names, so a website cannot reach the agent by DNS rebinding.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])

    async def converse(connection):
        transport = SmallWebRTCTransport(webrtc_connection=connection, params=TransportParams(
            audio_in_enabled=True, audio_out_enabled=True))
        worker = build_worker(transport.input(), transport.output(), voice, handler, stats)
        current.update(worker=worker, connection=connection)

        @transport.event_handler("on_client_disconnected")
        async def disconnected(_transport, _client):
            await worker.cancel()

        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        print("[web] Browser connected.", flush=True)
        try:
            await runner.run()
        finally:
            if current.get("worker") is worker:
                current.clear()
            print("[web] Browser disconnected.", flush=True)

    @app.get("/", include_in_schema=False)
    async def home():
        return FileResponse(PAGE, headers={"Content-Security-Policy": PAGE_POLICY, "Cache-Control": "no-store"})

    @app.get("/status")
    async def status():
        return {**stats(), "status": "ready", "transports": ["webrtc"],
                "stop_ms": round(1000 * voice.vad.params.stop_secs)}

    @app.post("/start")
    async def start():
        # No ICE servers. Both ends are on this Mac, so no public STUN lookup is needed.
        return {"sessionId": str(uuid.uuid4())}

    @app.api_route("/sessions/{session_id}/api/offer", methods=["POST", "PATCH"])
    @app.api_route("/api/offer", methods=["POST", "PATCH"])
    async def offer(request: Request):
        # Browsers only send this type cross-site after a CORS check, which this app never grants.
        if not request.headers.get("content-type", "").startswith("application/json"):
            raise HTTPException(415)
        patch = webrtc = None
        try:
            data = await request.json()
            if request.method == "PATCH":
                patch = SmallWebRTCPatchRequest(
                    pc_id=data["pc_id"], candidates=[IceCandidate(**c) for c in data.get("candidates", [])])
            else:
                webrtc = SmallWebRTCRequest(sdp=data["sdp"], type=data["type"], pc_id=data.get("pc_id"),
                                            restart_pc=data.get("restart_pc"))
        except (KeyError, TypeError, ValueError):
            raise HTTPException(400, "Invalid WebRTC request") from None
        if patch is not None:
            await peers.handle_patch_request(patch)
            return {"status": "success"}
        assert webrtc is not None

        async def connected(connection):
            await hang_up()
            tasks.add(task := asyncio.create_task(converse(connection)))
            task.add_done_callback(tasks.discard)

        return await peers.handle_web_request(webrtc, connected)

    try:  # Pipecat's own playground. Unlike the page above it loads Daily files from the internet.
        app.mount("/client", import_module("pipecat_ai_prebuilt.frontend").PipecatPrebuiltUI)
    except ImportError:
        pass
    return app


def warm_up(voice, nlp):
    """Load models before the page opens, so the first question is not the slow one."""
    nlp.classify("Hello there.")
    voice.transcribe(np.zeros(RATE, dtype="f4"))
    voice.synthesize("Ready.")


async def load_model(llm):
    """Bring Qwen into memory too. Without it the page still opens and explains the problem."""
    try:
        await llm.chat([{"role": "user", "content": "Hi"}])
    except Exception as exc:
        print(f"[web] Qwen is not ready ({type(exc).__name__}). Check logs/server.log.", flush=True)


async def serve(voice, handler, nlp, llm, stats: Stats = dict, port=7860, open_browser=True):
    import uvicorn
    from loguru import logger

    # These warn about the absent camera on every connect and the closed mic on every disconnect.
    for name in ("connection", "transport"):
        logger.disable("pipecat.transports.smallwebrtc." + name)
    logging.getLogger("phonemizer").setLevel(logging.ERROR)
    print("Loading models. The first start can take a minute.", flush=True)
    await asyncio.gather(asyncio.to_thread(warm_up, voice, nlp), load_model(llm))
    server = uvicorn.Server(uvicorn.Config(create_app(voice, handler, stats), host="127.0.0.1", port=port,
                                           log_level="warning", timeout_graceful_shutdown=3))
    url = f"http://localhost:{port}"

    async def announce():
        while not server.started:
            await asyncio.sleep(0.05)
        print(f"[web ON] Open {url} and select Start talking. Press Ctrl+C here to stop.", flush=True)
        if open_browser:
            await asyncio.to_thread(webbrowser.open, url)

    ready = asyncio.create_task(announce())
    try:
        await server.serve()
    finally:
        ready.cancel()
