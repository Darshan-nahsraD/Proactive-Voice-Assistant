"""Web pipeline with simulated audio. No browser, microphone or network."""
# Mocks replace methods here, which the type checker cannot follow.
# pyright: reportAttributeAccessIssue=false, reportFunctionMemberAccess=false
import asyncio
import importlib.util
import unittest
from unittest.mock import AsyncMock, Mock

import numpy as np
from pipecat.frames.frames import (
    Frame, InputAudioRawFrame, InterruptionFrame, LLMMessagesAppendFrame, TranscriptionFrame,
    TTSAudioRawFrame,
    VADUserStartedSpeakingFrame, VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.processors.frameworks.rtvi.frames import RTVIClientMessageFrame, RTVIServerMessageFrame
from pipecat.workers.runner import WorkerRunner

from src.voice import Voice
from src.web import MAX_TURN, PAGE, AgentProcessor, KokoroSpeech, TurnCollector, WebWhisper, speech_chunks


class Sink(FrameProcessor):
    def __init__(self):
        super().__init__()
        self.frames: list[Frame] = []

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        self.frames.append(frame)
        await self.push_frame(frame, direction)

    def of(self, kind):
        return [f for f in self.frames if isinstance(f, kind)]

    async def until(self, kind, count=1):
        async with asyncio.timeout(5):
            while len(self.of(kind)) < count:
                await asyncio.sleep(0.01)


def sound(blocks, value=1):
    pcm = np.full(320, value, dtype="<i2").tobytes()
    return [InputAudioRawFrame(audio=pcm, sample_rate=16000, num_channels=1) for _ in range(blocks)]


class WebTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.voice = Voice({})
        self.voice.transcribe = Mock(return_value="Explain gravity.")
        self.voice.synthesize = Mock(return_value=(np.zeros(2400, dtype="f4"), 24000))
        self.handler = AsyncMock(return_value="**One.** Two.")
        self.sink = Sink()
        self.worker = PipelineWorker(
            Pipeline([TurnCollector(), WebWhisper(self.voice),
                      AgentProcessor(lambda text: self.handler(text), lambda: {"tool": None}),
                      KokoroSpeech(self.voice), self.sink]),
            params=PipelineParams(audio_in_sample_rate=16000, audio_out_sample_rate=24000),
            idle_timeout_secs=None, enable_rtvi=False, enable_turn_tracking=False)
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(self.worker)
        self.task = asyncio.create_task(runner.run())

    async def asyncTearDown(self):
        await self.worker.cancel()
        await self.task

    async def speak(self, blocks=20):
        frames = [*sound(30, 7), VADUserStartedSpeakingFrame(), *sound(blocks), VADUserStoppedSpeakingFrame()]
        for frame in frames:
            await self.worker.queue_frame(frame)

    async def test_spoken_turn(self):
        await self.speak()
        await self.sink.until(TTSAudioRawFrame, 2)
        samples = self.voice.transcribe.call_args.args[0]
        self.assertEqual(len(samples), (20 + 20) * 320)  # 0.4 s from before speech was confirmed
        self.handler.assert_awaited_once_with("Explain gravity.")
        self.assertEqual([f.text for f in self.sink.of(TranscriptionFrame)], ["Explain gravity."])
        self.assertEqual([c.args[0] for c in self.voice.synthesize.call_args_list], ["One.", "Two."])
        self.assertEqual(self.sink.of(RTVIServerMessageFrame)[0].data,
                         {"tool": None, "event": "turn", "answer": "**One.** Two."})

    async def test_new_speech_cancels_the_reply(self):
        started, cancelled = asyncio.Event(), asyncio.Event()

        async def slow(_):
            started.set()
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                cancelled.set()
                raise

        self.handler = slow
        await self.speak()
        await asyncio.wait_for(started.wait(), 5)
        self.handler = AsyncMock(return_value="Done.")
        await self.speak()
        await asyncio.wait_for(cancelled.wait(), 5)
        await self.sink.until(TTSAudioRawFrame)
        self.assertEqual([f.data["answer"] for f in self.sink.of(RTVIServerMessageFrame)], ["Done."])

    async def _interrupted_then(self, first, second):
        started, heard = asyncio.Event(), []

        async def handler(text):
            heard.append(text)
            if len(heard) == 1:
                started.set()
                await asyncio.sleep(30)
            return "Done."

        self.handler = handler
        self.voice.transcribe.side_effect = [first, second]
        await self.speak()
        await asyncio.wait_for(started.wait(), 5)
        await self.speak()
        await self.sink.until(TTSAudioRawFrame)
        return heard[1]

    async def test_split_question_is_joined(self):
        self.assertEqual(await self._interrupted_then("So, can you tell me what is the...", "time of New Delhi."),
                         "So, can you tell me what is the time of New Delhi.")

    async def test_filler_does_not_lose_the_question(self):
        self.assertEqual(await self._interrupted_then("Encoder and decoder.", "Hmm, okay."), "Encoder and decoder.")

    async def test_complete_new_question_stands_alone(self):
        self.assertEqual(await self._interrupted_then("Explain what is", "What is the weather in Pune?"),
                         "What is the weather in Pune?")

    async def test_confirmation_is_never_joined(self):
        self.assertEqual(await self._interrupted_then("Confirm.", "for"), "for")

    def test_long_first_sentence_starts_early(self):
        text = ("Gradient descent is an optimization algorithm used to find the minimum of a function by iteratively "
                "moving in the direction of decreasing gradient. It is common.")
        chunks = speech_chunks(text)
        self.assertEqual(len(chunks), 3)
        self.assertLessEqual(len(chunks[0]), 91)
        self.assertEqual(" ".join(chunks).replace(",", ""), text)
        self.assertEqual(speech_chunks("The answer is 84."), ["The answer is 84."])

    async def test_typed_ignored_failed_and_stop(self):
        def typed(text):
            return LLMMessagesAppendFrame(messages=[{"role": "user", "content": text}])

        self.handler = AsyncMock(return_value="")
        await self.worker.queue_frame(typed("Hmm, okay."))
        await self.sink.until(RTVIServerMessageFrame)
        self.voice.synthesize.assert_not_called()
        self.handler = AsyncMock(side_effect=RuntimeError("private detail"))
        await self.worker.queue_frame(typed("Hello"))
        await self.sink.until(RTVIServerMessageFrame, 2)
        failed = self.sink.of(RTVIServerMessageFrame)[1].data
        self.assertTrue(failed["error"])
        self.assertNotIn("private", failed["answer"])
        await self.worker.queue_frame(RTVIClientMessageFrame(msg_id="1", type="stop"))
        await self.sink.until(InterruptionFrame)

    async def test_silence_and_long_turns_never_reach_the_agent(self):
        self.voice.transcribe.return_value = ""
        await self.speak()
        await self.sink.until(RTVIServerMessageFrame)
        self.assertEqual(self.sink.of(RTVIServerMessageFrame)[0].data, {"event": "silence"})
        self.voice.transcribe.reset_mock()
        await self.speak(MAX_TURN // 640 + 1)
        await self.sink.until(TTSAudioRawFrame)
        self.voice.transcribe.assert_not_called()
        self.handler.assert_not_awaited()

    @unittest.skipUnless(importlib.util.find_spec("fastapi") and importlib.util.find_spec("aiortc"),
                         "requires the web packages")
    async def test_page_is_local_and_guarded(self):
        import httpx

        from src.web import create_app

        self.voice.vad = Mock()
        self.voice.vad.params.stop_secs = 0.5
        app = create_app(self.voice, self.handler, lambda: {"memory": False})
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://localhost") as client:
            page = await client.get("/")
            self.assertIn("default-src 'none'", page.headers["content-security-policy"])
            self.assertEqual((await client.get("/status")).json()["stop_ms"], 500)
            self.assertEqual((await client.get("/status", headers={"host": "example.com"})).status_code, 400)
            self.assertEqual((await client.post("/api/offer", content="{}")).status_code, 415)
            self.assertEqual((await client.post("/api/offer", json={})).status_code, 400)
        source = PAGE.read_text("utf-8")
        self.assertNotIn("http", source)
        self.assertNotIn("innerHTML", source)


if __name__ == "__main__":
    unittest.main()
