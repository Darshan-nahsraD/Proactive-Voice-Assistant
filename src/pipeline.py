"""One Pipecat worker for microphone turns, audio files and typed turns."""
import asyncio
import time
from datetime import datetime, timezone

import numpy as np
from pipecat.frames.frames import InputAudioRawFrame, TranscriptionFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.workers.runner import WorkerRunner


def transcript(text):
    return TranscriptionFrame(text=text, user_id="local", timestamp=datetime.now(timezone.utc).isoformat(),
                              finalized=True)


class WhisperProcessor(FrameProcessor):
    def __init__(self, voice):
        super().__init__()
        self.voice = voice

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if isinstance(frame, InputAudioRawFrame) and direction == FrameDirection.DOWNSTREAM:
            future = frame.metadata["turn"]
            if future.done():
                return
            try:
                samples = np.frombuffer(frame.audio, dtype="<i2").astype("f4") / 32768
                before = time.monotonic()
                text = await asyncio.to_thread(self.voice.transcribe, samples)
                self.voice.stt_ms = round(1000 * (time.monotonic() - before))
                frame = transcript(text)
                frame.metadata["turn"] = future
            except Exception as exc:
                if not future.done():
                    future.set_exception(exc)
                return
        await self.push_frame(frame, direction)


class ClassifierProcessor(FrameProcessor):
    """Run independent classification, memory and response policy once on a final."""
    def __init__(self, handler):
        super().__init__()
        self.handler = handler

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if (isinstance(frame, TranscriptionFrame) and frame.finalized
                and direction == FrameDirection.DOWNSTREAM):
            future = frame.metadata.get("turn")
            if future is not None and not future.done():
                # Cancelling an interrupted turn also cancels its in-flight LLM response.
                work = asyncio.create_task(self.handler(frame.text))
                def cancel_if_needed(done):
                    if done.cancelled():
                        work.cancel()
                future.add_done_callback(cancel_if_needed)
                try:
                    answer = await work
                    if not future.done():
                        future.set_result(answer)
                except asyncio.CancelledError:
                    if not future.cancelled():
                        raise
                except Exception as exc:
                    if not future.done():
                        future.set_exception(exc)
                finally:
                    future.remove_done_callback(cancel_if_needed)
        await self.push_frame(frame, direction)


class Session:
    def __init__(self, voice, handler):
        self.worker = PipelineWorker(
            Pipeline([WhisperProcessor(voice), ClassifierProcessor(handler)]),
            idle_timeout_secs=None, enable_rtvi=False, enable_turn_tracking=False)
        self.runner = WorkerRunner(handle_sigint=False)
        self.lock = asyncio.Lock()

    async def __aenter__(self):
        await self.runner.add_workers(self.worker)
        self.task = asyncio.create_task(self.runner.run())
        return self

    async def __aexit__(self, *args):
        if not self.task.done():
            await self.worker.cancel()
        await self.task

    async def _submit(self, frame):
        async with self.lock:
            future = asyncio.get_running_loop().create_future()
            frame.metadata["turn"] = future
            await self.worker.queue_frame(frame)
            try:
                done, _ = await asyncio.wait([future, self.task], timeout=150,
                                             return_when=asyncio.FIRST_COMPLETED)
                if future in done:
                    return future.result()
                if self.task in done:
                    self.task.result()
                    raise RuntimeError("Pipecat stopped")
                raise TimeoutError("Turn deadline exceeded")
            finally:
                if not future.done():
                    future.cancel()

    async def text(self, text):
        return await self._submit(transcript(text))

    async def audio(self, samples):
        audio = (np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes()
        return await self._submit(InputAudioRawFrame(audio=audio, sample_rate=16000, num_channels=1))
