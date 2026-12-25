"""Real local integration measurements. No sound device, external tool, or user data."""
import asyncio
import json
import os
import tempfile
import time
from pathlib import Path

import httpx
import soundfile as sf
from scipy.signal import resample_poly

from main import Assistant, Session, Voice, connect, peak_mb, settings

CASES = [
    ("Calculate 17 times 6.", "calculator"),
    ("Calculate the square root of 81.", "calculator"),
    ("What time is it in UTC?", "local_time"),
    ("What is the weather in Paris?", "weather"),
    ("List my upcoming calendar events.", "calendar_list"),
    ("Explain gradient descent.", None),
]


async def measure():
    config = settings()
    config["mcp"] = {"enabled": True, "allow": ["local_time"]}
    os.environ.pop("GROQ_API_KEY", None)
    async with httpx.AsyncClient(trust_env=False) as client:
        tags = (await client.get("http://127.0.0.1:11434/api/tags")).json()
        assert any(r["name"] == config["ollama"]["model"] for r in tags["models"]), "Pull Qwen first"
    with tempfile.TemporaryDirectory() as tmp:
        config.update(memory_enabled=True, memory_path=str(Path(tmp) / "sample.json"))
        async with connect(config) as extra:
            voice = Voice(config)
            agent = Assistant(config, extra, report=lambda *_: None)
            record = {}

            async def handle(text):
                record["transcript"] = text
                return await agent.handle(text)

            async with Session(voice, handle) as session:
                await session.text("Hmm, okay.")
                print("Warm up:", await session.text("Hello!"), flush=True)
                print("Store:", await session.text("I study at IIT Delhi."), flush=True)
                await session.text("/reset")
                retrieval = await session.text("Which college do I study at?")
                print("Recall:", retrieval, flush=True)
                record["recall"] = retrieval
                await session.text("/memory clear")
                await session.text("/memory off")
                hit = attempted = success = 0
                record["cases"] = []
                for request, expected in CASES:
                    await session.text("/reset")
                    reply = await session.text(request)
                    selected = agent.last_tool
                    if expected in {"calculator", "local_time"}:
                        attempted += 1
                        success += int(selected == expected and agent.tool_success)
                    hit += int(selected == expected and (expected is not None or bool(reply)))
                    row = dict(prompt=request, expected=expected, selected=selected, answer=reply)
                    record["cases"].append(row)
                    print(row, flush=True)
                    if expected is None:
                        record["single_llm_ms"] = agent.llm.last_ms
                record["correct_selection"] = [hit, len(CASES)]
                record["local_execution"] = [success, attempted]
                await session.text("/reset")
                # Measure a warm, one-utterance clip through the actual production worker.
                waveform, rate = await asyncio.to_thread(voice.synthesize, "Explain gravity in one sentence.")
                samples = resample_poly(waveform, 16000, rate).astype("float32")
                await asyncio.to_thread(voice.transcribe, samples)
                await voice.detect(samples)
                before = time.perf_counter()
                try:
                    assert await voice.detect(samples)
                    after_vad = time.perf_counter()
                    reply = await session.audio(samples)
                    assert reply, "Empty response from voice pipeline"
                    after_reply = time.perf_counter()
                    waveform, rate = await asyncio.to_thread(voice.synthesize, reply)
                    after_tts = time.perf_counter()
                finally:
                    await voice.vad.cleanup()
                record.update(vad_ms=round((after_vad-before)*1000), stt_ms=voice.stt_ms,
                              llm_ms=agent.llm.last_ms, tts_ms=round((after_tts-after_reply)*1000),
                              clip_to_reply_ms=round((after_tts-before)*1000), python_peak_mib=peak_mb(),
                              answer=reply, output_seconds=round(len(waveform)/rate, 2))
                print(json.dumps(record, indent=2), flush=True)
                Path("logs").mkdir(exist_ok=True)
                Path("logs/benchmark.json").write_text(json.dumps(record, indent=2))
                sf.write("logs/reply.wav", waveform, rate)


if __name__ == "__main__":
    asyncio.run(measure())
