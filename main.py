"""Proactive assistant. Text mode is the default. Only --voice and --web use a microphone."""
import argparse
import asyncio
import json
import os
import resource
import sys
import time
from importlib.util import find_spec
from pathlib import Path

import yaml
from dotenv import load_dotenv

from src.assistant import Assistant, HELP, sensitive
from src.mcps.client import connect
from src.pipeline import Session
from src.voice import Voice

ROOT = Path(__file__).resolve().parent


def settings():
    load_dotenv(ROOT / ".env")
    return yaml.safe_load((ROOT / "configs/config.yaml").read_text())


def peak_mb():
    unit = 1024**2 if sys.platform == "darwin" else 1024
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / unit, 1)


async def main(args):
    config = settings()
    if args.web:
        missing = [name for name in ("aiortc", "fastapi", "uvicorn") if find_spec(name) is None]
        if missing:
            sys.exit(f"Web mode needs extra packages ({', '.join(missing)} missing). Run:\n"
                     "  uv pip install --python .venv/bin/python -r requirements.lock")
    if args.light:
        config["light"] = True
    if args.memory:
        config["memory_enabled"] = True
    if args.headphones:
        config["voice"]["headphones"] = True
    if args.no_mcp:
        config["mcp"]["enabled"] = False
    voice = Voice(config)
    async with connect(config) as extras:
        agent = Assistant(config, extras)
        last_stats = {}

        async def interact(text):
            if not text.strip():
                return ""
            start = time.monotonic()
            print("You >", "[redacted]" if sensitive(text) else text, flush=True)
            try:
                answer = await agent.handle(text)
            except Exception as exc:
                print(f"[error] {type(exc).__name__}. Check model installation and config.", file=sys.stderr)
                if args.ask or args.audio or args.web:
                    raise
                return ""
            ms = round((time.monotonic() - start) * 1000)
            stats = dict(event="turn", elapsed_ms=ms, tool=agent.last_tool,
                         success=agent.tool_success, peak_mib=peak_mb())
            if voice.stt_ms is not None:
                stats["stt_ms"] = voice.stt_ms
                voice.stt_ms = None
            print("Assistant >", answer or "[ignored]", flush=True)
            print(json.dumps(stats), flush=True)
            last_stats.clear()
            last_stats.update(stats)
            return answer

        if args.web:
            from src.web import serve

            def web_stats() -> dict:
                return {**last_stats, "memory": agent.enabled, "awaiting": agent.pending is not None,
                        "chat": agent.chatty, "saved": agent.saved}
            await serve(voice, interact, agent.nlp, agent.llm, web_stats, args.port, not args.no_browser)
            return
        async with Session(voice, interact) as session:
            if args.voice:
                await voice.listen(session.audio, session.text)
                return
            print(f"[mic OFF] memory={'on' if agent.enabled else 'off'} "
                  f"classifiers={'rules' if config.get('light') else 'MobileBERT'}", flush=True)
            if args.audio:
                import numpy as np
                import soundfile as sf
                from scipy.signal import resample_poly

                audio, rate = sf.read(args.audio, dtype="float32", always_2d=True)
                samples = resample_poly(audio.mean(axis=1), 16000, rate).astype(np.float32)
                try:
                    if not await voice.detect(samples):
                        print("No speech detected.")
                        return
                    answer = await session.audio(samples)
                finally:
                    await voice.vad.cleanup()
            elif args.ask:
                answer = await session.text(args.ask)
            else:
                print(HELP, flush=True)
                while True:
                    try:
                        line = await asyncio.to_thread(input, "> ")
                    except EOFError:
                        break
                    if line.strip().casefold() in {"/quit", "/exit"}:
                        break
                    await session.text(line)
                return
            if args.output and answer:
                import soundfile as sf

                waveform, rate = await asyncio.to_thread(voice.synthesize, answer)
                sf.write(args.output, waveform, rate)
                print("Saved audio to", args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--voice", action="store_true", help="start microphone in the foreground")
    mode.add_argument("--web", action="store_true", help="open the Pipecat page in a browser on this Mac")
    mode.add_argument("--ask", help="one typed request")
    mode.add_argument("--audio", type=Path, help="single recorded utterance instead of live microphone")
    parser.add_argument("--output", type=Path, help="write a WAV reply for --audio or --ask")
    parser.add_argument("--memory", action="store_true", help="enable local personal memory this session")
    parser.add_argument("--light", action="store_true", help="use rule-based classification and retrieval")
    parser.add_argument("--port", type=int, default=7860, help="port for --web")
    parser.add_argument("--no-browser", action="store_true", help="with --web, do not open the page automatically")
    parser.add_argument("--no-mcp", action="store_true")
    parser.add_argument("--headphones", action="store_true", help="allow spoken barge-in during playback")
    options = parser.parse_args()
    if options.output and not (options.audio or options.ask):
        parser.error("--output requires --ask or --audio")
    for field in ("audio", "output"):
        if value := getattr(options, field):
            setattr(options, field, value.resolve())
    os.chdir(ROOT)
    try:
        asyncio.run(main(options))
    except KeyboardInterrupt:
        print("Stopped.")
