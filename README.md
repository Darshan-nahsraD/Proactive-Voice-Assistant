<p align="center"><img src="assets/banner.svg" alt="Proactive Voice Assistant waveform banner" width="900"></p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/Inference-Local%20Ollama-6366f1" alt="Local Ollama">
  <img src="https://img.shields.io/badge/Voice-Pipecat-0891b2" alt="Pipecat">
  <img src="https://img.shields.io/badge/Tests-36%20passed-16a34a" alt="36 tests passed">
  <img src="https://img.shields.io/badge/Platform-macOS%20ARM64-475569?logo=apple&logoColor=white" alt="macOS ARM64">
</p>

<p align="center"><strong>A voice agent that listens, remembers with consent, and takes verified actions.</strong></p>

[Quick start](#quick-start) · [Architecture](#how-it-works) · [Integrations](#optional-services-and-privacy) · [Benchmarks](#verification)

## Quick start

```bash
bash scripts/setup.sh
./run.sh --voice
```

Requires Apple Silicon macOS and uv. Setup downloads the local models and installs an isolated environment. Grant microphone permission when macOS asks.


A local English assistant for an 8 GB Apple Silicon Mac. It listens only when launched in voice mode. Two independent sentence classifiers let it respond, remember a fact with consent, do both, or ignore filler. Qwen answers questions, selects tools and explains results.

## Run on this Mac

```bash
cd /path/to/Proactive-Voice-Assistant
./run.sh --voice
```

Allow microphone access for the terminal or editor if macOS prompts. For spoken interruptions, wear headphones and use `./run.sh --voice --headphones`. In speaker mode playback suppresses input plus a short echo tail. Type `/stop` to interrupt playback. Use `/mute`, `/unmute`, and `/quit` followed by Enter. The terminal shows mic status, transcripts, decisions, tools and timing. A slow first turn can occur when macOS loads native libraries and model weights.

| Command | Purpose |
| --- | --- |
| `./run.sh` | Interactive text with the mic off |
| `./run.sh --ask "Explain gradient descent."` | One response |
| `./run.sh --audio question.wav --output reply.wav` | Process one recorded utterance without opening the mic |
| `./run.sh --voice --memory` | Opt into persistent local facts for this session |
| `./run.sh --light --no-mcp` | Use rules and keyword retrieval, skip MCP |
| `/tools` | List registered tools |
| `/memory on`, `/memory off`, `/memory list`, `/memory clear` | Control storage, retrieval and deletion |
| `/reset` | Forget the conversation and outstanding requests |
| `/confirm`, `/cancel` | Approve or discard the displayed tool and arguments |

Try `/memory on`, then “I study at IIT Delhi.” Type `/reset` and ask “Which college do I study at?” Try “Calculate 19 times 3” or “What time is it in UTC?” For “Schedule a meeting tomorrow at 3 PM,” supply a title and duration when asked. Check the actual title, date, offset and duration before confirming. Say “confirm” or “cancel” in voice mode. A pending request expires after 90 seconds or a different turn. A standalone `--ask` cannot confirm a follow-up.

## How it works

```mermaid
flowchart TD
    A[Microphone] --> B[Silero VAD]
    B --> C[Whisper Base INT8]
    C --> D[spaCy + MobileBERT classifiers]
    D -->|Useful fact + consent| E[(Local memory / FAISS)]
    D -->|Request| F[Qwen3 via Ollama]
    E --> F
    F --> G[Validated tools / MCP]
    G -->|Result| F
    F --> H[Kokoro TTS]
    H --> I[Speaker]
    classDef model fill:#312e81,stroke:#818cf8,color:#fff
    class C,D,F,H model
```

```text
Mic → sounddevice → Pipecat Silero VAD → bounded 16 kHz utterance
                                            ↓
                            Pipecat WhisperProcessor (Base INT8)
                                            ↓
Text input ───────────────→ finalized TranscriptionFrame
                                            ↓
                          ClassifierProcessor → spaCy → MobileBERT × 2
                                          ↙     ↓     ↘
                                     ignore   answer   save local fact (opt-in)
                                                 ↕
                                  Qwen3 1.7B via Ollama ← recent turns + MiniLM / FAISS
                                                 ↕
                            validated Python and MCP tools → confirmation if external
                                                 ↓
                                 Kokoro INT8 → cancellable playback
```

The Pipecat worker handles finalized turns. Device capture and playback run around it so a new utterance can cancel generation. The local API streams tokens, with thinking off. The assistant waits for a complete decision before executing tools or speaking. It synthesizes one sentence ahead. Qwen gets a small relevant subset of schemas, one JSON-schema retry on invalid or missed tool calls and at most one execution per turn. Calendar changes return the actual API receipt. The built-in calculator interprets a restricted arithmetic syntax tree. Trig uses radians.

The default context is 3,072 tokens with four recent turns. Inference runs off the audio loop. FAISS runs in an isolated process to avoid the incompatible OpenMP libraries bundled with PyTorch and FAISS on this Mac. Only numeric vectors cross its pipe. Saved text lives in a private JSON file. The search index is rebuilt in memory.

## Install on another Apple Silicon Mac

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run `bash scripts/setup.sh` from the checkout. It prepares a local Python 3.12 environment with the macOS lock file, installs the checksum-verified Ollama CLI in `.runtime` if needed, and pulls only `qwen3:1.7b`. No Homebrew or global Python changes are required. The launcher uses loopback and stops only the server it started. To repair model downloads separately, run `.venv/bin/python scripts/models.py` and `bash scripts/local.sh bash scripts/pull.sh`. Silero comes with Pipecat and the spaCy model with the Python installation.

Edit `configs/config.yaml` for thresholds, history, voice or model settings. Set `voice.tts` to `pyttsx3` for system playback instead of Kokoro. WAV export always uses Kokoro.

## Optional services and privacy

Copy `.env.example` to `.env` only if configuring services. Keep credentials local. No key is needed for the core application.

- **Weather** uses [Open-Meteo](https://open-meteo.com/en/docs) and its geocoder, with GeoNames locations. Confirm the proposed city before transmission.
- **Google Calendar** uses the primary calendar. Enable Calendar API, create a desktop OAuth client, save its JSON as `credentials/google-client.json`, and run `.venv/bin/python -m src.tools.calendar`. Authorize in the browser. The scopes are `calendar.events.owned` and `calendar.freebusy`. List events before renaming, moving or cancelling. Changes use exact IDs and ETags. Recheck Calendar before retrying an interrupted write.
- **MCP** uses the [official Python SDK](https://github.com/modelcontextprotocol/python-sdk) over private stdio with dynamic discovery. The included server exposes local time and small adapters to provider APIs. Set `BRAVE_API_KEY` or `WOLFRAM_APP_ID` for [Brave Search](https://api.search.brave.com/) or [Wolfram short answers](https://products.wolframalpha.com/short-answers-api/documentation/). Read-only Slack also needs `SLACK_BOT_TOKEN`, `SLACK_CHANNEL_ID`, channel history access and `slack_history` in `mcp.allow`. No public server or legacy Node packages are needed.
- **Groq** is optional. Configure both `GROQ_API_KEY` and a model available to your account in `GROQ_MODEL`. When Ollama fails, type `/groq` to submit the current question without memory or chat history.

Memory defaults off. Disabling it leaves saved facts on disk until cleared. Local JSON is unencrypted. Credential filtering is heuristic. Avoid dictating secrets. Terminal scrollback can contain personal data. No microphone audio or transcripts are written to a log automatically. The test benchmark writes only its scripted examples.

## Verification

```bash
.venv/bin/python -m unittest discover -v
bash scripts/local.sh env RUN_MODEL_TESTS=1 RUN_OLLAMA_TESTS=1 .venv/bin/python -m unittest discover -v
.venv/bin/python -m tests.test_nlp --benchmark
bash scripts/local.sh .venv/bin/python -m scripts.benchmark
```

The labelled smoke set in `tests/test_nlp.py` contains 16 prompts. At 0.75, the raw actionable classifier measured precision 0.889, recall 1.000 and F1 0.941. Contextable measured 1.000 for all three. These few hand-labelled prompts do not estimate production performance. Both published configs omit semantic labels. The author's classifiers and real positive/negative probes identify index 1 as positive.

### Measured on this Mac

A warm synthetic recording of “Explain gravity in one sentence” produced 9.47 seconds of speech. The timings below describe a single run on this Mac, excluding initial model loads, real-time recording and playback.

| Measurement | Observed |
| --- | ---: |
| Silero scan | 13 ms |
| Whisper transcription | 540 ms |
| Qwen response for this clip | 964 ms |
| Kokoro full reply synthesis | 2,176 ms |
| Entire clip to completed waveform, including routing | 4,233 ms |
| Peak Python process RSS, excluding Ollama and child processes | 774.3 MiB |
| Tool choice including one direct answer | 6/6 |
| Local tool execution | 3/3 |

The six-prompt development check improved from 3/6 to 6/6 after adding a structured retry. This measures the whole routing policy on those examples. Weather and calendar selection stopped at confirmation. The three executions were two calculations and a real MCP clock lookup. A separate live Open-Meteo lookup succeeded. See `logs/benchmark.json` and `logs/reply.wav` on the installed Mac. Run `bash scripts/verify.sh` to repeat the suite and generate fresh measurements.

### Limits and next tests

- The suite passed 36 tests with model flags enabled. Device capture, interruption and playback controls used simulated devices. The audio path used actual speech models with synthesized input.
- Google Calendar writes and failures used mock HTTP responses. A real Qwen scheduling preview was cancelled without contacting Google. Try a local date such as tomorrow, a weekday, or YYYY-MM-DD, a clock time like 3 PM and a numeric duration. Check every proposed detail. Ambiguous dates and complex time zones need further testing.
- Live Brave, Wolfram, Slack and Groq requests need user credentials. Tool schemas are filtered by English keywords. Paraphrases, noisy speech and uncommon accents can cause misses.
- Next improvements include measuring physical microphone latency and evaluating a larger held-out set of recorded prompts.

## Credits

Independent implementation informed by [Pranjal Pravesh's proactive-agent](https://github.com/pranjal-pravesh/proactive-agent/tree/16d1bcf97a2fd2b9d071027949ec050070b593da). Its README states MIT and the examined tree lacked a separate license file. No upstream source was copied. Uses the author's [actionable](https://huggingface.co/pranjal-pravesh/mobilebert-finetuned-actionable) and [contextable](https://huggingface.co/pranjal-pravesh/mobilebert-finetuned-contextable) MobileBERT safetensors without retraining.

Other components include [Pipecat](https://docs.pipecat.ai/pipecat/fundamentals/custom-frame-processor), [Silero VAD](https://github.com/snakers4/silero-vad), [Faster-Whisper Base](https://huggingface.co/Systran/faster-whisper-base), [spaCy English](https://spacy.io/models/en), [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), [FAISS](https://github.com/facebookresearch/faiss), [Qwen3](https://ollama.com/library/qwen3:1.7b), [Ollama tools](https://docs.ollama.com/capabilities/tool-calling) and [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) via [kokoro-onnx](https://github.com/thewh1teagle/kokoro-onnx). Weights and third-party binaries remain outside version control.
