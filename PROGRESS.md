# Proactive Voice Assistant — handoff

**2026-12-26. Installed and tested.** Work from the project checkout. The local installation has a dedicated virtual environment and downloaded models.

## Exact next steps

1. Launch from Terminal. The voice command is the only mode that opens the mic.

   ```bash
   cd /path/to/Proactive-Voice-Assistant
   ./run.sh --voice
   ```

2. If prompted, grant the host terminal microphone access. Try “Calculate twelve times seven.” Check /mute, /unmute, /stop and /quit. For spoken interruption wear headphones and run `./run.sh --voice --headphones`. Use `./run.sh` for text or `./run.sh --audio logs/input-math.wav --output logs/check.wav` for a device-free smoke test.
3. Memory is opt-in. Type `/memory on`, state a fact, type `/reset` and ask about it. Use `/memory list`, `/memory clear`, `/memory off`.
4. Configure only desired optional accounts locally using README and .env.example. For Calendar, use the desktop OAuth file in `credentials/google-client.json`, run `.venv/bin/python -m src.tools.calendar`, then list events. Inspect the proposed arguments before confirming. No event was created during development.
5. To recheck after changes, run `bash scripts/verify.sh` and `.venv/bin/python -m tests.test_nlp --benchmark`. Scripts use synthetic prompts and never open the microphone. See `logs/final-tests.log`, `logs/benchmark.json`, `logs/reply.wav` and `logs/verified-answer.wav` in the installed folder.

## Completed

- [x] Inspected macOS arm64 and upstream architecture at 16d1bcf. Upstream README states MIT, no LICENSE file found. Independent code with references in README.
- [x] uv Python 3.12.16, dedicated .venv in each folder. 288 installed packages passed uv pip check. requirements.lock records the macOS versions. Anaconda unchanged. Homebrew unnecessary.
- [x] Project-local Ollama 0.40.26 and qwen3:1.7b Q4_K_M verified. Server starts on loopback, stops when the launcher exits if it owns the server. Tested /api/chat and native tools with thinking off.
- [x] Local HF cache includes both MobileBERT safetensors, Whisper Base and reused MiniLM. Silero is bundled with Pipecat. spaCy en_core_web_sm and Kokoro INT8 ONNX with voices installed. Model checks and label probes passed.
- [x] Pipecat final-frame processing, speech, session history, private fact storage, FAISS recall, calculator, weather, Calendar, stdio MCP discovery, time, opt-in API tools, controls, permissions, configuration and tests saved.
- [x] All 36 tests passed in the target with both model flags enabled (11.131 s). Includes real local inference and mocked external requests. Real Open-Meteo sample and local MCP clock passed. Real Qwen recalled IIT Delhi after a conversation reset.
- [x] Installed launcher transcribed “Calculate 12 times 7.” and returned “84.” in a verified 24 kHz WAV. Warm gravity recording to complete reply measured 4.233 s. Tool-selection development sample 6/6, three local executions succeeded. Full measurements and scope in README.

## Known issues and pending verification

- [ ] Physical microphone, speakers, noise and barge-in still need a live session. Controls were tested with simulated devices. First startup can be slow. One initial cold classifier load took 59 seconds.
- [ ] Google OAuth, live Calendar reads/writes, Brave, Wolfram, Slack and optional Groq require local credentials. No real third-party account actions were taken.
- [ ] Small models sometimes misinterpret time or tools. Common local slots use explicit calendar arithmetic. Review the preview every time. Broader language and accent coverage is unmeasured.

Resolved errors include an early Ollama startup race (readiness polling), PyTorch/FAISS OpenMP conflict (separate local numeric worker), three missed tool selections (schema-constrained retry), and a wrong proposed calendar time (local slot resolution). Retested tomorrow at 3 PM as a 30-minute event, verified the next day's 15:00–15:30 local preview and cancelled. No unresolved core test failures.
