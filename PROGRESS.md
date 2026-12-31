# Project status

## Completed

- Local Pipecat voice and browser WebRTC interfaces, shared assistant and tool routing.
- Speech formatting, configurable Whisper example phrases and conversational mode.
- Default suite verified with 68 tests, 64 passed and 4 skipped. Unawaited-mock warnings appeared in assistant tests.

## Next steps

- Run `bash scripts/verify.sh` for opt-in model tests and benchmarks.
- Verify microphone permissions, browser audio and interruption on the target Mac.
- Configure optional integrations locally using `.env.example` and the README.

Keep credentials, personal memory, logs and downloaded models outside version control.
