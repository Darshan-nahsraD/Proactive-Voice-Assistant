#!/bin/bash
set -eu
ollama pull qwen3:1.7b >logs/pull.log 2>&1 || { tail -c 400 logs/pull.log; exit 1; }
ollama show qwen3:1.7b
curl --fail -sS http://127.0.0.1:11434/api/chat -d '{"model":"qwen3:1.7b","messages":[{"role":"user","content":"Say hello in five words"}],"stream":false,"think":false,"options":{"num_ctx":3072,"num_predict":32}}'
