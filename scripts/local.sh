#!/bin/bash
# Run one command with a loopback Ollama instance. Only stop servers we own.
set -eu
cd "$(dirname "$0")/.."
export PATH="$PWD/.runtime/ollama:$PATH"
export OLLAMA_HOST=127.0.0.1:11434 OLLAMA_NO_CLOUD=1 OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_NUM_PARALLEL=1
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
mkdir -p logs
ready() { curl --noproxy '*' --max-time 2 -fs http://127.0.0.1:11434/api/version >/dev/null; }
if ! ready; then
  ollama serve >logs/server.log 2>&1 &
  pid=$!
  trap 'kill "$pid" 2>/dev/null || true; wait "$pid" || true' EXIT
  for i in {1..60}; do
    ready && break
    kill -0 "$pid" 2>/dev/null || break
    sleep 1
  done
  ready || { echo "Ollama failed to start. See logs/server.log"; exit 1; }
fi
"$@"
