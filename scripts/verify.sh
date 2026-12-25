#!/bin/bash
# Exercise real local models, including one synthetic recording. No devices or cloud services.
set -euo pipefail
cd "$(dirname "$0")/.."
export RUN_MODEL_TESTS=1 RUN_OLLAMA_TESTS=1
if [ "${1:-}" != "--inside" ]; then
  exec bash scripts/local.sh bash scripts/verify.sh --inside
fi
.venv/bin/python -m unittest discover -v >logs/tests.log 2>&1 || { tail -40 logs/tests.log; exit 1; }
tail -5 logs/tests.log
.venv/bin/python -m scripts.benchmark | tee logs/benchmark.log
