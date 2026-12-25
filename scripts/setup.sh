#!/bin/bash
# Run from a project checkout on macOS arm64 with uv on PATH.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p models logs
if ! test -x .venv/bin/python; then
  uv venv --python 3.12 .venv
fi
uv pip install --python .venv/bin/python -r requirements.lock
uv pip check --python .venv/bin/python
bash scripts/install_ollama.sh
.venv/bin/python scripts/models.py
bash scripts/local.sh bash scripts/pull.sh
