#!/bin/bash
set -eu
cd "$(dirname "$0")"
exec bash scripts/local.sh .venv/bin/python main.py "$@"
