#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
mkdir -p .runtime/ollama
if ! command -v ollama >/dev/null && ! test -x .runtime/ollama/ollama; then
  curl --fail --location --retry 3 -C - https://github.com/ollama/ollama/releases/download/v0.40.26/ollama-darwin.tgz -o .runtime/ollama-darwin.tgz
  echo '9398294c675959cbe0e01aa87682dc01efd36a38d307eaa7ce1ba4bae040ab3c  .runtime/ollama-darwin.tgz' | shasum -a 256 -c -
  tar -xzf .runtime/ollama-darwin.tgz -C .runtime/ollama
fi
