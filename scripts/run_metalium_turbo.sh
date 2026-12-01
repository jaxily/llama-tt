#!/usr/bin/env bash
# Quality-preserving Metalium turbo decode (~1.5× vs eager on SmolLM2-135M).
# Docs: runs/2026-12-01/STATUS.md
set -euo pipefail
: "${TT_METAL_HOME:=/home/jake/tt-metal}"
: "${TT_METAL_RUNTIME_ROOT:=$TT_METAL_HOME}"
: "${TT_METAL_BUILD_DIR:=$TT_METAL_HOME/build_Release}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export LD_LIBRARY_PATH="$ROOT/build-kernelport/bin:${TT_METAL_BUILD_DIR}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export GGML_METALIUM_CUSTOM_KERNELS="${GGML_METALIUM_CUSTOM_KERNELS:-1}"
export GGML_METALIUM_TRACE="${GGML_METALIUM_TRACE:-1}"
export TT_METAL_LOGGER_LEVEL="${TT_METAL_LOGGER_LEVEL:-Fatal}"
exec "$ROOT/build-kernelport/bin/llama-completion" -ngl 99 -nkvo --temp 0 "$@"
