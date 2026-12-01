#!/bin/bash
set -euo pipefail
cd /home/jake/src/llama-tt
echo "==== build start $(date) ===="
echo "host=$(hostname) pid=$$ nice=$(nice) nproc=$(nproc)"
echo "MemAvailable=$(awk '/MemAvailable:/ {printf "%.1f GiB", $2/1024/1024}' /proc/meminfo)"
echo "load=$(cut -d' ' -f1-3 /proc/loadavg)"

export TT_METAL_HOME=/home/jake/tt-metal
export TT_METAL_RUNTIME_ROOT=/home/jake/tt-metal
export TT_METAL_BUILD_DIR=/home/jake/tt-metal/build_Release

# cmake/python helpers only; this script does not run llama-cli or open a device
# shellcheck disable=SC1091
source /home/jake/tt-metal/python_env/bin/activate

echo "TT_METAL_HOME=$TT_METAL_HOME"
echo "TT_METAL_BUILD_DIR=$TT_METAL_BUILD_DIR"
echo "which cmake=$(which cmake)"
echo "HACK_DISABLE_CUSTOM_KERNELS=${HACK_DISABLE_CUSTOM_KERNELS:-OFF}"
echo "==== cmake ===="
cmake -S . -B build \
  -DGGML_METALIUM=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=OFF \
  -DLLAMA_BUILD_UI=OFF \
  -DGGML_METALIUM_HACK_DISABLE_CUSTOM_KERNELS="${HACK_DISABLE_CUSTOM_KERNELS:-OFF}"

echo "==== cmake --build -j2 $(date) ===="
# Only the binaries needed for later card tests; skip the broken/unneeded Web UI
cmake --build build -j2 --target llama-cli llama-bench test-backend-ops
echo "==== build success $(date) ===="
echo "---- binaries ----"
ls -lh build/bin/llama-cli build/bin/llama-bench build/bin/test-backend-ops 2>&1 || true
find build -maxdepth 4 -type f \( -name 'llama-cli' -o -name 'llama-bench' -o -name 'test-backend-ops' \) -ls 2>/dev/null || true
