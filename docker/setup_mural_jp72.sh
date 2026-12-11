#!/usr/bin/env bash
# Run INSIDE the container if you need to (re)compile MURAL after changing
# pcdet sources. The normal build_jetson_jp72.sh flow pre-extracts the compiled
# .so files, so this is only a fallback.
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/root/anytime/MURAL}"
CUDA_ARCH="${CUDA_ARCH:-8.7}"
MAX_JOBS="${MAX_JOBS:-8}"

cd "${REPO_ROOT}"

export TORCH_CUDA_ARCH_LIST="${CUDA_ARCH}"
export CXXFLAGS="${CXXFLAGS:-} -std=c++17"
export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS:-} -std=c++17"

python3 setup.py build_ext --inplace

rm -rf pcdet/trt_plugins/slice_and_batch_nhwc/build
cmake -S pcdet/trt_plugins/slice_and_batch_nhwc \
      -B pcdet/trt_plugins/slice_and_batch_nhwc/build \
      -DCUDA_ARCH="${CUDA_ARCH}"
cmake --build pcdet/trt_plugins/slice_and_batch_nhwc/build -j "${MAX_JOBS}"
