#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Build a CUDA_HOME that FlashInfer and vLLM can compile kernels with, for a host
# with no system CUDA toolkit of the training venv's version.
#
#   bash tmax/runbook/cuda_home.sh VENV DIR      # prints the CUDA_HOME to use
#
# Kernels compile at first use (FlashInfer's JIT cache, ~/.cache/flashinfer), with
# CUDA_HOME's nvcc against the headers next to it. The venv's own CUDA wheels do not
# make a usable toolkit: its nvcc and its runtime headers can be different minor
# versions (nvcc 13.4 with cudart 13.0 headers), which CCCL refuses at compile time
# ("CUDA compiler and CUDA toolkit headers are incompatible"), and an older nvcc
# earlier on PATH cannot target B300 (sm_103a). This installs, outside the venv,
# nvcc, crt, nvvm, nvrtc and CCCL at the venv's cudart version and cuBLAS at the
# venv's version, and lays them out the way FlashInfer links (lib64, lib64/stubs).
# The venv is not changed.
set -euo pipefail
VENV=$(realpath "${1:?usage: cuda_home.sh VENV DIR}")
DIR=$(realpath -m "${2:?usage: cuda_home.sh VENV DIR}")
PY=$VENV/bin/python
[ -x "$PY" ] || { echo "no $PY" >&2; exit 2; }
command -v uv >/dev/null || { echo "needs uv on PATH" >&2; exit 2; }

# The cudart and cuBLAS the venv's torch links against, from the installed wheels.
read -r CUDART CUBLAS < <("$PY" -c '
from importlib.metadata import version
print(version("nvidia-cuda-runtime"), version("nvidia-cublas"))')
MINOR=$(cut -d. -f1-2 <<< "$CUDART")
echo "venv cudart $CUDART, cublas $CUBLAS: toolkit $MINOR.* in $DIR" >&2

uv pip install --quiet --python "$PY" --target "$DIR" --no-deps \
    "nvidia-cuda-nvcc==$MINOR.*" "nvidia-cuda-crt==$MINOR.*" "nvidia-nvvm==$MINOR.*" \
    "nvidia-cuda-nvrtc==$MINOR.*" "nvidia-cuda-cccl==$MINOR.*" \
    "nvidia-cuda-runtime==$CUDART" "nvidia-cublas==$CUBLAS" >&2

HOME_DIR=$DIR/nvidia/cu${MINOR%%.*}
cd "$HOME_DIR"
ln -sfn lib lib64
for lib in cudart nvrtc cublas cublasLt; do
    real=$(ls "lib/lib$lib.so."* 2>/dev/null | grep -E "/lib$lib\.so\.[0-9]+$" | head -1)
    [ -n "$real" ] && ln -sfn "$(basename "$real")" "lib/lib$lib.so"
done
# The driver's libcuda; FlashInfer links -lcuda from lib64/stubs.
mkdir -p lib/stubs
driver=$(ldconfig -p 2>/dev/null | awk '/libcuda\.so(\.1)? / {print $NF; exit}')
[ -n "$driver" ] || { echo "no libcuda.so on this host (is the NVIDIA driver installed?)" >&2; exit 2; }
ln -sfn "$driver" lib/stubs/libcuda.so

got=$(bin/nvcc --version | sed -n 's/.*release \([0-9]*\.[0-9]*\).*/\1/p')
[ "$got" = "$MINOR" ] || { echo "nvcc $got does not match cudart $MINOR" >&2; exit 2; }
echo "$HOME_DIR"
