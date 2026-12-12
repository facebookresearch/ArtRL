#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Build the conda env the Countdown example trains in: Python 3.12 from
# miniforge, then the pinned GPU stack of tmax/runbook (torch 2.14 nightly cu130,
# vLLM, monarch, torchstore) installed into it with uv.
#
#   PREFIX=/data/$USER backbone/torchtitan/rl/examples/countdown/setup_env.sh
#
# Puts miniforge at $PREFIX/miniforge3, the env at $PREFIX/envs/artrl-countdown and
# uv's cache at $PREFIX/cache/uv (a home quota will not hold them). Needs Linux
# x86_64 and an NVIDIA driver for CUDA 13 (>= 580).
set -euo pipefail
PREFIX=${PREFIX:?set PREFIX to a directory with ~20 GB free}
REPO=$(cd "$(dirname "$0")/../../../../.." && pwd)
ENV=$PREFIX/envs/artrl-countdown
export UV_CACHE_DIR=$PREFIX/cache/uv
mkdir -p "$PREFIX/envs" "$UV_CACHE_DIR"

if [ ! -x "$PREFIX/miniforge3/bin/conda" ]; then
  curl -fsSL -o "$PREFIX/miniforge.sh" \
    https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
  bash "$PREFIX/miniforge.sh" -b -p "$PREFIX/miniforge3"
fi
[ -x "$ENV/bin/python" ] || "$PREFIX/miniforge3/bin/conda" create -y -p "$ENV" python=3.12

# The exact environment of the reference run (tmax/runbook/uv.lock).
(cd "$REPO/tmax/runbook" && UV_PROJECT_ENVIRONMENT=$ENV UV_LINK_MODE=copy \
  uv sync --frozen --python "$ENV/bin/python")

# The lock pins each NVIDIA library twice, for cu12 and cu13, and both wheels
# write the same file (e.g. nvidia/nccl/lib/libnccl.so.2). Whichever installs last
# wins; when it is cu12, torch fails with "undefined symbol: ncclCommResume" or a
# cuDNN 9.10-vs-9.24 mismatch. Reinstall the cu13 ones so they win.
CU13=$(grep -oE '"nvidia-[a-z-]+-cu13==[^"]+"' "$REPO/tmax/runbook/pyproject.toml" \
  | tr -d '"' | sort -u)
uv pip install --python "$ENV/bin/python" \
  $(for p in $CU13; do echo --reinstall-package "${p%%==*}"; done) $CU13

cd /tmp && "$ENV/bin/python" -c "
import torch, vllm, monarch
print('torch', torch.__version__, 'cuda', torch.cuda.is_available(),
      'cudnn', torch.backends.cudnn.version(), 'nccl', torch.cuda.nccl.version())"
echo "env ready: $ENV  (conda activate $ENV)"
