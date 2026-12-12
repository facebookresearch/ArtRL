#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Usage: CD_MODEL=... RL_GPUS=0,1 ./smoke.sh NEW_ROOT [artrl|fixed]
set -euo pipefail
ROOT=$(realpath -m "${1:?supply a fresh experiment directory}")
ARM=${2:-artrl}
: "${CD_MODEL:?set CD_MODEL to a local Qwen3-0.6B checkpoint}"
: "${RL_GPUS:?set RL_GPUS to trainer,generator device indices}"
CD_MODEL=$(realpath "$CD_MODEL")
export CD_MODEL
test -f "$CD_MODEL/config.json" || { echo "Missing $CD_MODEL/config.json" >&2; exit 1; }
DIR=$(cd "$(dirname "$0")" && pwd)
cd "$DIR/../../../../.."
PY=${PY:-python}
args=()
check=()
case "$ARM" in
  artrl)
    command -v codex >/dev/null || { echo "Install the Codex CLI first" >&2; exit 1; }
    codex login status
    args=(--author codex --batch 8 --parallel 1 --flush-seconds 5)
    check=(--check-rewrites)
    ;;
  fixed) ;;
  *) echo "Choose artrl or fixed" >&2; exit 2 ;;
esac
export CD_STEPS=25 CD_PROMPTS=32 CD_VAL_INTERVAL=10 CD_VAL_K=2
export CD_SEED=0 CD_LR=0.02 CD_REINSERT_WINDOW=128
export WANDB_PROJECT=${WANDB_PROJECT:-artrl-countdown}
module=backbone.torchtitan.rl.examples.countdown
"$PY" -m "$module.prepare" "$ROOT" --val4 32 --val5 32
echo "Follow training with tail -F '$ROOT/logs/trainer.log'"
"$DIR/run.sh" "$ROOT" "$ARM" "${args[@]}"
"$PY" -m "$module.report" "$ROOT" "${check[@]}"
