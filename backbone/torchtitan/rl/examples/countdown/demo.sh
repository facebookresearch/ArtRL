#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Usage: CD_MODEL=... RL_GPUS=0,0 ./demo.sh NEW_ROOT
# Set ART_GPUS to a second pair for concurrent runs.
set -euo pipefail
ROOT=$(realpath -m "${1:?supply a fresh experiment directory}")
: "${CD_MODEL:?set CD_MODEL to a local Qwen3-0.6B checkpoint}"
: "${RL_GPUS:?set RL_GPUS to trainer,generator device indices}"
CD_MODEL=$(realpath "$CD_MODEL")
export CD_MODEL
test -f "$CD_MODEL/config.json" || { echo "Missing $CD_MODEL/config.json" >&2; exit 1; }
# The ART-RL author runs on Codex; fall back to Claude Code when Codex is unusable.
AUTHOR_CLI=${AUTHOR_CLI:-}
if [ -z "$AUTHOR_CLI" ]; then
  if command -v codex >/dev/null && codex login status >/dev/null 2>&1; then
    AUTHOR_CLI=codex
  elif command -v claude >/dev/null; then
    echo "WARNING: the Codex CLI is missing or not logged in (run 'codex login')." >&2
    echo "WARNING: using Claude Code as the ART-RL task author; results may differ." >&2
    AUTHOR_CLI=claude
  else
    echo "ART-RL needs a task-author CLI: run 'codex login', or install Claude Code" >&2
    echo "('claude'), or set AUTHOR_CLI=codex|claude." >&2
    exit 1
  fi
fi
AUTHOR_MODEL=${AUTHOR_MODEL:-}
echo "ART-RL task author: $AUTHOR_CLI${AUTHOR_MODEL:+ (model $AUTHOR_MODEL)}"
DIR=$(cd "$(dirname "$0")" && pwd)
cd "$DIR/../../../../.."
PY=${PY:-python}
module=backbone.torchtitan.rl.examples.countdown
export CD_STEPS=80 CD_PROMPTS=16 CD_VAL_INTERVAL=10 CD_VAL_K=4 CD_TRAIN_FEEDBACK=1
export CD_SEED=${CD_SEED:-42} CD_LR=0.02 CD_MAX_NORM=1.0 CD_REINSERT_WINDOW=0
export WANDB_PROJECT=${WANDB_PROJECT:-artrl-countdown}
export WANDB_RUN_GROUP=${WANDB_RUN_GROUP:-$(basename "$ROOT")}
"$PY" -m "$module.prepare" "$ROOT/fixed" "$ROOT/art" --train 128 --train-operands 5 \
  --val4 128 --val5 128 --val6 128
echo "Follow progress with tail -F $ROOT/{fixed,art}/logs/trainer.log"
run_fixed() {
  WANDB_RUN_NAME="$WANDB_RUN_GROUP-fixed" "$DIR/run.sh" "$ROOT/fixed" fixed
}
run_art() {
  WANDB_RUN_NAME="$WANDB_RUN_GROUP-art" RL_GPUS="${ART_GPUS:-$RL_GPUS}" \
    "$DIR/run.sh" "$ROOT/art" artrl --author trace --cli "$AUTHOR_CLI" --parallel 4 --batch 8 \
    --poll 0.5 --flush-seconds 1 --max-rewrites 16 ${AUTHOR_MODEL:+--model "$AUTHOR_MODEL"}
}
if [ -n "${ART_GPUS:-}" ]; then
  run_fixed &
  pid=$!
  status=0
  run_art || status=$?
  wait "$pid" || status=$?
  if ((status)); then exit "$status"; fi
else
  run_fixed
  run_art
fi
"$PY" -m "$module.report" "$ROOT/fixed" "$ROOT/art"
"$PY" -m "$module.compare" "$ROOT/fixed" "$ROOT/art"
