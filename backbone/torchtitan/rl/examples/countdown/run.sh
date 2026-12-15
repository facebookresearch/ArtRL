#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# One Countdown arm on one experiment root (built by prepare.py).
#
#   RL_GPUS=6,4 backbone/torchtitan/rl/examples/countdown/run.sh ROOT fixed
#   RL_GPUS=6,4 backbone/torchtitan/rl/examples/countdown/run.sh ROOT artrl [author args...]
#
# fixed: the trainer alone, on a mix that never changes.
# artrl: the trainer plus author.py rewriting ROOT's mix while it trains.
# Environment: PY (default: python on PATH; point it at the env setup_env.sh built), CD_* knobs from
# config_registry.py. Logs: ROOT/logs/{trainer,author}.log.
set -euo pipefail
ROOT=$1
ARM=$2
shift 2
cd "$(dirname "$0")/../../../../.."
PY=${PY:-python}
export PYTHONPATH="$PWD:$PWD/backbone/torchtitan/core${PYTHONPATH:+:$PYTHONPATH}"
export CD_ROOT=$ROOT
export VLLM_USE_FLASHINFER_SAMPLER=${VLLM_USE_FLASHINFER_SAMPLER:-0}
mkdir -p "$ROOT/logs"
rm -f "$ROOT/trainer/DONE"

AUTHOR_PID=
if [ "$ARM" = artrl ]; then
  "$PY" -m backbone.torchtitan.rl.examples.countdown.author --root "$ROOT" "$@" \
    >> "$ROOT/logs/author.log" 2>&1 &
  AUTHOR_PID=$!
elif [ "$ARM" != fixed ]; then
  echo "arm must be fixed or artrl, got $ARM" >&2
  exit 2
fi

SIDECAR_PID=
if [ "${CD_WANDB:-0}" = 1 ]; then
  "$PY" -m backbone.torchtitan.rl.examples.countdown.wandb_sidecar --root "$ROOT" \
    --name "${WANDB_RUN_NAME:-$(basename "$ROOT")}" ${WANDB_RUN_GROUP:+--group "$WANDB_RUN_GROUP"} \
    >> "$ROOT/logs/sidecar.log" 2>&1 &
  SIDECAR_PID=$!
fi

set +e
"$PY" -m backbone.torchtitan.rl.train \
  --module backbone.torchtitan.rl.examples.countdown \
  --config rl_countdown_qwen3_0_6b >> "$ROOT/logs/trainer.log" 2>&1
RC=$?
set -e
mkdir -p "$ROOT/trainer"
echo "$RC" > "$ROOT/trainer/DONE"
if [ -n "$AUTHOR_PID" ] && ! wait "$AUTHOR_PID"; then
  echo "Countdown author failed. See $ROOT/logs/author.log" >&2
  if [ "$RC" -eq 0 ]; then RC=1; fi
fi
if [ -n "$SIDECAR_PID" ]; then wait "$SIDECAR_PID" || true; fi
exit $RC
