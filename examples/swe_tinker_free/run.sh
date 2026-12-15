#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# End-to-end launcher for the free-tier SWE Tinker ArtRL example (ScaleAI/SWE-bench_Pro).
# Usage:
#   examples/swe_tinker_free/run.sh [--smoke] [--dry-run] [--detach] [--base DIR] [--author claude|codex] [train args...]
set -euo pipefail

PY=${PY:-python3}
BASE=${BASE:-exp/swe-artrl}
AUTHOR=${AUTHOR:-claude}
DRY=0
SMOKE=0
DETACH=0
TRAIN_ARGS=()
RUN_NAME=swe-inkling

while [ $# -gt 0 ]; do
  case "$1" in
    --smoke) SMOKE=1; shift ;;
    --dry-run) DRY=1; shift ;;
    --detach) DETACH=1; shift ;;
    --base) BASE=$2; shift 2 ;;
    --base=*) BASE=${1#*=}; shift ;;
    --run-name) RUN_NAME=$2; TRAIN_ARGS+=("$1" "$2"); shift 2 ;;
    --run-name=*) RUN_NAME=${1#*=}; TRAIN_ARGS+=("$1"); shift ;;
    --author) AUTHOR=$2; shift 2 ;;
    --author=*) AUTHOR=${1#*=}; shift ;;
    *) TRAIN_ARGS+=("$1"); shift ;;
  esac
done

PREP_ARGS=("$BASE")
if [ "$SMOKE" -eq 1 ]; then
  TRAIN_ARGS+=(--steps 4 --groups 2 --k 4 --eval-every 2)
  PREP_ARGS+=(--train 16 --eval 4)
fi

# Bash 3.2 with nounset rejects an empty array expansion.
TRAIN_CMD=("$PY" -m examples.swe_tinker_free.train --base "$BASE")
if [ "${#TRAIN_ARGS[@]}" -gt 0 ]; then
  TRAIN_CMD+=("${TRAIN_ARGS[@]}")
fi

if [ "$DRY" -eq 1 ]; then
  echo "[art-rl swe] dry-run mode (BASE=$BASE)"
  if [ -f "$BASE/experiment.json" ]; then
    "${TRAIN_CMD[@]}" --dry-run
  else
    echo "DRY: would prepare $BASE via $PY -m examples.swe_tinker_free.prepare ${PREP_ARGS[*]}"
    echo "DRY: would run ${TRAIN_CMD[*]}"
    echo "DRY: would run $PY -m examples.swe_tinker_free.author --base $BASE --author $AUTHOR"
  fi
  exit 0
fi

case $AUTHOR in
  codex|claude) ;;
  *) echo "Choose --author claude or --author codex" >&2; exit 2 ;;
esac
if ! command -v "$AUTHOR" >/dev/null; then
  echo "Missing author CLI: $AUTHOR. Install it or select another signed-in CLI with --author." >&2
  exit 2
fi
if [[ $AUTHOR == codex ]] && ! codex login status >/dev/null 2>&1; then
  echo "Sign in with codex login before running the author" >&2
  exit 2
fi

# Default to a local open-daytona pool when no explicit DAYTONA_API_KEY is set.
if [ -z "${DAYTONA_API_KEY:-}" ] && command -v open-daytona >/dev/null 2>&1; then
  if ! open-daytona status >/dev/null 2>&1; then
    open-daytona up
  fi
  eval "$(open-daytona env)"
fi

if [ ! -f "$BASE/experiment.json" ]; then
  "$PY" -m examples.swe_tinker_free.prepare "${PREP_ARGS[@]}"
fi

PAIR="$(dirname "$0")/../run_with_author.sh"
AUTHOR_CMD=("$PY" -m examples.swe_tinker_free.author --base "$BASE" --author "$AUTHOR" --run-name "$RUN_NAME")
if [ "$DETACH" -eq 1 ]; then
  mkdir -p logs/swe_tinker_free
  nohup bash "$PAIR" logs/swe_tinker_free/author.log "${AUTHOR_CMD[@]}" -- "${TRAIN_CMD[@]}" \
    >logs/swe_tinker_free/train.log 2>&1 &
  echo "[art-rl swe] detached supervisor PID=$! (logs in logs/swe_tinker_free/)"
  exit 0
fi

bash "$PAIR" - "${AUTHOR_CMD[@]}" -- "${TRAIN_CMD[@]}"
"$PY" -m examples.swe_tinker_free.report "$BASE"
