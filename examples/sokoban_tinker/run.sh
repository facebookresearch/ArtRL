#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Fixed-task RL vs ART-RL on Sokoban, in one line: builds the boards if missing, then starts
# both arms (and the ART-RL arm's task author) in the background with the settings of the
# README's results.
#
#   examples/sokoban_tinker/run.sh [--smoke] [--base] [--seed N] [--out DIR] [-- train.py args...]
#
# Default: Inkling 2 Mini on Tinker's free tier ($0), 60 steps, 8192 tokens.
#   --smoke     4 steps of 8 boards on a 16-board held-out set: checks the loop end to end.
#   --base      Inkling 2 Mini Base instead (paid: the base model has no free tier), 100 steps,
#               2048 tokens, on the easiest boards.
#   --seed N    run seed (default 0).
#   --out DIR   output root (default exp/sokoban-mini, exp/sokoban-base or exp/sokoban-smoke).
# Arguments after -- go to every trainer (e.g. --concurrency 64).
#
# Needs TINKER_API_KEY, and a logged-in Codex CLI for the author (AUTHOR_MODEL pins its model;
# see run_pair.sh). Logs: OUT/<arm>/train.log, OUT/artrl/author.log. Progress:
#   python -m examples.sokoban_tinker.report OUT/fixed OUT/artrl --paired
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-python}
export PY

MODE=mini SEED=0 OUT=
while [[ $# -gt 0 ]]; do
  case $1 in
    --smoke) MODE=smoke; shift ;;
    --base) MODE=base; shift ;;
    --seed) SEED=$2; shift 2 ;;
    --out) OUT=$2; shift 2 ;;
    --) shift; break ;;
    -h|--help) sed -n '8,25p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option $1 (see --help)" >&2; exit 2 ;;
  esac
done
[[ -n ${TINKER_API_KEY:-} ]] || { echo "set TINKER_API_KEY" >&2; exit 2; }
command -v codex >/dev/null || { echo "Missing author CLI: codex" >&2; exit 2; }
OUT=${OUT:-exp/sokoban-$MODE}

# The board sets of the README's results; boards.py is deterministic given the seed.
DATA=${SOKOBAN_DATA:-exp/sokoban-data}
mkdir -p "$DATA"
B="$PY -m examples.sokoban_tinker.boards"
HARD='8x8-2box-long|8x8-3box|9x9-3box-long|10x10-4box'
[[ -s $DATA/eval_all.jsonl ]] || $B --out "$DATA/eval_all.jsonl" --per-band 32 --seed 1
[[ -s $DATA/eval_hard.jsonl ]] ||
  grep -E "\"band\": \"($HARD)\"" "$DATA/eval_all.jsonl" >"$DATA/eval_hard.jsonl"
case $MODE in
  mini|smoke)
    [[ -s $DATA/pool_mini.jsonl ]] || $B --out "$DATA/pool_mini.jsonl" --per-band 43 --seed 3 \
      --bands 8x8-3box,9x9-3box-long,10x10-4box --exclude "$DATA/eval_all.jsonl" ;;
  base)
    [[ -s $DATA/pool_base.jsonl ]] || $B --out "$DATA/pool_base.jsonl" --per-band 32 --seed 2 \
      --bands 6x6-1box-short,6x6-1box-long,7x7-2box,8x8-2box-long --exclude "$DATA/eval_all.jsonl" ;;
esac

COMMON=(--groups 32 --k 8 --eval-every 10 --eval-k 4 --seed "$SEED")
case $MODE in
  mini)
    exec examples/sokoban_tinker/run_pair.sh "$OUT" "$DATA/pool_mini.jsonl" "$DATA/eval_hard.jsonl" \
      fixed,artrl -- --model mini-free --steps 60 --max-tokens 8192 --lr 2e-5 --concurrency 32 \
      "${COMMON[@]}" "$@" ;;
  smoke)
    awk 'NR % 8 == 1' "$DATA/eval_hard.jsonl" >"$DATA/eval_smoke.jsonl"
    exec examples/sokoban_tinker/run_pair.sh "$OUT" "$DATA/pool_mini.jsonl" "$DATA/eval_smoke.jsonl" \
      fixed,artrl -- --model mini-free --steps 4 --groups 8 --k 8 --max-tokens 8192 --lr 2e-5 \
      --eval-every 4 --eval-k 2 --concurrency 32 --seed "$SEED" "$@" ;;
  base)
    exec examples/sokoban_tinker/run_pair.sh "$OUT" "$DATA/pool_base.jsonl" "$DATA/eval_all.jsonl" \
      fixed,artrl -- --model mini-base --steps 100 --max-tokens 2048 --lr 1e-4 --concurrency 128 \
      "${COMMON[@]}" "$@" ;;
esac
