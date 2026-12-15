#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Fixed-task RL vs ART-RL on Sokoban, both on Tinker, from one pool and seed.
#
#   examples/sokoban_tinker/run_pair.sh OUT POOL EVAL [ARMS] -- [train.py args...]
#
# ARMS is a comma list of fixed, artrl (Codex author), artrl-claude, artrl-rule
# (default: fixed,artrl). Each arm gets OUT/<arm>/ laid out from POOL; the trainers run in
# the background, and each ART-RL arm's author runs beside its trainer and exits when it
# is done. Logs: OUT/<arm>/train.log, OUT/<arm>/author.log. Needs TINKER_API_KEY;
# the Codex arm needs a logged-in Codex CLI (AUTHOR_MODEL pins its model).
set -euo pipefail
OUT=$1 POOL=$2 EVAL=$3
shift 3
ARMS=fixed,artrl
if [[ $# -gt 0 && $1 != -- ]]; then ARMS=$1; shift; fi
[[ ${1:-} == -- ]] && shift
PY=${PY:-python}
AUTHOR_MODEL=${AUTHOR_MODEL:-}
for arm in ${ARMS//,/ }; do
  case $arm in
    artrl) cli=codex ;;
    artrl-claude) cli=claude ;;
    fixed|artrl-rule) continue ;;
    *) echo "Unknown arm $arm" >&2; exit 2 ;;
  esac
  command -v "$cli" >/dev/null || { echo "Missing author CLI: $cli" >&2; exit 2; }
  if [[ $cli == codex ]] && ! codex login status >/dev/null 2>&1; then
    echo "Sign in with codex login before running the author" >&2
    exit 2
  fi
done
K=8
for ((i = 1; i <= $#; i++)); do [[ ${!i} == --k ]] && { j=$((i + 1)); K=${!j}; }; done
mkdir -p "$OUT"
for arm in ${ARMS//,/ }; do
  root=$OUT/$arm
  [[ -d $root/mix ]] || "$PY" -m examples.sokoban_tinker.prepare --pool "$POOL" --root "$root"
  train=("$PY" -W ignore -m examples.sokoban_tinker.train --root "$root" --eval-set "$EVAL" "$@")
  case $arm in
    fixed)
      nohup "${train[@]}" >>"$root/train.log" 2>&1 &
      echo "$arm trainer pid $!"
      continue ;;
    artrl) author=(--author codex ${AUTHOR_MODEL:+--model "$AUTHOR_MODEL"}) ;;
    artrl-claude) author=(--author claude) ;;
    artrl-rule) author=(--author rule) ;;
  esac
  nohup bash "$(dirname "$0")/../run_with_author.sh" "$root/author.log" \
    "$PY" -m examples.sokoban_tinker.author --root "$root" --k "$K" --banned "$EVAL" \
    "${author[@]}" ${AUTHOR_ARGS:-} -- "${train[@]}" >>"$root/train.log" 2>&1 &
  echo "$arm supervisor pid $! (logs: $root/train.log and $root/author.log)"
done
