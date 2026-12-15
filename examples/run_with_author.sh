#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Run one trainer and its author together, including under nohup.
# Usage: bash run_with_author.sh AUTHOR_LOG AUTHOR... -- TRAINER...
set -euo pipefail
log=$1
shift
author=()
while [[ $1 != -- ]]; do author+=("$1"); shift; done
shift

if [[ $log == - ]]; then
  "${author[@]}" &
else
  "${author[@]}" >>"$log" 2>&1 &
fi
writer=$!
"$@" &
trainer=$!
cleanup() {
  for pid in "$writer" "$trainer"; do
    if [[ -n $pid ]]; then
      kill "$pid" 2>/dev/null || true
      wait "$pid" 2>/dev/null || true
    fi
  done
}
trap cleanup EXIT
trap 'exit 130' INT TERM

# Bash 3.2 has no wait -n. A healthy author drains pending work after
# the trainer writes its completion marker.
while kill -0 "$writer" 2>/dev/null && kill -0 "$trainer" 2>/dev/null; do
  sleep 1
done
wait_author() {
  local rc=0
  wait "$writer" || rc=$?
  writer=
  if ((rc)); then
    echo "Author failed (exit $rc). Check CLI login, model and author logs." >&2
    exit "$rc"
  fi
}
if ! kill -0 "$writer" 2>/dev/null; then wait_author; fi
wait "$trainer"
trainer=
if [[ -n $writer ]]; then wait_author; fi
