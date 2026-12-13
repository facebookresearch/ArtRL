#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Start training, dedicated TB evaluation, and evolution from one configuration.
set -euo pipefail
trap 'echo "start failed at line $LINENO; check the run config and the output above" >&2' ERR
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CONFIG=$(realpath "${1:?usage: start.sh /path/to/run.env [--dry-run]}")
MODE=${2:-}
case "$MODE" in ''|--dry-run) ;; *) echo "unknown option: $MODE" >&2; exit 2 ;; esac
set -a
. "$HERE/rltrain.env"
. "$CONFIG"
set +a
: "${TRL_PROFILE:?set TRL_PROFILE in the run config}"
: "${TRL_BASE:?set a separate experiment root in the run config}"
: "${TRL_VENV:?set TRL_VENV in the run config}"
: "${TRL_MODEL:?set TRL_MODEL in the run config}"
: "${SWE_TB2_VAL_DATA:?set SWE_TB2_VAL_DATA in the run config}"
PROFILE=$HERE/profiles/$TRL_PROFILE.env
test -f "$PROFILE"
# launch_9b.sh checkpoints to $TRL_CKPT_ROOT/<run name>. Check it here: the
# trainer starts as a service after evolution is already running.
if [ -z "${RL_RESUME_FROM:-}${SWE_CKPT_FOLDER:-}${TRL_CKPT_ROOT:-}" ] && ! grep -q '^TRL_CKPT_ROOT=.' "$PROFILE"; then
    echo "set TRL_CKPT_ROOT (host-local checkpoint root) in the run config or the profile, or SWE_CKPT_FOLDER" >&2
    exit 2
fi
TRL_TT=$(sed -n 's/^TRL_TT=//p' "$PROFILE")
export TRL_TT
test -d "$TRL_TT"
test -x "$TRL_VENV/bin/python"
test -s "$TRL_MODEL/config.json"
test -s "$TRL_BASE/data/mix/live.jsonl"
test -s "$SWE_TB2_VAL_DATA"
test "${SWE_VAL_SAMPLES:-0}" -eq 89
test "${SWE_TB2_VAL_K:-0}" -eq 5
test "${SWE_NUM_EVAL_GENERATORS:-0}" -eq 1
test "${SWE_EVAL_GEN_DP:-0}" -eq 1
# shellcheck source=unit_name.sh
. "$HERE/unit_name.sh"
# A rewriter on a subscription sign-in needs no API key file (unit_name.sh).
if [ "${SWE_RETUNE_AGENT:-codex}" != claude ] && [ -n "${EVOLVE_CODEX_ACCOUNT_HOME:-}" ]; then
    test -s "$EVOLVE_CODEX_ACCOUNT_HOME/auth.json" \
        || { echo "no auth.json in EVOLVE_CODEX_ACCOUNT_HOME=$EVOLVE_CODEX_ACCOUNT_HOME (run codex login)" >&2; exit 2; }
fi
if art_rl_rewriter_needs_synth; then
    test -s "${SYNTH_ENV_FILE:?set SYNTH_ENV_FILE in the run config}"
fi
test -x "$TRL_BASE/bin/codex"
test -x "$TRL_BASE/bin/jq"
[ -f "$HOME/.config/daytona/env" ] && . "$HOME/.config/daytona/env"
: "${DAYTONA_API_KEY:?set DAYTONA_API_KEY or configure ~/.config/daytona/env}"
EVO=$TRL_TT/evolve
UNIT_SUFFIX=$(art_rl_unit_suffix "$TRL_BASE")
TRAIN_UNIT=train-$UNIT_SUFFIX
EVOLVE_UNIT=evolve-$UNIT_SUFFIX
# Trainer and loop run as systemd user units. A host without a user manager gets
# detached processes instead (setsid, pid files under the root): they outlive this
# shell, not a reboot.
TRAIN_PID=$TRL_BASE/train.pid
TRAIN_LOG=$TRL_BASE/train-launch.log
LOOP_PID=$TRL_BASE/evolution/loop.pid
SYSTEMD=1
art_rl_user_systemd || SYSTEMD=0
running() {  # unit name
    if [ "$SYSTEMD" = 1 ]; then
        systemctl --user is-active --quiet "$1"
    elif [ "$1" = "$TRAIN_UNIT" ]; then
        art_rl_pid_alive "$TRAIN_PID"
    else
        art_rl_pid_alive "$LOOP_PID"
    fi
}
stop_loop() {
    if [ "$SYSTEMD" = 1 ]; then
        systemctl --user stop "$EVOLVE_UNIT"
        return
    fi
    local pid pgid
    pid=$(cat "$LOOP_PID" 2>/dev/null) || return 0
    pgid=$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' ')
    # A signal to group 0 or 1 reaches far more than the loop; never send one.
    if [ "${pgid:-0}" -gt 1 ] 2>/dev/null; then
        kill -TERM -- "-$pgid" 2>/dev/null || true
    fi
}
for unit in "$TRAIN_UNIT" "$EVOLVE_UNIT"; do
    if running "$unit"; then
        echo "$unit is already running; use a different root or stop it deliberately" >&2
        exit 2
    fi
done
[ "$SYSTEMD" = 1 ] || echo "no systemd user session: trainer and loop start detached (setsid); launcher log $TRAIN_LOG"
echo "root=$TRL_BASE profile=$TRL_PROFILE GPUs=$RL_GPUS TB=89x5 interval=$SWE_VAL_INTERVAL"
echo "trainer: $TRL_BASE/runs/latest/stdout.log"
echo "evolution: $TRL_BASE/evolution/loop.log"
if [ "$MODE" = --dry-run ]; then
    bash "$HERE/launch_9b.sh" --dry-run
    echo "dry run: evolution and systemd services were not started"
    exit 0
fi
[ -d "$TRL_TT/backbone/torchtitan/core/torchtitan" ] \
    || { echo "missing core TorchTitan at $TRL_TT/backbone/torchtitan/core/torchtitan" >&2; exit 2; }
bash "$EVO/restart_evolve.sh" "${EVOLVE_WORKERS:-2}" 120
running "$EVOLVE_UNIT"
# Expand positional arguments in the service shell, not in this launcher.
# shellcheck disable=SC2016
if [ "$SYSTEMD" = 1 ]; then
    if ! systemd-run --user --unit="$TRAIN_UNIT" --collect --working-directory="$TRL_TT" \
        bash -c 'set -a; . "$1"; . "$2"; set +a; exec bash "$3"' \
        -- "$HERE/rltrain.env" "$CONFIG" "$HERE/launch_9b.sh"; then
        stop_loop
        exit 1
    fi
else
    # The environment a user unit would start from, not this shell's.
    setsid env -i HOME="$HOME" PATH="$PATH" USER="${USER:-}" LOGNAME="${LOGNAME:-}" \
        LANG="${LANG:-C.UTF-8}" ART_RL_NO_SYSTEMD="${ART_RL_NO_SYSTEMD:-0}" \
        bash -c 'cd "$4"; set -a; . "$1"; . "$2"; set +a; exec bash "$3"' \
        -- "$HERE/rltrain.env" "$CONFIG" "$HERE/launch_9b.sh" "$TRL_TT" \
        >> "$TRAIN_LOG" 2>&1 < /dev/null &
    echo "$!" > "$TRAIN_PID"
fi
# A trainer that fails its setup exits within seconds; catch that here.
sleep "${TRL_START_CHECK_S:-2}"
if ! running "$TRAIN_UNIT"; then
    stop_loop
    if [ "$SYSTEMD" = 1 ]; then
        journalctl --user -u "$TRAIN_UNIT" -n 20 --no-pager
    else
        tail -n 20 "$TRAIN_LOG"
    fi
    exit 1
fi
if [ "$SYSTEMD" = 1 ]; then
    echo "started $TRAIN_UNIT and $EVOLVE_UNIT"
else
    echo "started trainer pid $(cat "$TRAIN_PID") and loop pid $(cat "$LOOP_PID") (detached)"
fi
