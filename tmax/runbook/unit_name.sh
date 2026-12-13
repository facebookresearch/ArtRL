# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Sourced. Units for a root are train-<suffix> and evolve-<suffix>: its basename
# plus 8 hex digits of its resolved path, so roots sharing a basename never collide.
art_rl_unit_suffix() {
    local root
    root=$(realpath -m "$1")
    printf '%s-%s' "$(basename "$root")" "$(printf '%s' "$root" | sha256sum | cut -c1-8)"
}

# Whether this shell reaches a systemd user manager, so `systemd-run --user` works.
# A host without one (a container, a login whose user@<uid>.service failed, a Slurm
# job) gets the detached path: setsid processes with a pid file instead of units.
# ART_RL_NO_SYSTEMD=1 forces that path.
art_rl_user_systemd() {
    [ "${ART_RL_NO_SYSTEMD:-0}" != 1 ] \
        && command -v systemd-run >/dev/null 2>&1 \
        && systemctl --user show-environment >/dev/null 2>&1
}

# Whether the pid in a pid file is a live process.
art_rl_pid_alive() {
    local pid
    pid=$(cat "$1" 2>/dev/null) || return 1
    [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null
}

# Whether the rewriter needs the OpenAI-compatible endpoint's key (SYNTH_ENV_FILE).
# Codex sessions need it unless they run on a ChatGPT sign-in
# (EVOLVE_CODEX_ACCOUNT_HOME); Claude Code sessions need it only for the route a
# refused session takes to the remote-API codex (EVOLVE_CLAUDE_REFUSAL_ROUTE,
# default on). Claude Code's own login, a subscription or ANTHROPIC_API_KEY, is
# checked by the loop itself.
art_rl_rewriter_needs_synth() {
    if [ "${SWE_RETUNE_AGENT:-codex}" = claude ]; then
        [ "${EVOLVE_CLAUDE_REFUSAL_ROUTE:-1}" = 1 ]
    else
        [ -z "${EVOLVE_CODEX_ACCOUNT_HOME:-}" ]
    fi
}
