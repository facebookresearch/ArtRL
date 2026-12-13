#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Reproduce the 9B ART-RL run paper Qwen3.5-9B on one GPU host: prepare the configured
# seed set and the TB2.1 eval set, create an experiment root, write a profile and a run
# config over recipes/qwen35_9b.env, and start training + the evolve loop (start.sh).
#
#   bash tmax/runbook/repro_9b.sh --root DIR --venv DIR --model DIR \
#       --ckpt-root DIR [options] [--dry-run | --prepare-only]
#
# --dry-run       check every input and print what would run; writes nothing
# --prepare-only  do everything up to the launch, then `start.sh <config> --dry-run`
#                 (which lays out one dry-run directory under <root>/runs/)
#
# Credentials, from the environment (never written by this script):
#   DAYTONA_API_KEY   in ~/.config/daytona/env (the trainer reads it there; an
#                     export alone does not reach it)
#   the rewriter, one of (--rewriter auto, the default, takes the first available):
#     claude          ANTHROPIC_API_KEY for Claude Code, as the paper run did
#                     (ANTHROPIC_BASE_URL optional); with SYNTH_ENV_FILE (a file with
#                     OPENAI_API_KEY=...), SYNTH_API_BASE and SYNTH_MODEL a refused
#                     session goes once to that OpenAI-compatible endpoint
#     claude-account  Claude Code's own subscription sign-in (`claude`, then /login;
#                     CLAUDE_CONFIG_DIR, ~/.claude or EVOLVE_CLAUDE_ACCOUNT_HOME)
#     codex           the codex CLI's ChatGPT sign-in (`codex login`; ~/.codex or
#                     EVOLVE_CODEX_ACCOUNT_HOME)
# Tools, from PATH or CODEX_BIN / JQ_BIN / CLAUDE_BIN: codex, jq, claude (Claude
# rewriters only). Without a systemd user session start.sh starts detached processes.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CHECKOUT=$(cd "$HERE/../.." && pwd)
RECIPE=$HERE/recipes/qwen35_9b.env
CONFIG_PATH=$CHECKOUT/evolve/seeds.json
# Compare training fields independently of packaging provenance and row order.
SCREENED_CONTENT_SHA=c62d9592fdbaa3103e3ba6a7d240491965c5f4dfdb79a39abbf67acdc5e420c3
# The current builder keeps the archived Debian security suite on two QEMU images.
PATCHED_TB21_SHA=68ae6da035a16109cd80ab01d5d1dc38e11ecf177b3d286e4398e39a588d6505
PAPER_9B_TB21_SHA=40c72c14efc9043326de3ab26c23723fe44463e9378ccfd7fb8b3fcde0a693f1

usage() {
    sed -n '8,32p' "$0" | sed 's/^# \{0,1\}//'
    cat <<'EOF'

Options:
  --root DIR          new experiment root (TRL_BASE); reused if it already is one
  --venv DIR          training virtualenv (tmax/runbook/RUNBOOK.md builds it)
  --model DIR         Qwen3.5-9B HF directory (hf download Qwen/Qwen3.5-9B)
  --ckpt-root DIR     host-local checkpoint root (~102 GB per checkpoint)
  --work DIR          where the mix, TB2.1 JSONL, bin/ and run config go
                      (default: <root>-inputs)
  --prepared-dir DIR  a prepared seed mix (mix.jsonl + sources/)
  --seed-config FILE  seed data config JSON (default: evolve/seeds.json)
  --tb21 FILE         an already prepared TB2.1 eval JSONL
  --gpus LIST         GPUs for the run, e.g. 0,1,2,3,4,5,6,7 (default: all visible)
  --trainer-gpus N    trainer FSDP width (default 4 with 8+ GPUs, else 2); one GPU
                      goes to TB2.1 eval, the rest are single-GPU generators
  --profile NAME      tmax/runbook/profiles/NAME.env to write/use (default qwen35-9b-local)
  --rewriter NAME     auto (default): claude when ANTHROPIC_API_KEY is set, else
                      claude-account when Claude Code is signed in, else codex when
                      the codex CLI is signed in; or name one of the three
  --codex-model NAME  model for --rewriter codex (default: model in its config.toml)
  --avg-context N     average tokens a rollout holds in KV, to size concurrency
                      on GPUs larger than the paper's H100s (default 51200)
  --rollout-concurrency N, --eval-concurrency N
                      set those instead of sizing them
  --cuda-home DIR     CUDA toolkit kernels compile with (default: $CUDA_HOME, else the
                      venv's when its nvcc matches its headers; cuda_home.sh builds one)
  --gen-backend NAME  SWE_GEN_BACKEND for the generators (default: the recipe's,
                      vllm_native on B300, where the recipe's backend trips an FA4 assert)
  --dry-run | --prepare-only | -h
EOF
}

ROOT="" VENV="" MODEL="" CKPT_ROOT="" WORK="" PREPARED_DIR="" SEED_CONFIG="" TB21="" GPUS="" TRAINER_GPUS=""
REWRITER=auto CODEX_MODEL="" GEN_BACKEND="" CUDA_DIR=${CUDA_HOME:-}
AVG_CONTEXT=51200 CONC_SET="" EVAL_CONC_SET=""
PROFILE_NAME=qwen35-9b-local MODE=run
while [ $# -gt 0 ]; do
    case "$1" in
        --root) ROOT=$2; shift 2 ;;
        --venv) VENV=$2; shift 2 ;;
        --model) MODEL=$2; shift 2 ;;
        --ckpt-root) CKPT_ROOT=$2; shift 2 ;;
        --work) WORK=$2; shift 2 ;;
        --prepared-dir) PREPARED_DIR=$2; shift 2 ;;
        --seed-config) SEED_CONFIG=$2; shift 2 ;;
        --tb21) TB21=$2; shift 2 ;;
        --gpus) GPUS=$2; shift 2 ;;
        --trainer-gpus) TRAINER_GPUS=$2; shift 2 ;;
        --profile) PROFILE_NAME=$2; shift 2 ;;
        --rewriter) REWRITER=$2; shift 2 ;;
        --codex-model) CODEX_MODEL=$2; shift 2 ;;
        --gen-backend) GEN_BACKEND=$2; shift 2 ;;
        --cuda-home) CUDA_DIR=$2; shift 2 ;;
        --avg-context) AVG_CONTEXT=$2; shift 2 ;;
        --rollout-concurrency) CONC_SET=$2; shift 2 ;;
        --eval-concurrency) EVAL_CONC_SET=$2; shift 2 ;;
        --dry-run) MODE=dry; shift ;;
        --prepare-only) MODE=prepare; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown argument: $1 (see --help)" >&2; exit 2 ;;
    esac
done

case "$REWRITER" in
    auto|claude|claude-account|codex) ;;
    *) echo "--rewriter must be auto, claude, claude-account or codex" >&2; exit 2 ;;
esac

PROBLEMS=0
problem() { echo "  MISSING: $*" >&2; PROBLEMS=$((PROBLEMS + 1)); }
ok() { echo "  ok: $*"; }
check() {  # good message, missing message, test command...
    local good=$1 bad=$2
    shift 2
    if "$@"; then ok "$good"; else problem "$bad"; fi
}
abspath() { realpath -m -- "$1"; }

echo "== inputs"
for v in ROOT VENV MODEL CKPT_ROOT; do
    [ -n "${!v}" ] || problem "--$(tr '[:upper:]_' '[:lower:]-' <<< "$v") is required"
done
[ -n "$ROOT" ] && ROOT=$(abspath "$ROOT")
[ -n "$VENV" ] && VENV=$(abspath "$VENV")
[ -n "$MODEL" ] && MODEL=$(abspath "$MODEL")
[ -n "$CKPT_ROOT" ] && CKPT_ROOT=$(abspath "$CKPT_ROOT")
WORK=$(abspath "${WORK:-${ROOT:-/nonexistent}-inputs}")
[ -n "$PREPARED_DIR" ] && PREPARED_DIR=$(abspath "$PREPARED_DIR")
[ -n "$SEED_CONFIG" ] && CONFIG_PATH=$(abspath "$SEED_CONFIG")
[ -n "$TB21" ] && TB21=$(abspath "$TB21")
case "$PROFILE_NAME" in
    ''|*/*|*.env|example*) problem "--profile must be a plain new name (not example*)" ;;
esac
PROFILE=$HERE/profiles/$PROFILE_NAME.env
PY=$VENV/bin/python
if [ -n "$VENV" ]; then
    check "venv $VENV" "no $PY" test -x "$PY"
fi
if [ -n "$MODEL" ]; then
    check "model $MODEL" "no $MODEL/config.json" test -s "$MODEL/config.json"
fi
[ -n "$CKPT_ROOT" ] && ok "checkpoints under $CKPT_ROOT/<run name>"
ok "work dir $WORK"
[ -f "$RECIPE" ] || problem "recipe $RECIPE"
if [ -n "$PREPARED_DIR" ] && [ -n "$SEED_CONFIG" ]; then
    echo "--prepared-dir and --seed-config are mutually exclusive" >&2
    exit 2
fi
if [ -z "$PREPARED_DIR" ]; then
    check "seed config $CONFIG_PATH" "seed config $CONFIG_PATH" test -s "$CONFIG_PATH"
fi
if [ -z "$PREPARED_DIR" ] && [ -n "$(git -C "$CHECKOUT" status --porcelain --untracked-files=no)" ]; then
    problem "a clean checkout (preprocessing.py builds the seed mix only from one), or --prepared-dir"
fi
if [ -n "$PREPARED_DIR" ]; then
    check "prepared mix $PREPARED_DIR" "--prepared-dir needs manifest.json, mix.jsonl and sources/" \
        test -s "$PREPARED_DIR/manifest.json" -a -s "$PREPARED_DIR/mix.jsonl" -a -d "$PREPARED_DIR/sources"
fi
if [ -n "$TB21" ]; then
    check "TB2.1 $TB21" "--tb21 $TB21" test -s "$TB21"
fi

echo "== credentials (values are not printed)"
DAYTONA_FILE=$HOME/.config/daytona/env
if [ -f "$DAYTONA_FILE" ] && grep -q '^\(export \)\{0,1\}DAYTONA_API_KEY=.' "$DAYTONA_FILE"; then
    ok "DAYTONA_API_KEY in ~/.config/daytona/env"
else
    problem "DAYTONA_API_KEY=... in ~/.config/daytona/env (the trainer unit reads it there)"
fi
tool() {  # name, override variable
    local path=${!2:-}
    [ -n "$path" ] || path=$(command -v "$1" || true)
    if [ -n "$path" ] && [ -x "$path" ]; then
        realpath -- "$path"
    else
        echo ""
    fi
}
CODEX=$(tool codex CODEX_BIN)
JQ=$(tool jq JQ_BIN)
CLAUDE=$(tool claude CLAUDE_BIN)
CLAUDE_HOME_DIR=$(abspath "${EVOLVE_CLAUDE_ACCOUNT_HOME:-${CLAUDE_CONFIG_DIR:-$HOME/.claude}}")
CODEX_HOME_DIR=$(abspath "${EVOLVE_CODEX_ACCOUNT_HOME:-$HOME/.codex}")
synth_ok() {  # the OpenAI-compatible endpoint a refused Claude session goes to
    [ -n "${SYNTH_ENV_FILE:-}" ] && grep -q '^OPENAI_API_KEY=.' "$SYNTH_ENV_FILE" 2>/dev/null \
        && [ -n "${SYNTH_API_BASE:-}" ] && [ -n "${SYNTH_MODEL:-}" ]
}
claude_signed_in() {
    [ -n "$CLAUDE" ] && python3 -c 'import json, sys
oauth = json.load(open(sys.argv[1])).get("claudeAiOauth") or {}
sys.exit(not oauth.get("accessToken"))' "$CLAUDE_HOME_DIR/.credentials.json" 2>/dev/null
}
codex_signed_in() {
    [ -n "$CODEX" ] && python3 -c 'import json, sys
auth = json.load(open(sys.argv[1]))
sys.exit(not (auth.get("auth_mode") == "chatgpt" and auth.get("tokens", {}).get("access_token")))' \
        "$CODEX_HOME_DIR/auth.json" 2>/dev/null
}
# A refused Claude session goes once to the remote-API codex when the endpoint is
# configured; without one it is not rerouted (EVOLVE_CLAUDE_REFUSAL_ROUTE=0).
REFUSAL_ROUTE=0
synth_ok && REFUSAL_ROUTE=1
WHY="named by --rewriter"
if [ "$REWRITER" = auto ]; then
    if [ -n "${ANTHROPIC_API_KEY:-}" ]; then
        REWRITER=claude WHY="ANTHROPIC_API_KEY is set, as in the paper run"
    elif claude_signed_in; then
        REWRITER=claude-account WHY="no ANTHROPIC_API_KEY; Claude Code is signed in at $CLAUDE_HOME_DIR"
    elif codex_signed_in; then
        REWRITER=codex WHY="no ANTHROPIC_API_KEY and no Claude Code sign-in; codex is signed in at $CODEX_HOME_DIR"
    else
        REWRITER=none
        problem "a rewriter: ANTHROPIC_API_KEY (the paper run's), a Claude Code sign-in (claude, then /login) or a codex ChatGPT sign-in (codex login)"
    fi
fi
case "$REWRITER" in
    claude)
        check "ANTHROPIC_API_KEY set${ANTHROPIC_BASE_URL:+ (base $ANTHROPIC_BASE_URL)}" \
            "ANTHROPIC_API_KEY (or --rewriter claude-account / codex for a sign-in)" test -n "${ANTHROPIC_API_KEY:-}"
        ;;
    claude-account)
        if claude_signed_in; then
            ok "Claude Code sign-in in $CLAUDE_HOME_DIR/.credentials.json"
        else
            problem "a Claude Code sign-in in $CLAUDE_HOME_DIR/.credentials.json (run claude, then /login; or set EVOLVE_CLAUDE_ACCOUNT_HOME)"
        fi
        ;;
    codex)
        REFUSAL_ROUTE=0
        if codex_signed_in; then
            ok "codex ChatGPT sign-in in $CODEX_HOME_DIR/auth.json"
        else
            problem "a ChatGPT sign-in in $CODEX_HOME_DIR/auth.json (run codex login, or set EVOLVE_CODEX_ACCOUNT_HOME)"
        fi
        if [ -z "$CODEX_MODEL" ] && [ -f "$CODEX_HOME_DIR/config.toml" ]; then
            CODEX_MODEL=$(sed -n 's/^model *= *"\([^"]*\)".*/\1/p' "$CODEX_HOME_DIR/config.toml" | head -1)
        fi
        check "codex model $CODEX_MODEL" "--codex-model (no model in $CODEX_HOME_DIR/config.toml)" test -n "$CODEX_MODEL"
        ;;
esac
if [ "$REWRITER" != none ]; then
    echo "  rewriter: $REWRITER ($WHY)"
    case "$REWRITER" in
        claude*)
            if [ "$REFUSAL_ROUTE" = 1 ]; then
                SYNTH_ENV_FILE=$(abspath "$SYNTH_ENV_FILE")
                ok "refused sessions go to SYNTH_MODEL=$SYNTH_MODEL at SYNTH_API_BASE=$SYNTH_API_BASE"
            else
                echo "  no SYNTH_ENV_FILE / SYNTH_API_BASE / SYNTH_MODEL: a refused session is not rerouted"
            fi
            ;;
    esac
fi

echo "== tools"
TOOLS="CODEX JQ"
case "$REWRITER" in claude*) TOOLS="$TOOLS CLAUDE" ;; esac
for t in $TOOLS; do
    name=$(tr '[:upper:]' '[:lower:]' <<< "$t")
    check "$name ${!t}" "$name on PATH (or ${t}_BIN)" test -n "${!t}"
done
# shellcheck source=unit_name.sh
. "$HERE/unit_name.sh"
if art_rl_user_systemd; then
    ok "systemd user session (trainer and loop run as user units)"
else
    ok "no systemd user session: start.sh starts trainer and loop detached (setsid)"
fi

echo "== layout"
if [ -z "$GPUS" ]; then
    if command -v nvidia-smi >/dev/null; then
        GPUS=$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd, -)
    else
        GPUS=0,1,2,3,4,5,6,7
        echo "  no nvidia-smi here; assuming --gpus $GPUS"
    fi
fi
NGPU=$(awk -F, '{print NF}' <<< "$GPUS")
if [ -z "$TRAINER_GPUS" ]; then
    TRAINER_GPUS=2
    [ "$NGPU" -ge 8 ] && TRAINER_GPUS=4
fi
[[ "$TRAINER_GPUS" =~ ^[1-9][0-9]*$ ]] || { echo "--trainer-gpus must be a positive integer" >&2; exit 2; }
NGEN=$((NGPU - TRAINER_GPUS - 1))
if [ "$NGEN" -lt 1 ]; then
    problem "--gpus $GPUS leaves no generator after $TRAINER_GPUS trainer + 1 eval GPU"
    NGEN=1
fi
# Rollout concurrency. The 9B paper run's load per GPU, on H100, was 1904 rollouts
# over 64 generators and 445 eval rollouts over 32: about 30 and 14 per GPU. A GPU
# with more memory holds more: when a generator's KV cache holds more rollouts of
# --avg-context tokens (rollouts average 40-50K) than the paper's 30, each generator
# and eval GPU gets as many as its KV cache holds. On an H100 it holds about 27 at
# 50K, so the paper's numbers stand there (1904 and 445 on its layout); on a B300
# it holds about 126.
#   KV tokens = (GPU memory x SWE_GPU_MEM_LIMIT - weights - 5 GiB) / bytes per token
# where 5 GiB is vLLM's non-torch memory and peak activation and a token costs
# 2 (K, V) x kv heads x head dim x 2 bytes in each full-attention layer, less 4%
# for the linear-attention state that shares the pool (Qwen3.5: vLLM reported
# 6,464,947 tokens on a B300 at 0.85; this gives 6.44M).
kv_tokens_per_gpu() {  # GPU index -> KV tokens one single-GPU engine holds, or nothing
    local mem limit weights per_tok cfg
    mem=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i "$1" 2>/dev/null | head -1) || return 0
    limit=$(sed -n 's/^SWE_GPU_MEM_LIMIT=//p' "$RECIPE" | tail -1)
    weights=$(du -cb "$MODEL"/*.safetensors 2>/dev/null | tail -1 | cut -f1)
    cfg=$MODEL/config.json
    [ -n "$JQ" ] && [ -f "$cfg" ] || return 0
    per_tok=$("$JQ" -r '(.text_config // .) as $t
        | ([$t.layer_types[]? | select(. == "full_attention")] | length) as $full
        | (if $full > 0 then $full else ($t.num_hidden_layers // 0) end) as $n
        | ($t.head_dim // (($t.hidden_size // 0) / (($t.num_attention_heads // 1)))) as $hd
        | $n * 2 * ($t.num_key_value_heads // 0) * $hd * 2' "$cfg" 2>/dev/null) || return 0
    [[ "$mem" =~ ^[0-9]+$ ]] && [ -n "$limit" ] && [[ "${weights:-}" =~ ^[0-9]+$ ]] \
        && [ "${per_tok%.*}" -gt 0 ] 2>/dev/null || return 0
    awk -v m="$mem" -v l="$limit" -v w="$weights" -v b="$per_tok" 'BEGIN {
        kv = m * 1048576 * l - w - 5 * 1073741824
        if (kv > 0) printf "%d\n", kv / b * 0.96 }'
}
GEN_GPU=$(cut -d, -f"$((TRAINER_GPUS + 1))" <<< "$GPUS")
EVAL_GPU=$(cut -d, -f"$NGPU" <<< "$GPUS")
KV_GEN=$(kv_tokens_per_gpu "$GEN_GPU")
KV_EVAL=$(kv_tokens_per_gpu "$EVAL_GPU")
[[ "$AVG_CONTEXT" =~ ^[1-9][0-9]*$ ]] || { echo "--avg-context must be a positive integer" >&2; exit 2; }
PER_GEN=$(((1904 + 63) / 64)) PER_EVAL=$(((445 + 31) / 32))
CONC=$(((1904 * NGEN + 32) / 64))
EVAL_CONC=$(((445 + 16) / 32))
CONC_WHY="the 9B paper run's per-GPU load"
if [ -n "$KV_GEN" ] && [ $((KV_GEN / AVG_CONTEXT)) -gt "$PER_GEN" ]; then
    PER_GEN=$((KV_GEN / AVG_CONTEXT))
    CONC=$((PER_GEN * NGEN))
    CONC_WHY="KV cache: ~$KV_GEN tokens per generator / $AVG_CONTEXT"
    if [ -n "$KV_EVAL" ] && [ $((KV_EVAL / AVG_CONTEXT)) -gt "$PER_EVAL" ]; then
        PER_EVAL=$((KV_EVAL / AVG_CONTEXT))
        EVAL_CONC=$((PER_EVAL < 445 ? PER_EVAL : 445))
    fi
fi
[ -z "$CONC_SET" ] || { CONC=$CONC_SET; PER_GEN=$(((CONC + NGEN - 1) / NGEN)); CONC_WHY="--rollout-concurrency"; }
[ -z "$EVAL_CONC_SET" ] || { EVAL_CONC=$EVAL_CONC_SET; PER_EVAL=$EVAL_CONC; }
# The recipe's SWE_MAX_NUM_SEQS (48) caps how many sequences one engine schedules,
# eval engines included; raise it when a GPU is given more.
MAX_SEQS=$(sed -n 's/^SWE_MAX_NUM_SEQS=//p' "$RECIPE" | tail -1)
NEED_SEQS=$((PER_GEN > PER_EVAL ? PER_GEN : PER_EVAL))
[ "$NEED_SEQS" -gt "${MAX_SEQS:-0}" ] && MAX_SEQS=$NEED_SEQS || MAX_SEQS=""
if [ -n "$CUDA_DIR" ]; then
    CUDA_DIR=$(abspath "$CUDA_DIR")
    nvcc_v=$("$CUDA_DIR/bin/nvcc" --version 2>/dev/null | sed -n 's/.*release \([0-9]*\.[0-9]*\).*/\1/p' || true)
    hdr_v=$(sed -n 's/^#define CUDART_VERSION *\([0-9]*\).*/\1/p' "$CUDA_DIR/include/cuda_runtime_api.h" 2>/dev/null || true)
    if [ -n "$nvcc_v" ] && [ -n "$hdr_v" ] && [ "$nvcc_v" = "$((hdr_v / 1000)).$((hdr_v % 1000 / 10))" ]; then
        ok "CUDA_HOME $CUDA_DIR (nvcc $nvcc_v)"
    else
        problem "--cuda-home $CUDA_DIR: an nvcc matching its cudart headers (bash $HERE/cuda_home.sh VENV DIR builds one)"
    fi
else
    echo "  CUDA_HOME unset: launch_9b.sh uses the venv's toolkit if its nvcc matches its headers"
    echo "  (if not, build one: CUDA_HOME=\$(bash $HERE/cuda_home.sh $VENV DIR), or pass --cuda-home)"
fi
if [ -z "$GEN_BACKEND" ] && command -v nvidia-smi >/dev/null \
    && nvidia-smi --query-gpu=name --format=csv,noheader -i "$GPUS" 2>/dev/null | grep -q B300; then
    GEN_BACKEND=vllm_native
fi
echo "  GPUs [$GPUS]: trainer FSDP $TRAINER_GPUS, $NGEN single-GPU generator(s), 1 TB2.1 eval GPU"
[ -z "$GEN_BACKEND" ] || echo "  generator backend $GEN_BACKEND (SWE_GEN_BACKEND; the 9B paper run, on H100: torchtitan_wrapper)"
echo "  rollout concurrency $CONC ($CONC_WHY; the 9B paper run 1904 on 64 H100s), eval $EVAL_CONC (the 9B paper run 445 on 32)"
[ -z "$MAX_SEQS" ] || echo "  SWE_MAX_NUM_SEQS $MAX_SEQS per engine (recipe 48)"
echo "  the 9B paper run had 24 trainer + 64 generator + 32 eval GPUs on 16 hosts; same batch"
echo "  (32 x 12, off-policy 5) here, so each step and each eval pass take far longer"

[ "$PROBLEMS" -eq 0 ] || echo "$PROBLEMS input(s) missing; see above" >&2
if [ "$MODE" != dry ] && [ "$PROBLEMS" -ne 0 ]; then
    exit 2
fi

# ---- the plan ----------------------------------------------------------------
PYENV=(env "PYTHONPATH=$CHECKOUT:$CHECKOUT/backbone/torchtitan/core")
BIN=$WORK/bin
RUN_ENV=$WORK/qwen35_9b.run.env
TB21_OUT=${TB21:-$WORK/tb2_1_eval.jsonl}

run() {  # print, and run unless this is a dry run
    printf '  $'; printf ' %q' "$@"; printf '\n'
    [ "$MODE" = dry ] || "$@"
}

profile_text() {
    cat <<EOF
# Written by repro_9b.sh for the 9B paper run reproduction.
TRL_TT=$CHECKOUT
TRL_BASE=$ROOT
TRL_VENV=$VENV
TRL_MODEL=$MODEL
SWE_TB2_VAL_DATA=$TB21_OUT
TRL_CKPT_ROOT=$CKPT_ROOT
EOF
}

run_env_text() {
    cat <<EOF
# Written by repro_9b.sh: the 9B paper run recipe, then this machine's paths and layout.
. $RECIPE
TRL_PROFILE=$PROFILE_NAME
TRL_BASE=$ROOT
TRL_VENV=$VENV
TRL_MODEL=$MODEL
SWE_TB2_VAL_DATA=$TB21_OUT
TRL_CKPT_ROOT=$CKPT_ROOT
SYNTH_ENV_FILE=${SYNTH_ENV_FILE:-}
SYNTH_API_BASE=${SYNTH_API_BASE:-}
SYNTH_MODEL=${SYNTH_MODEL:-}
${ANTHROPIC_BASE_URL:+ANTHROPIC_BASE_URL=$ANTHROPIC_BASE_URL}
RL_GPUS=$GPUS
SWE_DP_SHARD=$TRAINER_GPUS
SWE_NUM_GENERATORS=$NGEN
SWE_ROLLOUT_CONCURRENCY=$CONC
SWE_EVAL_ROLLOUT_CONCURRENCY=$EVAL_CONC
SWE_NUM_EVAL_ROLLOUT_WORKERS=$((EVAL_CONC < 16 ? EVAL_CONC : 16))
${MAX_SEQS:+SWE_MAX_NUM_SEQS=$MAX_SEQS}
${GEN_BACKEND:+SWE_GEN_BACKEND=$GEN_BACKEND}
${CUDA_DIR:+CUDA_HOME=$CUDA_DIR}
EOF
    case "$REWRITER" in
        claude)
            cat <<EOF
# rewriter: claude ($WHY)
EVOLVE_CLAUDE_REFUSAL_ROUTE=$REFUSAL_ROUTE
EOF
            ;;
        claude-account)
            cat <<EOF
# rewriter: claude-account ($WHY): the recipe's Claude Code on the subscription
# sign-in instead of ANTHROPIC_API_KEY.
EVOLVE_CLAUDE_USE_API_KEY=0
EVOLVE_CLAUDE_ACCOUNT_HOME=$CLAUDE_HOME_DIR
EVOLVE_CLAUDE_REFUSAL_ROUTE=$REFUSAL_ROUTE
EOF
            ;;
        codex)
            cat <<EOF
# rewriter: codex ($WHY): the codex CLI's ChatGPT sign-in instead of the paper
# run's Claude Code on Opus 5.5. Same opus_short prompts, TMEM and blind verifier.
SWE_RETUNE_AGENT=codex
EVOLVE_CODEX_ACCOUNT_HOME=$CODEX_HOME_DIR
EVOLVE_CODEX_MODEL=$CODEX_MODEL
EVOLVE_CODEX_EXTRA_CONFIG=
EVOLVE_CLAUDE_USE_API_KEY=0
EVOLVE_CLAUDE_REFUSAL_ROUTE=0
EOF
            ;;
    esac
}

# The rewriter's Claude Code, restricted the way the 9B paper run ran it: shell and file tools
# only, no web tools, MCP servers, slash commands, settings or plugin hooks. --bare
# authenticates with ANTHROPIC_API_KEY only, so a subscription sign-in runs without it;
# the loop's own --setting-sources '' still keeps user settings and their hooks out.
claude_wrapper_text() {
    local bare=--bare
    [ "$REWRITER" = claude ] || bare=
    cat <<EOF
#!/bin/bash
export CLAUDE_CODE_DISABLE_AUTO_MEMORY=1
exec $(printf %q "$CLAUDE") "\$@" $bare --tools "Bash,Read,Edit,Write" \\
  --disallowedTools WebSearch WebFetch --disable-slash-commands --strict-mcp-config \\
  --mcp-config '{"mcpServers":{}}'
EOF
}

check_tb21() {
    local got
    got=$(sha256sum "$1" | cut -d' ' -f1)
    case "$got" in
        "$PAPER_9B_TB21_SHA") echo "  TB2.1 matches the original evaluation file" ;;
        "$PATCHED_TB21_SHA") echo "  TB2.1 matches the updated QEMU environments (see REPRO_9B.md)" ;;
        *) echo "  WARNING: unrecognized TB2.1 digest $got (see REPRO_9B.md)" >&2 ;;
    esac
}

echo "== 1. seed tasks"
BUILD_DEFAULT=0
if [ -n "$PREPARED_DIR" ]; then
    echo "  using --prepared-dir $PREPARED_DIR"
else
    if [ -z "$SEED_CONFIG" ]; then BUILD_DEFAULT=1; fi
    echo "  preparing seed mix via $CONFIG_PATH (pass --prepared-dir DIR to reuse)"
    if [ "$MODE" = dry ]; then
        run "${PYENV[@]}" "$PY" "$CHECKOUT/evolve/preprocessing.py" build \
            --config "$CONFIG_PATH" --out "$WORK/prepared"
        PREPARED_DIR="$WORK/prepared/mixes/<sha256>"
    else
        mkdir -p "$WORK"
        printf '  $ %s\n' "preprocessing.py build --config $CONFIG_PATH --out $WORK/prepared"
        PREPARED_DIR=$("${PYENV[@]}" "$PY" "$CHECKOUT/evolve/preprocessing.py" build \
            --config "$CONFIG_PATH" --out "$WORK/prepared" | tail -1 | tr -d '"')
    fi
fi
if [ "$MODE" != dry ]; then
    rows=$(wc -l < "$PREPARED_DIR/mix.jsonl")
    echo "  prepared mix $PREPARED_DIR: $rows rows"
    [ "$rows" -gt 0 ] || { echo "empty seed mix" >&2; exit 2; }
    if [ "$BUILD_DEFAULT" = 1 ]; then
        content_sha=$("${PYENV[@]}" "$PY" -c \
            'import sys; from tmax.reaudit_snapshot import training_content_sha256; print(training_content_sha256(sys.argv[1]))' \
            "$PREPARED_DIR/mix.jsonl")
        if [ "$content_sha" != "$SCREENED_CONTENT_SHA" ]; then
            echo "Seed content differs from the pinned reference ($content_sha). Check the inputs or use --seed-config for a custom mix." >&2
            exit 2
        fi
        echo "  training rows match the pinned reference"
    fi
fi

echo "== 2. TB2.1 eval set (89 tasks, environment patches on)"
if [ -n "$TB21" ]; then
    echo "  using --tb21 $TB21"
else
    run "${PYENV[@]}" "$PY" -m tmax.prepare_tb2_1_data --out "$TB21_OUT"
fi
if [ "$MODE" != dry ]; then
    [ "$(wc -l < "$TB21_OUT")" -eq 89 ] || { echo "$TB21_OUT does not have 89 rows" >&2; exit 2; }
    check_tb21 "$TB21_OUT"
fi

echo "== 3. bin/: codex, jq and the restricted claude wrapper"
# Codex runs its tools through helper executables it looks for next to itself
# (codex-code-mode-host, codex-exec-server). The loop runs the copy of $BIN it
# stages, so they go in $BIN beside codex; without them every command the
# rewriter runs fails ("code-mode host executable was not found").
CODEX_REAL=$(readlink -f "$CODEX" 2>/dev/null || echo "$CODEX")
CODEX_HELPERS=$(ls "$(dirname "$CODEX_REAL")"/codex-* 2>/dev/null || true)
if [ "$MODE" = dry ]; then
    echo "  would link $BIN/codex -> $CODEX_REAL, $BIN/jq -> $JQ"
    for h in $CODEX_HELPERS; do echo "  would link $BIN/$(basename "$h") -> $h"; done
    if [ -n "$CLAUDE" ]; then
        echo "  and write $BIN/claude:"
        claude_wrapper_text | sed 's/^/    | /'
    fi
else
    mkdir -p "$BIN"
    ln -sfn "$CODEX_REAL" "$BIN/codex"
    for h in $CODEX_HELPERS; do ln -sfn "$h" "$BIN/$(basename "$h")"; done
    ln -sfn "$JQ" "$BIN/jq"
    if [ -n "$CLAUDE" ]; then
        claude_wrapper_text > "$BIN/claude.new"
        chmod 755 "$BIN/claude.new"
        mv "$BIN/claude.new" "$BIN/claude"
    fi
fi

echo "== 4. experiment root"
if [ -f "$ROOT/experiment.json" ]; then
    echo "  $ROOT already is an experiment root; reusing it (its live mix is what trains)"
else
    run "${PYENV[@]}" "$PY" "$CHECKOUT/tmax/new_root.py" --base "$ROOT" \
        --prepared-dir "$PREPARED_DIR" --bin "$BIN" --profile "$PROFILE_NAME" \
        --purpose "reproduction of paper Qwen3.5-9B (9B, screened seeds, $REWRITER TMEM rewriter)"
fi

echo "== 5. profile $PROFILE"
if [ -f "$PROFILE" ]; then
    if [ "$(cat "$PROFILE")" != "$(profile_text)" ]; then
        echo "  $PROFILE exists with other paths; pick another --profile" >&2
        [ "$MODE" = dry ] || exit 2
    else
        echo "  unchanged"
    fi
elif [ "$MODE" = dry ]; then
    profile_text | sed 's/^/    | /'
else
    profile_text > "$PROFILE"
fi

echo "== 6. run config $RUN_ENV"
if [ "$MODE" = dry ]; then
    run_env_text | sed 's/^/    | /'
else
    mkdir -p "$WORK"
    run_env_text > "$RUN_ENV"
fi

echo "== 7. launch"
case "$MODE" in
    dry)
        run bash "$HERE/start.sh" "$RUN_ENV"
        echo "dry run: nothing was written or started"
        [ "$PROBLEMS" -eq 0 ] || exit 2
        ;;
    prepare)
        run bash "$HERE/start.sh" "$RUN_ENV" --dry-run
        echo "prepared; start with: bash $HERE/start.sh $RUN_ENV"
        ;;
    run)
        run bash "$HERE/start.sh" "$RUN_ENV"
        echo "W&B: rollout_reward/avg_train_reward is the learning curve; TB2.1 under validation/"
        ;;
esac
