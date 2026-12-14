# Reproducing the Qwen3.5-9B ART-RL run

The 9B recipe trains `Qwen/Qwen3.5-9B` with Terminus-2 while the
asynchronous evolve loop rewrites saturated tasks
with Claude Code (`opus_short` rewriter with two-level teacher memory, TMEM, and
blind verifier). The exact recipe is
[`recipes/qwen35_9b.env`](recipes/qwen35_9b.env), and [`repro_9b.sh`](repro_9b.sh)
prepares the data, experiment root, and run config before starting through
[`start.sh`](start.sh).

The default [configuration](../../evolve/seeds.json) pins a screened subset
of 1,235 tasks. The default build needs no login.
For this configuration the launcher checks a digest of the training rows
before starting a new experiment. The comparison excludes row order and the
two provenance fields `metadata.source` and `metadata.corpus`. It checks the
retained rows only. It cannot establish the original sampling order or full
training history. [Preprocessing](../../evolve/PREPROCESSING.md) separately
verifies the files in each task package.

## Prerequisites & API Keys

1. **Linux GPU host**: 8 GPUs (H100 80 GB per GPU in the paper's 16-node run), a
   systemd user session, the CUDA training virtualenv (`uv sync --project tmax/runbook`,
   see [RUNBOOK.md](RUNBOOK.md)), and `Qwen/Qwen3.5-9B` (`hf download Qwen/Qwen3.5-9B`).
2. **Daytona API key (`DAYTONA_API_KEY`)**: required for isolated task sandboxes.
   Export it in your shell **and** write `DAYTONA_API_KEY=...` to `~/.config/daytona/env`
   (the trainer runs as a systemd user unit and reads it from there).
3. **Rewriter credential**: `ANTHROPIC_API_KEY` for the task-rewriting Claude Code,
   as in the paper run (`claude` CLI on `PATH`; override model with
   `EVOLVE_CLAUDE_MODEL`, and optionally set `ANTHROPIC_BASE_URL`), or else a
   Claude Code subscription sign-in or a Codex ChatGPT sign-in (see
   [Rewriter sign-in](#rewriter-sign-in-hosts-without-systemd-b300)).
4. **OpenAI-compatible endpoint** (optional; where a refused Claude session goes):
   `SYNTH_API_BASE`, `SYNTH_MODEL`, and `SYNTH_ENV_FILE` containing `OPENAI_API_KEY=...`.
   `codex` and `jq` on `PATH` either way.
5. **Disk & W&B**: ~102 GB per checkpoint on host-local `--ckpt-root` (keeps last 2
   and every 20th), plus `wandb login`.

## One command

```bash
# 1. Configure sandbox + rewriter API keys
export DAYTONA_API_KEY=...
mkdir -p ~/.config/daytona && printf 'DAYTONA_API_KEY=%s\n' "$DAYTONA_API_KEY" > ~/.config/daytona/env
export ANTHROPIC_API_KEY=...
export SYNTH_ENV_FILE=$HOME/secrets/openai.env \
       SYNTH_API_BASE="$YOUR_API_BASE" \
       SYNTH_MODEL="$YOUR_MODEL"

# 2. Dry-run first (checks all prerequisites without writing), then remove --dry-run
bash tmax/runbook/repro_9b.sh --root /abs/exp/qwen35-9b --venv /abs/venv \
    --model /abs/Qwen3.5-9B --ckpt-root /abs/local-ckpt --dry-run
```

`--dry-run` validates every input and prints each step without modifying disk.
Dropping `--dry-run` prepares the configured seed mix,
builds the 89-task Terminal-Bench 2.1 eval JSONL (`python -m tmax.prepare_tb2_1_data`),
links `codex`, `jq`, and a restricted `claude` wrapper into `<root>-inputs/bin`,
initializes the experiment root (`tmax/new_root.py`), writes
`tmax/runbook/profiles/<--profile>.env` and `<root>-inputs/qwen35_9b.run.env`,
and launches [`start.sh`](start.sh). Pass `--prepare-only` to stop after
`start.sh --dry-run`, or `--prepared-dir` / `--tb21` to reuse prepared inputs.
Use `--seed-config FILE` for a different snapshot. The reference digest applies
only to the default configuration. The evaluation check separately
recognizes the original TB2.1 file and the updated file. The updated file
keeps the archived Debian security repository in the environments and test
setup for `qemu-startup` and `qemu-alpine-ssh`. The other 87 rows are
unchanged. An unknown digest generates a warning.

### Rewriter sign-in and hosts without systemd

The rewriter needs one of three credentials. `repro_9b.sh` takes the first one
available and prints which (`--rewriter auto`, the default); `--rewriter NAME`
names one:

| `--rewriter` | Credential | Agent |
|---|---|---|
| `claude` | `ANTHROPIC_API_KEY` (the paper run's) | Claude Code, `--bare` |
| `claude-account` | Claude Code's subscription sign-in (`claude`, then `/login`), in `CLAUDE_CONFIG_DIR`, `~/.claude` or `EVOLVE_CLAUDE_ACCOUNT_HOME` | Claude Code |
| `codex` | the codex CLI's ChatGPT sign-in (`codex login`), in `~/.codex` or `EVOLVE_CODEX_ACCOUNT_HOME`; model from its `config.toml` or `--codex-model` | Codex |

The prompts, teacher memory and blind verifier are the recipe's in all three; the
Claude rewriters run the recipe's Opus 5.5. With `SYNTH_ENV_FILE`, `SYNTH_API_BASE`
and `SYNTH_MODEL` set, a Claude session refused on policy grounds goes once to that
OpenAI-compatible endpoint, as in the paper run; without them it is not rerouted.

On a host without a systemd user session (`systemctl --user` cannot reach a
manager), `start.sh` starts the trainer and the evolve loop as detached processes
(`setsid`) instead of user units. Their pids are in `<root>/train.pid` and
`<root>/evolution/loop.pid`, and the launcher's output is in
`<root>/train-launch.log`. They outlive the shell that started them, but not a
reboot. `ART_RL_NO_SYSTEMD=1` selects this path on a host that has a manager.

### One 8-GPU B300 host

The paper run used 16 hosts; one 8-GPU host runs the same recipe and batch with
`--trainer-gpus 3`: GPUs 0-2 train (FSDP 3), GPUs 3-6 are four rollout
generators, and GPU 7 runs the TB2.1 evaluation. Steps take longer than on the
paper's 16 hosts.

One 8-GPU B300 host is not really enough for this recipe yet: it runs, but with
far less rollout concurrency than the paper's 64 generators, so training is slow.
Scale up the GPUs if you can, or stay tuned for further optimization. Questions
or problems: yichuan_wang@berkeley.edu.

```bash
# Kernels compile at first use and need an nvcc matching its CUDA headers (below).
CUDA_HOME=$(bash tmax/runbook/cuda_home.sh /abs/venv /abs/cuda-13.0)

bash tmax/runbook/repro_9b.sh --root /abs/exp/qwen35-9b --venv /abs/venv \
    --model /abs/Qwen3.5-9B --ckpt-root /abs/local-ckpt \
    --trainer-gpus 3 --cuda-home "$CUDA_HOME" --dry-run   # then without --dry-run
```

Two things differ from the paper's hosts, and both fail only once the engines
are up, so they are checked before launch:

- **Generation backend.** B300 needs `SWE_GEN_BACKEND=vllm_native`; the script
  sets it when it sees a B300 (`--gen-backend` overrides).
- **CUDA toolkit.** FlashInfer and vLLM compile kernels with `CUDA_HOME`'s `nvcc`
  against the headers next to it, and CCCL refuses a pair of different versions.
  An older `nvcc` on `PATH` (a conda CUDA 12.8) cannot target B300's `sm_103a`,
  and the venv's CUDA wheels can pair `nvcc` 13.4 with 13.0 headers; either way
  the TB2.1 eval engine dies on its first FlashInfer build. `cuda_home.sh` builds
  a matching toolkit outside the venv, and `repro_9b.sh --cuda-home` checks it.

Tuned for this host, and only on B300: the paper ran about 30 rollouts per H100
generator, and a B300's KV cache holds far more, so `repro_9b.sh` gives each
generator and the eval GPU as many rollouts as its KV cache holds at
`--avg-context` tokens each (default 51200): about 126 each, 504 rollouts over the
four generators, with `SWE_MAX_NUM_SEQS` raised to match. This is an estimate, not
part of the recipe; `--rollout-concurrency` and `--eval-concurrency` set the
numbers outright, and vLLM's own figure is the `GPU KV cache size` line in the
run's `stdout.log`. Each rollout and each rewrite holds a Daytona sandbox, so the
account must allow about 730 at once.

A 9B checkpoint is about 100 GB. One is written every 2 steps and the last two
plus every 20th are kept, about 2.2 TB over 400 steps: size `--ckpt-root` for it.

## Multi-node launch (Slurm / Monarch TCP)

`launch_9b.sh` targets a single host (`RL_GPUS` lists local GPUs). To run across
multiple nodes (from a 2-node smoke with 1 trainer + 1 generator host, up to the
paper's 16-node 9B layout with 1 controller + 3 trainer HSDP 3x8 + 8 generator
hosts x 8 single-GPU engines + 4 TB-2.1 eval hosts x 8 single-GPU engines), use
[`launch_slurm.sh`](launch_slurm.sh) inside a Slurm allocation (or start
[`monarch_worker.py`](monarch_worker.py) per worker node and export
`RL_TRAINER_HOST_ADDRS`, `RL_GENERATOR_HOST_ADDRS`, and optionally
`RL_EVAL_GENERATOR_HOST_ADDRS` before running `python -m backbone.torchtitan.rl.train`; on
that path also `mkdir` a run directory under `$TRL_BASE/runs/` and export it as
`TRL_RUN_DIR`, or the trainer writes no signals and evolution is off).

Evolution is part of the recipe on every layout: the trainer writes zero-variance
signals under the run directory and the evolve loop rewrites those tasks. Prepare
the root once on storage every node can read, start the loop on one host that
stays up, then launch training:

```bash
# 1. Prepare the seed mix, TB-2.1 eval set and experiment root (no training yet).
#    Writes <root>-inputs/qwen35_9b.run.env: the recipe plus this root's paths.
bash tmax/runbook/repro_9b.sh --root /abs/exp/qwen35-9b --venv /abs/venv \
    --model /abs/Qwen3.5-9B --ckpt-root /abs/local-ckpt --prepare-only

# 2. Load the run config (TRL_BASE, TRL_PROFILE, the recipe) on the launching host.
set -a; . tmax/runbook/rltrain.env; . /abs/exp/qwen35-9b-inputs/qwen35_9b.run.env; set +a
export DAYTONA_API_KEY=... ANTHROPIC_API_KEY=...

# 3. Start the evolve loop (systemd user unit; logs to $TRL_BASE/evolution/loop.log).
#    Active rewrites work under EVOLVE_WORK_ROOT, by default node-local
#    ~/.cache/art-rl/evolve_work/...; set it to a node-local disk if ~/.cache is not one.
bash evolve/restart_evolve.sh "$EVOLVE_WORKERS" 120

# 4. Train: 16-node 9B layout inside `salloc -N 16` / `sbatch -N 16`. The launcher
#    creates $TRL_BASE/runs/tmax-slurm--<stamp> and exports TRL_RUN_DIR, so the
#    trainer's signals reach the loop; it refuses to start without a root.
export SWE_PROMPT_DATA=$TRL_BASE/data/mix/live.jsonl \
       RL_CONTROLLER_NODE=1 \
       SWE_DP_SHARD=8 SWE_DP_REPLICATE=3 \
       SWE_NUM_GENERATORS=64 SWE_GEN_DP=1 \
       SWE_NUM_EVAL_GENERATORS=32 SWE_EVAL_GEN_DP=1 \
       SWE_ROLLOUT_CONCURRENCY=1904 SWE_EVAL_ROLLOUT_CONCURRENCY=445 \
       SWE_NUM_EVAL_ROLLOUT_WORKERS=16 \
       SWE_PACK_GENERATORS=1 SWE_PACKED_GPU_ORDINAL_FIX=1 SWE_TS_REPLICA_DEDUP=1
bash tmax/runbook/launch_slurm.sh --dry-run   # check the split, then drop --dry-run
```

Check that evolution is live once training runs: `$TRL_BASE/runs/latest/` gains
signal files within the first steps, and `evolution/loop.log` shows rewrites
starting. `ART_RL_FIXED_TASKS=1` is the only way to launch without a root, for a
deliberate fixed-task baseline.

On a single 8-GPU host (`repro_9b.sh` / `launch_9b.sh`), the recipe keeps the
same batch (`32 x 12`, off-policy 5) and scales rollout concurrency proportionally
to generator GPUs (`1904/64 -> 89` over 3; `445/32 -> 14` over 1). On B300 GPUs,
set `SWE_GEN_BACKEND=vllm_native` (see `rltrain.env`).

## Recipe compatibility notes

The recipe pins switches added after the original paper run so behavior stays
aligned (`SWE_RESUME_JOURNAL=0`, `TT_DAYTONA_EXEC_STATUS_RETRY=0`,
`NCCL_NVLS_ENABLE=0`, `EVOLVE_PRESET=none`). Three safety improvements apply by
default:
- Daytona infrastructure drops during the agent stage are masked from the loss
  rather than scored 0 (OOM kills still score 0);
- expanded self-destruct rules prevent agent commands from killing the sandbox;
- grading guards the Daytona working directory.

## Getting help

We really care whether you can replay and reproduce our work. If you cannot, or run into
any difficulty along the way, please contact [Yichuan Wang](https://yichuan-w.github.io/)
and [Zhifei Li](https://zhifei.li/), or [open an issue](https://github.com/facebookresearch/ArtRL/issues).
