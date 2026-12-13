# Countdown with Qwen3-0.6B

The model must reach a target using every supplied number exactly once with
addition, subtraction, multiplication and division. A local checker gives each
completion a binary reward. The same trainer runs both arms. ART-RL adds an
asynchronous process that rewrites tasks while the trainer keeps sampling.

> **Disclaimer.** This example is not a contribution of the paper, and its
> experiments are small and not run with the paper's rigour (one model size,
> a few seeds, short runs). It is a quick start that shows how ART-RL works
> end to end on a task that needs no sandbox, in about 20 minutes.

## Setup

Use Linux x86-64, a CUDA 13 capable driver, two free GPUs, Git and uv. Run
from the repository root. These commands use the pinned TorchTitan environment
and reinstall CUDA 13 libraries last because the lock also contains overlapping
CUDA 12 wheels. Keep this environment separate from the repository's CPU venv.

```bash
cd tmax/runbook
uv sync --frozen --python 3.12
uv sync --offline --frozen $(grep -oE '"nvidia-[a-z-]+-cu13==' pyproject.toml | tr -d '"=' | sort -u | sed 's/^/--reinstall-package /')
source .venv/bin/activate
cd ../..
export CUDA_HOME="$VIRTUAL_ENV/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PATH"
export CD_MODEL="$(hf download Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca)"
```

You can point `CD_MODEL` at an existing local checkpoint instead. For ART-RL,
install the Codex CLI, run `codex login` and verify `codex login status`.
We tested CLI 0.177.4 with the default model. The author sends tasks and sampled
answers to Codex in an ephemeral, read-only session per batch. Usage limits or
charges may apply. The CLI does not report dollar cost here. Fixed-task RL
requires no author credentials.

## Run the demo: ART-RL vs Fixed-task RL in 80 steps

After setup, run the paired demo from the repository root. It prepares both
arms, trains them, and prints the report and the paired comparison. With
`ART_GPUS` set, the two arms run concurrently in about 20 minutes on B300s;
without it, they run one after the other. A single GPU can host a trainer and
its generator together (`RL_GPUS=0,0`). The ART-RL arm needs a logged-in Codex
CLI (`codex login status`).

```bash
D=backbone/torchtitan/rl/examples/countdown
OUT="$HOME/experiments/countdown-demo-$(date +%s)"
RL_GPUS=0,0 ART_GPUS=1,1 "$D/demo.sh" "$OUT"
```

**Setting.** Both arms start from identical copies of 128 random five-number
tasks, which Qwen3-0.6B solves about 1% of the time. Each arm takes 80 SGD
updates of 16 groups x 8 completions (about 10 epochs over the pool), with the
gradient norm clipped at 1.0. Fixed-task RL trains on the pool as given. In
ART-RL, the `trace` author rewrites every task that comes back 0/8 or 8/8; a
rewrite replaces the task in place and is drawn again at its turn in the next
epoch, as in the terminal-agent runs (no re-insertion). Evaluation uses 128
held-out problems each with four, five and six numbers, four samples per
problem at temperature 1, every 10 steps.

**Result of `demo.sh`** (seed 42). Pass@1 at step 80:

| Held-out set | Fixed-task RL | ART-RL | Paired difference (95% CI) |
| --- | ---: | ---: | ---: |
| 4 numbers | 41.4% | **62.1%** | +20.7 pp [+15.8, +25.8] |
| 5 numbers (training size) | 14.3% | **27.5%** | +13.3 pp [+8.6, +18.2] |
| 6 numbers (never in the seed pool) | 7.2% | **16.4%** | +9.2 pp [+4.5, +14.1] |

| Step | 0 | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 numbers, Fixed | 1.2 | 1.2 | 1.6 | 3.9 | 6.6 | 9.2 | 11.1 | 12.7 | 14.3 |
| 5 numbers, ART-RL | 1.2 | 2.5 | 7.2 | 8.8 | 12.5 | 14.8 | 21.7 | 27.1 | 27.5 |
| 6 numbers, Fixed | 0.0 | 0.6 | 1.0 | 2.0 | 3.3 | 4.1 | 3.7 | 6.6 | 7.2 |
| 6 numbers, ART-RL | 0.0 | 0.8 | 2.7 | 4.1 | 5.1 | 5.9 | 8.4 | 17.4 | 16.4 |

The same setting over three seeds (separate runs of the same configuration):

| Seed | 4 numbers | 5 numbers | 6 numbers |
| --- | ---: | ---: | ---: |
| 42 | 47.5% → **62.1%** | 15.0% → **28.5%** | 7.0% → **17.6%** |
| 1 | 47.7% → **57.6%** | 17.2% → **28.9%** | 8.4% → **16.6%** |
| 7 | 49.6% → **58.2%** | 13.3% → **24.8%** | 7.6% → **16.4%** |

Each cell is Fixed-task RL → ART-RL at step 80. Every seed's paired 95%
interval excludes zero on all three sets. The intervals resample held-out
problems, not training seeds. A fixed seed does not make a run repeatable:
vLLM sampling, the asynchronous rollout schedule and the author's output and
timing all vary. Across five runs of this setting ART-RL led on every set, and
its five-number gain ranged from +2.5 to +13.5 pp.

**More data does not close the gap.** Fixed-task RL with larger pools of
random five-number tasks, same seed, steps and settings (pass@1 at step 80):

| Pool | Epochs | 4 numbers | 5 numbers | 6 numbers |
| --- | ---: | ---: | ---: | ---: |
| Fixed-task RL, 128 tasks | 10 | 47.5% | 15.0% | 7.0% |
| Fixed-task RL, 256 tasks | 5 | 36.9% | 12.9% | 5.1% |
| Fixed-task RL, 512 tasks | 2.5 | 44.9% | 17.2% | 8.4% |
| Fixed-task RL, 1,024 tasks | 1.25 | 50.0% | 17.4% | 10.0% |
| Fixed-task RL, 2,048 tasks | 0.6 | 18.4% | 7.0% | 1.6% |
| ART-RL, 128 tasks | 10 | **62.1%** | **28.5%** | **17.6%** |

New tasks of the same difficulty add little: most five-number tasks still come
back 0/8. Run `prepare.py --train N` and `run.sh ROOT fixed` to try a pool.

**Why ART-RL wins.** A 0/8 or 8/8 group has zero advantage, so its eight
completions teach nothing. Fixed-task RL trains 887 of its 1,280 groups that
way, because most five-number tasks stay out of reach. ART-RL trains 557, and
963 of its trained groups are rewritten tasks, 614 of them with mixed rewards.
Nothing in the code fixes a curriculum; the author's rewrites produce one:

| Training steps | Fixed-task RL groups (mean solved / 8) | ART-RL groups by operand count (mean solved / 8) |
| --- | --- | --- |
| 0–9 | 5 numbers: 160 (0.1) | 3: 3 (2.7), 4: 7 (1.6), 5: 150 (0.1) |
| 10–19 | 5 numbers: 160 (0.2) | 3: 49 (2.9), 4: 58 (4.0), 5: 53 (0.7) |
| 30–39 | 5 numbers: 160 (0.7) | 3: 39 (5.7), 4: 95 (6.2), 5: 26 (3.3) |
| 50–59 | 5 numbers: 160 (1.0) | 3: 19 (5.9), 4: 89 (6.8), 5: 48 (4.7), 6: 4 (4.0) |
| 70–79 | 5 numbers: 160 (1.6) | 3: 15 (5.1), 4: 44 (6.7), 5: 85 (5.5), 6: 16 (3.6) |

One task's history in this run (`c5-00103`), with the author's diagnosis
abridged and the solve count the trainer measured when the revision returned:

| Revision | Task | After | Author's diagnosis | Solved |
| --- | --- | --- | --- | ---: |
| 0 | `[76, 89, 41, 10, 33] → 71` | | | 0/8 |
| 1 | `[89, 76, 33] → 46` | all-fail | finds differences but cannot combine them with the rest | 4/8 |
| 2 | `[89, 76, 33, 10] → 36` | all-pass | combines a difference with a third number; add one operand | 7/8 |
| 3 | `[89, 76, 28, 33, 10] → 64` | all-pass | solves alternating sums in input order; add a fifth | 8/8 |
| 4 | `[89, 76, 28, 33, 10, 24] → 52` | all-pass | solves the familiar sequence immediately; add a sixth | 1/8 |

Across the run the author accepted 271 rewrites and rejected 49, mostly
all-pass rewrites that were not harder. It predicted a mean of 4.1 successes
for the next attempt; the trainer measured 4.2, and 80% of measured revisions
came back with mixed rewards.

### How the trace author writes a task

- The rollouter adds the tails of up to three sampled completions to each
  `signals.jsonl` row and records every training group in
  `train_feedback.jsonl`. Nothing reads the validation results.
- For each saturated task the author sends Codex the student's completions,
  the task's earlier revisions with their solve counts, up to six recent mixed
  peers, and the mean solve count by operand count over the last 128 groups
  (`trace_author.py`).
- Codex diagnoses the completions and writes one new problem with a solution
  and a predicted solve count, aiming for 2–6 out of eight. It chooses the size
  and direction of the step.
- The checker accepts 3–6 numbers in 1..100, a target in 1..1000, a solution
  that uses every number once and evaluates to the target, and the requested
  direction: more numbers is harder, and at equal count fewer derivations
  (five numbers or fewer) or more subtractions or a non-additive target (six
  numbers) is harder. It also rejects an earlier version of the task.
  Decisions are in `author/ledger.jsonl`.

The `calibrated` author is a narrower alternative: Codex only picks among
locally constructed, verified edits that keep or reduce the operand count.

W&B is optional. Set `CD_WANDB=1` and `WANDB_PROJECT`, with `WANDB_API_KEY`
supplied through the environment; training and per-set evaluation log to
separate runs. Follow `logs/trainer.log` and `logs/author.log` inside each arm's
directory, and inspect a finished run again with these commands.

```bash
python -m backbone.torchtitan.rl.examples.countdown.report "$OUT/fixed" "$OUT/art"
python -m backbone.torchtitan.rl.examples.countdown.compare "$OUT/fixed" "$OUT/art"
```

## What the trainer repeats

1. **Draw a task.** The dataset walks `mix/live.jsonl` in a shuffled order
   without replacement and reshuffles at the end of each epoch. In the demo
   the pool has 128 tasks and each step draws 16, so every task comes back
   once per eight steps. Evaluation uses separate tasks that never change.
2. **Sample eight answers.** Advantage is reward minus the group mean, so a
   0/8 or 8/8 group has zero advantage. The trainer keeps it in the batch and
   writes a signal to `signals.jsonl`.
3. **Rewrite in the background.** The author turns each signal into a new
   version of the same label in `mix/live.jsonl`, increments its `rev` and
   publishes a new `mix/version`. The trainer never waits for it.
4. **Serve the new revision.** The dataset checks the version once per step and
   swaps in each newer revision in place. With `CD_REINSERT_WINDOW=0`, as in
   the demo, the revision is drawn at the task's next turn in the epoch order,
   as in the terminal-agent runs. A positive window instead schedules an extra
   draw within that many draws, for pools too large to revisit within a run.
   The policy sees only the numbers and target, never the author's solution.

The [report](report.py) joins `trainer/training_lineage/samples.jsonl` with
`events.jsonl` by sample revision and uses occurrence IDs to match selected
groups to trained groups, excluding prefetches. Proposed changes are in
`author/ledger.jsonl` and publications in `author/publish.jsonl`.

## Other entry points

**Pipeline check (about 8 minutes).** `smoke.sh` trains one arm for 25 steps
on the 4-number pool and, for ART-RL, fails if no rewritten group reached an
optimizer step. Its 32-problem validation sets are a plumbing check, not a
comparison.

```bash
D=backbone/torchtitan/rl/examples/countdown
OUT="$HOME/experiments/countdown-smoke-$(date +%s)"
RL_GPUS=0,1 "$D/smoke.sh" "$OUT/art" artrl
```

**Custom runs.** `prepare.py` builds roots and `run.sh` runs one arm on one
root with any author: `--author trace` (the demo), `calibrated`, `codex`,
`claude` (the low-level default) or `rule` (local, no model). The `CD_*`
knobs are listed in [`config_registry.py`](config_registry.py).

```bash
D=backbone/torchtitan/rl/examples/countdown
OUT="$HOME/experiments/countdown-long-$(date +%s)"
export CD_STEPS=600 CD_PROMPTS=32 CD_SEED=42 CD_VAL_INTERVAL=50 CD_VAL_K=4
python -m backbone.torchtitan.rl.examples.countdown.prepare "$OUT/fixed" "$OUT/art" --val4 256 --val5 256
RL_GPUS=0,1 "$D/run.sh" "$OUT/fixed" fixed
RL_GPUS=0,1 CD_TRAIN_FEEDBACK=1 "$D/run.sh" "$OUT/art" artrl --author trace --batch 8 --parallel 4
python -m backbone.torchtitan.rl.examples.countdown.report "$OUT/fixed" "$OUT/art"
```
