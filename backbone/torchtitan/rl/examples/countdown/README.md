# Countdown with Qwen3-0.6B

The model must reach a target using every supplied number exactly once with
addition, subtraction, multiplication and division. A local checker gives each
completion a binary reward. The same trainer runs both arms. ART-RL adds an
asynchronous process that rewrites tasks while the trainer keeps sampling.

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
export RL_GPUS=0,1
```

You can point `CD_MODEL` at an existing local checkpoint instead. For the ART-RL
smoke test, install the Codex CLI, run `codex login` and verify `codex login status`.
We tested CLI 0.177.4 with the default model. The author sends tasks and sampled
answers to Codex in an ephemeral, read-only session per batch. Usage limits or
charges may apply. The CLI does not report dollar cost here. Fixed-task RL
requires no author credentials.

## Run the paired smoke test

Use a fresh directory per run. Run either arm alone or both sequentially on the
same GPU pair. The script prepares the data, trains and prints a report. The
ART-RL check fails if no rewritten group reached a training step. Scores vary
and there is no accuracy threshold.

```bash
D=backbone/torchtitan/rl/examples/countdown
OUT="$HOME/experiments/countdown-$(date +%s)"
"$D/smoke.sh" "$OUT/fixed" fixed
"$D/smoke.sh" "$OUT/art" artrl
python -m backbone.torchtitan.rl.examples.countdown.report "$OUT/fixed" "$OUT/art"
```

W&B is optional. Set `CD_WANDB=1`, `WANDB_PROJECT=artrl-countdown` and a
shared `WANDB_RUN_GROUP` before running, with `WANDB_API_KEY` supplied through
the environment. Training and evaluation log to separate runs. Follow
`logs/trainer.log` and `logs/author.log` inside the experiment directory.

## What the trainer repeats

1. **Draw a task.** Both arms start from the same 19,744 four-number tasks.
   The dataset shuffles indices and walks them without replacement, reshuffling
   at the end of each epoch. Evaluation uses separate, unchanged tasks.
2. **Sample eight new answers.** Each step uses 32 groups of eight completions.
   Advantage is reward minus the group mean. A 0/8 or 8/8 group has zero
   advantage for every answer. The trainer keeps it in the batch and writes
   a signal to `signals.jsonl`. Mixed groups already provide a learning signal.
3. **Rewrite in the background.** Codex sees the task and sample answers.
   It makes 0/8 easier and 8/8 harder. Fewer numbers means easier. With equal
   counts, more derivations of the target means easier. The verifier checks the
   stated solution, operand constraints and direction. The author replaces the
   same label in `mix/live.jsonl`, increments its revision and publishes a new
   `mix/version`. The smoke test uses one worker with batches of up to eight.
   Busy workers can miss signals. A label can be rewritten up to eight times.
4. **Reinsert the new revision.** Every 32 training draws the dataset checks
   the version. For each replacement it chooses a due time 1–128 draws ahead.
   A due task takes the next available slot without advancing the shuffled
   cursor. Ties can delay service. The latest revision also remains in the pool
   for future epochs. Only the numbers and target go to the policy. It
   generates eight fresh answers without seeing the author's solution.

For example, in our smoke run, task `cd-02887` went from **0/8** on
`[49, 20, 50, 60] → 97` at step 1 to **4/8** on `[49, 50, 60] → 59` at step 2.
The verifier accepted `49 + 60 - 50`. Four answers then received +0.5 advantage
and four received −0.5. The training log records group 44 as trained at step 2.

The [report](report.py) joins `trainer/training_lineage/samples.jsonl` with
`events.jsonl` by sample revision and uses occurrence IDs to match selected
groups to trained groups. This excludes prefetches. Check the proposed changes
in `author/ledger.jsonl` and actual publications in `author/publish.jsonl`.

## One 25-step run

Both arms used the same checkpoint, SGD learning rate 0.02, 32 groups per step,
eight answers per group, and 32 held-out problems per set with two samples
per problem at temperature 1. Pass@1 averages the binary scores of both samples.
The runs used seed configuration 0, which leaves generator sampling unseeded.

| Step | 4 numbers fixed | 4 numbers ART-RL | 5 numbers fixed | 5 numbers ART-RL |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 6.25% | 14.06% | 0.00% | 0.00% |
| 10 | 37.50% | 35.94% | 1.56% | 4.69% |
| 20 | 39.06% | 54.69% | 12.50% | 9.38% |
| 25 | 39.06% | 54.69% | 4.69% | 7.81% |

| Arm | Trainer wall time on 2× B300 | Groups trained | Mixed | Rewritten | Rewritten and mixed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed | 6m 16s | 800 | 457 | 0 | 0 |
| ART-RL + Codex | 7m 43s | 800 | 466 | 113 | 69 |

The author accepted 131 proposals and rejected two. Some accepted changes
had yet to reach training when it stopped. The 69 mixed rewritten groups are
part of the 466 mixed groups. The overall difference was nine mixed groups.
At step 25 ART-RL led by 15.63 and 3.13 percentage points respectively.
Accounting for the different step-0 samples, the gains differed by 7.81 and
3.13 points. One short run with small validation sets cannot establish a
reliable effect. Times include startup, evaluation and final checkpointing,
exclude environment setup and downloads, and can vary with compilation caches.

## Longer comparison

Use a new output directory. These commands run sequentially. For concurrent
runs use separate shells and disjoint GPU pairs. The low-level launcher defaults
to Claude for ART-RL. Select `--author codex` for Codex, optionally with
`--model`, or `--author rule` for local rule-based rewrites.

```bash
D=backbone/torchtitan/rl/examples/countdown
OUT="$HOME/experiments/countdown-long-$(date +%s)"
export CD_STEPS=600 CD_PROMPTS=32 CD_SEED=42 CD_VAL_INTERVAL=50 CD_VAL_K=4
python -m backbone.torchtitan.rl.examples.countdown.prepare "$OUT/fixed" "$OUT/art" --val4 256 --val5 256
"$D/run.sh" "$OUT/fixed" fixed
"$D/run.sh" "$OUT/art" artrl --author codex --batch 8 --parallel 1 --flush-seconds 5
python -m backbone.torchtitan.rl.examples.countdown.report "$OUT/fixed" "$OUT/art"
```
