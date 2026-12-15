# Sokoban on Tinker: ArtRL for $0

Train Inkling 2 Mini to play Sokoban with LoRA RL on [Tinker](https://thinkingmachines.ai/tinker/),
for **$0** on Tinker's free tier, with Fixed-task RL and ArtRL side by side. You need only a
`TINKER_API_KEY` and a logged-in Codex CLI (the Improver).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/sokoban_results-dark.svg">
    <img src="../../assets/sokoban_results.svg" alt="Held-out solve rate over training steps, Fixed-task RL vs ART-RL" width="100%">
  </picture>
</p>

## Quick start

From the repository root:

```bash
uv pip install -e ".[math]"
export TINKER_API_KEY=...
bash examples/sokoban_tinker/run.sh --smoke   # 4 steps: checks that everything runs
bash examples/sokoban_tinker/run.sh           # the full comparison (60 steps)
python -m examples.sokoban_tinker.report exp/sokoban-mini/fixed exp/sokoban-mini/artrl --paired
```

`run.sh` builds the boards and starts both arms in the background. The author uses the Codex CLI default model unless you set `AUTHOR_MODEL`.
If the author fails, the corresponding trainer stops. Check
`exp/sokoban-mini/<arm>/train.log` and `exp/sokoban-mini/artrl/author.log`.

**If the free tier stalls.** The free tier limits how many training clients can run at once, and
`run.sh` runs two arms side by side. When that limit is hit, the log shows `Training ... is
paused. Reason: concurrent training clients rate limit hit.` and a step that normally takes about
two minutes can take 20 to 45 minutes. The run still finishes, only slower. If you cannot wait,
use the paid endpoint of the same model: `bash examples/sokoban_tinker/run.sh -- --model mini`
(billed).

**Base model playground.** `bash examples/sokoban_tinker/run.sh --base` runs the same
comparison on Inkling 2 Mini Base. The base model has no free tier, so this one is billed.

## Results

Held-out solve rate at the end of training (mean over seeds):

| | Fixed-task RL | ArtRL |
| --- | ---: | ---: |
| Inkling 2 Mini, all held-out boards | 43.7% | **54.5%** |
| Inkling 2 Mini, hardest boards (10x10, 4 boxes) | 20.7% | **39.5%** |
| Inkling 2 Mini Base, first band (6x6, 1 box) | 16.0% | **70.3%** |

- Same model, boards, seed and samples per step in both arms; the only difference is the author.
- Two seeds per model, and both win significantly (paired bootstrap over boards, 95% CI excludes
  zero): Mini +8.6 and +13.1 points, Mini Base +8.8 and +10.8 points over all seven bands.
- Settings. Mini: 60 steps, 32 boards x 8 samples, 8,192 tokens, lr 2e-5, LoRA rank 32.
  Mini Base: 100 steps, 2,048 tokens, lr 1e-4. The Mini runs were measured on Tinker's paid
  endpoint of the same model; `run.sh` uses the same settings on the free tier.

**Why it works.** On a fixed pool most groups are all-failed early in training (24 of 32 per
step for Mini, 31 of 32 for Mini Base) and give no gradient. The Improver rewrites those boards
a step easier, so ArtRL trains on about 27 useful groups per step instead, and the boards
climb back to the held-out difficulty as the policy improves. For Mini, much of what it learns
is to finish its reasoning within the 8,192-token limit, which Fixed-task RL rarely reaches.

## How it works

- **The task.** A board is text (`#` wall, `.` goal, `$` box, `@` player). The policy answers the
  whole move sequence at once; the reward is 1 if every box ends on a goal. Boards are generated
  solvable, and an exact solver gives their optimal move count, which sets seven difficulty
  bands from 6x6 with 1 box to 10x10 with 4 boxes.
- **Trainer** (`train.py`): ordinary group RL on Tinker. Each step samples 8 answers to each of
  32 boards and takes one optimizer step. A group with no variance (all solved or all failed) is
  handed to the Improver.
- **Improver** (`author.py`): a separate process. It reads the student's attempts and writes
  a harder board for an all-solved group, an easier one for an all-failed group. The trainer
  picks up new boards at its next step and never waits.
- **Verification.** Every rewrite is checked exactly: solvable, 6x6 to 10x10, at most 4 boxes,
  not a held-out board, not winnable by pressing one key, and harder or easier as asked.
- **Fixed-task RL** is the same trainer without the Improver.

## More options

- `run.sh --seed N` for another seed; `run.sh -- --concurrency N` to change requests in flight.
- `run_pair.sh` runs any set of arms: `fixed`, `artrl` (Codex author), `artrl-claude`, and
  `artrl-rule` (random boards one step easier or harder, an ablation).
- `probe.py` measures a model's base rate on a board set; `report.py` prints curves and paired
  tests; `python -m pytest examples/sokoban_tinker` runs the offline tests.
- The trainer saves no checkpoints by default (`--save-every 0`): an Inkling 2 Mini state is
  4.4 GB.
