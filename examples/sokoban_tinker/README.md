# Sokoban on Tinker: ART-RL for $0 on the free tier

ART-RL plugs into a plain Tinker LoRA RL loop: the trainer below is ordinary group RL on
[Tinker](https://thinkingmachines.ai/tinker/), and the task author is a separate process that
rewrites the Sokoban boards it trains on while it runs. Everything runs from a laptop with a
`TINKER_API_KEY` and a logged-in Codex CLI (the author); on Tinker's free tier
(`thinkingmachines/Inkling-2-Mini:peft:65536:free`) it costs $0.

On the same boards, model and samples per step, ART-RL **doubles Inkling 2 Mini's solve rate
on the hardest held-out boards** (10x10, 4 boxes: 20.7% -> 39.5%, mean of two seeds), and
takes **Inkling 2 Mini Base from 2% to 73%** on its first band where Fixed-task RL reaches
16% (three seeds).

<p align="center">
  <img src="../../assets/sokoban_results.png" alt="Held-out solve rate over training steps, Fixed-task RL vs ART-RL: Inkling 2 Mini on the four hardest bands and on 10x10 4-box boards, and Inkling 2 Mini Base on 6x6 1-box boards" width="100%">
</p>

## Quick start: $0 on the free tier

From the repository root:

```bash
uv pip install -e ".[math]"        # the Tinker SDK and Inkling's chat format
export TINKER_API_KEY=...          # plus a logged-in Codex CLI for the task author
bash examples/sokoban_tinker/run.sh --smoke     # 4 steps, both arms: checks the loop end to end
bash examples/sokoban_tinker/run.sh             # the Inkling 2 Mini comparison below (60 steps)
python -m examples.sokoban_tinker.report exp/sokoban-mini/fixed exp/sokoban-mini/artrl --paired
```

`run.sh` builds the board sets (deterministic: the same boards as the results below), then
starts Fixed-task RL and ART-RL side by side in the background, each from the same pool and
seed, with the ART-RL arm's author beside it (`AUTHOR_MODEL`, default `gpt-6.3-astra`). Logs
are in `exp/sokoban-mini/<arm>/train.log` and `exp/sokoban-mini/artrl/author.log`; pass
`--seed N` for another seed and `-- --concurrency N` to change requests in flight per arm
(default 32, where free-tier throughput levels off). `python -m pytest examples/sokoban_tinker`
runs the offline tests.

**Play with the base model.** `bash examples/sokoban_tinker/run.sh --base` runs the same
comparison on Inkling 2 Mini Base, which starts from almost nothing (below). The base model has
no free tier, so this one is billed (about 30 M sampled tokens per arm).

## The task

A board is XSB text (`#` wall, `-` floor, `.` goal, `$` box, `*` box on goal, `@` player, `+`
player on goal). The prompt shows the board and the coordinates of the player, boxes and
goals; the policy answers the whole move sequence at once, ending with
`<answer>UDLR...</answer>`. The reward is 1 if replaying those moves leaves every box on a
goal, else 0.

Boards come from `boards.py`: goals are placed at random, boxes start on them, and the player
then walks and pulls boxes backwards, so every board is solvable. `game.Board.solve` (an exact
breadth-first search over player and box positions, with dead-square pruning) gives the
optimal move count, which defines the difficulty bands (room size, boxes, optimal moves).

## The loop

- **Trainer** (`train.py`): each step takes the next 32 boards of the live mix, samples 8
  solutions of each with the current weights, grades them, and takes one Adam step with
  Tinker's `importance_sampling` loss on advantage `reward - group mean` (token-mean
  normalized). A group that all solved or all failed has no gradient; the trainer writes it
  to `signals.jsonl` with the attempts' moves and the end of their reasoning.
- **Task author** (`author.py`): a separate process. It reads new signals, asks the author
  for a harder board after an all-solved group and an easier one after an all-failed group,
  and publishes accepted rewrites as a new mix version, which the trainer re-reads at its next
  step. The trainer never waits on it. The author reads the student's attempts, the label's
  earlier revisions with their solve counts, and the recent solve rate by difficulty, as the
  Countdown `trace` author does. `--author rule` replaces it with a random board one
  difficulty step up or down, an ablation without the author's reading.
- **Verification** is exact: a rewrite must parse, be 6 x 6 to 10 x 10 with at most 4 boxes,
  need at least 2 moves, be solvable, not be solvable by repeating one move, differ from every
  held-out board, and move in the asked direction of `(boxes, optimal moves)`. The size floor
  and the repeated-move check came from the first base-model runs: asked for easier boards,
  the author shrank them to one-row corridors that `RRRR` solves, the policy learned to spam
  one direction (43% on its training boards) and gained nothing on held-out rooms.
- **Fixed-task RL** is the same trainer with no author.

## Results

Held-out solve rate is the mean over 4 samples per board at temperature 1, on boards never in a
training pool and that the author may not reproduce. Both arms of a seed share the pool, the
seed and every setting; the only difference is the author. The runs were measured on Tinker's
paid endpoint of the same model (`thinkingmachines/Inkling-2-Mini`, 128 requests in flight per
arm, about 2 hours for 60 steps); `run.sh` runs the same settings on the free tier, where the
limit is throughput, not the result.

### Inkling 2 Mini

Pool: 129 boards, 43 each of 8x8 3 boxes, 9x9 3 boxes (25-60 moves) and 10x10 4 boxes.
Held out: 128 boards of the four hardest bands. 60 steps of 32 boards x 8 samples, 8,192
tokens, learning rate 2e-5, LoRA rank 32, default thinking effort. Seed 0:

| step | Fixed | ART-RL | 9x9 Fixed | 9x9 ART-RL | 10x10 Fixed | 10x10 ART-RL |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 22.1 | 24.2 | 0.0 | 0.0 | 2.3 | 0.8 |
| 20 | 24.6 | 24.8 | 0.8 | 0.8 | 3.1 | 0.8 |
| 40 | 33.2 | 39.3 | 0.0 | 2.3 | 9.4 | 18.8 |
| 50 | 37.5 | 45.9 | 0.0 | 10.2 | 13.3 | 24.2 |
| 60 | **45.1** | **53.7** | 9.4 | **23.4** | 20.3 | **39.8** |

Seed 1 ends at **42.2 (Fixed) vs 55.3 (ART-RL)**; 9x9 7.8 vs 22.7, 10x10 21.1 vs 39.1.

Paired difference at step 60 (ART-RL minus Fixed, percentage points, 95% bootstrap over boards):

| band | seed 0 | seed 1 |
| --- | ---: | ---: |
| 8x8, 2 boxes, 15-30 moves | -0.8 [-11.7, +9.4] | +9.4 [+1.6, +18.0] |
| 8x8, 3 boxes | +1.6 [-4.7, +8.6] | +10.2 [+2.3, +18.8] |
| 9x9, 3 boxes, 25-60 moves | **+14.1 [+6.2, +22.7]** | **+14.8 [+6.2, +23.4]** |
| 10x10, 4 boxes | **+19.5 [+11.7, +29.7]** | **+18.0 [+9.4, +27.3]** |
| all four bands | **+8.6 [+4.1, +13.1]** | **+13.1 [+8.8, +17.4]** |

Why: on the fixed pool, two thirds of the groups are all-failed (24 of 32 in the first ten
steps, still 15 of 32 at step 50) and carry no gradient. The author rewrites those boards a
step easier (a 4-box 10x10 becomes a 3-box board of 15-19 moves), so ART-RL trains on 27 of 32
mixed groups from step 10 on, and the boards it trains on climb back toward the held-out
difficulty as the policy improves. Both arms see the same number of samples.

What the gain is made of: at 8,192 tokens 88% of the step-0 samples are cut off before
answering, and Inkling 2 Mini is right on 86-95% of the boards it does finish. Fixed-task RL
still truncates 65% at step 59; ART-RL, trained on boards it can finish, drops to 14-20% (mean
length 8.0k to 6.0-6.3k tokens). So the policy ART-RL trains solves the same boards within a
smaller budget: the gain is largest where the base rate is limited by the budget, and it is a
gain at that budget.

### Inkling 2 Mini Base

Run with `run.sh --base`. Pool: 128 boards from the four easiest bands, which the base model
solves about 1% of the time. Held out: all seven bands (224 boards). 100 steps, 2,048 tokens,
learning rate 1e-4. The 6x6 1-box band (3-6 moves) is where the base model starts:

| step | Fixed s0 | Fixed s1 | Fixed s2 | ART-RL s0 | ART-RL s1 | ART-RL s2 | rule author s0 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 4.7 | 0.8 | 2.3 | 1.6 | 3.1 | 2.3 | 3.1 |
| 30 | 3.9 | 5.5 | 3.9 | 5.5 | 11.7 | 10.9 | 1.6 |
| 50 | 6.2 | 7.8 | 8.6 | 22.7 | 35.9 | 27.3 | 20.3 |
| 70 | 7.0 | 11.7 | 13.3 | 38.3 | 45.3 | 50.0 | 35.2 |
| 100 | 21.1 | 10.9 | 15.6 | **68.0** | **72.7** | **78.1** | 41.4 |

Paired difference at step 100 (ART-RL minus Fixed, percentage points, 95% bootstrap over boards):

| band | seed 0 | seed 1 | seed 2 | rule author, seed 0 |
| --- | ---: | ---: | ---: | ---: |
| 6x6, 1 box, 3-6 moves | **+46.9 [+34.4, +58.6]** | **+61.7 [+51.6, +71.9]** | **+62.5 [+51.6, +72.7]** | +20.3 [+6.2, +35.2] |
| 6x6, 1 box, 7-14 moves | +6.2 [+2.3, +10.9] | +7.0 [+2.3, +12.5] | +13.3 [+5.5, +21.9] | 0.0 |
| 7x7, 2 boxes | +8.6 [+2.3, +15.6] | +7.0 [+1.6, +13.3] | +18.0 [+8.6, +27.3] | +7.8 [+2.3, +14.1] |
| all seven bands | **+8.8 [+6.0, +11.9]** | **+10.8 [+7.4, +14.2]** | **+13.3 [+9.6, +17.3]** | +4.0 [+1.7, +6.6] |

(No arm solves a board in the four bands of 8x8 and larger yet.) Fixed-task RL sees a mixed
group about once per step (31 of 32 all-failed for the first 60 steps) and barely moves. The
author turns each failure into a short board in a real 6x6 room; the policy learns those (73%
training accuracy by step 90), the boards climb back up in difficulty as it does, and the skill
transfers to held-out boards it never saw, including the longer 1-box and the 2-box bands. The
rule author (`run_pair.sh ... artrl-rule`: random boards one difficulty step easier, no reading
of the attempts) captures part of the gain; reading the attempts roughly doubles it.

## Base rates

`probe.py`, 16 boards per band, 4 samples each, temperature 1:

| band | Inkling 2 Mini (16,384 tokens) | Inkling 2 Mini Base (2,048 tokens) |
| --- | ---: | ---: |
| 6x6, 1 box, 3-6 moves | 100% | 3.1% |
| 6x6, 1 box, 7-14 moves | 98% | 0% |
| 7x7, 2 boxes, 6-14 moves | 100% | 0% |
| 8x8, 2 boxes, 15-30 moves | 86% | 0% |
| 8x8, 3 boxes, 12-40 moves | 73% | 0% |
| 9x9, 3 boxes, 25-60 moves | 16% | 0% |
| 10x10, 4 boxes, 20-80 moves | 36% | 0% |

Inkling 2 Mini already plays small boards; its failures on the largest are mostly answers
cut off at the token limit (mean 15k tokens). The base model rarely produces a well-formed
answer at all, which leaves the most room for RL and is the setting where Countdown showed
ART-RL's gain (a seed pool the model solves about 1% of the time).

## Running parts by hand

`run.sh` wraps three tools, which also run alone:

```bash
python -m examples.sokoban_tinker.boards --out DIR/eval_all.jsonl --per-band 32 --seed 1
examples/sokoban_tinker/run_pair.sh OUT POOL EVAL fixed,artrl,artrl-rule -- --model mini-free ...
python -m examples.sokoban_tinker.probe --model mini-free --boards EVAL --max-tokens 16384
```

`boards.py` writes a band set (`--bands`, `--exclude`); `run_pair.sh` lays out one root per
arm and starts the trainers and authors (`artrl-claude` uses Claude Code as the author,
`artrl-rule` the rule author); `probe.py` measures base rates. The trainer also takes
`--wide-eval-set FILE` to evaluate a second set at `--wide-eval-max-tokens` at the first and
last step, and records per-band truncation in every evaluation.

**Checkpoint storage.** The trainer saves no training state by default (`--save-every 0`). A
state of Inkling 2 Mini is 4.4 GB, and on the free storage plan a full organization store
makes Tinker close every training client that saves. `--save-every N` (for `--resume`) keeps
every state it saves, so use it sparingly and delete old states.
