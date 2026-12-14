# Sokoban on Tinker: ART-RL vs Fixed-task RL without a GPU

ART-RL on Sokoban, trained with LoRA on [Tinker](https://thinkingmachines.ai/tinker/), so the
whole loop runs from a laptop with a `TINKER_API_KEY` (and, for the ART-RL arm, a logged-in
Codex or Claude Code CLI as the task author). The policy is Inkling 2 Mini Base or Inkling 2
Mini.

> **Status:** all runs final (two seeds per setting; the rule-author ablation has one).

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

## Commands

From the repository root, with the `math` extra installed (`uv pip install -e ".[math]"`: the
Tinker SDK and Inkling's chat format):

```bash
export TINKER_API_KEY=...
D=exp/sokoban
python -m examples.sokoban_tinker.boards --out $D/eval.jsonl --per-band 32 --seed 1
python -m examples.sokoban_tinker.boards --out $D/pool.jsonl --per-band 32 --seed 2 \
    --bands 6x6-1box-short,6x6-1box-long,7x7-2box,8x8-2box-long --exclude $D/eval.jsonl
PY=python examples/sokoban_tinker/run_pair.sh $D/base $D/pool.jsonl $D/eval.jsonl fixed,artrl -- \
    --model mini-base --steps 100 --groups 32 --k 8 --max-tokens 2048 --lr 5e-5 --eval-every 10
python -m examples.sokoban_tinker.report $D/base/fixed $D/base/artrl --paired
python -m examples.sokoban_tinker.probe --model mini-base --boards $D/eval.jsonl   # base rates
python -m pytest examples/sokoban_tinker                                         # offline tests
```

`run_pair.sh` lays out one root per arm from the pool, starts the trainers in the background,
and runs the Codex author (`AUTHOR_MODEL`, default `gpt-6.3-astra`) beside the ART-RL trainer;
`artrl-claude` and `artrl-rule` arms use Claude Code and the rule author.

**Checkpoint storage.** The trainer saves no training state by default (`--save-every 0`). A
state of Inkling 2 Mini is 4.4 GB, and on the free storage plan a full organization store
makes Tinker close every training client that saves. `--save-every N` (for `--resume`) keeps
every state it saves, so use it sparingly and delete old states.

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

## Results

Held-out solve rate is the mean over 4 samples per board at temperature 1, on boards that are
never in a training pool and that the author may not reproduce.

### Inkling 2 Mini: ART-RL learns the hardest boards twice as fast

Pool: 129 boards, 43 each of the three hardest bands (8x8 3 boxes, 9x9 3 boxes long, 10x10 4
boxes). Held out: the four hardest bands, 32 boards each. 60 steps, 32 groups x 8 samples,
8,192 tokens, lr 2e-5, LoRA rank 32, default thinking effort. Seed 0 (seed 1 below):

| step | Fixed | ART-RL | 9x9 Fixed | 9x9 ART-RL | 10x10 Fixed | 10x10 ART-RL |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 22.1 | 24.2 | 0.0 | 0.0 | 2.3 | 0.8 |
| 20 | 24.6 | 24.8 | 0.8 | 0.8 | 3.1 | 0.8 |
| 40 | 33.2 | 39.3 | 0.0 | 2.3 | 9.4 | 18.8 |
| 50 | 37.5 | 45.9 | 0.0 | 10.2 | 13.3 | 24.2 |
| 60 | **45.1** | **53.7** | 9.4 | **23.4** | 20.3 | **39.8** |

Seed 1 ends at **42.2 (Fixed) vs 55.3 (ART-RL)**; 9x9 7.8 vs 22.7, 10x10 21.1 vs 39.1.

Paired difference at step 60 (ART-RL minus Fixed, 95% bootstrap over boards):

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
difficulty as the policy improves. Both arms see the same number of samples and tokens.

### Inkling 2 Mini with thinking off: no difference

With thinking effort 0 and 4,096 tokens, on a pool of 8x8 2- and 3-box boards (which the policy
already solves about half the time), both arms rise from about 19% to about 60% in 60 steps.
Paired difference at step 60: -3.1 pp [-6.4, +0.2] (seed 0) and +3.0 pp [-0.9, +6.9] (seed 1).
The fixed pool already gives most groups a signal here (22-24 of 32 mixed by the end), so
there is little for the author to fix.

### Inkling 2 Mini Base: Fixed-task RL stalls, ART-RL learns the first bands

Pool: 128 boards from the four easiest bands, which the base model solves about 1% of the time.
100 steps, 2,048 tokens, lr 1e-4, two seeds. Held out: all seven bands (224 boards). The 6x6
1-box band (3-6 moves) is where the base model starts:

| step | Fixed s0 | Fixed s1 | ART-RL s0 | ART-RL s1 | rule author s0 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 4.7 | 0.8 | 1.6 | 3.1 | 3.1 |
| 30 | 3.9 | 5.5 | 5.5 | 11.7 | 1.6 |
| 50 | 6.2 | 7.8 | 22.7 | 35.9 | 20.3 |
| 70 | 7.0 | 11.7 | 38.3 | 45.3 | 35.2 |
| 100 | 21.1 | 10.9 | **68.0** | **72.7** | 41.4 |

Paired difference at step 100 (ART-RL minus Fixed, 95% bootstrap over boards):

| band | seed 0 | seed 1 | rule author, seed 0 |
| --- | ---: | ---: | ---: |
| 6x6, 1 box, 3-6 moves | **+46.9 [+34.4, +58.6]** | **+61.7 [+51.6, +71.9]** | +20.3 [+6.2, +35.2] |
| 6x6, 1 box, 7-14 moves | +6.2 [+2.3, +10.9] | +7.0 [+2.3, +12.5] | 0.0 |
| 7x7, 2 boxes | +8.6 [+2.3, +15.6] | +7.0 [+1.6, +13.3] | +7.8 [+2.3, +14.1] |
| all seven bands | **+8.8 [+6.0, +11.9]** | **+10.8 [+7.4, +14.2]** | +4.0 [+1.7, +6.6] |

(No arm solves a board in the four bands of 8x8 and larger yet.) Fixed-task RL sees a mixed
group about once per step (31 of 32 all-failed for the first 60 steps) and barely moves. The
author turns each failure into a short board in a real 6x6 room; the policy learns those (73%
training accuracy by step 90), the boards climb back up in difficulty as it does, and the skill
transfers to held-out boards it never saw, including the longer 1-box and the 2-box bands. The
rule author (random boards one difficulty step easier, no reading of the attempts) captures
part of the gain; reading the attempts roughly doubles it.

### Cost

Measured from token counts: a 60-step Inkling 2 Mini arm samples about 130-150 M tokens; a
100-step base arm about 30 M. Everything in this section came to well under the $5,000 budget
of the night it was run.
