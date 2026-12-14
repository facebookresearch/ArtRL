# Sokoban on Tinker: ART-RL vs Fixed-task RL without a GPU

ART-RL on Sokoban, trained with LoRA on [Tinker](https://thinkingmachines.ai/tinker/), so the
whole loop runs from a laptop with a `TINKER_API_KEY` (and, for the ART-RL arm, a logged-in
Codex or Claude Code CLI as the task author). The policy is Inkling 2 Mini Base or Inkling 2
Mini.

> **Status: work in progress.** The results section is filled in as the runs finish.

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
- **Verification** is exact: a rewrite must parse, be at most 10 x 10 with at most 4 boxes,
  be solvable, differ from every held-out board, and move in the asked direction of
  `(boxes, optimal moves)`.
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

(pending)
