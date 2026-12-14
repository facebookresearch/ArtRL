<h1 align="center">ArtRL: <ins>A</ins>daptively <ins>R</ins>ewriting <ins>T</ins>asks Online for Agentic <ins>RL</ins></h1>

<p align="center">
  <a href="https://yichuan-w.github.io/">Yichuan Wang</a><sup>1,2,*</sup>,
  <a href="https://zhifei.li/">Zhifei Li</a><sup>3,*</sup>,
  <a href="https://github.com/Fangzhou66">Fangzhou Zhao</a><sup>1,*</sup>,
  <a href="https://jiachengzhuml.github.io/">Jiacheng Zhu</a><sup>2</sup>,
  <a href="https://shuhuayu.github.io/">Shuhua Yu</a><sup>2</sup>,
  <a href="https://github.com/tianyu-l">Tianyu Liu</a><sup>2</sup>,
  <a href="https://github.com/dcci">Davide Italiano</a><sup>2</sup>,<br>
  <a href="https://www.cs.princeton.edu/~ravian/">Ravi Netravali</a><sup>3</sup>,
  <a href="https://tridao.me/">Tri Dao</a><sup>3</sup>,
  <a href="https://people.eecs.berkeley.edu/~alexdimakis/">Alex Dimakis</a><sup>1</sup>,
  <a href="https://people.eecs.berkeley.edu/~istoica/">Ion Stoica</a><sup>1</sup>,
  <a href="https://people.eecs.berkeley.edu/~matei/">Matei Zaharia</a><sup>1</sup>,
  <a href="https://people.eecs.berkeley.edu/~jegonzal/">Joseph E. Gonzalez</a><sup>1</sup>
</p>

<p align="center">
  <sup>1</sup>UC Berkeley &middot; <sup>2</sup>Meta Superintelligence Labs &middot; <sup>3</sup>Princeton University &middot; <sup>*</sup>Equal contribution
</p>

<p align="center">
  <b>Keep agentic RL climbing after fixed task pools saturate.</b><br>
  An asynchronous task-evolution SDK you can plug into any RL training loop in a few lines of Python.
</p>

<p align="center">
  <a href="https://artrl.ai/"><img src="https://img.shields.io/badge/homepage-artrl.ai-8b5cf6" alt="Homepage"></a>
  <a href="https://github.com/facebookresearch/ArtRL/actions/workflows/unit_test_cpu.yaml"><img src="https://github.com/facebookresearch/ArtRL/actions/workflows/unit_test_cpu.yaml/badge.svg" alt="CPU Tests"></a>
  <a href="docs/README.md"><img src="https://img.shields.io/badge/docs-hub-0ea5e9" alt="Docs"></a>
  <a href="#install"><img src="https://img.shields.io/badge/python-3.12%2B-3776ab" alt="Python 3.12+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-BSD--3--Clause-blue" alt="License"></a>
  <a href="https://yichuan-w.github.io/asset/data_rl_paper.pdf"><img src="https://img.shields.io/badge/paper-preprint%202026-b31b1b" alt="Preprint 2026"></a>
</p>

<p align="center">
  <a href="https://artrl.ai/">Homepage</a> &middot;
  <a href="#results">Results</a> &middot;
  <a href="#how-it-works">How It Works</a> &middot;
  <a href="#install">Install</a> &middot;
  <a href="#quick-start">Quick Start</a> &middot;
  <a href="https://yichuan-w.github.io/asset/data_rl_paper.pdf">Paper</a> &middot;
  <a href="#reproduce-our-paper">Reproduce Paper</a> &middot;
  <a href="docs/README.md">Docs</a> &middot;
  <a href="#citation">Citation</a>
</p>

---

**ArtRL** stands for **A**daptively **R**ewriting **T**asks Online for Agentic **RL**: instead of training on a fixed task pool, it keeps rewriting the tasks themselves while RL runs.

Fixed RL task pools plateau once easy tasks reach `all pass` and hard tasks stay `all fail`, since both yield zero advantage. **ArtRL** runs asynchronous coding agents alongside your trainer: whenever a group has zero variance, an agent reads the rollout traces, rewrites the task harder or easier, verifies it in a fresh sandbox, and hot-reloads it into training with **zero trainer wait**. On Terminal-Bench 2.1, ArtRL delivers **1.7x to 2.0x** the RL gain of fixed-task training and achieves state-of-the-art performance among models trained from the same base model, reaching **40.2%** on Qwen3.5-9B and scaling to **56.0%**&nbsp;on&nbsp;Qwen3.5-122B-A10B.

## Results

<p align="center">
  <img src="assets/results_curves.png" alt="Terminal-Bench 2.1 scaling curves across Qwen3.5 9B, 35B-A3B, and 122B-A10B over RL steps, and held-out transfer on SWE-bench Pro V2 and AutomationBench" width="100%">
</p>

- **Terminal-Bench 2.1 (RL alone, no SFT):** Delivers **1.7x to 2.0x** the RL gain of Fixed-task RL on avg@5 (**40.2%** vs. 31.0% on Qwen3.5-9B; **46.1%** vs. 39.6% on Qwen3.5-35B-A3B, beating 122B Base; **56.0%** vs. 50.8% on Qwen3.5-122B-A10B at step 200) and lifts pass@5 task coverage from 40.4% &rarr; **59.6%** (9B), 49.4% &rarr; **64.0%** (35B-A3B), and 61.8% &rarr; **73.0%** (122B-A10B).
- **Held-out domain &amp; harness transfer (Qwen3.5-9B):** Lifts SWE-bench Pro V2 to **57.2%** (vs. 54.1% Fixed / 40.3% Base), AutomationBench full pass to **21.7%** (vs. 16.2% / 10.6%), AIME 2025 to **93.9%** (vs. 88.3%), and HLE pass@3 to **25.2%** (vs. 20.9%), while beating Fixed-task RL by **+5 to +11** avg@5 across four unseen agent harnesses.
- **Verified &amp; hack-resistant:** **0 / 874** test leaks across audited revisions, and **0.0%** hack rate (`0 / 309`) on Impossible-LiveCodeBench (Terminus-2 conflicting split), with less than half the attempted-hack rate of Fixed-task RL (4.2% vs. 10.7%).
- **Zero trainer wait:** Median RL step time stays flat (**416.5 s** vs. 419.6 s Fixed-task RL, **5.1x** faster than synchronous rewriting), with **99%** of rewrites landing before the task returns.

## How It Works

<p align="center">
  <img src="assets/overview.png" alt="ArtRL training pipeline: RL trainer emitting all-pass/all-fail signals to asynchronous coding agents with two-level memory, decoupled verification, and sandboxed safeguards" width="100%">
</p>

- **Trace-guided rewriting:** Reads the live policy's execution traces to make mastered tasks harder (real domain constraints, edge cases) and unreachable tasks solvable (targeted scaffolding).
- **Two-level task memory:** Combines each task's own revision history with peer tasks' current outcomes to keep revisions calibrated to the live policy.
- **Decoupled verification:** A separate verifier session authors grading tests without seeing the reference solution; every revision must pass reference, untouched-workspace, and mock-attempt probes in fresh sandboxes.
- **Zero trainer wait:** `evolve/` runs asynchronously on CPU and atomically publishes versioned mixes (`data/mix/live.jsonl`) without ever pausing rollouts or gradient steps.

## Install

Requires Python `3.12+` and [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/facebookresearch/ArtRL.git && cd ArtRL
uv pip install -e ".[evolve]"
```

Optional extras: `".[dev]"` (local tests &amp; lint), `".[math]"` ($0 free-tier Tinker examples: Sokoban, math), `".[tinker]"` (cloud LoRA RL on Tinker). For the full Linux/CUDA 13.0 TorchTitan GPU stack, run `uv sync --project tmax/runbook`.

## Quick Start

### 1. Plug ART-RL into any RL loop (5 lines)

ArtRL is a hook for any RL engine (**TorchTitan, Tinker, veRL, TRL, OpenRLHF, or your own loop**); our main demo is an async RL stack we built from scratch on TorchTitan. Trainer and evolver share only files under one root:

```python
from art_rl import ArtRL

pool = ArtRL.open("./exp-my-rl", seed_tasks="./tasks.jsonl", run="grpo-run-1")

for step in range(num_steps):
    batch = pool.sample(32)                              # auto hot-reloads evolved tasks
    rewards, traces = run_your_rl_step(batch)            # your existing RL trainer
    for task, r, t in zip(batch, rewards, traces):
        pool.report(task, rewards=r, traces=t)           # emits harder/easier signals on 0-variance groups
```

Start the asynchronous rewriter beside your trainer in a second terminal:

```bash
art-rl evolve --root ./exp-my-rl                         # add `--once --dry --limit 1` for an offline dry-run
```

Verify your local install offline (~2s, no GPU or API keys):

```bash
uv pip install -e ".[dev]" && art-rl info && art-rl test smoke
```

### 2. Try ART-RL for $0 on Tinker's free tier: Sokoban

ART-RL works with a plain [Tinker](https://thinkingmachines.ai/tinker/) LoRA RL loop. With only a
`TINKER_API_KEY` (and a logged-in Codex CLI as the task author), train Inkling 2 Mini on Sokoban
for **$0** on Tinker's free tier (`thinkingmachines/Inkling-2-Mini:peft:65536:free`), with
Fixed-task RL and ART-RL side by side on the same boards. ART-RL **doubles the solve rate on the
hardest held-out boards** (10x10, 4 boxes: 20.7% → **39.5%**), and takes Inkling 2 Mini Base from
2% to **73%** on its first band where Fixed-task RL reaches 16%:

<p align="center">
  <img src="assets/sokoban_results.png" alt="Sokoban held-out solve rate over training steps, Fixed-task RL vs ART-RL, for Inkling 2 Mini and Inkling 2 Mini Base" width="100%">
</p>

```bash
uv pip install -e ".[math]"
export TINKER_API_KEY=...
bash examples/sokoban_tinker/run.sh --smoke   # 4 steps of both arms: checks the loop end to end
bash examples/sokoban_tinker/run.sh           # the full Inkling 2 Mini comparison (60 steps)
python -m examples.sokoban_tinker.report exp/sokoban-mini/fixed exp/sokoban-mini/artrl --paired
```

To play with a base model, `run.sh --base` runs the same comparison on Inkling 2 Mini Base
(billed: the base model has no free tier). Setup, per-seed results and paired tests are in the
[Sokoban README](examples/sokoban_tinker/README.md). A free-tier example on math problems is in
[`examples/math_tinker_free/`](examples/math_tinker_free/README.md), and terminal-agent Tinker
LoRA RL with Hugging Face export in [`backbone/tinker/README.md`](backbone/tinker/README.md).

### 3. See ART-RL work in 20 minutes: the Countdown demo

One command trains Qwen3-0.6B twice on the same random Countdown tasks for 80 steps: once on
the fixed pool, and once with Codex rewriting the tasks online. With the same model, data and
compute, ART-RL **nearly doubles five-number accuracy and more than doubles six-number
accuracy** over Fixed-task RL, and Fixed-task RL with 8x more tasks still falls short.
Pass@1 on held-out problems, step 0 → step 80:

| Held-out set | Fixed-task RL | ART-RL |
| --- | ---: | ---: |
| 4 numbers | 8.0% → 41.4% | 8.0% → **62.1%** (+20.7 pp) |
| 5 numbers | 1.2% → 14.3% | 1.2% → **27.5%** (1.9x) |
| 6 numbers | 0.0% → 7.2% | 0.0% → **16.4%** (2.3x) |

No curriculum is coded in: reading the student's rollouts, the author cuts out-of-reach
five-number tasks down to three numbers, then adds one number at a time as each version is
mastered, until the student trains on six-number tasks it was never given.

```bash
CD_MODEL=/path/to/Qwen3-0.6B RL_GPUS=0,0 ART_GPUS=1,1 \
  backbone/torchtitan/rl/examples/countdown/demo.sh "$HOME/experiments/countdown-demo"
```

Setup, per-seed results and the full curriculum are in the
[Countdown README](backbone/torchtitan/rl/examples/countdown/README.md).

## Reproduce Our Paper

Paper: [ART-RL: Adaptively Rewriting Tasks Online for Agentic RL](https://yichuan-w.github.io/asset/data_rl_paper.pdf)

1. **Configure API keys** (Daytona for isolated task sandboxes + Claude for the task-rewriting agent):
   ```bash
   export DAYTONA_API_KEY=dtn_...
   export ANTHROPIC_API_KEY=sk-ant-...
   mkdir -p ~/.config/daytona && printf 'DAYTONA_API_KEY=%s\n' "$DAYTONA_API_KEY" > ~/.config/daytona/env
   ```
2. **Evaluate on Terminal-Bench 2.1** (89 tasks, `k=5`, Terminus-2 + Daytona):
   ```bash
   art-rl prepare-tb2 --out /abs/tb2_1_eval.jsonl
   TRL_VENV=$PWD/tmax/runbook/.venv art-rl eval --out /abs/evals/step-100 --data /abs/tb2_1_eval.jsonl --model /abs/Qwen3.5-9B
   ```
3. **Train with task evolution on** (install the CUDA 13.0 env via `uv sync --project tmax/runbook`). The default [seed configuration](evolve/PREPROCESSING.md) uses a pinned Hugging Face snapshot. You can also supply your own `--seed-config FILE` or reuse a verified mix with `--prepared-dir DIR`.
   ```bash
   bash tmax/runbook/repro_9b.sh --root /abs/exp/qwen35-9b --venv /abs/venv \
       --model /abs/Qwen3.5-9B --ckpt-root /abs/local-ckpt --dry-run   # then drop --dry-run
   ```
   Evolution is on by default: each launch writes its run under the experiment root, where the evolve loop reads the trainer's signals, and the multi-node launcher refuses to start without a root (`ART_RL_FIXED_TASKS=1` is the explicit fixed-task baseline). Active rewrites work on node-local disk (`EVOLVE_WORK_ROOT`, default `~/.cache/art-rl/evolve_work/...`); if the experiment root is on network or FUSE storage, keep this on a local disk.
   - **Qwen3.5-9B &amp; multi-node Slurm/TCP launch:** [`tmax/runbook/REPRO_9B.md`](tmax/runbook/REPRO_9B.md) ([`repro_9b.sh`](tmax/runbook/repro_9b.sh), [`recipes/qwen35_9b.env`](tmax/runbook/recipes/qwen35_9b.env))
   - **Qwen3.5-35B-A3B &amp; Qwen3.5-122B-A10B MoE recipes:** [`tmax/runbook/REPRO_MOE.md`](tmax/runbook/REPRO_MOE.md) ([`recipes/qwen35_35b_a3b.env`](tmax/runbook/recipes/qwen35_35b_a3b.env), [`recipes/qwen35_122b_a10b.env`](tmax/runbook/recipes/qwen35_122b_a10b.env))
   - **Standalone walkthrough &amp; full docs index:** [`tmax/EVOLVE_QUICKSTART.md`](tmax/EVOLVE_QUICKSTART.md) &middot; [`docs/README.md`](docs/README.md)

<a id="layout"></a>

<details>
<summary><strong>CLI Reference, Repository Layout &amp; Full CPU Test Suites</strong></summary>

<br>

| Command | Action |
| --- | --- |
| `art-rl info` | Show versions, paths, installed extras, and API key status |
| `art-rl test [smoke\|rl\|evolve\|tmax\|examples\|core\|all]` | Run CPU pytest suites (`smoke` works under bare `.[dev]`) |
| `art-rl evolve --root <dir> [args...]` | Run the asynchronous task-evolution loop (`evolve/run_loop.py`) |
| `art-rl tinker <check\|smoke\|train\|billing>` | Pre-flight, `alphabet_sort` smoke, LoRA training, and billing on Tinker |
| `art-rl prepare-tb2 [args...]` | Build the 89-task Terminal-Bench 2.1 evaluation JSONL |
| `art-rl eval [args...]` | Run Terminal-Bench 2.1 evaluation (`tmax/runbook/eval.sh`) |
| `art-rl train [args...]` | Launch full TorchTitan RL training (`backbone.torchtitan.rl.train`) |

| Path | Description |
| --- | --- |
| `art_rl/` | Python SDK (`ArtRL` in `sdk.py`) and `art-rl` CLI (`cli.py`) |
| [`examples/sokoban_tinker/`](examples/sokoban_tinker/README.md) | $0 free-tier Tinker Sokoban example: Fixed-task RL vs ART-RL in one line (`run.sh`; `--base` for the base model) |
| [`examples/math_tinker_free/`](examples/math_tinker_free/README.md) | $0 free-tier Tinker math ART-RL example (`run.sh` and `run_comparison.sh`) |
| [`evolve/`](evolve/README.md) | Asynchronous task-rewriting loop (`run_loop.py`), verification/audit checks, and task-package utilities |
| [`tmax/`](tmax/README.md) | Task environment, grading, on-disk contract (`LAYOUT.md`), dataset builders, and GPU launchers (`tmax/runbook/`) |
| [`harness/`](harness/README.md) | Sandboxes (Daytona, Harbor compose), agent loops (Terminus-2, mini-SWE-agent, OpenHands, Claude Code), and `harness.generation` |
| [`backbone/torchtitan/`](backbone/README.md) | TorchTitan RL engine (`rl/`), trainer-side task glue (`tmax/`), and vendored TorchTitan core (`core/`) |
| [`backbone/tinker/`](backbone/tinker/README.md) | Cloud LoRA RL backbone on Tinker (`smoke_alphabet_sort.py`, `train.py`, `billing.py`, `export_hf.py`) |
| [`docs/`](docs/README.md) | Documentation hub (`README.md`) and cross-package interface contracts (`INTERFACES.md`) |
| `tests/rl/` | Unit and contract tests for SDK, CLI, RL engine, harness, and package layering |

Full CPU suites (matching [`.github/workflows/unit_test_cpu.yaml`](.github/workflows/unit_test_cpu.yaml)): `art-rl test all` (or individually: `rl`, `evolve`, `tmax`, `examples`, `core`). Coding-agent maps: [`CLAUDE.md`](CLAUDE.md), [`llms.txt`](llms.txt).

</details>

## Citation

**[ART-RL: Adaptively Rewriting Tasks Online for Agentic RL](https://yichuan-w.github.io/asset/data_rl_paper.pdf)**
<sub>Yichuan Wang<sup>1,2,*</sup>, Zhifei Li<sup>3,*</sup>, Fangzhou Zhao<sup>1,*</sup>, Jiacheng Zhu<sup>2</sup>, Shuhua Yu<sup>2</sup>, Tianyu Liu<sup>2</sup>, Davide Italiano<sup>2</sup>, Ravi Netravali<sup>3</sup>, Tri Dao<sup>3</sup>, Alex Dimakis<sup>1</sup>, Ion Stoica<sup>1</sup>, Matei Zaharia<sup>1</sup>, Joseph E. Gonzalez<sup>1</sup> &nbsp;&middot;&nbsp; <sup>1</sup>UC Berkeley &middot; <sup>2</sup>Meta Superintelligence Labs &middot; <sup>3</sup>Princeton University</sub>

```bibtex
@misc{wang2026artrl,
  title={ART-RL: Adaptively Rewriting Tasks Online for Agentic RL},
  author={Yichuan Wang and Zhifei Li and Fangzhou Zhao and Jiacheng Zhu and Shuhua Yu and Tianyu Liu and Davide Italiano and Ravi Netravali and Tri Dao and Alex Dimakis and Ion Stoica and Matei Zaharia and Joseph E. Gonzalez},
  year={2026},
  note={Preprint},
  url={https://yichuan-w.github.io/asset/data_rl_paper.pdf}
}
```

## Contributing, Acknowledgements &amp; License

See [`CONTRIBUTING.md`](CONTRIBUTING.md), [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md), and [`SECURITY.md`](SECURITY.md). We thank Charlie Ruan, Rulin Shao, Qiuyang Mang, Dacheng Li, Shiyi Cao, Zhongzhi Li, and Yihang Yao for helpful discussions and feedback. Built on [TorchTitan](https://github.com/pytorch/torchtitan), [vLLM](https://github.com/vllm-project/vllm), and [Harbor](https://www.harborframework.com). Licensed under BSD 3-Clause ([`LICENSE`](LICENSE)).
