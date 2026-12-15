<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/artrl-logo-dark.svg">
    <img src="assets/artrl-logo.svg" alt="ArtRL" width="250">
  </picture>
</p>

<h3 align="center">Adaptively Rewriting Tasks Online for Agentic RL</h3>

<p align="center"><em>Evolve tasks online. Watch your RL climb.</em></p>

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
  <a href="https://artrl.ai/"><b>&#127760; ArtRL.ai</b></a> &nbsp;&middot;&nbsp;
  <a href="https://arxiv.org/pdf/2612.21970"><b>arXiv</b></a> &nbsp;&middot;&nbsp;
  <a href="#results">Results</a> &nbsp;&middot;&nbsp;
  <a href="#how-it-works">How It Works</a> &nbsp;&middot;&nbsp;
  <a href="#install">Install</a> &nbsp;&middot;&nbsp;
  <a href="#quick-start">Quick Start</a> &nbsp;&middot;&nbsp;
  <a href="#integrations">Integrations</a> &nbsp;&middot;&nbsp;
  <a href="#reproduce-our-paper">Reproduce</a> &nbsp;&middot;&nbsp;
  <a href="#citation">Citation</a>
</p>

---

When RL tasks get too easy or stay impossible, fixed training stalls. ArtRL runs coding agents beside your trainer to rewrite those tasks harder or easier, verify them in sandboxes, and hot-reload them without pausing training.

## Results

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/results_curves-dark.svg">
    <img src="assets/results_curves.svg" alt="Terminal-Bench 2.1 scaling curves across Qwen3.5 9B, 35B-A3B, and 122B-A10B over RL steps, and held-out transfer on SWE-bench Pro V2 and AutomationBench" width="100%">
  </picture>
</p>

While Fixed RL plateaus once seed tasks saturate, ArtRL keeps climbing across every model scale and transfers out of domain:

- **Smaller models beat larger tiers:** On Terminal-Bench 2.1, 9B (`40.2%`) passes 35B Fixed RL (`39.6%`) and beats 15K-task Tmax-9B (`26.5%`) using just 1,235 seeds.
- **Raises the ceiling, not just pass@1:** Online rewrites keep expanding pass@5 and pass@32 so the agent solves harder tasks.
- **Transfers cleanly with zero overhead:** Gains carry to unseen domains (`93.9%` AIME 2025) and harnesses (`+5` to `+11` pts), cut attempted reward hacks in half (`0%` success), and add no step-time overhead.

## How It Works

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/overview-dark.svg">
    <img src="assets/overview.svg" alt="ArtRL training pipeline: RL trainer emitting all-pass/all-fail signals to asynchronous coding agents with two-level memory, decoupled verification, and sandboxed safeguards" width="100%">
  </picture>
</p>

While Fixed RL wastes all-pass and all-fail rollouts, ArtRL turns them back into live training signal via three core techniques:

- **Trace-guided rewrites:** Reads failing rollouts to add hints, or passing rollouts to add harder constraints.
- **Blinded verification &amp; memory:** Uses revision history to tune difficulty, while a separate agent writes tests without seeing the reference solution.
- **Async background loop:** Runs on CPU beside any trainer and swaps updated tasks in with zero training wait.

## Install

Requires Python `3.12+` and [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/facebookresearch/ArtRL.git && cd ArtRL
uv pip install -e ".[all]" && art-rl test smoke
```

For Linux GPU weight sync with TorchTitan, also install [TorchStore](https://github.com/meta-pytorch/torchstore) (`uv pip install --no-deps "git+https://github.com/meta-pytorch/torchstore.git@5a4d5d3f4d653f2ed7cc913a66e49f822dfd6c1d"`), or run `uv sync --project tmax/runbook` for the pinned paper environment.

## Quick Start

### 1. Any RL Loop (4 Lines)

Works with **TorchTitan, SkyRL, Tinker, veRL, TRL, OpenRLHF**, or any custom trainer loop:

```python
from art_rl import ArtRL
pool = ArtRL.open("./exp", seed_tasks="examples/quickstart_rewrite/tasks.jsonl")
for task in pool.sample(1):  # hot-reloads evolved tasks (or `pool.sync(batch)`)
    pool.report(task, rewards=[1.0, 1.0], traces=["attempt 1...", "attempt 2..."])
```

Run the async **Improver** in a second terminal, or replay a recorded transition offline with `python -m examples.quickstart_rewrite.demo`:

```bash
art-rl evolve --root ./exp   # add `--once --dry --limit 1` for an offline dry-run
```

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/sdk_terminals-dark.svg">
    <img src="assets/sdk_terminals.svg" alt="Two-terminal ArtRL loop: RL trainer emits 0/k and k/k signals into ./exp while the async Improver (`art-rl evolve`) rewrites, verifies, and hot-swaps updated tasks back with zero trainer pause" width="100%">
  </picture>
</p>

### 2. Runnable Examples

#### 📦 &nbsp;Sokoban (Free: Tinker, No Sandbox)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/task_sokoban-dark.svg">
    <img src="assets/task_sokoban.svg" alt="Sokoban task diagram: 6x6 grid board solved by directional moves and verified by exact replay" width="100%">
  </picture>
</p>

Trains `Inkling-2-Mini:free` on Tinker without containers, doubling accuracy on hardest 10x10 4-box boards from **20.7%** to **39.5%** ([guide](examples/sokoban_tinker/README.md)):

```bash
export TINKER_API_KEY=...
bash examples/sokoban_tinker/run.sh --smoke   # drop --smoke for 60 steps
```

<details>
<summary>60-step &amp; 100-step learning curves (39.5% vs. 20.7% Fixed)</summary>

<br>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/sokoban_results-dark.svg">
    <img src="assets/sokoban_results.svg" alt="Sokoban held-out solve rate over training steps, Fixed-task RL vs ART-RL" width="100%">
  </picture>
</p>

</details>

---

#### 🧮 &nbsp;Countdown (TorchTitan GPU, 20 min)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/task_countdown-dark.svg">
    <img src="assets/task_countdown.svg" alt="Countdown task diagram: target and five numbers solved by exact arithmetic expression" width="100%">
  </picture>
</p>

Trains Qwen3-0.6B online with TorchTitan, reaching **16.4%** vs. **7.2%** (**2.3x**) on unseen 6-number puzzles ([guide](backbone/torchtitan/rl/examples/countdown/README.md)):

```bash
CD_MODEL=/path/to/Qwen3-0.6B RL_GPUS=0,0 ART_GPUS=1,1 \
  backbone/torchtitan/rl/examples/countdown/demo.sh "$HOME/experiments/countdown-demo"
```

---

#### 💻 &nbsp;SWE-bench Pro (Free: Tinker + Daytona)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/task_swe-dark.svg">
    <img src="assets/task_swe.svg" alt="SWE-bench Pro task diagram: GitHub issue and codebase solved by a Daytona sandbox agent and verified by hidden repo tests" width="100%">
  </picture>
</p>

Uses **Tinker's `$0` free tier** (`Inkling-2-Mini:free`) for RL and [Daytona](https://www.daytona.io/) sandboxes (hosted Daytona, or locally on your own machine via our Daytona-compatible [`open-daytona`](https://github.com/andylizf/open-daytona) server), lifting held-out solve rate from **34.38%** to **46.88%** while Fixed drops to **31.25%** (-6.25 pp) at step 20 ([guide](examples/swe_tinker_free/README.md)):

```bash
pip install open-daytona && open-daytona up   # or export DAYTONA_API_KEY / DAYTONA_API_URL
export TINKER_API_KEY=...
python3 -m examples.swe_tinker_free.prepare roots exp/swe-artrl --train 48 --eval 16
examples/swe_tinker_free/run.sh --base exp/swe-artrl --steps 20 --groups 4 --k 4
```

<details>
<summary>20-step training curves (46.88% vs. 31.25% Fixed)</summary>

<br>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/swe_results-dark.svg">
    <img src="assets/swe_results.svg" alt="SWE-bench Pro 20-step held-out solve rate and training comparison, Fixed-task RL vs ART-RL" width="100%">
  </picture>
</p>

</details>

<a id="layout"></a>

<details>
<summary><strong>More Examples, CLI Reference &amp; Project Structure</strong></summary>

<br>

**More Examples**

| Example | Backend | Summary | Guide |
| --- | --- | --- | --- |
| **Math (Tinker)** | Tinker (`$0`), no sandbox | Online arithmetic curriculum comparison | [`examples/math_tinker_free/`](examples/math_tinker_free/README.md) |
| **DAPO-Math** | TorchTitan GPU | GPU math RL loop wired to `ArtRL` | [`backbone/torchtitan/rl/examples/dapo_math/`](backbone/torchtitan/rl/examples/dapo_math/README.md) |
| **Offline Replay** | CPU (`< 1 s`, no keys) | Replays real Terminal-Bench `r2 -> r3` step | [`examples/quickstart_rewrite/`](examples/quickstart_rewrite/README.md) |

**CLI Reference**

| Command | Action |
| --- | --- |
| `art-rl info` | Show versions, paths, installed extras, and API key status |
| `art-rl test [smoke\|rl\|evolve\|tmax\|examples\|core\|all]` | Run CPU pytest suites (`smoke` works under bare `.[dev]`) |
| `art-rl evolve --root <dir> [args...]` | Run the asynchronous Improver loop (`evolve/run_loop.py`) |
| `art-rl tinker <check\|smoke\|train\|billing>` | Pre-flight, `alphabet_sort` smoke, LoRA training, and billing on Tinker |
| `art-rl prepare-tb2 [args...]` | Build the 89-task Terminal-Bench 2.1 evaluation JSONL |
| `art-rl eval [args...]` | Run Terminal-Bench 2.1 evaluation (`tmax/runbook/eval.sh`) |
| `art-rl train [args...]` | Launch full TorchTitan RL training (`backbone.torchtitan.rl.train`) |

**Repository Layout**

| Path | Description |
| --- | --- |
| `art_rl/` | Python SDK (`ArtRL` in `sdk.py`) and `art-rl` CLI (`cli.py`) |
| [`evolve/`](evolve/README.md) | Lightweight `rewrite_pipeline.py` (default) and paper `--reproduce` loop (`reproduce_loop.py`) |
| [`tmax/`](tmax/README.md) | Task environment, grading, on-disk contract (`LAYOUT.md`), and GPU launchers (`tmax/runbook/`) |
| [`harness/`](harness/README.md) | Sandboxes (Daytona, Harbor compose), agent loops, and `harness.generation` |
| [`backbone/torchtitan/`](backbone/README.md) | TorchTitan RL engine (`rl/`), `tmax/` glue, examples, and vendored core (`core/`) |
| [`backbone/tinker/`](backbone/tinker/README.md) | Cloud LoRA RL backbone on Tinker (`smoke_alphabet_sort.py`, `train.py`, `billing.py`, `export_hf.py`) |
| [`docs/`](docs/README.md) | Documentation hub (`README.md`) and cross-package contracts (`INTERFACES.md`) |
| `tests/rl/` | Unit and contract tests (`art-rl test all` matches [`.github/workflows/unit_test_cpu.yaml`](.github/workflows/unit_test_cpu.yaml)) |

Coding-agent maps: [`CLAUDE.md`](CLAUDE.md), [`llms.txt`](llms.txt).

</details>

## Integrations

ArtRL integrates with major RL training backbones, rollout engines, and sandbox runtimes via native backbones and the 4-line [`ArtRL`](art_rl/sdk.py) SDK:

<p align="center">
  <a href="https://github.com/pytorch/torchtitan"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/logos/torchtitan-dark.svg"><img src="assets/logos/torchtitan.svg" alt="TorchTitan GPU Backbone" width="152" height="44"></picture></a>&nbsp;
  <a href="https://thinkingmachines.ai/tinker/"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/logos/tinker-dark.svg"><img src="assets/logos/tinker.svg" alt="Tinker Cloud LoRA" width="152" height="44"></picture></a>&nbsp;
  <a href="https://github.com/vllm-project/vllm"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/logos/vllm-dark.svg"><img src="assets/logos/vllm.svg" alt="vLLM Fast Rollouts" width="152" height="44"></picture></a>&nbsp;
  <a href="https://www.daytona.io/"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/logos/daytona-dark.svg"><img src="assets/logos/daytona.svg" alt="Daytona Sandboxes" width="152" height="44"></picture></a>&nbsp;
  <a href="https://github.com/andylizf/open-daytona"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/logos/open-daytona-dark.svg"><img src="assets/logos/open-daytona.svg" alt="open-daytona Local Runner" width="152" height="44"></picture></a>
  <br>
  <a href="https://www.harborframework.com/"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/logos/harbor-dark.svg"><img src="assets/logos/harbor.svg" alt="Harbor Task Format" width="152" height="44"></picture></a>&nbsp;
  <a href="https://github.com/skyrl-project/SkyRL"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/logos/skyrl-dark.svg"><img src="assets/logos/skyrl.svg" alt="SkyRL 4-Line SDK" width="152" height="44"></picture></a>&nbsp;
  <a href="https://github.com/verl-project/verl"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/logos/verl-dark.svg"><img src="assets/logos/verl.svg" alt="veRL 4-Line SDK" width="152" height="44"></picture></a>&nbsp;
  <a href="https://github.com/huggingface/trl"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/logos/trl-dark.svg"><img src="assets/logos/trl.svg" alt="TRL 4-Line SDK" width="152" height="44"></picture></a>&nbsp;
  <a href="https://github.com/OpenRLHF/OpenRLHF"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/logos/openrlhf-dark.svg"><img src="assets/logos/openrlhf.svg" alt="OpenRLHF 4-Line SDK" width="152" height="44"></picture></a>
</p>

- **Built-in training &amp; execution:** Ships full training and rollout integration with [**TorchTitan**](https://github.com/pytorch/torchtitan), [**vLLM**](https://github.com/vllm-project/vllm), [**Tinker**](https://thinkingmachines.ai/tinker/), [**Daytona**](https://www.daytona.io/) (with our Daytona-compatible local runner [**open-daytona**](https://github.com/andylizf/open-daytona)), and [**Harbor**](https://www.harborframework.com/).
- **Drop-in SDK compatibility:** Connects to [**SkyRL**](https://github.com/skyrl-project/SkyRL), [**veRL**](https://github.com/verl-project/verl), [**TRL**](https://github.com/huggingface/trl), [**OpenRLHF**](https://github.com/OpenRLHF/OpenRLHF), or any custom trainer loop via `sample()`, `report()`, and `sync()`.

## Reproduce Our Paper

### 1. Credentials

Configure sandbox access ([Daytona](https://www.daytona.io/) keys or the Daytona-compatible local [`open-daytona`](https://github.com/andylizf/open-daytona) runner) and `ANTHROPIC_API_KEY` for Claude/Codex rewriting:

```bash
export DAYTONA_API_KEY=dtn_...
export ANTHROPIC_API_KEY=sk-ant-...
mkdir -p ~/.config/daytona
printf 'DAYTONA_API_KEY=%s\n' "$DAYTONA_API_KEY" > ~/.config/daytona/env
```

### 2. Evaluate &amp; Train

Install GPU dependencies (`tmax/runbook`) and run Terminal-Bench 2.1 evaluation or training:

```bash
# Install GPU dependencies and build the 89-task TB-2.1 eval split
uv sync --project tmax/runbook
art-rl prepare-tb2 --out "$HOME/tb2_1_eval.jsonl"

# Dry-run the Qwen3.5-9B paper recipe (drop --dry-run to launch)
MODEL="/path/to/Qwen3.5-9B" bash tmax/runbook/repro_9b.sh \
  --root "$HOME/exp/qwen35-9b" --venv "$HOME/venv" \
  --model "$MODEL" --ckpt-root "$HOME/ckpt" --dry-run
```

For multi-node **9B**, MoE (**35B-A3B**, **122B-A10B**), and seed guides, see the [documentation hub](docs/README.md) ([`REPRO_9B.md`](tmax/runbook/REPRO_9B.md), [`REPRO_MOE.md`](tmax/runbook/REPRO_MOE.md), [`EVOLVE_QUICKSTART.md`](tmax/EVOLVE_QUICKSTART.md)).

If you reproduce our results or hit any trouble, reach out to [Yichuan Wang](https://yichuan-w.github.io/) and [Zhifei Li](https://zhifei.li/), or [open an issue](https://github.com/facebookresearch/ArtRL/issues).

## Contributing, Acknowledgements &amp; License

See [`CONTRIBUTING.md`](CONTRIBUTING.md), [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md), and [`SECURITY.md`](SECURITY.md). We thank Charlie Ruan, Rulin Shao, Qiuyang Mang, Dacheng Li, Shiyi Cao, Zhongzhi Li, Yihang Yao, Wenhao Chai, and Bo Peng for helpful discussions and feedback. Built on [TorchTitan](https://github.com/pytorch/torchtitan), [vLLM](https://github.com/vllm-project/vllm), [Daytona](https://www.daytona.io/), and [Harbor](https://www.harborframework.com). Licensed under BSD 3-Clause ([`LICENSE`](LICENSE)).

## Citation

If you find ArtRL useful in your research, please cite [our paper](https://arxiv.org/pdf/2612.21970):

```bibtex
@misc{wang2026artrl,
  title={ArtRL: Adaptively Rewriting Tasks Online for Agentic RL},
  author={Yichuan Wang and Zhifei Li and Fangzhou Zhao and Jiacheng Zhu and Shuhua Yu and Tianyu Liu and Davide Italiano and Ravi Netravali and Tri Dao and Alex Dimakis and Ion Stoica and Matei Zaharia and Joseph E. Gonzalez},
  year={2026},
  eprint={2612.21970},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  url={https://arxiv.org/pdf/2612.21970}
}
```
