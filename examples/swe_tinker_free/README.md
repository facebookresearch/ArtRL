# Free-Tier SWE Agentic RL with Tinker and Daytona

Runs online ArtRL group training on real repository software engineering tasks from [`ScaleAI/SWE-bench_Pro`](https://huggingface.co/datasets/ScaleAI/SWE-bench_Pro) with `mini-swe-agent`, Daytona sandboxes, and Thinking Machines' `$0` free-tier [`Inkling-2-Mini:free`](https://tinker-docs.thinkingmachines.ai/) policy (`thinkingmachines/Inkling-2-Mini:peft:65536:free`), while an asynchronous **Improver** runs on `evolve.rewrite_pipeline.RewritePipeline`.

## Requirements

- Python `3.12+` and `uv pip install -e ".[all]"` (or `".[swe,evolve]"`)
- `TINKER_API_KEY` exported for `$0` free-tier cloud sampling and LoRA updates (`Inkling-2-Mini:free`)
- [Daytona](https://www.daytona.io/) sandboxes via `DAYTONA_API_KEY` and `DAYTONA_API_URL`, or locally on your machine using our Daytona-compatible [`open-daytona`](https://github.com/andylizf/open-daytona) runner (`pip install open-daytona && open-daytona up`, no Docker or root needed on Linux; auto-detected by `run.sh`)
- Sign in to Claude Code for the default Improver, or run `codex login` and pass `--author codex` to `run.sh`. If the CLI fails, the launcher stops the trainer.

## Quick Start

Verify imports, offline sample loading, centered advantages, and DPPO datum construction without touching Tinker or Daytona:

```bash
art-rl test examples
python3 -m examples.swe_tinker_free.prepare exp/swe-smoke --train 4 --eval 2 --tasks-dir /path/to/SWE-bench_Pro-os/v2/tasks
python3 -m examples.swe_tinker_free.train --base exp/swe-smoke --dry-run
examples/swe_tinker_free/run.sh --dry-run
```

Run an end-to-end training and task-evolution loop:

```bash
# 1. Materialize train/held-out roots (sparse-clones scaleapi/SWE-bench_Pro-os@v2.0.0 if --tasks-dir is omitted)
python3 -m examples.swe_tinker_free.prepare exp/swe-artrl --train 48 --eval 16

# 2. Launch 4-step smoke run or full run (trainer + async author + summary report)
examples/swe_tinker_free/run.sh --smoke --base exp/swe-artrl
examples/swe_tinker_free/run.sh --base exp/swe-artrl --steps 20 --groups 4 --k 4
```

Paid Tinker models (for example `thinkingmachines/Inkling-2-Mini` — the paid 64K equivalent of `Inkling-2-Mini:free`, or `Qwen/Qwen3-8B`) are refused unless `--allow-paid` is passed explicitly:

```bash
python3 -m examples.swe_tinker_free.train --base exp/swe-artrl --model thinkingmachines/Inkling-2-Mini --allow-paid
```

## Baseline Probe on ScaleAI/SWE-bench_Pro

Before training, a 16-task baseline probe (`k=4`, 64 rollouts total across Go, JS, and Python with `effort=1.0`, `max_turns=80`, `time_budget=480s`, `Inkling-2-Mini:free`) established mixed-variance RL headroom at `$0` policy cost (`train.py` defaults to `--effort 0.0` with `Inkling2.bridge_to_next_turn` TITO prefix-packed trajectories, `--lr 5e-6`, `--grad-clip-norm 1.0`, `--min-train-groups 3`, buffered mixed groups, and skips `protonmail/webclients` and `gravitational/teleport` which crash at container init):

| Metric | Result |
| --- | --- |
| Overall solve rate | `22 / 64` (`34.4%`) |
| Non-empty patches generated | `34 / 64` |
| Group variance (`k=4`) | `6 / 16` mixed, `2 / 16` all-solved (`harder`), `8 / 16` all-failed (`easier`) |
| Go subset (`6` tasks) | `2 / 24` (`8.3%`) — `1` mixed (`future-architect/vuls` `2/4`) |
| JS subset (`5` tasks) | `5 / 20` (`25.0%`) — `2` mixed (`element-web` `2/4`, `protonmail/webclients` `3/4`) |
| Python subset (`5` tasks) | `15 / 20` (`75.0%`) — `3` mixed (`qutebrowser` `1/4`, `ansible` `3/4`, `openlibrary` `3/4`), `2` all-solved |

If you want a harder low-baseline subset for longer RL runs, pass `--lang go,js` to `prepare.py`. Alpine-based Go images run `apk add --no-cache grep` best-effort (`USER root ... || true`) in `data.sandbox_dockerfile` so sandbox images with restricted Alpine mirrors still build; tasks whose Alpine repos are unreachable may fail `grep -b` in Daytona (`gravitational/teleport` errored `4/4` during isolated mirror builds).

## 20-Step Inkling-2-Mini Comparison (`run3` vs `run4-norewrite`)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/swe_results-dark.svg">
    <img src="../../assets/swe_results.svg" alt="SWE-bench Pro 20-step held-out solve rate and training comparison, Fixed-task RL vs ART-RL" width="100%">
  </picture>
</p>

Matched 20-step runs on the same 48-train / 16-held-out split (`thinkingmachines/Inkling-2-Mini`, `--allow-paid`, `--effort 0.0`, TITO, `--lr 5e-6`, `--min-train-groups 3`, `k=4`, 1 seed each):

| Arm | Step 0 | Step 5 | Step 10 | Step 15 | Step 20 | Step 0 → 20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed-task RL (`run4-norewrite`) | 37.50% | 31.25% | 25.00% | 37.50% | 31.25% | -6.25 pp |
| ArtRL (`run3`, online Improver) | 34.38% | 43.75% | 43.75% | **50.00%** | **46.88%** | **+12.50 pp** |

- Across 20 training steps (`65` accepted / `35` rejected rewrites, `16/20` steps training on rewritten tasks), ArtRL raised average training batch solve rate (`0.567` vs `0.425`), reduced all-failed groups (`46` vs `70`), and finished step 20 ahead on `4` of `16` held-out tasks (`0` behind, `12` tied).
- Note on controls: `run4-norewrite` hit transient `TimeoutError` eval episodes (`3, 1, 4, 4, 5` vs `0` in `run3`); restricting step-20 held-out eval to the `13` error-free tasks leaves ArtRL ahead `46.2%` vs `38.5%` (`+7.7` pp). The 48/16 split holds out tasks across the same 8 repositories (`go`, `python`, `js`).

## Layout

| File | Role |
| --- | --- |
| `model.py` | `FREE_MODEL`, `--allow-paid` guard, `InklingChat` (`Inkling2` multi-turn rendering), `TinkerEpisodeAdapter` |
| `data.py` | `ScaleAI/SWE-bench_Pro` + `scaleapi/SWE-bench_Pro-os@v2.0.0` sparse loader and `sandbox_dockerfile` |
| `prepare.py` | Materializes `ArtRL` root (`data/mix/live.jsonl`) and held-out `evalsets/heldout.jsonl` |
| `grader.py` | Extracts `/app` git diff vs `base_commit` and runs `bash /tests/test.sh` in a fresh sandbox |
| `author.py` | Async `RewritePipeline` runner with `DaytonaSandbox` repo inspection, test evolution, and verifier validation |
| `train.py` | Multi-turn GRPO/DPPO training loop (`training_samples_from_traces` + `backbone.tinker.loss.dppo_tv`) |
| `report.py` | Summarizes `steps.jsonl`, `evals.jsonl`, and `evolution/ledger.jsonl` |
| `test_swe_example.py` | Offline CPU unit tests (`art-rl test examples`) |
