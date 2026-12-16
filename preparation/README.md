# Prepare local tasks

This pipeline turns raw Harbor packages into a private, verified seed mix.
The verifier first runs on three fresh, untouched workspaces. If any
passes, the task is excluded before any model call. Your model then audits
task quality and solves approved tasks in instrumented containers. Each
recorded solution must then pass three consecutive fresh-container replays.
Finally, the pipeline removes instructions that overlap evaluation data.
The original training subset and reference answers are not distributed.

## Run from the repository root

Use Python 3.12+ and a dedicated Linux worker with a local Docker daemon,
cgroup v2 and a writable image cache. The worker must be able to read the
containers' cgroup counters under `/sys/fs/cgroup`. Do not put credentials,
sensitive files or other workloads on the build worker. Review the input
source before building untrusted Dockerfiles. Image builds can access the
network and download dependencies.

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e '.[prep]'
```

Set `PREP_API_BASE`, `PREP_MODEL` and `PREP_API_KEY` in your shell or secret
manager. Supply your own API base including its version path. The client
appends `/chat/completions` and sends a bearer token. The client reads
`choices[0].message.content` as JSON for the audit and raw XML for the solver.
Use HTTPS or a loopback HTTP server. Use an endpoint authorized to process
the task files, including the grading tests. The solver sees only the task
instruction, its terminal state and its interaction history.
No API credentials are passed to task containers or written to snapshots.

```bash
# Inspect a small batch and its per-task decisions before scaling up.
python -m preparation --limit 10 --allow-partial
cat data/calibforge/work/*/report.jsonl

# Removing the limit considers the full index and reuses completed decisions.
python -m preparation --allow-partial

# Build from the latest successful snapshot in a clean, committed checkout.
python evolve/preprocessing.py build --config evolve/seeds.json --out data/prepared
```

Each candidate can incur model, build and storage costs. Omit `--allow-partial`
to stop on a sandbox error. With it, failed environments are omitted and
counted. API failures stop the run. A run with zero accepted tasks fails.
Only use snapshots from successful commands. An unsuccessful rerun can leave
an older snapshot in place.

By default, containers have no network. Some raw verifiers download packages
at grading time. For those, supply `--network NAME` for a dedicated Docker
network with egress restricted to the required dependency mirrors. This
network applies during both solving and grading. Keep it isolated from
private services and the model endpoint. Use a disk quota on the worker,
since the sampled disk check cannot enforce a hard storage quota.

## Inputs and quality checks

- The defaults in [source.py](source.py) pin the original CalibForge index
  and the Terminal-Bench 2.1 holdout to full revisions. Each raw file is
  checked against its Git or LFS object digest. Holdout text stays local.
- For local inputs, pass `--raw /path/to/calibforge --holdout /path/to/eval`.
  The raw root contains `metadata.jsonl` with unique `task_id` and relative
  `task_path` fields, and the corresponding packages. Use regular files.
  A local `--holdout` replaces the default evaluation source. Use
  `--extra-holdout` to add evaluation inputs while keeping the default.
- The loader rejects unsafe paths, pre-solved packages, benchmark canaries,
  unavailable build contexts and unsupported verifiers. It skips the security
  category. The loader limits the package text to 160,000 characters. Allow
  enough model context for the rubric, files, candidate list and output.
- Exact duplicate instructions after case and whitespace normalization
  are kept once. The loader checks source canaries before model calls.

## Prompts

The judge uses [v13-harbor3](audit.txt). The [inventory](inventory.py) lists
paths, verifier statements and files copied into the image. The client supplies
the instruction, Dockerfile, bootstrap, verifier, additional test files and
readable build inputs. `task.toml` stays local for resource and timeout rules.
A short transport instruction maps the rubric's file interface to one API
request. The response is the contents of the expected JSON file. The client
checks the [original schema](audit.schema.json), task ID and judge label.
Only a `SEED` row with verdict `CLEAN` advances.

The solver uses Harbor 0.22.0's Terminus-2 XML template
(`terminus-xml-plain.txt`). Its first turn includes the instruction and
initial tmux screen. Each subsequent turn can issue several keystrokes.
A submission requires two consecutive completion signals. No audit verdicts
or test files are included in solver messages.

The snapshot records SHA-256 digests for the rubric, schema and solver
template under `prompts`. These also participate in the cache key. Changing
a prompt invalidates cached decisions. Model choice and local sandbox
conditions can affect outcomes even with identical templates.

## Validation and sizing

The [Docker adapter](sandbox.py) builds the training row's tmux-enabled
image with its COPY context. Each trial starts in a fresh container without
host mounts. After the static checks above, [rollout.py](rollout.py) runs
the following steps for each uncached task.

1. **Test the untouched workspace three times.** Seed each workspace and
   run the TMax grader without an agent. Stop on the first pass and log
   `empty_passed`. Only three explicit zero rewards allow a task to proceed.
   Missing verdicts, timeouts and infrastructure failures never count as zeros.
2. **Audit task quality.** Send the current task files to the judge once.
   Reject blocked tasks before calling the solver.
3. **Generate and grade the reference solution.** Record terminal actions
   while the model works. Upload the tests after submission and grade the
   result in the same sandbox. Stop at the first full reward and size the
   training sandbox from the live attempts.
4. **Replay the same solution three times.** Each replay starts a fresh
   container at the final training allocation and plays the recorded
   keystrokes and waits without calling the model. All three must score 1.
   The original solve does not count. A failing grade, missed action deadline
   or resource ceiling rejects the task immediately. Infrastructure retries
   restart the streak at zero and keep the allocation fixed.
5. **Decontaminate the verified pool.** After all tasks have been processed,
   check every verified instruction against the held-out instructions.
   Only survivors enter the paired Parquet and tar files.

The default is three solution attempts of up to 64 turns each. Set
`--attempts` and `--turns` to change the solver budgets. These options leave
the three empty trials and three successful replays unchanged. Each transient
API request gets up to three tries. Empty trials, solution generation and
replay have independent sandbox retry budgets (`--retries`, default two per
phase). A failed solution costs one attempt. Solver retries do not repeat
the empty trials or audit.

Empty trials and solving start at 1 CPU, 1 GiB of memory and a 1 GiB disk budget.
Tasks declaring 8 GiB of memory start at 4 CPUs, 8 GiB of memory and
10 GiB of disk. An OOM or a measured peak reaching 98% of the memory or
disk budget triggers a fresh run at that larger size. Discard the capped
reading. If expansion was needed for solving, keep the larger allocation
as a floor. Exclude tasks that cannot fit at the maximum size.

### Live resource measurements

The meter takes the environment baseline after workspace setup. Sampling
starts before the agent's first action and continues through grading in the
same container. In each entry of `rollout_measurements`, unsuffixed readings
are taken just before grading. Fields ending in `_full` also cover grading.
If there was no submission, both sets use the final reading and reward is
null. Only uncapped live solution attempts contribute to sizing.

- `peak_cpu_cores` is the maximum change in cgroup `cpu.stat` usage in seconds
  divided by elapsed seconds between samples. `cpu_seconds` measures CPU time
  since the baseline.
- `peak_ram_mb` uses the kernel's cgroup `memory.peak` from container startup.
  On older kernels the meter reports the maximum sampled `memory.current`
  instead. `memory_counter` identifies which reading was available.
- `peak_disk_mb` is the maximum total from `du -sx --block-size=1 /` inside
  the container. It includes the image and working files. `disk_env_mb`
  records the starting occupancy. The meter waits one second between scans.
  Brief disk spikes and sampled RAM spikes can be missed.

For each resource, take the maximum across both readings and all uncapped
solution attempts, including failed exploration. Round CPU demand up to
whole cores and add 30% headroom to RAM and disk. Respect declared floors.
Replay checks the resulting allocation without changing these measurements.

## Final instruction overlap check

The default run checks **Terminal-Bench 2.1 only**. Appendix D.3 of the
paper reports five evaluation suites. To check the same set of suites,
supply the remaining instructions from your own local copies. Each input
can be a Harbor tree with `tasks/<id>/instruction.md` or `<id>/instruction.md`,
or a JSONL file with one nonempty `instruction` string per record.

```bash
python -m preparation --allow-partial \
  --extra-holdout /path/to/swe-bench-pro.jsonl \
  --extra-holdout /path/to/automationbench.jsonl \
  --extra-holdout /path/to/aime-2024-2025.jsonl \
  --extra-holdout /path/to/hle.jsonl
```

The check lowercases text, treats non-ASCII-alphanumeric characters as
separators, and excludes a task if its instruction shares any contiguous
13-word sequence with one evaluation instruction. Sequences never cross
task boundaries. This rule compares instructions only. It can miss
paraphrases. Source and generated-solution canary checks remain separate.

Changing evaluation inputs reuses completed task checks and reruns the
final comparison. `snapshot.json` records input names, instruction counts,
digests and the numbers verified and excluded. The report marks matches
as `overlap_instruction`. No held-out text is sent to the model or packed.

## Outputs and training

`data/calibforge/` is ignored by Git. Keep it private, including caches,
logs and per-task checkpoints. `--out DIR` selects another directory.
Set `local_dir` in a copy of [the config](../evolve/seeds.json)
relative to that config file and use `--config` or the launcher's
`--seed-config` for a custom location.

| File under the output directory | Contents |
| --- | --- |
| `data/tasks.parquet` | Empty rewards, audit, recorded actions, `replay_rewards`, `replay_sandbox_retries`, package digests, measurements and allocations |
| `data/tasks.tar` | Matching original files under `tasks/<id>/` |
| `snapshot.json` | Paired file hashes, input and code provenance, model name, `empty_trials` and `replay_trials` |
| `work/<key>/` | Per-task decisions and report for the current inputs and model settings |

Rebuild older local snapshots with `python -m preparation`. Local rows
must contain `replay_rewards = [1, 1, 1]` before preprocessing.

[Preprocessing](../evolve/PREPROCESSING.md) creates `mix.jsonl` plus
the source tree used by evolution. It writes the recorded actions into the
package only. The [9B launcher](../tmax/runbook/REPRO_9B.md) can build
directly from the default snapshot or reuse a prepared directory via
`--prepared-dir DIR`. Keep that directory available for the lifetime
of the experiment.

## Smoke test without a model account

```bash
uv pip install pytest
python -m pytest -q evolve/tests/test_calibforge.py
# On a Linux Docker worker, also exercise a local API fixture and the real grader.
TEST_CALIBFORGE_DOCKER=1 python -m pytest -q evolve/tests/test_calibforge.py
```

The Docker test creates a temporary file during a failed first attempt and
deletes it before grading. The second attempt succeeds without that file.
The test checks all three replays and verifies that the first attempt's
disk peak survives.
It needs image and package downloads during the build and makes no external
model requests.
