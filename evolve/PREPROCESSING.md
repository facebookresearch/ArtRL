# Task preprocessing

Start with the [CalibForge workflow](../preparation/README.md) to generate
a local snapshot. The default [configuration](seeds.json) reads it from
`data/calibforge/`. A custom `local_dir` is resolved relative to the config
file. Keep the snapshot and its work directory private.

If you already have a prepared mix, pass `--prepared-dir DIR` to the launcher.
If you have a configuration pinned to a Hub commit, use it with
`--seed-config FILE` without running the local generator.

## Build and verify a mix

Run from the root of a clean, committed checkout with the project Python
environment. The build requires `pyarrow` and `huggingface-hub`.

```bash
python evolve/preprocessing.py build --config evolve/seeds.json --out ./data/prepared
```

The last line is a JSON string containing the path to
`data/prepared/mixes/<sha256>`. The directory contains `mix.jsonl`,
`sources/`, the configuration and the manifest. Keep this directory in place
while an experiment uses its source links. Pass its path to
`tmax/new_root.py --prepared-dir DIR` or
[`repro_9b.sh --prepared-dir DIR`](../tmax/runbook/REPRO_9B.md).

The builder checks the hashes of `data/tasks.parquet` and `data/tasks.tar`
against `snapshot.json`. It verifies archive membership and every package
digest before saving the recorded actions as `solution/gpt6_actions.json`.
The training rows include resource settings and verifier timeouts.
Changing either file invalidates the preparation checkpoints. Rebuilding
the same input rechecks each package before reusing a checkpoint.

Logs and per-task checkpoints live in `data/prepared/work/<input-key>/`.

## Other inputs

For a Hub snapshot, remove `local_dir`, set `repo` and a full 40-character
`revision`, and specify the `metadata` and `archives` paths. Pass the file to the builder with
`--config` or to the launcher with `--seed-config`. Set `count` to a positive
integer to sample a deterministic subset, or leave it null for all rows.
Use `exclude` to omit IDs. Remote sources also accept `skip_unsolved` and
`skip_unpackable`.

```json
{
  "name": "custom-source",
  "repo": "<org>/<dataset>",
  "revision": "<full-40-character-commit>",
  "adapter": "swe_peaks",
  "metadata": "metadata/tasks.parquet",
  "archives": ["data/tasks-00000.tar"],
  "count": null
}
```

The `swe_peaks` adapter adds 30% headroom to measured RAM and disk peaks.
The `tmax_reaudit` adapter uses published allocations directly.
If the snapshot supplies `metadata/cache_manifest.jsonl`, the builder
verifies the listed cache archives at the same commit and prepares the
Dockerfiles that require them.

For training rows alone, `python -m tmax.prepare_tmax_reaudit_data` accepts
local `--parquet` and `--tar` paths or a Hub revision with
`ART_RL_SEED_HF_REPO` set. It verifies the paired
layout as well as legacy three-file snapshots. When a paired action table
omits both archive-location columns, the reader uses `tasks/<task_id>/`
inside `data/tasks.tar` and verifies each package digest.
