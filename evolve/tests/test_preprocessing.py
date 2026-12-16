# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import hashlib
import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

EVOLUTION = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVOLUTION))
import preprocessing


def fixture(tmp_path, monkeypatch):
    archive = tmp_path / "tasks.tar"
    with tarfile.open(archive, "w") as bundle:
        for tid in ("task_a", "task_b"):
            for name, content in {
                "instruction.md": "Create /app/result.\n",
                "environment/Dockerfile": "FROM ubuntu:24.04\nWORKDIR /app\n",
                "tests/test.sh": "echo 1 > /logs/verifier/reward.txt\n",
                "solution/solve.sh": "touch /app/result\n",
            }.items():
                member = tarfile.TarInfo(f"tasks/{tid}/{name}")
                member.size = len(content.encode())
                bundle.addfile(member, io.BytesIO(content.encode()))
    metadata = tmp_path / "tasks.parquet"
    pq.write_table(
        pa.table(
            {
                "instance_id": ["task_a", "task_b"],
                "peak_ram_mb": [1500.0, None],
                "peak_disk_mb": [300.0, None],
            }
        ),
        metadata,
    )
    source = {
        "name": "swe",
        "repo": "example/tasks",
        "revision": "a" * 40,
        "adapter": "swe_peaks",
        "metadata": "tasks.parquet",
        "archives": ["tasks.tar"],
        "count": None,
    }
    monkeypatch.setattr(
        preprocessing,
        "fetch_source",
        lambda *_: {
            "tasks.parquet": {
                "path": metadata,
                "sha256": preprocessing.digest(metadata),
            },
            "tasks.tar": {"path": archive, "sha256": preprocessing.digest(archive)},
        },
    )
    monkeypatch.setattr(
        preprocessing.subprocess,
        "check_output",
        lambda args, **_: "" if "status" in args else "b" * 40,
    )
    return {"seed": 7, "sources": [source]}


def test_rebuild_resume_and_tampering(tmp_path, monkeypatch):
    config = fixture(tmp_path, monkeypatch)
    first = preprocessing.build(config, tmp_path / "first")
    second = preprocessing.build(config, tmp_path / "second")
    assert first.name == second.name
    assert preprocessing.build(config, tmp_path / "first") == first
    assert (first / "mix.jsonl").read_bytes() == (second / "mix.jsonl").read_bytes()
    rows = {
        row["label"]: row
        for row in map(json.loads, (first / "mix.jsonl").read_text().splitlines())
    }
    assert rows["task_a"]["metadata"]["daytona_mem_gb"] == 2
    assert rows["task_a"]["metadata"]["daytona_disk_gb"] == 1
    assert rows["task_b"]["metadata"]["daytona_mem_gb"] == 2
    assert rows["task_b"]["metadata"]["daytona_disk_gb"] == 2
    assert "tmux" in rows["task_a"]["metadata"]["dockerfile"]
    (second / "mix.jsonl").write_text("corrupt\n")
    with pytest.raises(ValueError, match="digest mismatch"):
        preprocessing.verify(second)


def test_published_allocations_are_not_scaled_again():
    result = preprocessing.resources(
        {"adapter": "tmax_reaudit"},
        {"req_cpus": 1, "req_memory_mb": 6144, "est_disk_mb": 8192},
    )
    assert result == {"daytona_cpu": 1, "daytona_mem_gb": 6, "daytona_disk_gb": 8}


def test_resource_caps_match_measured_daytona_max():
    # 2026-11-01 probe measured a per-sandbox max of 16 CPU / 16 GB RAM / 50 GB disk.
    # The disk-starved tasks are raised to 20 GB, which must now pass (was capped at 10).
    assert preprocessing.resources(
        {"adapter": "tmax_reaudit"},
        {"req_cpus": 1, "req_memory_mb": 4096, "est_disk_mb": 20480},
    ) == {"daytona_cpu": 1, "daytona_mem_gb": 4, "daytona_disk_gb": 20}
    # 16 GB RAM and 50 GB disk sit exactly at the new caps and pass.
    assert preprocessing.resources(
        {"adapter": "tmax_reaudit"},
        {"req_cpus": 2, "req_memory_mb": 16384, "est_disk_mb": 51200},
    ) == {"daytona_cpu": 2, "daytona_mem_gb": 16, "daytona_disk_gb": 50}
    # Above the measured max still raises.
    with pytest.raises(ValueError, match="exceeds platform cap"):
        preprocessing.resources(
            {"adapter": "tmax_reaudit"},
            {"req_cpus": 1, "req_memory_mb": 4096, "est_disk_mb": 52224},  # 51 GB disk
        )
    with pytest.raises(ValueError, match="exceeds platform cap"):
        preprocessing.resources(
            {"adapter": "tmax_reaudit"},
            {"req_cpus": 1, "req_memory_mb": 17408, "est_disk_mb": 10240},  # 17 GB RAM
        )


def test_configuration_rejects_floating_revision(tmp_path, monkeypatch):
    config = fixture(tmp_path, monkeypatch)
    config["sources"][0]["revision"] = "main"
    with pytest.raises(ValueError, match="full commit SHA"):
        preprocessing.check_config(config)


def test_source_collision_is_not_silently_deduplicated(tmp_path, monkeypatch):
    config = fixture(tmp_path, monkeypatch)
    config["sources"].append({**config["sources"][0], "name": "other"})
    with pytest.raises(ValueError, match="collision"):
        preprocessing.build(config, tmp_path / "output")


def test_selection_is_exact_and_reproducible(tmp_path, monkeypatch):
    config = fixture(tmp_path, monkeypatch)
    config["sources"][0]["count"] = 1
    first = preprocessing.build(config, tmp_path / "first")
    second = preprocessing.build(config, tmp_path / "second")
    assert first.name == second.name
    rows = [json.loads(line) for line in (first / "mix.jsonl").read_text().splitlines()]
    assert len(rows) == 1
    source = first / "sources" / config["sources"][0]["name"] / "tasks"
    assert {p.name for p in source.iterdir()} == {rows[0]["metadata"]["instance_id"]}


def test_archive_cannot_escape_destination(tmp_path):
    archive = tmp_path / "bad.tar"
    with tarfile.open(archive, "w") as bundle:
        member = tarfile.TarInfo("../outside")
        member.size = 1
        bundle.addfile(member, io.BytesIO(b"x"))
    with pytest.raises(ValueError, match="unsafe archive"):
        preprocessing.extract(archive, tmp_path / "unpacked")
    assert not (tmp_path / "outside").exists()


def test_offline_cache_and_validated_grader_budget_survive_preparation(
    tmp_path, monkeypatch
):
    config = fixture(tmp_path, monkeypatch)
    source = config["sources"][0]
    files = preprocessing.fetch_source(source, None, None)
    metadata = files["tasks.parquet"]["path"]
    table = pq.read_table(metadata)
    table = table.rename_columns(
        ["task_id" if name == "instance_id" else name for name in table.column_names]
    )
    table = table.append_column("image", pa.array(["image_a", "image_b"]))
    table = table.append_column("prefetched_cache_required", pa.array([True, False]))
    table = table.append_column("validated_test_timeout_s", pa.array([2700, 600]))
    pq.write_table(table, metadata)
    files["tasks.parquet"]["sha256"] = preprocessing.digest(metadata)
    cache = tmp_path / "cache.tar.gz"
    cache.write_bytes(b"offline-cache-fixture")
    manifest = tmp_path / "cache_manifest.jsonl"
    manifest.write_text(
        json.dumps(
            {
                "image": "image_a",
                "file": "caches/cache.tar.gz",
                "sha256": preprocessing.digest(cache),
            }
        )
        + "\n"
    )
    files["metadata/cache_manifest.jsonl"] = {
        "path": manifest,
        "sha256": preprocessing.digest(manifest),
    }
    files["caches/cache.tar.gz"] = {
        "path": cache,
        "sha256": preprocessing.digest(cache),
    }
    monkeypatch.setattr(preprocessing, "fetch_source", lambda *_: files)
    output = preprocessing.build(config, tmp_path / "out")
    row = next(
        row
        for row in map(json.loads, (output / "mix.jsonl").read_text().splitlines())
        if row["label"] == "task_a"
    )
    assert row["metadata"]["verifier_timeout_sec"] == 2700
    assert (
        f"/resolve/{source['revision']}/caches/cache.tar.gz"
        in row["metadata"]["dockerfile"]
    )
    assert preprocessing.digest(cache) in row["metadata"]["dockerfile"]
    assert "build_context" not in row["metadata"]
    assert (
        "sha256sum -c -"
        in (output / "sources/swe/tasks/task_a/environment/Dockerfile").read_text()
    )
    assert preprocessing.build(config, tmp_path / "out") == output


def action_fixture(tmp_path, monkeypatch, skip_unsolved):
    actions = json.dumps(
        [
            {
                "step_id": 1,
                "offset_sec": 0.0,
                "duration": 1.0,
                "kind": "terminal_action",
                "keystrokes": "touch /app/result\n",
            },
            {
                "step_id": 2,
                "offset_sec": 1.0,
                "duration": 0.0,
                "kind": "completion_marker",
                "keystrokes": "",
            },
            {
                "step_id": 3,
                "offset_sec": 1.0,
                "duration": 0.0,
                "kind": "completion_marker",
                "keystrokes": "",
            },
        ]
    )
    archive = tmp_path / "tasks.tar"
    with tarfile.open(archive, "w") as bundle:
        for tid in ("task_a", "task_b"):
            for name, content in {
                "instruction.md": "Create /app/result.\n",
                "environment/Dockerfile": "FROM ubuntu:24.04\nWORKDIR /app\n",
                "tests/test.sh": "echo 1 > /logs/verifier/reward.txt\n",
            }.items():
                member = tarfile.TarInfo(f"tasks/{tid}/{name}")
                member.size = len(content.encode())
                bundle.addfile(member, io.BytesIO(content.encode()))
    metadata = tmp_path / "split.parquet"
    pq.write_table(
        pa.table(
            {
                "task_id": ["task_a", "task_b"],
                "solution": [actions, ""],
                "solution_format": ["terminus_tmux_actions_v1", ""],
                "req_cpus": [1, 1],
                "req_memory_mb": [2048, 2048],
                "est_disk_mb": [2048, 2048],
            }
        ),
        metadata,
    )
    monkeypatch.setattr(
        preprocessing,
        "fetch_source",
        lambda *_: {
            "split.parquet": {
                "path": metadata,
                "sha256": preprocessing.digest(metadata),
            },
            "tasks.tar": {"path": archive, "sha256": preprocessing.digest(archive)},
        },
    )
    monkeypatch.setattr(
        preprocessing.subprocess,
        "check_output",
        lambda args, **_: "" if "status" in args else "b" * 40,
    )
    source = {
        "name": "seed_corpus",
        "repo": "example/tasks",
        "revision": "a" * 40,
        "adapter": "tmax_reaudit",
        "metadata": "split.parquet",
        "archives": ["tasks.tar"],
        "count": None,
        "skip_unsolved": skip_unsolved,
    }
    return {"seed": 7, "sources": [source]}, actions


def test_column_solution_reaches_the_package(tmp_path, monkeypatch):
    config, actions = action_fixture(tmp_path, monkeypatch, skip_unsolved=True)
    output = preprocessing.build(config, tmp_path / "out")
    labels = [
        json.loads(line)["label"]
        for line in (output / "mix.jsonl").read_text().splitlines()
    ]
    assert labels == ["task_a"]
    tasks = output / "sources/seed_corpus/tasks"
    assert (tasks / "task_a/solution/gpt6_actions.json").read_text() == actions
    assert not (tasks / "task_b").exists()


def test_unsolved_rows_stay_without_the_switch(tmp_path, monkeypatch):
    config, _ = action_fixture(tmp_path, monkeypatch, skip_unsolved=False)
    output = preprocessing.build(config, tmp_path / "out")
    assert len((output / "mix.jsonl").read_text().splitlines()) == 2
    assert not (output / "sources/seed_corpus/tasks/task_b/solution").exists()


def test_package_checks_precede_solution_materialization_and_survive_resume(
    tmp_path, monkeypatch
):
    config, _ = action_fixture(tmp_path, monkeypatch, skip_unsolved=False)
    split = tmp_path / "split.parquet"
    with tarfile.open(tmp_path / "tasks.tar") as archive:
        contents = {
            member.name.removeprefix("tasks/task_a/"): archive.extractfile(
                member
            ).read()
            for member in archive
            if member.name.startswith("tasks/task_a/")
        }
    expected = hashlib.sha256(
        b"".join(
            name.encode() + b"\0" + contents[name] + b"\0" for name in sorted(contents)
        )
    ).hexdigest()
    table = pq.read_table(split)
    pq.write_table(
        table.append_column("task_content_sha256", [[expected, expected]]), split
    )
    out = tmp_path / "out"
    first = preprocessing.build(config, out)
    assert preprocessing.build(config, out) == first
    pq.write_table(
        table.append_column("task_content_sha256", [[expected, "0" * 64]]), split
    )
    with pytest.raises(ValueError, match="task_content_sha256.*task_b"):
        preprocessing.build(config, out)


def test_safeguard_blocked_reaches_the_row_only_when_true(tmp_path, monkeypatch):
    config = fixture(tmp_path, monkeypatch)
    source = config["sources"][0]
    files = preprocessing.fetch_source(source, None, None)
    metadata = files["tasks.parquet"]["path"]
    table = pq.read_table(metadata).append_column(
        "safeguard_blocked", pa.array([True, False])
    )
    pq.write_table(table, metadata)
    files["tasks.parquet"]["sha256"] = preprocessing.digest(metadata)
    monkeypatch.setattr(preprocessing, "fetch_source", lambda *_: files)
    output = preprocessing.build(config, tmp_path / "out")
    rows = {
        row["label"]: row["metadata"]
        for row in map(json.loads, (output / "mix.jsonl").read_text().splitlines())
    }
    assert rows["task_a"]["safeguard_blocked"] is True
    # Missing means false, so a false row is byte-identical to a split without the column.
    assert "safeguard_blocked" not in rows["task_b"]


def test_default_config_uses_local_pair():
    config = json.loads((EVOLUTION / "seeds.json").read_text())
    preprocessing.check_config(config)
    (source,) = config["sources"]
    assert source["local_dir"] == "../data/calibforge"
    assert source["metadata"] == "data/tasks.parquet"
    assert source["archives"] == ["data/tasks.tar"]
    assert "repo" not in source
    source["repo"] = "example/tasks"
    with pytest.raises(ValueError):
        preprocessing.check_config(config)


def test_incomplete_remote_snapshot_fails_before_downloading(monkeypatch):
    from types import SimpleNamespace

    source = {
        "repo": "example/tasks",
        "revision": "a" * 40,
        "metadata": "data/tasks.parquet",
        "archives": ["data/tasks.tar"],
    }
    calls = []

    def dataset_info(repo, *, revision, files_metadata):
        calls.append((repo, revision))
        return SimpleNamespace(
            sha=revision, siblings=[SimpleNamespace(rfilename="data/tasks.parquet")]
        )

    def unexpected_download(*args, **kwargs):
        pytest.fail("incomplete seed snapshots must fail before downloading files")

    hub = SimpleNamespace(
        HfApi=lambda **kwargs: SimpleNamespace(dataset_info=dataset_info),
        hf_hub_download=unexpected_download,
        snapshot_download=unexpected_download,
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    with pytest.raises(ValueError, match=r"lacks required files.*data/tasks\.tar"):
        preprocessing.fetch_source(source, None, False)
    assert calls == [(source["repo"], source["revision"])]


def test_prepared_mix_initializes_root(tmp_path, monkeypatch):
    cfg = fixture(tmp_path, monkeypatch)
    prepared = preprocessing.build(cfg, tmp_path / "out")
    assert prepared.parent.name == "mixes"
    root = tmp_path / "experiment"
    subprocess.run(
        [
            sys.executable,
            str(EVOLUTION.parent / "tmax/new_root.py"),
            "--base",
            str(root),
            "--prepared-dir",
            str(prepared),
        ],
        check=True,
    )
    assert (root / "data/mix/live.jsonl").is_file()
    assert (root / "data/sources/swe").resolve() == prepared / "sources/swe"
