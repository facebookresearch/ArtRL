# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Build a local seed snapshot from CalibForge with a user-supplied model."""

import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from evolve import pack_to_dataset
from evolve.recorded_solution import REPLAY_TRIALS

from .model import Model, prompt_identity
from .rollout import EMPTY_TRIALS, evaluate_task
from .source import (
    CANARIES,
    files,
    grams,
    holdout_index,
    index,
    inspect_task,
    package,
    RAW_REVISION,
)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    tmp.write_text(
        json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    )
    tmp.replace(path)


def snapshot(out, rows, provenance):
    """Publish the manifest last so an interrupted pair cannot pass preprocessing."""
    if not rows:
        raise ValueError("no validated tasks, refusing to write an empty snapshot")
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        (stage / "data").mkdir()
        with tarfile.open(stage / "data/tasks.tar", "w") as tar:
            for task, row in rows:
                checksum = hashlib.sha256()
                for rel, path in files(task):
                    info = tarfile.TarInfo(f"{row['member_prefix']}/{rel}")
                    content = path.read_bytes()
                    info.size = len(content)
                    tar.addfile(info, io.BytesIO(content))
                    checksum.update(rel.encode() + b"\0" + content + b"\0")
                if checksum.hexdigest() != row["task_content_sha256"]:
                    raise ValueError("source package changed after validation")
        pq.write_table(
            pa.Table.from_pylist([row for _, row in rows]), stage / "data/tasks.parquet"
        )
        hashes = {
            name: digest(stage / name)
            for name in ("data/tasks.parquet", "data/tasks.tar")
        }
        (out / "data").mkdir(exist_ok=True)
        for name in hashes:
            (stage / name).replace(out / name)
        save(out / "snapshot.json", {"files": hashes, "rows": len(rows), **provenance})


def candidate(task, model, args, cache, seen):
    try:
        sha, audit = inspect_task(task)
    except UnicodeError:
        return None, "non_text_verifier"
    except ValueError as exc:
        return None, str(exc)
    normalized = " ".join(audit["instruction.md"].lower().split())
    if normalized in seen:
        return None, "duplicate"
    record = cache / f"{task.name}-{sha}.json"
    if record.exists():
        result = json.loads(record.read_text())
        if result["row"]:
            seen.add(normalized)
        return result["row"], result["status"]

    metadata = pack_to_dataset.to_row(str(task))["metadata"]
    if metadata["tmax"].get("separate_verifier") or "dockerfile" not in metadata:
        return None, "unsupported_environment"
    solved, status = evaluate_task(model, metadata, audit, args)
    row = None
    if solved is not None:
        keys = "\n".join(a["keystrokes"] for a in json.loads(solved["solution"]))
        if any(c in keys.lower().encode() for c in CANARIES):
            status = "solution_canary"
        else:
            status = "verified"
            seen.add(normalized)
            row = dict(
                task_id=task.name,
                member_prefix=f"tasks/{task.name}",
                shard="data/tasks.tar",
                task_content_sha256=sha,
                pre_test_sh="",
                pre_test_env_identity="",
                protected_paths=json.dumps(metadata["tmax"].get("protected_paths", [])),
                protected_cmds=json.dumps(metadata["tmax"].get("protected_cmds", [])),
                **solved,
            )
    save(record, {"row": row, "status": status})
    return row, status


def build(args):
    model = Model()
    rows = index(args.raw, args.limit)
    checkout = Path(__file__).resolve().parents[1]
    dependencies = [
        "evolve/pack_to_dataset.py",
        "evolve/recorded_solution.py",
        "tmax/grading.py",
        "tmax/prepare_rts_data.py",
        "tmax/resource_sizing.py",
    ]
    provenance = dict(
        training_code={name: digest(checkout / name) for name in dependencies},
        revision=RAW_REVISION if args.raw is None else "local",
        model=model.name,
        prompts=prompt_identity(),
        empty_trials=EMPTY_TRIALS,
        replay_trials=REPLAY_TRIALS,
        attempts=args.attempts,
        turns=args.turns,
        retries=args.retries,
        network=args.network,
        pipeline={p.name: digest(p) for p in Path(__file__).parent.glob("*.py")},
    )
    key = hashlib.sha256(
        json.dumps([provenance, model.url], sort_keys=True).encode()
    ).hexdigest()
    cache = args.out / "work" / key
    cache.mkdir(parents=True, exist_ok=True)
    verified = []
    report = {}
    seen = set()
    errors = 0
    for row in rows:
        task_id = row["task_id"]
        if row.get("category") == "security":
            status = "excluded_category"
        else:
            task = package(row, args.raw, args.out / "raw")
            try:
                seed, status = candidate(task, model, args, cache, seen)
                if seed:
                    verified.append((task, seed))
            except ValueError as exc:
                status = "invalid_package_" + type(exc).__name__
            except (RuntimeError, subprocess.TimeoutExpired) as exc:
                errors += 1
                status = "infrastructure_error_" + type(exc).__name__
                if not args.allow_partial:
                    raise
        report[task_id] = status
        print(task_id, status, file=sys.stderr, flush=True)

    # Keep holdout data outside the judge, solver and their cache key. Recheck
    # the complete verified pool on every invocation, including resumed runs.
    sources, heldout = holdout_index(args.holdout, args.extra_holdout)
    selected = []
    for task, seed in verified:
        if not grams((task / "instruction.md").read_text(encoding="utf-8")).isdisjoint(
            heldout
        ):
            report[task.name] = "overlap_instruction"
            continue
        report[task.name] = "accepted"
        selected.append((task, seed))

    with (cache / "report.jsonl").open("w") as log:
        for task_id, status in report.items():
            log.write(json.dumps({"task_id": task_id, "status": status}) + "\n")
    provenance["holdout_sha256"] = hashlib.sha256(
        json.dumps(sources, sort_keys=True).encode()
    ).hexdigest()
    provenance["decontamination"] = {
        "field": "instruction",
        "words": 13,
        "sources": sources,
        "verified": len(verified),
        "excluded": len(verified) - len(selected),
    }
    snapshot(
        args.out,
        selected,
        {**provenance, "examined": len(rows), "infrastructure_errors": errors},
    )
    print(
        json.dumps(
            {
                "snapshot": str(args.out),
                "verified": len(verified),
                "overlap_excluded": len(verified) - len(selected),
                "accepted": len(selected),
                "examined": len(rows),
                "infrastructure_errors": errors,
            }
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw", type=Path, help="local CalibForge tree containing metadata.jsonl"
    )
    parser.add_argument(
        "--holdout",
        type=Path,
        help="local evaluation tree or instruction JSONL replacing pinned TB2.1",
    )
    parser.add_argument(
        "--extra-holdout",
        action="append",
        type=Path,
        default=[],
        help="additional local evaluation tree or instruction JSONL (repeatable)",
    )
    parser.add_argument("--out", type=Path, default=Path("data/calibforge"))
    parser.add_argument(
        "--network", default="none", help="Docker network for task containers"
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="skip failed sandboxes after retries and report their count",
    )
    parser.add_argument("--turns", type=int, default=64)
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--retries", type=int, default=2)
    args = parser.parse_args()
    if (
        min(args.turns, args.attempts) < 1
        or args.retries < 0
        or (args.limit is not None and args.limit < 1)
    ):
        parser.error("turns, attempts and limit must be positive, retries nonnegative")
    if (
        args.network in {"host", "default", "bridge"}
        or ":" in args.network
        or args.network.startswith("-")
    ):
        parser.error("choose none or a dedicated isolated Docker network")
    for key in ("PREP_API_BASE", "PREP_MODEL", "PREP_API_KEY"):
        if not os.getenv(key):
            parser.error(f"set {key}")
    os.umask(0o077)
    build(args)


if __name__ == "__main__":
    main()
