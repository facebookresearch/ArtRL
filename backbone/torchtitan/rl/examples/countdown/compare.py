# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


"""Paired comparison of the pre-specified final evaluation for demo.sh."""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from statistics import mean

from backbone.torchtitan.rl.examples.countdown.calibration import key
from backbone.torchtitan.rl.examples.countdown.report import trained_groups


def scores(root: Path, name: str, step: int) -> dict:
    expected = {
        key(row)
        for row in map(
            json.loads, (root / "eval" / f"{name}.jsonl").read_text().splitlines()
        )
    }
    results = {}
    with (root / "val_results.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["set"] != name or row["policy_version"] != step:
                continue
            if key(row) in results:
                raise ValueError(f"Duplicate evaluation for {name}")
            results[key(row)] = mean(row["rewards"])
    if results.keys() != expected:
        raise ValueError(
            f"Expected {len(expected)} distinct {name} tasks at step {step} in {root}"
        )
    return results


def rewrite_keys(root: Path) -> set:
    """Include every accepted revision, even after another edit replaces it."""
    seen = set()
    missing = set()
    with (root / "author/ledger.jsonl").open() as stream:
        for row in map(json.loads, stream):
            if row.get("status", row.get("verdict")) != "accepted":
                continue
            if "new" in row:
                seen.add(key(row["new"]))
            else:
                missing.add((row["task"], row["result_rev"]))

    # Older status-only ledgers omit the problem. A superseded revision
    # produced a training signal before it was replaced in the live pool.
    if not missing:
        return seen
    recovered = {}
    for path in (root / "mix/live.jsonl", root / "signals.jsonl"):
        if not path.is_file():
            continue
        with path.open() as stream:
            for row in map(json.loads, stream):
                revision = (row["label"], row["rev"])
                if revision in missing:
                    problem = key(row)
                    if recovered.setdefault(revision, problem) != problem:
                        raise ValueError(
                            f"Conflicting problems for revision {revision}"
                        )
    unknown = missing - recovered.keys()
    if unknown:
        raise ValueError(
            f"Cannot check evaluation overlap for revisions {sorted(unknown)}"
        )
    seen.update(recovered.values())
    return seen


def compare(fixed: Path, art: Path, step: int = 80, groups: int = 16) -> None:
    seed = (fixed / "mix/seed.jsonl").read_bytes()
    if (
        seed != (art / "mix/seed.jsonl").read_bytes()
        or seed != (fixed / "mix/live.jsonl").read_bytes()
    ):
        raise ValueError("Initial pools differ or baseline was modified")
    seen = {key(row) for row in map(json.loads, seed.splitlines())}
    if len(seen) != len(seed.splitlines()):
        raise ValueError("Expected distinct training problems")
    for root in (fixed, art):
        trained = trained_groups(root)
        if trained["total"] != step * groups or (
            root == art and not trained["rewritten"]
        ):
            raise ValueError(
                f"Check training progress and rewrite use at {root}: {trained}"
            )
    seen.update(rewrite_keys(art))
    for name in sorted(p.stem for p in (fixed / "eval").glob("*.jsonl")):
        a, b = scores(fixed, name, step), scores(art, name, step)
        if a.keys() != b.keys() or seen.intersection(a):
            raise ValueError("Mismatched validation tasks or train/evaluation overlap")
        diff = [b[k] - a[k] for k in sorted(a)]
        rng = random.Random(42)
        means = sorted(
            sum(rng.choices(diff, k=len(diff))) / len(diff) for _ in range(10000)
        )
        print(
            f"{name} step {step}: fixed {mean(a.values()):.2%}, ART-RL {mean(b.values()):.2%}, "
            f"delta {100 * mean(diff):+.2f} pp, paired 95% bootstrap CI "
            f"[{100 * means[249]:+.2f}, {100 * means[9749]:+.2f}] pp"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixed", type=Path)
    parser.add_argument("art", type=Path)
    args = parser.parse_args()
    compare(
        args.fixed,
        args.art,
        int(os.environ.get("CD_STEPS", "80")),
        int(os.environ.get("CD_PROMPTS", "16")),
    )
