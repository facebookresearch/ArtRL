# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Side-by-side Countdown report for experiment roots.

    python -m backbone.torchtitan.rl.examples.countdown.report ROOT [ROOT ...]

Per validation pass (policy version) and set: mean accuracy over every sample
(pass@1 at temperature 1) and the share of problems solved at least once, with a
95% interval from a problem-level bootstrap. Then, per run, the training-group
counts from ``signals.jsonl`` and the author's totals.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def _rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def _ci(per_problem: list[float], n_boot: int = 1000) -> tuple[float, float]:
    rng = random.Random(0)
    n = len(per_problem)
    means = sorted(
        sum(rng.choice(per_problem) for _ in range(n)) / n for _ in range(n_boot)
    )
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot)]


def val_table(root: Path) -> dict[tuple[int, str], dict]:
    by = defaultdict(list)
    for r in _rows(root / "val_results.jsonl"):
        by[(int(r.get("policy_version") or 0), r["set"])].append(r["rewards"])
    out = {}
    for key, groups in sorted(by.items()):
        acc = [sum(g) / len(g) for g in groups]
        out[key] = {
            "n": len(groups),
            "acc": sum(acc) / len(acc),
            "ci": _ci(acc),
            "solved": sum(1 for g in groups if max(g) > 0) / len(groups),
        }
    return out


def trained_groups(root: Path) -> dict[str, int]:
    """Count committed training groups, excluding prefetched and unused samples."""
    lineage = root / "trainer" / "training_lineage"
    rewritten = {
        row["sample_revision"]
        for row in _rows(lineage / "samples.jsonl")
        if row["input"].get("rev", 0) > 0
    }
    counts = dict(total=0, mixed=0, rewritten=0, rewritten_mixed=0)
    mixed = set()
    events = lineage / "events.jsonl"
    if not events.exists():
        return counts
    with events.open() as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # The trainer may still be writing the last line.
            if row["event"] == "selected" and 0 < row["solved"] < row["total"]:
                mixed.add(row["occurrence_id"])
            elif row["event"] == "trained":
                is_mixed = row["occurrence_id"] in mixed
                counts["total"] += 1
                counts["mixed"] += is_mixed
                if row["sample_revision"] in rewritten:
                    counts["rewritten"] += 1
                    counts["rewritten_mixed"] += is_mixed
    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("roots", nargs="+", type=Path)
    ap.add_argument(
        "--check-rewrites",
        action="store_true",
        help="fail if any supplied run trained on no rewritten groups",
    )
    args = ap.parse_args()
    tables = {root.name: val_table(root) for root in args.roots}
    sets = sorted({s for t in tables.values() for (_, s) in t})
    versions = sorted({v for t in tables.values() for (v, _) in t})
    for s in sets:
        print(f"\n== {s}: pass@1 (95% CI) | solved-any")
        print("step  " + "  ".join(f"{name:>28}" for name in tables))
        for v in versions:
            cells = []
            for t in tables.values():
                c = t.get((v, s))
                cells.append(
                    f"{c['acc']:.3f} ({c['ci'][0]:.3f}-{c['ci'][1]:.3f}) | {c['solved']:.2f}"
                    if c and c["n"] >= 8
                    else " " * 28
                )
            print(f"{v:>4}  " + "  ".join(f"{x:>28}" for x in cells))
    for root in args.roots:
        sig = _rows(root / "signals.jsonl")
        kinds = defaultdict(int)
        for s in sig:
            kinds[s["kind"]] += 1
        print(
            f"\n{root.name}: zero-variance training groups: "
            f"all_fail={kinds['all_fail']} all_pass={kinds['all_pass']}"
        )
        counts = trained_groups(root)
        print("  trained groups: " + " ".join(f"{k}={v}" for k, v in counts.items()))
        if args.check_rewrites and not counts["rewritten"]:
            raise SystemExit(f"{root}: no trained rewrites. Check logs/author.log")
        st = root / "author" / "state.json"
        if st.exists():
            d = json.loads(st.read_text())
            print(
                f"  author: accepted={d['accepted']} rejected={d['rejected']} "
                f"cost=${d['cost_usd']:.2f} by_kind={d['by_kind']}"
            )
            mix = _rows(root / "mix" / "live.jsonl")
            origin = defaultdict(int)
            ops = defaultdict(int)
            for r in mix:
                origin[r.get("origin", "seed")] += 1
                ops[len(r["numbers"])] += 1
            print(
                f"  mix now: origin={dict(origin)} operands={dict(sorted(ops.items()))}"
            )


if __name__ == "__main__":
    main()
