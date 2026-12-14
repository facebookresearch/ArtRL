# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Print held-out solve rates by band and step, training group counts, and rewrites.

    python -m examples.sokoban_tinker.report exp/fixed exp/artrl [--paired]

With ``--paired`` and exactly two roots, the last common evaluation step is compared
board by board (second minus first) with a 95% bootstrap interval over boards.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def band_of(board_id: str) -> str:
    return board_id.rsplit("-", 1)[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--paired", action="store_true")
    ap.add_argument("--window", type=int, default=10)
    args = ap.parse_args()
    roots = [Path(r) for r in args.roots]
    evals = {r: {e["step"]: e for e in rows(r / "evals.jsonl")} for r in roots}
    bands = []
    for r in roots:
        for e in evals[r].values():
            for b in e["acc"]:
                if b not in bands:
                    bands.append(b)
    steps = sorted({s for r in roots for s in evals[r]})
    print("Held-out solve rate (avg over k samples), by band:")
    for b in bands + ["ALL"]:
        print(f"\n  {b}")
        print(
            "    "
            + "step".ljust(8)
            + "".join(f"{r.parent.name + '/' + r.name:>22}" for r in roots)
        )
        for s in steps:
            cells = []
            for r in roots:
                e = evals[r].get(s)
                v = (
                    None
                    if e is None
                    else (e["acc_all"] if b == "ALL" else e["acc"].get(b))
                )
                cells.append(f"{'' if v is None else f'{100 * v:.1f}':>22}")
            print("    " + str(s).ljust(8) + "".join(cells))
    print(
        "\nTraining groups per window (mixed / all solved / all failed; rewrites trained; train acc):"
    )
    for r in roots:
        st = rows(r / "steps.jsonl")
        print(f"  {r}")
        for i in range(0, len(st), args.window):
            w = st[i : i + args.window]
            m = sum(x["mixed"] for x in w) / len(w)
            so = sum(x["all_solved"] for x in w) / len(w)
            fa = sum(x["all_failed"] for x in w) / len(w)
            rw = sum(x["rewrites_trained"] for x in w) / len(w)
            acc = statistics.mean(x["train_acc"] for x in w)
            toks = statistics.mean(x["mean_tokens"] for x in w)
            print(
                f"    steps {w[0]['step']:>3}-{w[-1]['step']:<3} {m:5.1f} / {so:5.1f} / {fa:5.1f}"
                f"   rewrites {rw:5.1f}   acc {acc:.3f}   toks {toks:.0f}"
            )
        rw = rows(r / "rewrites.jsonl")
        if rw:
            v = Counter(
                (
                    x["kind"],
                    x["verdict"]
                    if x["verdict"] in ("ok", "no candidate")
                    else x["verdict"].split(":")[0],
                )
                for x in rw
            )
            print(
                "    rewrites: "
                + ", ".join(f"{k[0]} {k[1]}: {n}" for k, n in sorted(v.items()))
            )
            mix = rows(r / "mix" / "live.jsonl")
            dist = Counter((m["boxes"], 5 * (m["moves"] // 5)) for m in mix)
            print(
                "    live mix (boxes, moves bucket): "
                + ", ".join(
                    f"{b}b/{mv}-{mv + 4}: {n}" for (b, mv), n in sorted(dist.items())
                )
            )
    if args.paired and len(roots) == 2:
        a, b = roots
        common = sorted(set(evals[a]) & set(evals[b]))
        if common:
            s = common[-1]
            pa, pb = evals[a][s]["per_board"], evals[b][s]["per_board"]
            k = evals[a][s]["k"]
            by = defaultdict(list)
            for bid in pa:
                if bid in pb:
                    by[band_of(bid)].append((pb[bid] - pa[bid]) / k)
                    by["ALL"].append((pb[bid] - pa[bid]) / k)
            rng = random.Random(0)
            print(
                f"\nPaired difference at step {s} ({b.name} minus {a.name}), 95% bootstrap over boards:"
            )
            for band, d in by.items():
                boots = sorted(
                    statistics.mean(rng.choices(d, k=len(d))) for _ in range(2000)
                )
                print(
                    f"  {band:<18} {100 * statistics.mean(d):+6.1f} pp  [{100 * boots[50]:+.1f}, {100 * boots[1949]:+.1f}]"
                )


if __name__ == "__main__":
    main()
