# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Build Countdown experiment roots, one per arm, from the same seed pool.

    python -m backbone.torchtitan.rl.examples.countdown.prepare \\
        /data/.../cd-fixed /data/.../cd-artrl --train 20000

Each root gets::

    mix/live.jsonl   the training pool (4 numbers in 1..100, target <= 1000)
    mix/version      0; the author bumps it on each publish
    eval/val4.jsonl  held-out 4-number problems (in distribution)
    eval/val5.jsonl  5-number problems (harder; the capability check)
    eval/val6.jsonl  6-number problems, with ``--val6 N``

The pool follows the score-centering reference: 20,000 problems from seed 0,
shuffled with seed 0; the held-out head is taken before the training rows.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from backbone.torchtitan.rl.examples.countdown.task import generate_rows


def build(
    train: int, val4: int, val5: int, train_operands: int = 4, val6: int = 0
) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    """``train_operands=5`` trains on a separate 5-number pool (seed 2, disjoint
    from the 5-number validation set, seed 1): the hard-start setting, where the
    base model solves ~1% and most groups carry no gradient."""
    pool = generate_rows(20_000, seed=0, prefix="cd")
    random.Random(0).shuffle(pool)
    held, rest = pool[:val4], pool[val4:]
    if train_operands == 5:
        rest = generate_rows(train, seed=2, prefix="c5", num_operands=5)
    elif train_operands != 4:
        raise ValueError("--train-operands must be 4 or 5")
    if train > len(rest):
        raise ValueError(f"--train {train} exceeds the {len(rest)} rows left")
    v5 = generate_rows(val5, seed=1, prefix="v5", num_operands=5)
    v6 = generate_rows(val6, seed=3, prefix="v6", num_operands=6)
    return rest[:train], held, v5, v6


def write_root(root: Path, mix: list[dict], evals: dict[str, list[dict]]) -> None:
    if (root / "mix" / "live.jsonl").exists():
        raise SystemExit(f"{root} already has a mix; refusing to overwrite")
    (root / "mix").mkdir(parents=True, exist_ok=True)
    (root / "eval").mkdir(parents=True, exist_ok=True)
    (root / "mix" / "live.jsonl").write_text("".join(json.dumps(r) + "\n" for r in mix))
    (root / "mix" / "seed.jsonl").write_text("".join(json.dumps(r) + "\n" for r in mix))
    (root / "mix" / "version").write_text("0\n")
    for name, rows in evals.items():
        (root / "eval" / f"{name}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows)
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("roots", nargs="+", type=Path)
    ap.add_argument("--train", type=int, default=19_744)
    ap.add_argument("--val4", type=int, default=256)
    ap.add_argument("--val5", type=int, default=256)
    ap.add_argument("--val6", type=int, default=0, help="6-number problems (0: none)")
    ap.add_argument("--train-operands", type=int, default=4, choices=(4, 5))
    args = ap.parse_args()
    mix, v4, v5, v6 = build(
        args.train, args.val4, args.val5, args.train_operands, args.val6
    )
    evals = {"val4": v4, "val5": v5, **({"val6": v6} if v6 else {})}
    for root in args.roots:
        write_root(root, mix, evals)
        print(
            f"{root}: {len(mix)} train, "
            + ", ".join(f"{len(v)} {k}" for k, v in evals.items())
        )


if __name__ == "__main__":
    main()
