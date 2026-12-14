# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Board sets: random solvable boards in difficulty bands (size, boxes, optimal moves).

    python -m examples.sokoban_tinker.boards --out data/bands.jsonl --per-band 32 --seed 0

Each row: ``{"id", "band", "board", "solution", "moves", "pushes", "boxes", "size"}``.
``solution`` is an optimal one, from the exact search.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from examples.sokoban_tinker import game

# name: (height, width, boxes, pulls, min optimal moves, max optimal moves)
BANDS = {
    "6x6-1box-short": (6, 6, 1, 60, 3, 6),
    "6x6-1box-long": (6, 6, 1, 80, 7, 14),
    "7x7-2box": (7, 7, 2, 100, 6, 14),
    "8x8-2box-long": (8, 8, 2, 150, 15, 30),
    "8x8-3box": (8, 8, 3, 200, 12, 40),
    "9x9-3box-long": (9, 9, 3, 300, 25, 60),
    "10x10-4box": (10, 10, 4, 400, 20, 80),
}


def make(band: str, rng: random.Random, n: int, seen: set[str]) -> list[dict]:
    h, w, boxes, pulls, lo, hi = BANDS[band]
    rows = []
    while len(rows) < n:
        got = game.generate(
            rng,
            height=h,
            width=w,
            boxes=boxes,
            pulls=pulls,
            min_moves=lo,
            max_moves=hi,
            wall_frac=0.12,
            max_states=300_000,
        )
        if got is None:
            continue
        board, sol = got
        text = str(board)
        if text in seen:
            continue
        seen.add(text)
        rows.append(
            {
                "id": f"{band}-{len(rows):04d}",
                "band": band,
                "board": text,
                "solution": sol,
                "moves": len(sol),
                "pushes": game.pushes(board, sol),
                "boxes": boxes,
                "size": f"{h}x{w}",
            }
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-band", type=int, default=32)
    ap.add_argument("--bands", default=",".join(BANDS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--exclude",
        nargs="*",
        default=[],
        help="jsonl files whose boards must not repeat",
    )
    args = ap.parse_args()
    rng = random.Random(args.seed)
    seen: set[str] = set()
    for path in args.exclude:
        for line in Path(path).read_text().splitlines():
            if line.strip():
                seen.add(json.loads(line)["board"])
    rows = []
    for band in args.bands.split(","):
        rows += make(band, rng, args.per_band, seen)
        print(band, "done", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    print(f"wrote {len(rows)} boards to {args.out}")


if __name__ == "__main__":
    main()
