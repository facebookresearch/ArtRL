# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Lay out an experiment root from a board set: the training pool as mix version 0.

    python -m examples.sokoban_tinker.prepare --pool data/pool.jsonl --root exp/sokoban-artrl

Both arms of a comparison start from copies of the same root.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--root", nargs="+", required=True)
    args = ap.parse_args()
    rows = [
        json.loads(l) for l in Path(args.pool).read_text().splitlines() if l.strip()
    ]
    for root in map(Path, args.root):
        if (root / "mix").exists():
            raise SystemExit(f"{root} already has a mix")
        (root / "mix").mkdir(parents=True)
        live = [{**r, "label": r["id"], "rev": 0, "origin": "seed"} for r in rows]
        (root / "mix" / "live.jsonl").write_text(
            "\n".join(json.dumps(r) for r in live) + "\n"
        )
        (root / "mix" / "version").write_text("0")
        (root / "mix" / "seed.jsonl").write_text(
            (root / "mix" / "live.jsonl").read_text()
        )
        print(f"{root}: {len(live)} boards")


if __name__ == "__main__":
    main()
