# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Base solve rates of a model on boards of each difficulty band, ``k`` samples each.

    python -m examples.sokoban_tinker.probe --model mini-free --boards data/bands.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import json
import statistics
import time
from pathlib import Path

from examples.sokoban_tinker import game, prompt
from examples.sokoban_tinker.model import Chat, resolve, Sampler, wait


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mini-free")
    ap.add_argument("--boards", required=True)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--effort", type=float, default=None)
    ap.add_argument("--limit", type=int, default=0, help="boards per band (0: all)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import tinker

    model = resolve(args.model)
    rows = [
        json.loads(line)
        for line in Path(args.boards).read_text().splitlines()
        if line.strip()
    ]
    if args.limit:
        per = collections.Counter()
        kept = []
        for r in rows:
            if per[r["band"]] < args.limit:
                per[r["band"]] += 1
                kept.append(r)
        rows = kept
    chat = Chat(model, effort=args.effort)
    sampler = Sampler(chat, args.concurrency)
    svc = tinker.ServiceClient()
    sampler.client = await wait(svc.create_sampling_client(base_model=model))
    t0 = time.time()

    async def one(row):
        _, atts = await sampler.sample(
            prompt.render(row["board"]),
            args.k,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
        )
        return row, atts

    results = await asyncio.gather(*(one(r) for r in rows))
    by_band = collections.defaultdict(list)
    out = []
    for row, atts in results:
        scores = [game.grade(row["board"], a.text) for a in atts]
        by_band[row["band"]].append(scores)
        out.append(
            {
                "id": row["id"],
                "band": row["band"],
                "scores": scores,
                "lens": [len(a.tokens) for a in atts],
                "stop": [a.stop_reason for a in atts],
                "answers": [game.parse_answer(a.text) for a in atts],
                "sample_text": atts[0].text[-600:],
            }
        )
    print(
        f"model={model} k={args.k} max_tokens={args.max_tokens} t={time.time() - t0:.0f}s tokens={sampler.tokens}"
    )
    print(
        f"{'band':<22}{'n':>4}{'acc':>7}{'pass@k':>8}{'0/k':>6}{'mixed':>7}{'k/k':>6}{'mean toks':>10}"
    )
    for band in sorted(by_band, key=lambda b: [r["band"] for r in rows].index(b)):
        s = by_band[band]
        acc = statistics.mean(x for g in s for x in g)
        passk = statistics.mean(max(g) for g in s)
        zero = sum(1 for g in s if max(g) == 0)
        full = sum(1 for g in s if min(g) == 1)
        toks = statistics.mean(l for o in out if o["band"] == band for l in o["lens"])
        print(
            f"{band:<22}{len(s):>4}{acc:>7.3f}{passk:>8.3f}{zero:>6}{len(s) - zero - full:>7}{full:>6}{toks:>10.0f}"
        )
    if args.out:
        Path(args.out).write_text("\n".join(json.dumps(o) for o in out) + "\n")


if __name__ == "__main__":
    asyncio.run(main())
