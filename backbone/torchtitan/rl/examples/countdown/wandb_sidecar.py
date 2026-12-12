# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Log what the trainer's W&B run does not split out, as a second W&B run.

    python -m backbone.torchtitan.rl.examples.countdown.wandb_sidecar --root ROOT \\
        --name cd-artrl --group countdown-0.6b

Every ``--poll`` seconds it reads the root's files and logs, keyed by the RL step
(``rl_step``): per-set validation accuracy from ``val_results.jsonl`` (``val4``
in distribution, ``val5`` harder), the zero-variance training groups from
``signals.jsonl``, the author's totals and the mix composition. Exits once the
trainer has written ``trainer/DONE`` and everything is logged. Entity and project
come from ``WANDB_ENTITY`` / ``WANDB_PROJECT``.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path


def _rows(path: Path) -> list[dict]:
    out = []
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--group", default=None)
    ap.add_argument("--poll", type=float, default=60.0)
    ap.add_argument(
        "--min-problems",
        type=int,
        default=200,
        help="log a validation pass once this many of its problems are in",
    )
    args = ap.parse_args()
    import wandb

    run = wandb.init(
        name=f"{args.name}-eval",
        group=args.group,
        job_type="eval",
        config={"root": str(args.root)},
    )
    run.define_metric("rl_step")
    run.define_metric("*", step_metric="rl_step")
    logged_val: set[int] = set()
    last_signal_step = -1
    while True:
        done = (args.root / "trainer" / "DONE").exists()
        # Validation passes, one per policy version.
        by = defaultdict(lambda: defaultdict(list))
        for r in _rows(args.root / "val_results.jsonl"):
            by[int(r.get("policy_version") or 0)][r["set"]].append(r["rewards"])
        versions = sorted(by)
        for v in versions:
            if v in logged_val:
                continue
            complete = v != versions[-1] or done
            sets = by[v]
            if not complete and min(len(g) for g in sets.values()) < args.min_problems:
                continue
            row = {"rl_step": v}
            for name, groups in sets.items():
                acc = [sum(g) / len(g) for g in groups]
                row[f"eval/{name}/pass@1"] = sum(acc) / len(acc)
                row[f"eval/{name}/solved_any"] = sum(
                    1 for g in groups if max(g) > 0
                ) / len(groups)
                row[f"eval/{name}/n_problems"] = len(groups)
            run.log(row)
            logged_val.add(v)
        # Training-group signals, per step.
        per_step = defaultdict(lambda: defaultdict(int))
        for s in _rows(args.root / "signals.jsonl"):
            per_step[int(s.get("policy_version") or 0)][s["kind"]] += 1
        steps = sorted(per_step)
        author = {}
        st = args.root / "author" / "state.json"
        if st.exists():
            d = json.loads(st.read_text())
            author = {
                "author/accepted": d["accepted"],
                "author/rejected": d["rejected"],
                "author/cost_usd": d["cost_usd"],
            }
            for kind, c in d.get("by_kind", {}).items():
                author[f"author/{kind}/accepted"] = c["accepted"]
                author[f"author/{kind}/rejected"] = c["rejected"]
        mix = _rows(args.root / "mix" / "live.jsonl")
        mixrow = {}
        if mix:
            n = len(mix)
            ops = defaultdict(int)
            origin = defaultdict(int)
            for r in mix:
                ops[len(r["numbers"])] += 1
                origin[r.get("origin", "seed")] += 1
            mixrow = {f"mix/operands_{k}": c / n for k, c in ops.items()}
            mixrow.update({f"mix/origin_{k}": c / n for k, c in origin.items()})
        for v in steps[:-1] if not done else steps:
            if v <= last_signal_step:
                continue
            row = {
                "rl_step": v,
                "signals/all_fail": per_step[v]["all_fail"],
                "signals/all_pass": per_step[v]["all_pass"],
            }
            if v == (steps[-2] if len(steps) > 1 and not done else steps[-1]):
                row.update(author)
                row.update(mixrow)
            run.log(row)
            last_signal_step = v
        if done:
            break
        time.sleep(args.poll)
    run.finish()


if __name__ == "__main__":
    main()
