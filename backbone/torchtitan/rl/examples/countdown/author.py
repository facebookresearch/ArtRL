# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Countdown task author: turns the trainer's zero-variance signals into rewrites.

Built on the shared ``evolve.rewrite_pipeline.RewritePipeline`` with a Countdown
``prompt_override`` and exact arithmetic verification, rather than duplicating
signal discovery, subprocess authoring, ledger recording, and atomic mix publishing.

    python -m backbone.torchtitan.rl.examples.countdown.author --root ROOT \\
        [--author claude|codex|calibrated|rule|trace] [--batch 32] [--parallel 3]
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess  # kept as module attr for existing monkeypatch tests
import sys
import time
from pathlib import Path
from typing import Any

from evolve.rewrite_pipeline import (
    AuthorCLIError,
    invoke_cli_author,
    parse_json_payload,
    PromptOverride,
    RewriteCandidate,
    RewritePipeline,
    RewriteRequest,
)

from backbone.torchtitan.rl.examples.countdown import calibration, trace_author
from backbone.torchtitan.rl.examples.countdown.task import (
    _random_expr,
    check_expression,
    count_solutions,
    valid_row,
)

MAX_OPERANDS = 5  # the exact solver's derivation count stays fast up to 5


# ---------------------------------------------------------------- verification


def difficulty(numbers: list[int], target: int) -> tuple[int, int]:
    """(operands, -derivations): larger is harder."""
    return (len(numbers), -count_solutions(numbers, target))


def verify(old: dict, new: dict, kind: str) -> str | None:
    """None when ``new`` is an acceptable rewrite of ``old``; else why not."""
    why = valid_row(new, max_operands=MAX_OPERANDS)
    if why:
        return why
    if not check_expression(
        str(new.get("solution", "")), new["numbers"], new["target"]
    ):
        return "stated solution does not check"
    if (
        sorted(new["numbers"]) == sorted(old["numbers"])
        and new["target"] == old["target"]
    ):
        return "unchanged"
    d_old, d_new = (
        difficulty(old["numbers"], old["target"]),
        difficulty(new["numbers"], new["target"]),
    )
    if kind == "all_pass" and not d_new > d_old:
        return f"not harder (operands, -derivations) {d_new} vs {d_old}"
    if kind == "all_fail" and not d_new < d_old:
        return f"not easier (operands, -derivations) {d_new} vs {d_old}"
    return None


# ---------------------------------------------------------------- authors


def rule_author(items: list[dict], rng: random.Random) -> dict[str, dict]:
    out = {}
    for it in items:
        nums, kind = list(it["numbers"]), it["kind"]
        if kind == "all_pass":
            if len(nums) < MAX_OPERANDS:
                nums = nums + [rng.randint(1, 100)]
            pick = min
        else:
            if len(nums) > 3:
                nums = rng.sample(nums, len(nums) - 1)
            pick = max
        cands = []
        for _ in range(80):
            val, expr = _random_expr(rng, nums)
            if val.denominator == 1 and 1 <= val <= 1000:
                cands.append((count_solutions(nums, int(val)), int(val), expr))
        if cands:
            _n, target, expr = pick(cands)
            out[it["id"]] = {
                "numbers": nums,
                "target": target,
                "solution": expr[1:-1] if expr[0] == "(" else expr,
                "change": f"rule {kind}",
            }
    return out


AUTHOR_PROMPT = """\
You write practice problems for a small language model (Qwen3-0.6B) that is being
trained with reinforcement learning on the Countdown game: given a list of
numbers and a target, write an arithmetic expression using each number exactly
once with + - * / (any parentheses) that equals the target.

The model just attempted each problem below 8 times.
- "all_pass": it solved all 8. Write a HARDER problem that still teaches the same
  game, so it gets a learning signal again. Make it need more search, not just
  bigger numbers: add one more number, or choose a target that can only be
  reached in few ways (needs a multiplication or division, or a non-obvious
  intermediate value). Its passing answer is shown.
- "all_fail": it solved none. Write an EASIER problem that keeps the core skill
  but is within reach: drop a number, or choose a target with many derivations
  (reachable mostly by addition/subtraction). Its failing answers are shown;
  use them to see where it goes wrong (e.g. it ignores a number, reuses one, or
  gets the arithmetic wrong).

Hard rules for every problem you write:
- 3 to 5 numbers, each an integer from 1 to 100 (repeats allowed);
- the target is an integer from 1 to 1000;
- the problem must be solvable; give one solution expression that uses every
  number exactly once and evaluates exactly to the target. Check your arithmetic.
- harder means: more numbers than the original, or the same count with fewer ways
  to reach the target. Easier means the reverse. Rewrites that do not move in
  the asked direction are rejected by an exact solver.

Problems:
{items}

Reply with only a JSON array, one object per problem, no prose:
[{{"id": "<id>", "numbers": [...], "target": <int>, "solution": "<expression>",
  "change": "<one short phrase>"}}]
"""


def _parse_json_array(text: str) -> list[dict]:
    data = parse_json_payload(text)
    if isinstance(data, list):
        return [d for d in data if isinstance(d, dict)]
    return []


def build_prompt(
    backend: str,
    items: list[dict],
    root_dir: Path,
    prompt_override: PromptOverride = None,
) -> tuple[str, str]:
    """Build ``(prompt, cli_backend)`` with optional ``prompt_override``."""
    shown = [
        {
            "id": it["id"],
            "kind": it["kind"],
            "numbers": it["numbers"],
            "target": it["target"],
            "policy_answers": it.get("answers", []),
        }
        for it in items
    ]
    if prompt_override is not None and isinstance(prompt_override, str):
        return prompt_override.format(items=json.dumps(shown, indent=1)), backend
    if backend == "calibrated":
        evidence = calibration.context(root_dir, items)
        return calibration.GUIDANCE + json.dumps(evidence, ensure_ascii=False), "codex"
    if backend == "trace":
        evidence = trace_author.memory(root_dir, items)
        for it, task in zip(items, evidence["tasks"]):
            it["past"] = task["revision_history"]
        template = (
            prompt_override if isinstance(prompt_override, str) else trace_author.PROMPT
        )
        return template + json.dumps(evidence, ensure_ascii=False), backend
    return AUTHOR_PROMPT.format(items=json.dumps(shown, indent=1)), backend


def cli_author(
    backend: str,
    items: list[dict],
    session_dir: Path,
    model: str | None,
    timeout: int,
    cli: str = "codex",
    *,
    prompt_override: PromptOverride = None,
) -> tuple[dict[str, dict], dict]:
    """Run Codex/Claude on a batch of Countdown items via ``rewrite_pipeline``."""
    prompt, resolved = build_prompt(
        backend,
        items,
        session_dir.parents[2],
        prompt_override=prompt_override,
    )
    target_cli = (
        cli if backend == "trace" else ("codex" if resolved == "codex" else backend)
    )
    if subprocess.run is not invoke_cli_author.__globals__["subprocess"].run:
        # Honor monkeypatches to countdown.author.subprocess in CPU unit tests.
        invoke_cli_author.__globals__["subprocess"] = subprocess
    text, meta = invoke_cli_author(
        target_cli, prompt, session_dir, model=model, timeout=timeout
    )
    out = {}
    for d in _parse_json_array(text):
        if "id" in d:
            out[str(d["id"])] = d
    if backend == "calibrated":
        chosen = {}
        for i, it in enumerate(items):
            decision = out.get(str(i), {})
            index = decision.get("choice")
            prediction = decision.get("predicted")
            if (
                type(index) is int
                and 0 <= index < len(it["options"])
                and type(prediction) is int
                and 0 <= prediction <= 8
            ):
                chosen[it["id"]] = dict(
                    it["options"][index],
                    predicted=prediction,
                    change="Codex selected a verified edit",
                )
        return chosen, meta
    return out, meta


# ---------------------------------------------------------------- loop


class Author:
    """Thin Countdown adapter delegating signal discovery/mix publishing to ``RewritePipeline``."""

    def __init__(
        self,
        args: argparse.Namespace,
        *,
        prompt_override: PromptOverride = None,
    ) -> None:
        self.args = args
        self.root: Path = args.root
        self.prompt_override = prompt_override
        self.pipeline = RewritePipeline(
            self.root,
            prompt_override=prompt_override,
            layout_mode="countdown",
        )
        self.dir = self.root / "author"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.dir / "state.json"
        self.state = (
            json.loads(self.state_path.read_text(encoding="utf-8"))
            if self.state_path.exists()
            else {
                "batches": 0,
                "accepted": 0,
                "rejected": 0,
                "cost_usd": 0.0,
                "by_kind": {},
            }
        )
        self.rng = random.Random(args.seed)

    def save(self) -> None:
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=1), encoding="utf-8")
        tmp.replace(self.state_path)

    def _to_item(self, req: RewriteRequest) -> dict[str, Any]:
        kind = "all_pass" if req.direction == "harder" else "all_fail"
        return {
            "id": req.task_id,
            "label": req.task_id,
            "rev": req.rev,
            "kind": kind,
            "numbers": req.row["numbers"],
            "target": req.row["target"],
            "answers": req.signal.payload.get("answers", []),
            "traces": req.traces,
        }

    def _invoke_cli(
        self, items: list[dict], session_dir: Path
    ) -> tuple[dict[str, dict], dict]:
        kwargs = (
            {"prompt_override": self.prompt_override}
            if self.prompt_override is not None
            else {}
        )

        def call(model):
            cands, meta = cli_author(
                self.args.author,
                items,
                session_dir,
                model,
                self.args.timeout,
                self.args.cli,
                **kwargs,
            )
            if meta.get("returncode"):
                raise AuthorCLIError(f"Author failed. See {session_dir}")
            return cands, meta

        model = self.args.model
        try:
            return call(model)
        except AuthorCLIError:
            if not model:
                raise
            result = call(None)
            print(
                f"[author] WARNING: --model {model} failed. Using the CLI default.",
                file=sys.stderr,
                flush=True,
            )
            self.args.model = None
            return result

    def run_batch(self, items: list[dict]) -> list[tuple[dict, dict, str]]:
        b = self.state["batches"] = self.state["batches"] + 1
        session_dir = self.dir / "sessions" / f"{b:05d}"
        if self.args.author in ("claude", "codex", "calibrated", "trace"):
            cands, meta = self._invoke_cli(items, session_dir)
        else:
            cands, meta = rule_author(items, self.rng), {}
        accepted: list[tuple[dict, dict, str]] = []
        for it in items:
            cand = cands.get(it["id"])
            if cand is None:
                continue
            if self.args.author == "calibrated" and cand not in it.get("options", []):
                continue
            new = {
                "numbers": [int(x) for x in cand["numbers"]],
                "target": int(cand["target"]),
                "solution": str(cand.get("solution", "")),
            }
            old = {"numbers": it["numbers"], "target": it["target"]}
            why = (
                trace_author.verify(old, new, it["kind"], it.get("past", []))
                if self.args.author == "trace"
                else verify(old, new, it["kind"])
            )
            if why is None:
                accepted.append((it, new, it["kind"]))
        if meta.get("cost_usd"):
            self.state["cost_usd"] += float(meta["cost_usd"])
        return accepted

    def _author_one(self, req: RewriteRequest) -> RewriteCandidate | None:
        if self.args.kinds != "both":
            kind = "all_pass" if req.direction == "harder" else "all_fail"
            if kind != self.args.kinds:
                return None
        item = self._to_item(req)
        b = self.state["batches"] = self.state["batches"] + 1
        session_dir = self.dir / "sessions" / f"{b:05d}"
        if self.args.author in ("claude", "codex", "calibrated", "trace"):
            cands, meta = self._invoke_cli([item], session_dir)
        else:
            cands, meta = rule_author([item], self.rng), {}
        if meta.get("cost_usd"):
            self.state["cost_usd"] += float(meta["cost_usd"])
        cand = cands.get(item["id"])
        if cand is None:
            return None
        if self.args.author == "calibrated" and cand not in item.get("options", []):
            return None
        row_updates = {
            "numbers": [int(x) for x in cand["numbers"]],
            "target": int(cand["target"]),
            "solution": str(cand.get("solution", "")),
        }
        return RewriteCandidate(
            row_updates=row_updates,
            metadata_updates={"past": item.get("past", [])},
            reason=str(cand.get("change") or cand.get("diagnosis") or ""),
        )

    def _verify_one(self, req: RewriteRequest, cand: RewriteCandidate) -> str | None:
        kind = "all_pass" if req.direction == "harder" else "all_fail"
        new = {
            "numbers": cand.row_updates["numbers"],
            "target": cand.row_updates["target"],
            "solution": cand.row_updates["solution"],
        }
        old = {"numbers": req.row["numbers"], "target": req.row["target"]}
        if self.args.author == "trace":
            return trace_author.verify(
                old, new, kind, cand.metadata_updates.get("past", [])
            )
        return verify(old, new, kind)

    def loop(self) -> None:
        stop_file = self.root / "trainer" / "DONE"
        while True:
            outcomes = self.pipeline.step(
                author=self._author_one,
                verifier=self._verify_one,
                prompt_override=self.prompt_override,
                limit=self.args.batch,
                max_rewrites=self.args.max_rewrites,
                parallel=self.args.parallel,
            )
            for out in outcomes:
                kind = "all_pass" if out.direction == "harder" else "all_fail"
                bucket = self.state["by_kind"].setdefault(
                    kind, {"accepted": 0, "rejected": 0}
                )
                if out.status == "accepted":
                    self.state["accepted"] += 1
                    bucket["accepted"] += 1
                elif out.status == "rejected":
                    self.state["rejected"] += 1
                    bucket["rejected"] += 1
            self.save()
            if self.args.once or stop_file.exists():
                return
            time.sleep(self.args.poll)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument(
        "--author",
        choices=["claude", "codex", "calibrated", "trace", "rule"],
        default="claude",
    )
    ap.add_argument("--model", default=None, help="CLI --model (default: CLI default)")
    ap.add_argument(
        "--cli",
        choices=["codex", "claude"],
        default="codex",
        help="agent for --author trace",
    )
    ap.add_argument("--kinds", choices=["both", "all_pass", "all_fail"], default="both")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--parallel", type=int, default=3)
    ap.add_argument("--flush-seconds", type=float, default=30.0)
    ap.add_argument("--max-rewrites", type=int, default=8, help="per task")
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--poll", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--once", action="store_true", help="one pass over current signals")
    ap.add_argument(
        "--prompt-override", default=None, help="Custom prompt template override"
    )
    args = ap.parse_args(argv)
    Author(args, prompt_override=args.prompt_override).loop()


if __name__ == "__main__":
    main(sys.argv[1:])
