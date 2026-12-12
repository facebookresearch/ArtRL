# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Countdown (Gandhi et al., 2024) as plain data: generate, solve, grade.

Torch-free on purpose: the trainer's rollouter, the task author and the tests all
import it. Generation follows the score-centering reference
(github.com/martin-marek/score-centering, ``envs/countdown.py``): random numbers
combined pairwise in a random order with random ops, re-rolled until the value is
an integer in range.

A task row (one line of the mix) is::

    {"label": "cd-00042", "numbers": [44, 19, 35, 7], "target": 98, "rev": 0,
     "origin": "seed", "solution": "(44 + 19) + 35"}

``label`` is stable across rewrites; ``rev`` goes up by one with each accepted one.
"""

from __future__ import annotations

import random
import re
from collections import Counter
from fractions import Fraction
from functools import lru_cache

OPERATIONS = ("+", "-", "*", "/")

SYSTEM_PROMPT = (
    "You are a helpful assistant. You first thinks about the reasoning process in "
    "the mind and then provides the user with the answer."
)


def instruction(numbers: list[int], target: int) -> str:
    return (
        f" Using the numbers {numbers}, create an equation that equals {target}. You "
        "can use basic arithmetic operations (+, -, *, /) and each number can only be "
        "used once. Show your work in <think> </think> tags. And return the final "
        "answer in <answer> </answer> tags, for example <answer> (1 + 2) / 3 </answer>."
    )


# ---------------------------------------------------------------- generation


def _random_expr(rng: random.Random, numbers: list[int]) -> tuple[Fraction, str]:
    items = [(Fraction(n), str(n)) for n in numbers]
    while len(items) > 1:
        i, j = rng.sample(range(len(items)), 2)
        av, ae = items[i]
        bv, be = items[j]
        op = rng.choice(OPERATIONS)
        if op == "/" and bv == 0:
            op = "+"
        val = {"+": av + bv, "-": av - bv, "*": av * bv, "/": av / bv if bv else av}[op]
        items = [items[k] for k in range(len(items)) if k not in (i, j)]
        items.append((val, f"({ae} {op} {be})"))
    return items[0]


def generate(
    rng: random.Random,
    num_operands: int = 4,
    min_number: int = 1,
    max_number: int = 100,
    max_target: int = 1000,
    max_tries: int = 200,
) -> dict:
    """One solvable instance as a row without label; re-rolls until in range."""
    for _ in range(max_tries):
        numbers = [rng.randint(min_number, max_number) for _ in range(num_operands)]
        val, expr = _random_expr(rng, numbers)
        if val.denominator == 1 and 1 <= val <= max_target:
            return {
                "numbers": numbers,
                "target": int(val),
                "solution": expr[1:-1] if expr[0] == "(" else expr,
            }
    raise RuntimeError("no in-range integer target found in max_tries")


def generate_rows(
    n: int,
    *,
    seed: int,
    prefix: str,
    num_operands: int = 4,
    max_target: int = 1000,
) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        row = generate(rng, num_operands=num_operands, max_target=max_target)
        rows.append({"label": f"{prefix}-{i:05d}", **row, "rev": 0, "origin": "seed"})
    return rows


# ---------------------------------------------------------------- solving


@lru_cache(maxsize=200_000)
def _reachable(values: tuple[Fraction, ...]) -> frozenset[Fraction]:
    """Every value an expression over all of ``values`` (each once) can take."""
    if len(values) == 1:
        return frozenset(values)
    out: set[Fraction] = set()
    n = len(values)
    # Split the multiset into two non-empty halves (each split once).
    for mask in range(1, (1 << n) - 1):
        if mask & 1 == 0:
            continue  # canonical: element 0 always on the left
        left = tuple(sorted(values[i] for i in range(n) if mask >> i & 1))
        right = tuple(sorted(values[i] for i in range(n) if not mask >> i & 1))
        for a in _reachable(left):
            for b in _reachable(right):
                out.add(a + b)
                out.add(a - b)
                out.add(b - a)
                out.add(a * b)
                if b:
                    out.add(a / b)
                if a:
                    out.add(b / a)
    return frozenset(out)


def solvable(numbers: list[int], target: int) -> bool:
    if len(numbers) > 6:
        raise ValueError("solver supports at most 6 numbers")
    return Fraction(target) in _reachable(tuple(sorted(Fraction(x) for x in numbers)))


def count_targets(numbers: list[int], max_target: int = 1000) -> int:
    """How many integer targets in 1..max_target the numbers can reach (a breadth proxy)."""
    vals = _reachable(tuple(sorted(Fraction(x) for x in numbers)))
    return sum(1 for v in vals if v.denominator == 1 and 1 <= v <= max_target)


def count_solutions(numbers: list[int], target: int, cap: int = 2000) -> int:
    """Number of distinct (left-to-right binary tree, op) derivations reaching
    ``target``, capped. A rough difficulty proxy: fewer ways in is harder."""
    goal = Fraction(target)
    count = 0

    def rec(items: list[Fraction]) -> None:
        nonlocal count
        if count >= cap:
            return
        if len(items) == 1:
            if items[0] == goal:
                count += 1
            return
        n = len(items)
        for i in range(n):
            for j in range(i + 1, n):
                a, b = items[i], items[j]
                rest = [items[k] for k in range(n) if k != i and k != j]
                cands = {a + b, a - b, b - a, a * b}
                if b:
                    cands.add(a / b)
                if a:
                    cands.add(b / a)
                for v in cands:
                    rec(rest + [v])

    rec([Fraction(x) for x in numbers])
    return count


# ---------------------------------------------------------------- grading

_ALLOWED = re.compile(r"^[\d\s+\-*/().]+$")


def extract_answer(text: str) -> str | None:
    found = re.findall(r"<answer>(.*?)</answer>", text or "", re.DOTALL)
    return found[-1].strip() if found else None


def check_expression(expr: str | None, numbers: list[int], target: int) -> bool:
    """Whether ``expr`` uses each number exactly once with + - * / and equals target."""
    if not expr or not _ALLOWED.match(expr) or "**" in expr or "//" in expr:
        return False
    if Counter(int(x) for x in re.findall(r"\d+", expr)) != Counter(numbers):
        return False
    try:
        return abs(eval(expr, {"__builtins__": {}}, {}) - target) < 1e-9
    except Exception:
        return False


def score(text: str, numbers: list[int], target: int) -> float:
    """1.0 iff the last <answer> is a valid expression for (numbers, target)."""
    return 1.0 if check_expression(extract_answer(text), numbers, target) else 0.0


def valid_row(
    row: dict, *, max_operands: int = 6, max_number: int = 100, max_target: int = 1000
) -> str | None:
    """None when ``row`` is a well-formed, solvable task; else the reason it is not."""
    nums, target = row.get("numbers"), row.get("target")
    if not isinstance(nums, list) or not all(isinstance(x, int) for x in nums):
        return "numbers must be a list of integers"
    if not 3 <= len(nums) <= max_operands:
        return f"needs 3..{max_operands} numbers"
    if not all(1 <= x <= max_number for x in nums):
        return f"numbers must be in 1..{max_number}"
    if not isinstance(target, int) or not 1 <= target <= max_target:
        return f"target must be an integer in 1..{max_target}"
    if not solvable(nums, target):
        return "not solvable"
    return None
