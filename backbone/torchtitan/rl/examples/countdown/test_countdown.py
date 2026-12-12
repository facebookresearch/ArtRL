# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU tests for the Countdown example: grading, solver, hot reload, author."""

from __future__ import annotations

import json
import random

import pytest

from backbone.torchtitan.rl.examples.countdown import author, prepare, report
from backbone.torchtitan.rl.examples.countdown.task import (
    check_expression,
    count_solutions,
    generate,
    score,
    solvable,
)


def test_score_requires_every_number_once():
    assert score("<answer> (44 + 19) + 35 </answer>", [44, 19, 35], 98) == 1.0
    assert score("<answer> 44 + 19 </answer>", [44, 19, 35], 98) == 0.0
    assert score("<answer> 44 + 44 + 10 </answer>", [44, 19, 35], 98) == 0.0
    assert score("no tags 44 + 19 + 35", [44, 19, 35], 98) == 0.0
    assert score("<answer>2 ** 3</answer>", [2, 3], 8) == 0.0


def test_generated_problems_are_solvable_and_their_solution_checks():
    rng = random.Random(0)
    for n in (3, 4, 5):
        for _ in range(5):
            row = generate(rng, num_operands=n)
            assert solvable(row["numbers"], row["target"])
            assert check_expression(row["solution"], row["numbers"], row["target"])
            assert count_solutions(row["numbers"], row["target"]) >= 1


def test_solver_knows_unsolvable():
    assert not solvable([1, 1, 1], 100)
    assert solvable([6, 4, 2], 12)  # 6 * 4 / 2


@pytest.fixture
def root(tmp_path):
    r = tmp_path / "root"
    mix, v4, v5 = prepare.build(64, 8, 8)
    prepare.write_root(r, mix, {"val4": v4, "val5": v5})
    return r


def test_prepare_refuses_to_overwrite(root):
    with pytest.raises(SystemExit):
        prepare.write_root(root, [], {})


def test_mix_dataset_hot_reload_reinserts_rewrite(root):
    data = pytest.importorskip("backbone.torchtitan.rl.examples.countdown.data")
    ds = data.CountdownMixDataset(
        data.CountdownMixDataset.Config(
            root=str(root), reload_check_every=4, reinsert_window=8
        )
    )
    first = [next(ds) for _ in range(4)]
    rows = [
        json.loads(x) for x in (root / "mix" / "live.jsonl").read_text().splitlines()
    ]
    target = next(r for r in rows if r["label"] == first[0].label)
    target.update(numbers=[1, 2, 3], target=6, rev=1)
    (root / "mix" / "live.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows)
    )
    (root / "mix" / "version").write_text("1\n")
    later = [next(ds) for _ in range(12)]
    hits = [s for s in later if s.label == first[0].label]
    assert hits and hits[0].rev == 1 and hits[0].numbers == (1, 2, 3)
    assert ds.drain_lineage_events()[0]["replaced"] == 1


def test_verify_direction():
    old = {"numbers": [10, 20, 30, 40], "target": 100}
    harder = {
        "numbers": [10, 20, 30, 40, 7],
        "target": 107,
        "solution": "10 + 20 + 30 + 40 + 7",
    }
    easier = {"numbers": [10, 20, 30], "target": 60, "solution": "10 + 20 + 30"}
    assert author.verify(old, harder, "all_pass") is None
    assert author.verify(old, easier, "all_fail") is None
    assert "not harder" in author.verify(old, easier, "all_pass")
    bad = dict(easier, solution="10 + 20")
    assert "does not check" in author.verify(old, bad, "all_fail")


def test_rule_author_publishes_new_version(root):
    rows = [
        json.loads(x) for x in (root / "mix" / "live.jsonl").read_text().splitlines()
    ]
    with (root / "signals.jsonl").open("w") as f:
        for i, r in enumerate(rows[:6]):
            f.write(
                json.dumps(
                    {
                        "label": r["label"],
                        "rev": 0,
                        "numbers": r["numbers"],
                        "target": r["target"],
                        "kind": "all_pass" if i % 2 else "all_fail",
                        "answers": [],
                    }
                )
                + "\n"
            )
    author.main(
        [
            "--root",
            str(root),
            "--author",
            "rule",
            "--once",
            "--batch",
            "6",
            "--poll",
            "0",
        ]
    )
    state = json.loads((root / "author" / "state.json").read_text())
    assert state["accepted"] >= 4
    assert (root / "mix" / "version").read_text().strip() == "1"
    new = [
        json.loads(x) for x in (root / "mix" / "live.jsonl").read_text().splitlines()
    ]
    changed = [r for r in new if r["rev"] == 1]
    assert len(changed) == state["accepted"]
    assert all(solvable(r["numbers"], r["target"]) for r in changed)


@pytest.mark.parametrize("backend", ["codex", "claude"])
def test_cli_author(backend, monkeypatch, tmp_path):
    item = dict(id="1", numbers=[10, 20, 30, 40], target=100, kind="all_fail")
    candidate = dict(id="1", numbers=[10, 20, 30], target=60, solution="10+20+30")

    def run(cmd, **kwargs):
        assert cmd[0] == backend
        assert "--model" in cmd and "test-model" in cmd
        assert "WANDB_API_KEY" not in kwargs["env"]
        assert item["kind"] in kwargs["input"]
        result = json.dumps([candidate])
        if backend == "claude":
            result = json.dumps({"result": result, "total_cost_usd": 0.01})
        else:
            assert cmd[1] == "exec" and cmd[-1] == "-"
            assert "read-only" in cmd and "--ephemeral" in cmd
        return author.subprocess.CompletedProcess(cmd, 0, stdout=result)

    monkeypatch.setenv("WANDB_API_KEY", "test")
    monkeypatch.setattr(author.subprocess, "run", run)
    out, meta = author.cli_author(backend, [item], tmp_path, "test-model", 30)
    assert out == {"1": candidate}
    assert meta.get("cost_usd") == (0.01 if backend == "claude" else None)


def test_trained_groups_excludes_prefetch_and_untrained_rewrites(tmp_path):
    lineage = tmp_path / "trainer" / "training_lineage"
    lineage.mkdir(parents=True)
    samples = [
        {"sample_revision": name, "input": {"rev": rev}}
        for name, rev in [("seed", 0), ("changed", 1), ("pending", 2)]
    ]
    events = []
    for name, solved in [("seed", 8), ("changed", 4), ("pending", 3)]:
        fields = dict(occurrence_id=name, sample_revision=name)
        events.append(dict(fields, event="selected", solved=solved, total=8))
        if name != "pending":
            events.append(dict(fields, event="trained"))
    for kind, rows in [("samples", samples), ("events", events)]:
        (lineage / f"{kind}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows)
        )
    assert report.trained_groups(tmp_path) == dict(
        total=2, mixed=1, rewritten=1, rewritten_mixed=1
    )
