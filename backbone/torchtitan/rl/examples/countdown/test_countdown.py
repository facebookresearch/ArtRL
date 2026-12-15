# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU tests for the Countdown example: grading, solver, hot reload, author."""

from __future__ import annotations

import argparse
import json
import random

import pytest

from backbone.torchtitan.rl.examples.countdown import author, compare, prepare, report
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
    mix, v4, v5, _ = prepare.build(64, 8, 8)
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

    assert compare.rewrite_keys(root) == {compare.key(r) for r in changed}


def test_compare_checks_superseded_rewrites(root, monkeypatch):
    fixed = root.parent / "fixed"
    first = json.loads((root / "eval/val4.jsonl").read_text().splitlines()[0])
    rows = list(map(json.loads, (root / "mix/seed.jsonl").read_text().splitlines()))
    prepare.write_root(fixed, rows, {"val4": [first]})
    label = rows[0]["label"]
    old = dict(first, label=label, rev=1)
    live = dict(rows[0], rev=2, target=123)
    (root / "mix/live.jsonl").write_text(json.dumps(live) + "\n")
    ledger = root / "author/ledger.jsonl"
    ledger.parent.mkdir(exist_ok=True)
    entries = [
        {"verdict": "accepted", "new": rows[1]},
        {"status": "rejected"},
        {"status": "superseded"},
        {"status": "accepted", "task": label, "result_rev": 1},
        {"status": "accepted", "task": label, "result_rev": 2},
    ]
    ledger.write_text("".join(json.dumps(e) + "\n" for e in entries))
    with pytest.raises(ValueError, match="Cannot check evaluation overlap"):
        compare.rewrite_keys(root)
    (root / "signals.jsonl").write_text(json.dumps(old) + "\n")
    assert compare.rewrite_keys(root) == {compare.key(r) for r in (old, live, rows[1])}
    with (root / "signals.jsonl").open("a") as stream:
        stream.write(json.dumps(dict(old, target=old["target"] + 1)) + "\n")
    with pytest.raises(ValueError, match="Conflicting"):
        compare.rewrite_keys(root)
    (root / "signals.jsonl").write_text(json.dumps(old) + "\n")
    monkeypatch.setattr(
        compare, "trained_groups", lambda _: {"total": 1, "rewritten": 1}
    )
    monkeypatch.setattr(compare, "scores", lambda *_: {compare.key(first): 1})
    with pytest.raises(ValueError, match="overlap"):
        compare.compare(fixed, root, step=1, groups=1)


@pytest.mark.parametrize("backend", ["codex", "claude"])
def test_cli_author(backend, monkeypatch, tmp_path):
    item = dict(id="1", numbers=[10, 20, 30, 40], target=100, kind="all_fail")
    candidate = dict(id="1", numbers=[10, 20, 30], target=60, solution="10+20+30")

    def run(cmd, **kwargs):
        assert cmd[0] == backend
        assert "--model" in cmd and "test-model" in cmd
        assert "WANDB_API_KEY" not in kwargs["env"]
        prompt = kwargs["input"] if kwargs.get("input") is not None else cmd[-1]
        assert item["kind"] in prompt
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


def test_calibrated_steps_keep_operands_and_exclude_previous_versions():
    edit = author.calibration
    original = dict(numbers=[90, 27, 65, 53], target=181)
    hard = dict(numbers=[90, 27, 65, 53, 3], target=252, kind="all_fail")
    choices = edit.edits(hard, [original, hard])
    assert choices and any(len(row["numbers"]) == 4 for row in choices)
    for row in choices:
        assert edit.key(row) not in {edit.key(original), edit.key(hard)}
        assert edit.level(row) < edit.level(hard)
        assert check_expression(row["solution"], row["numbers"], row["target"])
    easy = dict(numbers=[3, 4, 6, 8], target=21, kind="all_pass")
    choices = edit.edits(easy, [])
    assert choices
    for row in choices:
        assert row["numbers"] == easy["numbers"]
        assert edit.level(row) > edit.level(easy)


def test_calibrated_cli_uses_only_training_history(tmp_path, monkeypatch):
    item = dict(
        id="task", label="task", kind="all_fail", numbers=[2, 3, 5, 7, 11], target=26
    )
    peer = dict(label="peer", numbers=[2, 3, 5, 7], target=17, solved=3)
    history = dict(item, solved=0, failure_tail="MISSING_OPERAND")
    (tmp_path / "train_feedback.jsonl").write_text(
        json.dumps(history) + "\n" + json.dumps(peer) + "\n"
    )
    (tmp_path / "val_results.jsonl").write_text("VALIDATION_SECRET")

    def run(cmd, **kwargs):
        prompt = kwargs["input"] if kwargs.get("input") is not None else cmd[-1]
        assert "VALIDATION_SECRET" not in prompt
        assert "MISSING_OPERAND" in prompt and '"recent_mean": 3.0' in prompt
        assert '"label": "peer"' in prompt
        return author.subprocess.CompletedProcess(
            cmd, 0, stdout='[{"id":0, "choice":0, "predicted":4, "target":999}]'
        )

    monkeypatch.setattr(author.subprocess, "run", run)
    chosen, _ = author.cli_author(
        "calibrated", [item], tmp_path / "author/sessions/00001", None, 60
    )
    assert chosen["task"]["target"] == item["options"][0]["target"] != 999
    assert chosen["task"]["predicted"] == 4


def test_trace_author_verifies_direction_and_repeats():
    from backbone.torchtitan.rl.examples.countdown import trace_author as t

    hard = dict(numbers=[96, 42, 11, 68, 77], target=549)
    easier = dict(numbers=[96, 42, 11, 68], target=217, solution="96+42+11+68")
    assert t.verify(hard, easier, "all_fail") is None
    assert t.verify(hard, easier, "all_pass") == "not harder"
    assert t.verify(hard, easier, "all_fail", [easier]) == "repeats an earlier version"
    wrong = dict(easier, solution="96+42+11")
    assert t.verify(hard, wrong, "all_fail") == "stated solution does not check"
    six = dict(numbers=[96, 42, 11, 68, 7, 2], target=203, solution="96+42+11+68-7*2")
    assert t.verify(easier, six, "all_pass") is None
    assert t.verify(
        dict(numbers=[1, 2, 3], target=6),
        dict(numbers=[1] * 7, target=7, solution="1+1+1+1+1+1+1"),
        "all_pass",
    )


@pytest.mark.parametrize("cli", ["codex", "claude"])
def test_trace_cli_reads_rollouts_and_memory_not_validation(cli, tmp_path, monkeypatch):
    item = dict(
        id="task",
        label="task",
        rev=1,
        kind="all_fail",
        numbers=[2, 3, 5, 7, 11],
        target=26,
        traces=["STUDENT_TRACE"],
    )
    past = dict(label="task", rev=0, numbers=[2, 3, 5, 7, 11], target=30, solved=0)
    peer = dict(label="peer", numbers=[2, 3, 5, 7], target=17, solved=3)
    (tmp_path / "train_feedback.jsonl").write_text(
        json.dumps(past) + "\n" + json.dumps(peer) + "\n"
    )
    (tmp_path / "val_results.jsonl").write_text("VALIDATION_SECRET")

    def run(cmd, **kwargs):
        prompt = kwargs["input"] if kwargs.get("input") is not None else cmd[-1]
        assert "VALIDATION_SECRET" not in prompt
        assert "STUDENT_TRACE" in prompt and '"target": 30' in prompt
        assert '"mixed_peers": [{"numbers": [2, 3, 5, 7]' in prompt
        assert cmd[0] == cli
        reply = [dict(id="task", numbers=[2, 3, 5, 7], target=17, solution="2+3+5+7")]
        out = json.dumps(reply)
        if cli == "claude":
            out = json.dumps({"result": out, "total_cost_usd": 0.01})
        return author.subprocess.CompletedProcess(cmd, 0, stdout=out)

    monkeypatch.setattr(author.subprocess, "run", run)
    chosen, _ = author.cli_author(
        "trace", [item], tmp_path / "author/sessions/00001", None, 60, cli
    )
    assert chosen["task"]["target"] == 17 and item["past"][0]["target"] == 30


def test_countdown_author_supports_prompt_override(tmp_path, monkeypatch):
    item = dict(id="1", label="1", rev=0, kind="all_pass", numbers=[2, 3, 4], target=24)
    seen = []

    def fake_run(cmd, **kwargs):
        seen.append(kwargs["input"])
        return author.subprocess.CompletedProcess(
            cmd,
            0,
            stdout=json.dumps(
                [
                    {
                        "id": "1",
                        "numbers": [2, 3, 4, 5],
                        "target": 29,
                        "solution": "2+3+4*6",
                    }
                ]
            ),
        )

    monkeypatch.setattr(author.subprocess, "run", fake_run)
    author.cli_author(
        "codex",
        [item],
        tmp_path / "author/sessions/00002",
        None,
        30,
        prompt_override="CUSTOM_COUNTDOWN_HEURISTIC {items}",
    )
    assert seen and "CUSTOM_COUNTDOWN_HEURISTIC" in seen[0]


def test_author_falls_back_to_cli_default_model(tmp_path, monkeypatch):
    calls = []

    def fake_cli_author(backend, items, session, model, timeout, cli):
        calls.append(model)
        return {}, {"returncode": 1 if model else 0}

    monkeypatch.setattr(author, "cli_author", fake_cli_author)
    args = argparse.Namespace(
        root=tmp_path,
        author="trace",
        model="retired-model",
        timeout=1,
        cli="codex",
        seed=0,
    )
    a = author.Author(args)
    a.run_batch([])
    a.run_batch([])
    # one failed pinned call, one retry on the default, then the default only
    assert calls == ["retired-model", None, None]
    assert args.model is None
