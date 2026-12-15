# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Offline smoke tests for ``examples.quickstart_rewrite``."""

from __future__ import annotations

import json
from pathlib import Path

from examples.quickstart_rewrite.demo import run_demo


def test_quickstart_rewrite_demo_runs_offline(tmp_path: Path) -> None:
    root = tmp_path / "exp-quickstart"
    summary = run_demo(root)
    assert summary["initial_mix_version"] == 1
    assert summary["reloaded_mix_version"] == 2
    assert summary["rewritten_rev"] == 3
    assert summary["post_rewrite_signal"] is None

    sig = json.loads(Path(summary["signal_path"]).read_text(encoding="utf-8"))
    assert sig["task"] == "debugging_20260416_031414_002"
    assert sig["direction"] == "harder"
    assert sig["solved"] == 12
    assert sig["total"] == 12
    assert (root / "evolution" / "ledger.jsonl").is_file()


def test_rewrite_pipeline_prompt_override_and_verifier(tmp_path: Path) -> None:
    from art_rl import ArtRL
    from evolve.rewrite_pipeline import render_prompt, RewriteCandidate, RewritePipeline

    root = tmp_path / "exp-pipeline"
    pool = ArtRL.open(
        root,
        seed_tasks=[
            {"label": "t1", "prompt": "Original problem body", "metadata": {"rev": 0}},
            {"label": "t2", "prompt": "Second problem body", "metadata": {"rev": 0}},
        ],
        run="demo-run",
        seed=0,
    )
    pool.report(pool.tasks[0], rewards=[0.0, 0.0], group=1)
    pool.report(pool.tasks[1], rewards=[1.0, 1.0], group=2)

    seen_prompts: list[str] = []

    def fake_author(req):
        rendered = render_prompt(
            req,
            prompt_override='Custom override [{task_id}] dir={direction} json={{"k": 1}}:\n{prompt}',
        )
        seen_prompts.append(rendered)
        if req.task_id == "t1":
            return RewriteCandidate(prompt="BAD_CANDIDATE", reason="test reject")
        return RewriteCandidate(prompt="Updated harder t2", reason="test accept")

    def strict_verifier(_req, cand):
        if cand.prompt == "BAD_CANDIDATE":
            return (False, "failed verifier rule")
        return (True, "")

    pipeline = RewritePipeline(root)
    outcomes = pipeline.step(author=fake_author, verifier=strict_verifier)
    by_id = {o.task_id: o for o in outcomes}
    assert by_id["t1"].status == "rejected"
    assert by_id["t1"].reason == "failed verifier rule"
    assert by_id["t2"].status == "accepted"
    assert by_id["t2"].result_rev == 1
    assert by_id["t2"].mix_version == 2
    assert any(
        "Custom override [t2] dir=harder" in p and '{"k": 1}' in p for p in seen_prompts
    )
    assert (root / "evolution" / "tasks" / "t2" / "r1" / "instruction.md").read_text(
        encoding="utf-8"
    ) == "Updated harder t2"
    assert (root / "evolution" / "tasks" / "t2" / "lineage.jsonl").is_file()


def test_reproduce_presets_cover_three_scales(monkeypatch) -> None:
    from evolve.rewrite_pipeline import apply_reproduce_defaults, REPRODUCE_PRESETS

    for key in set(REPRODUCE_PRESETS["9b"]) | set(REPRODUCE_PRESETS["122b"]):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("EVOLVE_WORKERS", "16")  # caller override must win
    applied = apply_reproduce_defaults("122b")
    assert applied["EVOLVE_REWRITER"] == "opus_short"
    assert applied["EVOLVE_HARDER_CROSSCHECK"] == "1"
    assert applied["EVOLVE_PUBLISH_WEAK_AUDIT"] == "reject_defects_no_trap"
    assert "EVOLVE_WORKERS" not in applied


def test_invoke_cli_author_claude_disables_tools(tmp_path: Path, monkeypatch) -> None:
    import subprocess
    from types import SimpleNamespace

    from evolve import rewrite_pipeline as rp

    seen: dict[str, object] = {}

    def fake_run(cmd, **_kwargs):
        seen["cmd"] = cmd
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps({"result": '{"prompt": "new", "reason": "ok"}'}),
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    text, _meta = rp.invoke_cli_author("claude", "hello", tmp_path / "sess")
    cmd = list(seen["cmd"])  # type: ignore[arg-type]
    idx = cmd.index("--tools")
    assert cmd[idx + 1] == ""
    assert "new" in text


def test_cli_failure_keeps_signal_for_retry(tmp_path, monkeypatch):
    import subprocess

    import pytest

    from art_rl import ArtRL
    from evolve import rewrite_pipeline as rp

    pool = ArtRL.open(tmp_path, seed_tasks=[{"label": "t1", "prompt": "Solve"}])
    pool.report(pool.tasks[0], rewards=[0.0, 0.0])
    pipeline = rp.RewritePipeline(tmp_path)
    calls = []
    for key in ("DAYTONA_API_KEY", "TINKER_API_KEY", "WANDB_API_KEY"):
        monkeypatch.setenv(key, "unused")

    def fail(cmd, **kwargs):
        calls.append(cmd)
        assert "--ignore-user-config" in cmd and "read-only" in cmd
        assert 'cli_auth_credentials_store="auto"' in cmd and "--model" not in cmd
        assert (
            not {"DAYTONA_API_KEY", "TINKER_API_KEY", "WANDB_API_KEY"}
            & kwargs["env"].keys()
        )
        return subprocess.CompletedProcess(cmd, 1, "", "login failed")

    monkeypatch.setattr(subprocess, "run", fail)
    assert pipeline.step("codex", dry=True)[0].status == "dry"
    assert not calls
    with pytest.raises(rp.AuthorCLIError, match="codex.*status 1"):
        pipeline.step("codex")
    assert len(calls) == 1 and len(pipeline.discover_signals()) == 1
    assert not pipeline.ledger_path.exists()


def test_claude_error_envelope_is_a_failure(tmp_path, monkeypatch):
    import subprocess

    import pytest

    from evolve import rewrite_pipeline as rp

    def fail(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 0, '{"is_error":true}', "")

    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(rp.AuthorCLIError, match="claude"):
        rp.invoke_cli_author("claude", "test", tmp_path)
