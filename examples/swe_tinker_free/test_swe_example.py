# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Offline CPU tests for ``examples/swe_tinker_free``."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from examples.swe_tinker_free import author, data, grader, prepare, report, train
from examples.swe_tinker_free.model import FREE_MODEL, require_model, TurnTrace


def test_require_model_guards_free_tier() -> None:
    assert require_model(FREE_MODEL) == FREE_MODEL
    assert require_model("Qwen/Qwen3-8B", allow_paid=True) == "Qwen/Qwen3-8B"
    with pytest.raises(SystemExit):
        require_model("Qwen/Qwen3-8B")


def test_sandbox_dockerfile_includes_user_root_for_apk() -> None:
    df = data.sandbox_dockerfile("ghcr.io/example/alpine:v1")
    assert "FROM ghcr.io/example/alpine:v1" in df
    assert "USER root" in df
    assert "apk add --no-cache grep" in df


def test_grade_patch_empty_and_mocked_sandbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "test.sh").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")

    # Empty patch must score 0.0 without creating a sandbox.
    calls: list[str] = []

    class FailSandbox:
        def __init__(self, **_kwargs):
            calls.append("created")

    monkeypatch.setattr(grader, "DaytonaSandbox", FailSandbox)
    r0, info0 = asyncio.run(
        grader.grade_patch(
            image="img",
            base_commit="abc",
            tests_dir=tests_dir,
            patch="",
            task_id="t0",
        )
    )
    assert r0 == 0.0 and info0["skipped"] == "empty_patch"
    assert calls == []

    class FakeSandbox:
        def __init__(self, **_kwargs):
            self.files: dict[str, bytes] = {}
            self.cmds: list[str] = []

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_exc):
            return False

        async def write_file(self, path: str, content: bytes) -> None:
            self.files[path] = content

        async def exec(self, cmd: str, **_kwargs):
            self.cmds.append(cmd)
            if "reward.txt" in cmd:
                return (0, "1\n", "")
            return (0, "", "")

    monkeypatch.setattr(grader, "DaytonaSandbox", FakeSandbox)
    r1, info1 = asyncio.run(
        grader.grade_patch(
            image="img",
            base_commit="abc",
            tests_dir=tests_dir,
            patch="diff --git a/x b/x\n",
            task_id="t1",
        )
    )
    assert r1 == 1.0 and info1["test_rc"] == 0


def test_prepare_dry_run_author_and_report_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tasks_dir = tmp_path / "v2" / "tasks"
    rows = []
    for idx in range(4):
        iid = f"instance_repo__p-{idx}"
        tdir = tasks_dir / iid
        (tdir / "tests").mkdir(parents=True)
        (tdir / "tests" / "test.sh").write_text("echo 1 > /logs/verifier/reward.txt\n")
        (tdir / "instruction.md").write_text(f"Fix issue {idx} cleanly.\n")
        rows.append(
            {
                "instance_id": iid,
                "repo": f"org/repo-{idx % 2}",
                "repo_language": "go" if idx % 2 == 0 else "js",
                "base_commit": f"deadbeef{idx}",
                "docker_image": f"ghcr.io/example/img:{idx}",
            }
        )

    monkeypatch.setitem(
        sys.modules,
        "datasets",
        type("FakeDS", (), {"load_dataset": staticmethod(lambda *_a, **_kw: rows)}),
    )
    train_rows, eval_rows = data.build_swebench_pro_rows(
        train_n=3, eval_n=1, languages=("go", "js"), seed=0, tasks_dir=tasks_dir
    )
    assert len(train_rows) == 3 and len(eval_rows) == 1

    root = tmp_path / "exp-swe"
    pool = prepare.write_root(root, train_rows, eval_rows)
    assert (root / "data" / "evalsets" / "heldout.jsonl").is_file()

    # Exercise trainer offline dry-run -> DPPO datum shapes.
    dry = train.dry_run(argparse.Namespace(base=str(root), groups=2, k=4, seed=0))
    assert dry["groups"] == 2 and dry["training_samples"] == 8

    # Emit an all-fail signal and rewrite via shared RewritePipeline + SWE_PROMPT_OVERRIDE.
    sample_task = pool.sample(1)[0]
    pool.report(
        sample_task,
        rewards=[0.0, 0.0, 0.0, 0.0],
        traces=[[{"turn": 1, "raw": "ls -la", "output": "ok"}] for _ in range(4)],
        group=0,
        agent="miniswe",
    )

    seen_prompts: list[str] = []

    def fake_author_cli(backend: str, prompt: str, session_dir: Path, **_kwargs):
        seen_prompts.append(prompt)
        return (
            json.dumps(
                {
                    "prompt": str(sample_task["prompt"])
                    + "\nHint: check module tests under ./pkg/.",
                    "reason": "added reproduction scoping hint",
                }
            ),
            {"seconds": 0.1},
        )

    import evolve.rewrite_pipeline as rp

    monkeypatch.setattr(rp, "invoke_cli_author", fake_author_cli)
    outcomes = author.run_author(root, author="claude", once=True, use_sandbox=False)
    assert len(outcomes) == 1 and outcomes[0].status == "accepted"
    assert "Fix issue" in seen_prompts[0]
    assert "ls -la" in seen_prompts[0]

    reloaded = pool.sample(len(pool), reload=True)
    updated = next(r for r in reloaded if r["task_id"] == sample_task["task_id"])
    assert updated["metadata"]["rev"] == 1
    assert "scoping" not in updated["prompt"] and "./pkg/" in updated["prompt"]

    # Check report rendering against the initialized root.
    txt = report.render_report([root], markdown=True)
    assert "exp-swe" in txt and "1/0" in txt


def test_swe_signal_records_actual_finishes(tmp_path: Path) -> None:
    pool = prepare.write_root(tmp_path / "exp", [{"task_id": "t", "prompt": "p"}], [])
    row = pool.sample(1)[0]
    reasons = ["hit_time_budget", "hit_max_turns", "format_error", "submit", "error"]
    group = train.GroupResult(
        row,
        7,
        [
            train.EpisodeResult(
                i, 0.0, reason, 0, 0, [], [], infra_failed=reason == "error"
            )
            for i, reason in enumerate(reasons)
        ],
    )
    signal = group.report_signal(pool)
    assert signal is not None
    payload = json.loads(signal.read_text())
    assert (payload["direction"], payload["total"]) == ("easier", 4)
    headers = [
        json.loads((pool.run.path / path).read_text().splitlines()[0])
        for path in payload["attempts"]
    ]
    assert [h["finish_reason"] for h in headers] == reasons
    assert [h["submitted"] for h in headers] == [False, False, False, True, False]
    assert headers[-1]["infra_failed"] and headers[-1]["status"] == "error"


@pytest.mark.parametrize("reward", [0.0, 1.0])
def test_swe_one_valid_attempt_never_signals(tmp_path: Path, reward: float) -> None:
    pool = prepare.write_root(tmp_path / "exp", [{"task_id": "t", "prompt": "p"}], [])
    group = train.GroupResult(
        pool.sample(1)[0],
        2,
        [
            train.EpisodeResult(0, reward, "submit", 1, 0, [], []),
            train.EpisodeResult(1, 0.0, "error", 0, 0, [], [], infra_failed=True),
        ],
    )
    assert group.kind == "unscored"
    assert group.report_signal(pool) is None
    assert not pool.run.signal_files()


def test_sdk_finish_reasons_optional_and_aligned(tmp_path: Path) -> None:
    pool = prepare.write_root(tmp_path / "exp", [{"task_id": "t", "prompt": "p"}], [])
    row = pool.sample(1)[0]
    with pytest.raises(ValueError, match="finish_reasons"):
        pool.report(row, rewards=[0, 0], finish_reasons=["submit"])
    signal = pool.report(
        row, rewards=[1, 0], traces=[[], []], infra_failed=[False, True]
    )
    assert signal is not None
    headers = [
        json.loads((pool.run.path / path).read_text().splitlines()[0])
        for path in json.loads(signal.read_text())["attempts"]
    ]
    assert [(h["finish_reason"], h["submitted"]) for h in headers] == [
        ("submit", True),
        ("error", False),
    ]


def test_training_samples_from_traces_prefix_packing_and_infra_filter() -> None:
    t0 = TurnTrace(1, [1, 2], [3, 4], [-0.1, -0.2], "ok", 5, "end_turn")
    t1 = TurnTrace(2, [1, 2, 3, 4, 5], [6, 7], [-0.3, -0.4], "done", 0, "end_turn")
    t_break = TurnTrace(2, [9, 9, 5], [6, 7], [-0.3, -0.4], "done", 0, "end_turn")
    group = train.GroupResult(
        row={"task_id": "t0", "prompt": "p", "metadata": {}},
        group=7,
        episodes=[
            train.EpisodeResult(0, 1.0, "submit", 2, 10, [t0, t1], []),
            train.EpisodeResult(1, 0.0, "hit_max_turns", 2, 0, [t0, t_break], []),
            train.EpisodeResult(2, 0.0, "error", 0, 0, [], [], infra_failed=True),
        ],
    )
    assert group.kind == "mixed"
    samples = train.training_samples_from_traces([group], policy_version=3)
    # Episode 0 packs t0+t1 into 1 TrainingSample; episode 1 breaks prefix -> 2 samples;
    # episode 2 is infra_failed -> excluded from scoring/mean (mean over {1.0, 0.0} = 0.5).
    assert len(samples) == 3
    assert samples[0].token_ids == [1, 2, 3, 4, 5, 6, 7]
    assert samples[0].loss_mask == [False, False, True, True, False, True, True]
    assert samples[0].advantage == [0.0, 0.0, 0.5, 0.5, 0.0, 0.5, 0.5]
    assert samples[1].advantage == [0.0, 0.0, -0.5, -0.5]
    assert samples[2].advantage == [0.0, 0.0, 0.0, -0.5, -0.5]


def test_run_sh_dry_run(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    proc = subprocess.run(
        [
            "bash",
            "examples/swe_tinker_free/run.sh",
            "--dry-run",
            "--smoke",
            "--base",
            str(tmp_path / "swe"),
        ],
        cwd=repo_root,
        env={**os.environ, "PY": sys.executable, "PYTHONPATH": str(repo_root)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "DRY: would prepare" in proc.stdout


def test_tinker_episode_adapter_records_real_spend_meter(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from backbone.tinker import generate as gen_mod

    from examples.swe_tinker_free.model import TinkerEpisodeAdapter

    class FakeChat:
        def render_payload(self, _system: str, _messages: list[dict]):
            return [10, 11, 12], object()

        def stop(self) -> list[int]:
            return [2]

        @staticmethod
        def parse(_parser, _tokens: list[int]):
            return "```bash\nls\n```", 4, None

    class FakeClient:
        async def sample(self, **_kwargs):
            return SimpleNamespace(
                sequences=[
                    SimpleNamespace(
                        tokens=[20, 21],
                        logprobs=[-0.1, -0.2],
                        stop_reason="stop",
                    )
                ]
            )

    meter = gen_mod.SpendMeter(
        gen_mod.Prices(0.0, 0.0, 0.0, 0.0, source="free"),
        0.0,
        tmp_path / "missing_dir" / "spend.jsonl",
    )
    adapter = TinkerEpisodeAdapter(FakeClient(), FakeChat(), meter=meter)
    out = asyncio.run(
        adapter.complete(
            "s0", {"system": "sys", "messages": [{"role": "user", "content": "hi"}]}
        )
    )
    assert out is not None and out["usage"] == {"input_tokens": 3, "output_tokens": 2}
    assert meter.tokens["prefill"] == 3 and meter.tokens["sample"] == 2


def test_tinker_episode_adapter_multi_turn_tito_packs_single_sample() -> None:
    from types import SimpleNamespace

    from examples.swe_tinker_free.model import TinkerEpisodeAdapter

    class FakeSpan:
        def __init__(self, tokens: list[int]):
            self.span = SimpleNamespace(tokens=tokens)

    class FakeChat:
        def render_spans(self, _system: str, _messages: list[dict]):
            return [FakeSpan([1, 2, 3])], "om0", object()

        def bridge_payload(
            self,
            prefix_spans,
            last_completion,
            _history_om,
            _system,
            _messages,
            _new_msgs,
        ):
            extended = list(prefix_spans) + [
                FakeSpan(list(last_completion)),
                FakeSpan([90, 91]),
            ]
            return extended, "om1", object()

        def stop(self) -> list[int]:
            return [2]

        @staticmethod
        def parse(_parser, tokens: list[int]):
            return f"tok:{len(tokens)}", 0, None

    class FakeClient:
        def __init__(self) -> None:
            self.calls: list[list[int]] = []

        async def sample(self, **kwargs):
            toks = list(kwargs["prompt"].to_ints())
            self.calls.append(toks)
            comp = [10, 11] if len(self.calls) == 1 else [20, 21]
            return SimpleNamespace(
                sequences=[
                    SimpleNamespace(
                        tokens=comp,
                        logprobs=[-0.1, -0.2],
                        stop_reason="stop",
                    )
                ]
            )

    client = FakeClient()
    adapter = TinkerEpisodeAdapter(client, FakeChat())
    msgs: list[dict] = [{"role": "user", "content": "start"}]
    out1 = asyncio.run(adapter.complete("s1", {"system": "sys", "messages": msgs}))
    assert out1 is not None
    msgs.append({"role": "assistant", "content": out1["content"][0]["text"]})
    msgs.append({"role": "user", "content": "obs"})
    out2 = asyncio.run(adapter.complete("s1", {"system": "sys", "messages": msgs}))
    assert out2 is not None

    assert client.calls[0] == [1, 2, 3]
    assert client.calls[1] == [1, 2, 3, 10, 11, 90, 91]

    group = train.GroupResult(
        row={"task_id": "t0", "prompt": "p", "metadata": {}},
        group=0,
        episodes=[
            train.EpisodeResult(0, 1.0, "submit", 2, 0, adapter.traces, []),
            train.EpisodeResult(1, 0.0, "submit", 1, 0, adapter.traces[:1], []),
        ],
    )
    samples = train.training_samples_from_traces([group], policy_version=1)
    assert len(samples) == 2
    assert samples[0].token_ids == [1, 2, 3, 10, 11, 90, 91, 20, 21]
    assert samples[0].loss_mask == [
        False,
        False,
        False,
        True,
        True,
        False,
        False,
        True,
        True,
    ]


def test_swe_author_sandbox_harder_and_easier_evolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from evolve.rewrite_pipeline import PendingSignal, RewriteCandidate, RewriteRequest

    assert author._parse_list('["a", "b"]') == ["a", "b"]
    assert author._parse_list("['x', 'y']") == ["x", "y"]

    tasks_dir = tmp_path / "v2" / "tasks"
    rows = []
    for idx in range(2):
        iid = f"instance_repo__s-{idx}"
        tdir = tasks_dir / iid / "tests"
        tdir.mkdir(parents=True)
        cfg = {
            "fail_to_pass": json.dumps([f"TestOrig{idx}a", f"TestOrig{idx}b"]),
            "pass_to_pass": "[]",
            "selected_test_files_to_run": json.dumps(["pkg/foo_test.go"]),
        }
        (tdir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        (tdir / "test_patch.patch").write_text(
            "--- a/pkg/foo_test.go\n+++ b/pkg/foo_test.go\n@@ -1 +1 @@\n+func TestOrig(){}\n",
            encoding="utf-8",
        )
        (tdir / "test.sh").write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
        (tdir / "run_script.sh").write_text("#!/bin/bash\n", encoding="utf-8")
        (tdir / "parser.py").write_text("# parser\n", encoding="utf-8")
        (tasks_dir / iid / "instruction.md").write_text(f"Solve task {idx}.\n")
        rows.append(
            {
                "instance_id": iid,
                "repo": f"org/repo-{idx}",
                "repo_language": "go",
                "base_commit": f"deadbeef{idx}",
                "docker_image": f"ghcr.io/example/img:{idx}",
            }
        )

    monkeypatch.setitem(
        sys.modules,
        "datasets",
        type("FakeDS", (), {"load_dataset": staticmethod(lambda *_a, **_kw: rows)}),
    )
    train_rows, eval_rows = data.build_swebench_pro_rows(
        train_n=2, eval_n=0, languages=("go",), seed=0, tasks_dir=tasks_dir
    )
    root = tmp_path / "exp-evolve"
    pool = prepare.write_root(root, train_rows, eval_rows)
    loaded = pool.sample(len(pool), reload=True)
    by_idx = {r["metadata"]["instance_id"]: r for r in loaded}
    r_hard = by_idx["instance_repo__s-0"]
    r_easy = by_idx["instance_repo__s-1"]

    # Reject immutable metadata mutations; accept valid updated tests_dir.
    sig_dummy = PendingSignal("s", r_hard["task_id"], 0, "harder", 4, 4, "r0", 0, {})
    bad_req = RewriteRequest(
        root, r_hard["task_id"], 0, "harder", 4, 4, r_hard, sig_dummy
    )
    ok, why = author._verify_swe_candidate(
        bad_req,
        RewriteCandidate(
            prompt=str(r_hard["prompt"]) + "\nTighter.",
            metadata_updates={"docker_image": "evil/img"},
        ),
    )
    assert not ok and "docker_image" in why

    # Report all-solved (with saved winning patch) on task 0 and all-failed on task 1.
    winning_patch = (
        "diff --git a/pkg/foo.go b/pkg/foo.go\n--- a/pkg/foo.go\n+++ b/pkg/foo.go\n"
    )
    pool.report(
        r_hard,
        rewards=[1.0, 1.0],
        traces=[
            [{"turn": 1, "raw": "patch", "output": "ok", "patch": winning_patch}],
            [{"turn": 1, "raw": "p"}],
        ],
        group=0,
        agent="miniswe",
    )
    pool.report(
        r_easy,
        rewards=[0.0, 0.0],
        traces=[
            [{"turn": 1, "raw": "ls", "output": "err"}],
            [{"turn": 1, "raw": "ls"}],
        ],
        group=1,
        agent="miniswe",
    )

    shared_lock_box: dict[str, asyncio.Lock] = {}

    class FakeEvolutionSandbox:
        def __init__(self, **_kwargs):
            self.applied_patch = False
            self.tests_cfg: dict = {}
            self.extra_file = ""

        async def __aenter__(self):
            lock = shared_lock_box.setdefault("lock", asyncio.Lock())
            async with lock:
                await asyncio.sleep(0)
            return self

        async def __aexit__(self, *_exc):
            return False

        async def write_file(self, path: str, content: bytes | str) -> None:
            raw = (
                content.decode("utf-8") if isinstance(content, bytes) else str(content)
            )
            if path == "/tests/config.json":
                self.tests_cfg = json.loads(raw)
            elif path == "/app/pkg/foo_test.go":
                self.extra_file = raw

        async def read_file(self, path: str) -> str:
            if path == "/app/pkg/foo_test.go":
                return "package pkg\nfunc TestOrig(){}\n"
            f2p = author._parse_list(self.tests_cfg.get("fail_to_pass"))
            if path == "/logs/verifier/reward.txt":
                return "0\n"
            if path == "/logs/verifier/output.json":
                statuses = [
                    {
                        "name": name,
                        "status": "PASSED"
                        if (self.applied_patch and name != "TestEvolvedEdge")
                        else "FAILED",
                    }
                    for name in f2p
                ]
                return json.dumps({"tests": statuses})
            return ""

        async def exec(self, cmd: str, **_kwargs):
            if "git apply /tmp/candidate.patch" in cmd:
                self.applied_patch = True
            elif "git reset --hard" in cmd:
                self.applied_patch = False
            if "git diff" in cmd and "-- ." in cmd:
                return (
                    0,
                    "--- a/pkg/foo_test.go\n+++ b/pkg/foo_test.go\n+func TestEvolvedEdge(){}\n",
                    "",
                )
            return (0, "", "")

    monkeypatch.setattr(author, "DaytonaSandbox", FakeEvolutionSandbox)

    def fake_cli_author(_backend: str, prompt: str, _session_dir: Path, **_kwargs):
        if "instance_repo__s-0" in prompt:
            assert "Winning student patch" in prompt
            payload = {
                "prompt": str(r_hard["prompt"]) + "\nHandle nil slice boundary too.",
                "reason": "added nil-slice edge test",
                "fail_to_pass": ["TestOrig0a", "TestOrig0b", "TestEvolvedEdge"],
                "append_to_test_file": {
                    "pkg/foo_test.go": "func TestEvolvedEdge(t *testing.T) {}"
                },
            }
        else:
            payload = {
                "prompt": str(r_easy["prompt"]) + "\nInspect pkg/foo.go edge handling.",
                "reason": "narrowed failing bundle to TestOrig1a + scoped prompt",
                "fail_to_pass": ["TestOrig1a"],
            }
        return json.dumps(payload), {"cost_usd": 0.01}

    monkeypatch.setattr(author, "invoke_cli_author", fake_cli_author)
    outcomes = author.run_author(
        root, author="claude", once=True, parallel=2, use_sandbox=True
    )
    assert len(outcomes) == 2 and all(o.status == "accepted" for o in outcomes)

    after = {
        r["metadata"]["instance_id"]: r for r in pool.sample(len(pool), reload=True)
    }
    hard1 = after["instance_repo__s-0"]
    easy1 = after["instance_repo__s-1"]
    assert hard1["metadata"]["rev"] == 1
    hard_cfg = json.loads(
        (Path(hard1["metadata"]["tests_dir"]) / "config.json").read_text()
    )
    assert "TestEvolvedEdge" in author._parse_list(hard_cfg["fail_to_pass"])
    assert (
        "TestEvolvedEdge"
        in (Path(hard1["metadata"]["tests_dir"]) / "test_patch.patch").read_text()
    )

    assert easy1["metadata"]["rev"] == 1
    easy_cfg = json.loads(
        (Path(easy1["metadata"]["tests_dir"]) / "config.json").read_text()
    )
    assert author._parse_list(easy_cfg["fail_to_pass"]) == ["TestOrig1a"]


def test_open_daytona_autodiscovery(tmp_path: Path, monkeypatch) -> None:
    import socket

    from harness.sandbox import daytona as daytona_mod

    monkeypatch.delenv("DAYTONA_API_KEY", raising=False)
    monkeypatch.delenv("DAYTONA_API_URL", raising=False)
    monkeypatch.setenv("OPEN_DAYTONA_STATE", str(tmp_path))
    monkeypatch.setattr(daytona_mod, "_API_KEY_OVERRIDE", None)

    assert daytona_mod.resolve_daytona_credentials() == (None, None, None)

    # Bind an ephemeral localhost socket mimicking open-daytona's gateway.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]
        (tmp_path / "pool.json").write_text(json.dumps({"port": port}))
        (tmp_path / "token").write_text("odt_local_test_token\n")

        key, url, src = daytona_mod.resolve_daytona_credentials()
        assert key == "odt_local_test_token"
        assert url == f"http://127.0.0.1:{port}/api"
        assert src == "open-daytona"

        # Explicit env vars always override local open-daytona auto-discovery.
        monkeypatch.setenv("DAYTONA_API_KEY", "dtn_explicit")
        key2, url2, src2 = daytona_mod.resolve_daytona_credentials()
        assert key2 == "dtn_explicit"
        assert url2 is None
        assert src2 == "env"

    # Once the local gateway stops listening, stale state files are ignored.
    monkeypatch.delenv("DAYTONA_API_KEY", raising=False)
    assert daytona_mod.resolve_daytona_credentials() == (None, None, None)
