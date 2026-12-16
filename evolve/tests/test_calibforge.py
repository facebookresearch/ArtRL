# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""No dataset, credentials or network access needed for the default tests."""

import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

import pyarrow.parquet as pq
import pytest

from preparation import __main__ as pipeline, model, rollout, source
from tmax.prepare_tmax_reaudit_data import RefuseError, verify_and_extract

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evolve"))
import preprocessing


def inputs(tmp_path):
    raw = tmp_path / "raw"
    task = raw / "multi_solver" / "example"
    (task / "environment").mkdir(parents=True)
    (task / "tests").mkdir()
    (task / "tests/test.sh").write_text(
        'if [ "$(cat /app/result)" = done ]; then echo 1; else echo 0; fi > /logs/verifier/reward.txt\n'
    )
    (task / "tests/test_outputs.py").write_text(
        "result = open('/app/result').read().strip()\nassert result == 'done'\n"
    )
    (task / "instruction.md").write_text("Write done to /app/result.\n")
    (task / "environment/Dockerfile").write_text("FROM ubuntu:24.04\nWORKDIR /app\n")
    (task / "task.toml").write_text(
        '[environment]\nmemory = "2G"\nstorage = "2G"\n[verifier]\ntimeout_sec = 60\n'
    )
    (raw / "metadata.jsonl").write_text(
        json.dumps({"task_id": task.name, "task_path": "multi_solver/example"})
    )
    held = tmp_path / "eval" / "other"
    held.mkdir(parents=True)
    (held / "instruction.md").write_text(" ".join(f"word{n}" for n in range(20)))
    return SimpleNamespace(
        raw=raw,
        holdout=held.parent,
        extra_holdout=[],
        out=tmp_path / "snapshot",
        limit=None,
        attempts=2,
        retries=2,
        turns=4,
        network="none",
    )


def accepted(task_id="example"):
    row = dict.fromkeys(model.SCHEMA["required"])
    row.update(
        task_id=task_id,
        agent="judge",
        rubric_version=model.RUBRIC,
        tier="SEED",
        verdict="CLEAN",
        core_step="write the requested file",
        assertions=["L2: result content | pass"],
        last_assert_line=2,
        expectation_source="test_only",
        excluded_material=[],
        protected_paths=[],
        evidence="assert result == 'done'",
        evidence_file="tests/test_outputs.py",
        evidence_line=2,
        reason="The verifier checks the content of the result file.",
        exploit_status="none_found",
        pass_probe="tests/test_outputs.py:2 rejects a missing or empty result",
    )
    return row


def xml(keys=None, duration=0.3, complete=False):
    cmd = (
        "" if keys is None else f'<keystrokes duration="{duration}">{keys}</keystrokes>'
    )
    return (
        "<response><analysis>Inspect.</analysis><plan>Check the result.</plan>"
        f"<commands>{cmd}</commands><task_complete>{str(complete).lower()}</task_complete></response>"
    )


class Fake:
    name = "test"
    url = "http://127.0.0.1"

    def __init__(self):
        self.calls = 0

    def __call__(self, messages, *, judge=False):
        if judge:
            assert messages[0]["content"].startswith(model.AUDIT)
            return accepted(json.loads(messages[1]["content"])["task_id"])
        assert messages[0]["role"] == "user"
        assert messages[0]["content"].startswith(model.SOLVE.split("{instruction}")[0])
        assert "reward.txt" not in str(messages)
        if len(messages) == 1:
            self.calls += 1
            if self.calls == 1:
                return xml(
                    "dd if=/dev/zero of=/app/temp bs=1M count=12 && "
                    "sleep 3 && rm /app/temp; echo wrong > /app/result\n",
                    4,
                )
            return xml("echo done > /app/result\n")
        return xml(complete=True)


@pytest.mark.skipif(
    os.environ.get("TEST_CALIBFORGE_DOCKER") != "1", reason="opt-in Linux Docker test"
)
def test_docker(tmp_path):
    args = inputs(tmp_path)
    fake = Fake()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802 - BaseHTTPRequestHandler method
            assert self.path == "/v1/chat/completions"
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            messages = body["messages"]
            judge = messages[0]["role"] == "system"
            data = fake(messages, judge=judge)
            if judge:
                data = json.dumps(data)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(
                json.dumps({"choices": [{"message": {"content": data}}]}).encode()
            )

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "preparation",
                    "--raw",
                    str(args.raw),
                    "--out",
                    str(args.out),
                    "--holdout",
                    str(args.holdout),
                    "--attempts",
                    "2",
                ],
                check=True,
                cwd=ROOT,
                env={
                    **os.environ,
                    "PREP_API_BASE": f"http://127.0.0.1:{server.server_port}/v1",
                    "PREP_MODEL": "fixture",
                    "PREP_API_KEY": "local",
                },
            )
        finally:
            server.shutdown()
            thread.join()
    (row,) = pq.read_table(args.out / "data/tasks.parquet").to_pylist()
    assert row["attempts"] == fake.calls == 2
    assert row["empty_rewards"] == [0, 0, 0]
    assert row["rollout_reward"] == 1
    assert row["replay_rewards"] == [1, 1, 1]
    first, second = row["rollout_measurements"]
    assert first["reward"] == 0 and second["reward"] == 1
    assert first["peak_disk_mb"] - first["disk_env_mb"] >= 10
    for reading in (first, second):
        assert reading["samples_full"] > reading["samples"]
        assert reading["peak_ram_mb_full"] >= reading["peak_ram_mb"]
        assert reading["peak_disk_mb_full"] >= reading["peak_disk_mb"]
    assert row["peak_disk_mb"] == first["peak_disk_mb_full"]
    assert second["peak_disk_mb"] < first["peak_disk_mb"]
    assert "temp" not in row["solution"]
    assert (
        min(
            row[k]
            for k in ("cpu_seconds", "peak_cpu_cores", "peak_ram_mb", "peak_disk_mb")
        )
        > 0
    )
    print(
        {
            k: row[k]
            for k in (
                "attempts",
                "cpu_seconds",
                "peak_cpu_cores",
                "peak_ram_mb",
                "peak_disk_mb",
                "memory_counter",
            )
        }
    )


def test_source_checks(tmp_path):
    args = inputs(tmp_path)
    task = args.raw / "multi_solver/example"
    _, audit = source.inspect_task(task)
    _, held = source.holdout_index(args.holdout)
    assert source.grams(audit["instruction.md"]).isdisjoint(held)
    audit["instruction.md"] = ", ".join(f"WORD{n}" for n in range(13))
    assert source.grams(audit["instruction.md"]) & held
    (task / "tests/fixture").write_bytes(b"Harbor-Canary")
    with pytest.raises(ValueError, match="canary"):
        source.inspect_task(task)
    for name in ["/abs", "a/../b", "a//b", "a/./b"]:
        with pytest.raises(ValueError):
            source.safe_relative(name)
    (args.raw / "metadata.jsonl").write_text(
        '{"task_path":"../example","task_id":"example"}'
    )
    with pytest.raises(ValueError):
        source.index(args.raw, None)


@pytest.fixture
def fast_clock(monkeypatch):
    # The fake terminals return immediately instead of waiting for each action.
    monkeypatch.setattr(
        rollout, "time", SimpleNamespace(monotonic=lambda: 0, sleep=lambda _: None)
    )


def test_local_pair_and_resume(tmp_path, monkeypatch, fast_clock):
    args = inputs(tmp_path)
    fake = Fake()
    monkeypatch.setattr(rollout, "image", lambda *_: nullcontext("tag"))
    sizes = []
    events = []

    def run(tag, md, size, network, budget, timeout, act, *, collect):
        sizes.append(size)
        if act is None:
            events.append("empty")
            # Control peaks must not affect the task allocation.
            return [], 0, {"peak_ram_mb": 9999, "peak_disk_mb": 9999}
        if len(sizes) == 4:
            raise RuntimeError("transient sandbox failure")
        sent = []
        box = SimpleNamespace(send=lambda k, d: sent.append((k, d)), screen=lambda: "")
        actions = act(box, float("inf"))
        if not collect:
            assert sent == [("echo done > /app/result\n", 0.3)]
            events.append("replay")
            return actions, 1, None
        success = "echo done" in str(actions)
        events.append("correct" if success else "wrong")
        return (
            actions,
            int(success),
            dict(
                peak_cpu_cores=1.6 if success else 0.2,
                cpu_seconds=12 if success else 45,
                peak_ram_mb=200 if success else 1200,
                peak_ram_mb_full=400 if success else 1700,
                peak_disk_mb=100 if success else 3100,
                memory_counter="memory.peak",
            ),
        )

    def endpoint(messages, *, judge=False):
        if judge:
            events.append("audit")
        return fake(messages, judge=judge)

    endpoint.name = fake.name
    endpoint.url = fake.url
    monkeypatch.setattr(pipeline, "Model", lambda: endpoint)
    monkeypatch.setattr(rollout, "episode", run)
    pipeline.build(args)
    pipeline.build(args)
    assert (
        json.loads((args.out / "snapshot.json").read_text())["prompts"]
        == model.prompt_identity()
    )
    assert fake.calls == 2
    assert events == ["empty"] * 3 + ["audit", "wrong", "correct"] + ["replay"] * 3
    assert sizes == [(1, 1, 1)] * 6 + [(2, 3, 4)] * 3
    assert json.loads((args.out / "snapshot.json").read_text())["replay_trials"] == 3
    cfg = json.loads((ROOT / "evolve/seeds.json").read_text())
    cfg["sources"][0]["local_dir"] = "snapshot"
    monkeypatch.setattr(
        preprocessing.subprocess,
        "check_output",
        lambda cmd, **kwargs: "" if "status" in cmd else "b" * 40,
    )
    built = preprocessing.build(cfg, tmp_path / "prepared", config_dir=tmp_path)
    assert preprocessing.build(cfg, tmp_path / "prepared", config_dir=tmp_path) == built
    assert preprocessing.verify(built)["rows"] == 1
    row = json.loads((built / "mix.jsonl").read_text())
    assert "tmux" in row["metadata"]["dockerfile"]
    assert row["metadata"]["daytona_mem_gb"] == 3
    assert row["metadata"]["daytona_disk_gb"] == 4
    assert row["metadata"]["daytona_cpu"] == 2
    peaks = row["metadata"]["resource_inputs"]
    assert peaks["resource_source"] == "reference_rollout"
    assert peaks["peak_ram_mb"] == 1700 and peaks["peak_disk_mb"] == 3100
    assert peaks["peak_cpu_cores"] == 1.6 and peaks["cpu_seconds"] == 45
    assert "echo done" not in json.dumps(row)
    actions = (
        built / "sources/calibforge/tasks/example/solution/gpt6_actions.json"
    ).read_text()
    assert rollout.parse_actions(actions)[0]["keystrokes"].startswith("echo done")
    table = pq.read_table(args.out / "data/tasks.parquet").to_pylist()
    assert set(json.loads(table[0]["audit_json"])) == {"audit"}
    assert table[0]["replay_rewards"] == [1, 1, 1]
    assert table[0]["sandbox_retries"] == 1
    assert table[0]["replay_sandbox_retries"] == 0
    assert len(table[0]["rollout_measurements"]) == 2
    table[0]["task_content_sha256"] = "0" * 64
    tar = args.out / "data/tasks.tar"
    with pytest.raises(RefuseError, match="task_content_sha256"):
        verify_and_extract(tar, table, tmp_path / "bad")
    # An old snapshot can have valid file hashes but no proof of fresh replays.
    parquet = args.out / "data/tasks.parquet"
    old = pq.read_table(parquet).drop(["replay_rewards"])
    pq.write_table(old, parquet)
    manifest = json.loads((args.out / "snapshot.json").read_text())
    manifest["files"]["data/tasks.parquet"] = pipeline.digest(parquet)
    pipeline.save(args.out / "snapshot.json", manifest)
    with pytest.raises(ValueError, match="three passing replays"):
        preprocessing.build(cfg, tmp_path / "prepared", config_dir=tmp_path)

    tar.write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest mismatch"):
        preprocessing.build(cfg, tmp_path / "prepared", config_dir=tmp_path)


@pytest.mark.parametrize("hit_on_control", [True, False])
def test_expansion_is_a_floor_only_for_live_attempts(
    tmp_path, monkeypatch, hit_on_control, fast_clock
):
    args = inputs(tmp_path)
    _, files = source.inspect_task(args.raw / "multi_solver/example")
    monkeypatch.setattr(rollout, "image", lambda *_: nullcontext("tag"))
    sizes = []

    def run(tag, md, size, network, budget, timeout, act, *, collect):
        sizes.append(size)
        if (act is None) == hit_on_control and size != rollout.TOP:
            raise rollout.CeilingError()
        if act is None:
            return [], 0, None
        actions = act(
            SimpleNamespace(send=lambda *_: None, screen=lambda: ""), float("inf")
        )
        return (
            actions,
            1,
            dict(
                peak_ram_mb=100,
                peak_disk_mb=30,
                peak_cpu_cores=0.5,
                cpu_seconds=2,
                memory_counter="memory.current",
            ),
        )

    monkeypatch.setattr(rollout, "episode", run)
    result, status = rollout.evaluate_task(
        Fake(), {"instance_id": "example"}, files, args
    )
    assert status == "accepted"
    assert result["attempts"] == 1
    assert result["peak_ram_mb"] == 100
    assert result["peak_disk_mb"] == 30
    if hit_on_control:
        assert sizes[-4] == (1, 1, 1)
        assert sizes[-3:] == [(1, 2, 2)] * 3
        assert result["req_memory_mb"] == result["est_disk_mb"] == 2048
    else:
        assert sizes[-3:] == [rollout.TOP] * 3
        assert result["req_memory_mb"] == 8192 and result["est_disk_mb"] == 10240


@pytest.mark.parametrize(
    "verdicts, expected",
    [
        ([0], "replay_failed"),
        ([1, 0], "replay_failed"),
        ([1, 1, 0], "replay_failed"),
        ([rollout.CeilingError()], "replay_resource_limit"),
        ([None], "replay_timeout"),
        ([1, RuntimeError(), 1, 1, 1], "accepted"),
        ([RuntimeError()] * 3, "infrastructure_error"),
    ],
)
def test_reference_replays(tmp_path, monkeypatch, fast_clock, verdicts, expected):
    args = inputs(tmp_path)
    _, files = source.inspect_task(args.raw / "multi_solver/example")
    monkeypatch.setattr(rollout, "image", lambda *_: nullcontext("tag"))
    states = iter(verdicts)
    calls = []
    fake = Fake()

    def run(tag, md, size, network, budget, timeout, act, *, collect):
        if act is None:
            return [], 0, None
        if collect:
            actions = act(
                SimpleNamespace(send=lambda *_: None, screen=lambda: ""), float("inf")
            )
            return (
                actions,
                int(fake.calls == 2),
                dict(
                    peak_cpu_cores=0.5,
                    cpu_seconds=1,
                    peak_ram_mb=100,
                    peak_disk_mb=200,
                    memory_counter="memory.peak",
                ),
            )
        assert (size, budget, timeout) == ((1, 2, 2), 900, 60)
        verdict = next(states)
        calls.append(verdict)
        if isinstance(verdict, Exception):
            raise verdict
        return (
            act(
                SimpleNamespace(send=lambda *_: None),
                0 if verdict is None else float("inf"),
            ),
            verdict,
            None,
        )

    monkeypatch.setattr(rollout, "episode", run)
    if expected == "infrastructure_error":
        with pytest.raises(RuntimeError):
            rollout.evaluate_task(fake, {"instance_id": "example"}, files, args)
    else:
        result, status = rollout.evaluate_task(
            fake, {"instance_id": "example"}, files, args
        )
        assert status == expected
        if expected == "accepted":
            assert result["replay_rewards"] == [1, 1, 1]
            assert result["replay_sandbox_retries"] == 1
        else:
            assert result is None
    assert fake.calls == 2
    assert calls == verdicts


def test_replay_respects_time_and_markers(monkeypatch):
    now = [100.0]
    sent = []

    def sleep(seconds):
        now[0] += seconds

    def send(keys, duration):
        sent.append((now[0], keys, duration))
        sleep(duration)

    monkeypatch.setattr(
        rollout, "time", SimpleNamespace(monotonic=lambda: now[0], sleep=sleep)
    )
    box = SimpleNamespace(send=send)
    actions = [
        dict(kind="terminal_action", offset_sec=0, keystrokes="pwd\n", duration=2),
        dict(kind="terminal_action", offset_sec=3, keystrokes="C-c", duration=1),
        dict(kind="completion_marker", offset_sec=4, keystrokes="", duration=0),
    ]
    actions.append(actions[-1])
    assert rollout.replay(actions, box, 105) == actions
    assert sent == [(100, "pwd\n", 2), (103, "C-c", 1)]
    assert now[0] == 104
    assert rollout.replay(actions, box, 105) is None
    assert len(sent) == 2


@pytest.fixture
def empty_probes(monkeypatch):
    def setup(outcomes):
        events = []
        results = iter(outcomes)

        def run(tag, md, size, network, budget, timeout, act, *, collect):
            assert act is None
            events.append("empty")
            result = next(results)
            if isinstance(result, Exception):
                raise result
            return [], result, None

        monkeypatch.setattr(rollout, "image", lambda *_: nullcontext("tag"))
        monkeypatch.setattr(rollout, "episode", run)
        return events

    return setup


def test_only_task_files_are_sent_to_the_judge(tmp_path, empty_probes):
    args = inputs(tmp_path)
    task = args.raw / "multi_solver/example"
    _, files = source.inspect_task(task)
    events = empty_probes([0, RuntimeError("sandbox failure"), 0, 0])

    def judge(messages, **options):
        assert (
            options["judge"] and messages[0]["content"] == model.AUDIT + model.TRANSPORT
        )
        events.append(json.loads(messages[1]["content"]))
        row = accepted()
        row.update(
            tier="UNSURE",
            verdict="CLEAN",
            uncertain_fact="tests/test_outputs.py:2 cannot establish a core requirement",
            pass_probe=None,
        )
        return row

    assert pipeline.candidate(task, judge, args, args.out, set()) == (
        None,
        "audit_rejected",
    )
    assert events[:-1] == ["empty"] * 4
    body = events[-1]
    assert body["files"] == {k: v for k, v in files.items() if k != "task.toml"}
    assert body["inventory"]["failing_statements"] == [{"line": 2, "kind": "assert"}]
    assert body["inventory"]["verifier"] == "tests/test_outputs.py"


@pytest.mark.parametrize("passed_on", [1, 2, 3])
def test_any_empty_pass_rejects_before_model_call(tmp_path, empty_probes, passed_on):
    args = inputs(tmp_path)
    task = args.raw / "multi_solver/example"
    events = empty_probes([0] * (passed_on - 1) + [1])
    assert pipeline.candidate(task, None, args, args.out, set()) == (
        None,
        "empty_passed",
    )
    assert events == ["empty"] * passed_on


def test_empty_infrastructure_error_cannot_count_as_zero(tmp_path, empty_probes):
    args = inputs(tmp_path)
    task = args.raw / "multi_solver/example"
    events = empty_probes([0, 0] + [RuntimeError("missing verdict")] * 3)
    with pytest.raises(RuntimeError, match="missing verdict"):
        pipeline.candidate(task, None, args, args.out, set())
    assert events == ["empty"] * 5
    assert not args.out.exists()


def test_decontaminate_verified_pool_before_packaging_and_on_resume(
    tmp_path, monkeypatch
):
    args = inputs(tmp_path)
    task = args.raw / "multi_solver/example"
    other = task.with_name("other")
    shutil.copytree(task, other)
    words = " ".join(f"match{n}" for n in range(13))
    (task / "tests/test_outputs.py").write_text(
        "result = open('/app/result').read().strip()\nassert result == 'done'\n"
    )
    (task / "instruction.md").write_text(words)
    with (args.raw / "metadata.jsonl").open("a") as stream:
        stream.write(
            "\n" + json.dumps({"task_id": "other", "task_path": "multi_solver/other"})
        )

    extra = tmp_path / "evaluation.jsonl"
    extra.write_text(json.dumps({"instruction": words.upper().replace(" ", ", ")}))
    args.extra_holdout = [extra]
    events = []

    def evaluate(model, metadata, audit, args):
        events.append(metadata["instance_id"])
        return {"solution": json.dumps([{"keystrokes": words}])}, "accepted"

    def index(root, extra):
        events.append("decontaminate")
        return source.holdout_index(root, extra)

    monkeypatch.setattr(pipeline, "Model", Fake)
    monkeypatch.setattr(pipeline, "evaluate_task", evaluate)
    monkeypatch.setattr(pipeline, "holdout_index", index)
    pipeline.build(args)
    assert events == ["example", "other", "decontaminate"]
    manifest = json.loads((args.out / "snapshot.json").read_text())
    info = manifest["decontamination"]
    assert info["verified"] == 2 and info["excluded"] == manifest["rows"] == 1
    assert len(info["sources"]) == 2
    assert words not in json.dumps(manifest).lower()
    table = args.out / "data/tasks.parquet"
    assert pq.read_table(table)["task_id"].to_pylist() == ["other"]
    with tarfile.open(args.out / "data/tasks.tar") as archive:
        assert all(name.startswith("tasks/other/") for name in archive.getnames())
    report = next((args.out / "work").glob("*/report.jsonl"))
    assert (
        json.loads(report.read_text().splitlines()[0])["status"]
        == "overlap_instruction"
    )

    # Changing only evaluation data must recheck all cached results without more rollouts.
    extra.write_text(json.dumps({"instruction": "unrelated problem"}))
    pipeline.build(args)
    assert events == ["example", "other", "decontaminate", "decontaminate"]
    assert pq.read_table(table)["task_id"].to_pylist() == ["example", "other"]


def test_instruction_boundaries_and_invalid_holdout(tmp_path):
    args = inputs(tmp_path)
    extra = tmp_path / "extra.jsonl"
    words = [f"x{i}" for i in range(13)]
    extra.write_text(
        "\n".join(
            json.dumps({"instruction": " ".join(part)})
            for part in (words[:6], words[6:])
        )
    )
    _, held = source.holdout_index(args.holdout, [extra])
    assert source.grams(" ".join(words)).isdisjoint(held)
    extra.write_text('{"question":"wrong field"}')
    with pytest.raises(ValueError, match="missing instruction"):
        source.holdout_index(args.holdout, [extra])


def test_api_retries_and_never_logs_keys(monkeypatch):
    monkeypatch.setenv("PREP_API_BASE", "https://example.invalid/v1")
    monkeypatch.setenv("PREP_MODEL", "fixture")
    monkeypatch.setenv("PREP_API_KEY", "fake-secret")
    monkeypatch.setattr(model.time, "sleep", lambda _: None)
    responses = iter([429, 503, 200, 401])

    def post(url, **kwargs):
        assert url == "https://example.invalid/v1/chat/completions"
        assert not kwargs["allow_redirects"]
        return SimpleNamespace(
            status_code=next(responses),
            json=lambda: {
                "choices": [{"message": {"content": '{"verdict":"REJECT"}'}}]
            },
        )

    monkeypatch.setattr(model.requests, "post", post)
    endpoint = model.Model()
    assert endpoint([], judge=True) == {"verdict": "REJECT"}
    with pytest.raises(model.ModelError, match="401") as error:
        endpoint([], judge=True)
    assert "fake-secret" not in str(error.value)


def test_pinned_prompts_and_verdict_contract(tmp_path):
    identity = model.prompt_identity()
    assert identity["rubric"] == "v13-harbor3"
    assert (
        identity["audit_sha256"]
        == "8ebb7fcfe2072347e2fd1b7e7b5ad9b49e7d79257ffb180311764ccf08819824"
    )
    assert (
        identity["solver_sha256"]
        == "721c0ada54921cbb7bb9f817f2306c79ff4ba3381d08be7eb97fbeb0d99d298d"
    )
    assert (
        identity["schema_sha256"]
        == "e18060a30dace643b4e50ed53d263e2ea25c6d278895ec11c0cbf072695552d3"
    )
    args = inputs(tmp_path)
    _, files = source.inspect_task(args.raw / "multi_solver/example")
    for override in (
        {"task_id": "other"},
        {"oracle_reachable": "tests/test_outputs.py:1 supplied file"},
        {"core_step": ""},
    ):
        invalid = {**accepted(), **override}
        with pytest.raises(model.ModelError):
            model.audit_task(
                lambda *a, **kw: invalid, files, {"instance_id": "example"}
            )


def test_judge_only_sees_staged_context(tmp_path):
    args = inputs(tmp_path)
    task = args.raw / "multi_solver/example"
    (task / "environment/Dockerfile").write_text("FROM scratch\nCOPY assets /app\n")
    (task / "environment/assets").mkdir()
    (task / "environment/assets/file").write_text("input")
    (task / "environment/other").write_text("do not include")
    _, files = source.inspect_task(task)
    texts, inventory = model.judge_files(files, {"assets/file": "ignored"})
    assert texts["environment/assets/file"] == "input"
    assert "environment/other" not in texts
    assert inventory["copied_files"] == [
        dict(rel="environment/assets/file", copy_line=2, text=True, bytes=5)
    ]
    assert (
        dict(
            path="/app/result",
            seen_in=["instruction.md:1", "tests/test.sh:1", "tests/test_outputs.py:1"],
        )
        in inventory["programs"]
    )


def test_terminal_batches_and_confirmation():
    sent = []
    box = SimpleNamespace(screen=lambda: "prompt>", send=lambda k, d: sent.append(k))
    commands = xml("pwd\n").replace(
        "</commands>", '<keystrokes duration="1">ls\n</keystrokes></commands>'
    )
    answers = iter([commands, xml(complete=True), xml(complete=True)])
    prompts = []

    def respond(history):
        prompts.append(history[-1]["content"])
        return next(answers)

    result = rollout.record(respond, "list files", 3, box, float("inf"))
    assert sent == ["pwd\n", "ls\n"]
    assert prompts[0] == model.SOLVE.format(
        instruction="list files", terminal_state="prompt>"
    )
    assert "Are you sure" in prompts[-1]
    assert [x["step_id"] for x in result] == [1, 1, 2, 3]
    assert (
        rollout.record(
            lambda h: xml("pwd\n", complete=True), "list files", 1, box, float("inf")
        )
        is None
    )


def test_measurement_preserves_peaks_and_detects_ceilings(tmp_path, monkeypatch):
    from preparation import sandbox

    meter = sandbox.Meter(None, 1)
    meter.group = tmp_path
    meter.started = 0
    meter.base_cpu = 1000000
    meter.base_disk = 3 * 1024**2
    meter.memory_counter = "memory.peak"
    for file, text in {
        "memory.peak": 50 * 1024**2,
        "memory.current": 12 * 1024**2,
        "memory.max": 100 * 1024**2,
        "memory.events": "oom_kill 0",
    }.items():
        (tmp_path / file).write_text(str(text))
    now = [1.0]
    monkeypatch.setattr(sandbox, "time", SimpleNamespace(monotonic=lambda: now[0]))
    (tmp_path / "cpu.stat").write_text("usage_usec 1100000")
    disk = [22 * 1024**2]
    monkeypatch.setattr(meter, "disk_usage", lambda: disk[0])
    meter.sample()
    now[0] = 2
    disk[0] = 4 * 1024**2
    (tmp_path / "cpu.stat").write_text("usage_usec 2600000")
    m = meter.sample()
    assert m["peak_cpu_cores"] == 1.5 and m["cpu_seconds"] == 1.6
    assert m["peak_ram_mb"] == 50 and m["peak_ram_task_mb"] == 12
    assert m["peak_disk_mb"] == 22 and m["disk_env_mb"] == 3
    (tmp_path / "memory.peak").write_text(str(98 * 1024**2))
    with pytest.raises(sandbox.CeilingError):
        meter.sample()
    meter.memory_counter = "memory.current"
    assert meter.sample()["peak_ram_mb"] == 12
    disk[0] = int(0.99 * 1024**3)
    with pytest.raises(sandbox.CeilingError):
        meter.sample()
