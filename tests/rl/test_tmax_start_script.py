# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Exercise the startup script without GPUs or real systemd services."""

import hashlib
import os
import shutil
import signal
import subprocess
from pathlib import Path

import pytest


def unit_suffix(root):
    resolved = os.path.realpath(root)
    digest = hashlib.sha256(resolved.encode()).hexdigest()[:8]
    return f"{os.path.basename(resolved)}-{digest}"


@pytest.fixture
def starter(tmp_path):
    source = Path(__file__).resolve().parents[2] / "tmax/runbook"
    checkout = tmp_path / "checkout"
    runbook = checkout / "tmax/runbook"
    runbook.mkdir(parents=True)
    for name in ("start.sh", "rltrain.env", "unit_name.sh"):
        shutil.copy2(source / name, runbook / name)
    (runbook / "profiles").mkdir()
    (runbook / "profiles/test.env").write_text(f"TRL_TT={checkout}\n")
    root = tmp_path / "experiment"
    suffix = unit_suffix(root)
    binaries = tmp_path / "tools"
    binaries.mkdir()

    def script(path, body):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/usr/bin/env bash\nset -eu\n" + body)
        path.chmod(0o755)

    script(binaries / "sleep", "exit 0\n")
    script(
        binaries / "systemctl",
        """
echo "systemctl $*" >> "$TEST_TRACE"
case "$2" in
  show-environment) test "${NO_BUS:-0}" != 1 ;;
  is-active) test -f "$TEST_STATE/${!#}" ;;
  stop) rm "$TEST_STATE/${!#}" ;;
esac
""",
    )
    script(
        binaries / "systemd-run",
        """
echo "systemd-run" >> "$TEST_TRACE"
if [ "${FAIL_TRAIN:-0}" = 1 ]; then exit 1; fi
touch "$TEST_STATE/train-$TEST_SUFFIX"
while [ "$1" != bash ]; do shift; done
"$@"
""",
    )
    script(
        runbook / "launch_9b.sh",
        """
echo "train ${1:-start} TB=$SWE_VAL_SAMPLES K=$SWE_TB2_VAL_K eval=$SWE_NUM_EVAL_GENERATORS" >> "$TEST_TRACE"
# Detached: stay up like a trainer unless the test wants the launch to fail.
if [ -n "${TEST_DETACHED:-}" ] && [ "${1:-}" != --dry-run ]; then
    test -f "$TEST_STATE/fail-train" && exit 1
    exec /bin/sleep 30
fi
""",
    )
    script(
        checkout / "evolve/restart_evolve.sh",
        """
echo "evolve $*" >> "$TEST_TRACE"
touch "$TEST_STATE/evolve-$TEST_SUFFIX"
if [ -n "${TEST_LOOP_PID:-}" ]; then
    mkdir -p "$TRL_BASE/evolution"
    echo "$TEST_LOOP_PID" > "$TRL_BASE/evolution/loop.pid"
fi
""",
    )
    (checkout / "backbone/torchtitan/core/torchtitan").mkdir(parents=True)
    for relative in ("venv/bin/python", "experiment/bin/codex", "experiment/bin/jq"):
        script(tmp_path / relative, "exit 0\n")
    for relative in (
        "model/config.json",
        "experiment/data/mix/live.jsonl",
        "tb.jsonl",
        "synth.env",
    ):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}\n")
    config = tmp_path / "run.env"
    config.write_text(
        f"""TRL_PROFILE=test
TRL_BASE={root}
TRL_VENV={tmp_path}/venv
TRL_MODEL={tmp_path}/model
SWE_TB2_VAL_DATA={tmp_path}/tb.jsonl
SYNTH_ENV_FILE={tmp_path}/synth.env
TRL_CKPT_ROOT={tmp_path}/ckpt
RL_GPUS=0,1,2,3,4,5
SWE_VAL_SAMPLES=89
SWE_TB2_VAL_K=5
SWE_NUM_EVAL_GENERATORS=1
SWE_EVAL_GEN_DP=1
"""
    )
    state = tmp_path / "state"
    state.mkdir()
    trace = tmp_path / "trace"
    env = {
        **os.environ,
        "HOME": str(tmp_path),
        "PATH": f"{binaries}:{os.environ['PATH']}",
        "DAYTONA_API_KEY": "test-key",
        "TEST_TRACE": str(trace),
        "TEST_STATE": str(state),
        "TEST_SUFFIX": suffix,
    }

    def run(*args, **overrides):
        result = subprocess.run(
            ["bash", str(runbook / "start.sh"), str(config), *args],
            env={**env, **overrides},
            text=True,
            capture_output=True,
        )
        return result, trace.read_text()

    run.config = config
    run.root = root
    return run, state, suffix


def test_dry_run_starts_no_services(starter):
    run, _, _ = starter
    result, trace = run("--dry-run")
    assert result.returncode == 0, result.stderr
    assert "train --dry-run TB=89 K=5 eval=1" in trace
    assert "systemd-run" not in trace
    assert "evolve 2 120" not in trace


def test_start_passes_eval_config_to_trainer_and_starts_loop(starter):
    run, state, suffix = starter
    result, trace = run()
    assert result.returncode == 0, result.stderr
    assert "evolve 2 120" in trace
    assert "train start TB=89 K=5 eval=1" in trace
    assert (state / f"train-{suffix}").exists()


def test_existing_training_is_not_replaced(starter):
    run, state, suffix = starter
    (state / f"train-{suffix}").touch()
    result, trace = run()
    assert result.returncode == 2
    assert "already running" in result.stderr
    assert "systemd-run" not in trace


def test_failed_training_launch_stops_the_new_loop(starter):
    run, state, suffix = starter
    result, trace = run(FAIL_TRAIN="1")
    assert result.returncode == 1
    assert f"systemctl --user stop evolve-{suffix}" in trace
    assert not (state / f"evolve-{suffix}").exists()


def test_missing_checkpoint_root_is_refused_before_anything_starts(starter, tmp_path):
    run, state, suffix = starter
    config = tmp_path / "run.env"
    config.write_text(
        "".join(
            line
            for line in config.read_text().splitlines(True)
            if not line.startswith("TRL_CKPT_ROOT=")
        )
    )
    (tmp_path / "trace").touch()
    result, trace = run(TRL_CKPT_ROOT="", SWE_CKPT_FOLDER="", RL_RESUME_FROM="")
    assert result.returncode == 2
    assert "set TRL_CKPT_ROOT" in result.stderr
    assert trace == ""
    assert not (state / f"evolve-{suffix}").exists()


def test_missing_core_backbone_is_refused_before_the_loop_starts(starter, tmp_path):
    run, state, suffix = starter
    shutil.rmtree(tmp_path / "checkout/backbone/torchtitan/core/torchtitan")
    result, trace = run()
    assert result.returncode == 2
    assert "missing core TorchTitan" in result.stderr
    assert "evolve 2 120" not in trace
    assert not (state / f"evolve-{suffix}").exists()


def test_unit_suffix_tells_roots_with_one_basename_apart(tmp_path):
    helper = Path(__file__).resolve().parents[2] / "tmax/runbook/unit_name.sh"
    names = []
    for run in ("a", "b"):
        root = tmp_path / run / "root"
        root.mkdir(parents=True)
        out = subprocess.run(
            ["bash", "-c", f'. "{helper}"; art_rl_unit_suffix "$1"', "-", str(root)],
            check=True,
            text=True,
            capture_output=True,
        ).stdout
        assert out == unit_suffix(root)
        names.append(out)
    assert names[0] != names[1] and names[0].startswith("root-")


@pytest.fixture
def detached(starter, tmp_path):
    """start.sh on a host whose systemd user manager is unreachable."""
    run, state, suffix = starter
    # start.sh waits 2 s before it checks the trainer: a real wait, so a trainer
    # that fails at once is seen as failed.
    (tmp_path / "tools/sleep").unlink()
    # The detached trainer starts from a clean environment, as a unit would: the
    # test's own variables reach launch_9b.sh only through the run config.
    with run.config.open("a") as f:
        f.write(
            f"TEST_TRACE={tmp_path / 'trace'}\nTEST_STATE={state}\nTEST_DETACHED=1\n"
        )
    # A stand-in loop that SIGTERM stops. An earlier test in the same process can
    # leave SIGTERM blocked (train.py's signal forensics), and a blocked mask is
    # inherited across exec.
    loop = subprocess.Popen(
        ["/bin/sleep", "60"],
        start_new_session=True,
        preexec_fn=lambda: signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM}),
    )
    started = []

    def go(**overrides):
        result, trace = run(NO_BUS="1", TEST_LOOP_PID=str(loop.pid), **overrides)
        pid_file = run.root / "train.pid"
        if pid_file.exists():
            started.append(int(pid_file.read_text()))
        return result, trace

    yield go, state, loop, run.root
    for pid in started:
        try:
            os.killpg(pid, 15)
        except (ProcessLookupError, PermissionError):
            pass
    if loop.poll() is None:
        loop.kill()
    loop.wait()


def test_without_user_systemd_trainer_and_loop_start_detached(detached):
    go, _, loop, root = detached
    result, trace = go()
    assert result.returncode == 0, result.stderr
    assert "no systemd user session" in result.stdout
    assert "systemd-run" not in trace
    assert "evolve 2 120" in trace
    assert "train start TB=89 K=5 eval=1" in trace
    pid = int((root / "train.pid").read_text())
    os.kill(pid, 0)
    # Its own session, so it outlives the shell that started it.
    assert os.getsid(pid) == pid
    assert loop.poll() is None


def test_without_user_systemd_a_running_trainer_is_not_replaced(detached):
    go, _, _, root = detached
    holder = subprocess.Popen(["/bin/sleep", "60"])
    try:
        (root).mkdir(parents=True, exist_ok=True)
        (root / "train.pid").write_text(f"{holder.pid}\n")
        result, trace = go()
        assert result.returncode == 2
        assert "already running" in result.stderr
        assert "evolve 2 120" not in trace
    finally:
        holder.kill()
        holder.wait()


def test_without_user_systemd_a_failed_trainer_stops_the_new_loop(detached):
    go, state, loop, _ = detached
    (state / "fail-train").touch()
    # Wait long enough for the stub's exit to be seen even on a loaded host.
    result, _ = go(TRL_START_CHECK_S="10")
    assert result.returncode == 1, result.stdout + result.stderr
    assert loop.wait(timeout=10) is not None


def test_codex_account_needs_no_synth_env_file(starter, tmp_path):
    run, _, _ = starter
    account = tmp_path / "codex-home"
    account.mkdir()
    lines = [
        line
        for line in run.config.read_text().splitlines(True)
        if not line.startswith("SYNTH_ENV_FILE=")
    ]
    run.config.write_text(
        "".join(lines)
        + f"SWE_RETUNE_AGENT=codex\nEVOLVE_CODEX_ACCOUNT_HOME={account}\n"
    )
    (tmp_path / "trace").touch()
    result, _ = run("--dry-run", SYNTH_ENV_FILE="")
    assert result.returncode == 2
    assert "no auth.json" in result.stderr
    (account / "auth.json").write_text("{}\n")
    result, trace = run("--dry-run", SYNTH_ENV_FILE="")
    assert result.returncode == 0, result.stderr
    assert "train --dry-run" in trace


def test_claude_sign_in_without_refusal_route_needs_no_synth_env_file(
    starter, tmp_path
):
    run, _, _ = starter
    (tmp_path / "trace").touch()
    lines = [
        line
        for line in run.config.read_text().splitlines(True)
        if not line.startswith("SYNTH_ENV_FILE=")
    ]
    base = "".join(lines) + "SWE_RETUNE_AGENT=claude\nEVOLVE_CLAUDE_USE_API_KEY=0\n"
    run.config.write_text(base + "EVOLVE_CLAUDE_REFUSAL_ROUTE=1\n")
    result, _ = run("--dry-run", SYNTH_ENV_FILE="")
    assert result.returncode != 0
    run.config.write_text(base + "EVOLVE_CLAUDE_REFUSAL_ROUTE=0\n")
    result, trace = run("--dry-run", SYNTH_ENV_FILE="")
    assert result.returncode == 0, result.stderr
    assert "train --dry-run" in trace
