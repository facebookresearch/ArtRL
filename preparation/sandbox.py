# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Run each trial in a fresh Linux container and retain only live solution readings."""

import asyncio
import base64
import json
import re
import subprocess
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from tmax.grading import grade_tmax, seed_workspace
from tmax.integrity_baseline import capture_baseline


class CeilingError(Exception):
    """A resource ceiling censored this attempt."""


def docker(*args, timeout=60, data=None, check=True):
    result = subprocess.run(
        ["docker", *args], input=data, capture_output=True, timeout=timeout, check=False
    )
    if result.returncode and check:
        # Never include container commands, task data or verifier output in errors.
        raise RuntimeError(f"docker {args[0]} failed ({result.returncode})")
    return result


@contextmanager
def image(metadata):
    """Only send the context that training will have, never the checkout."""
    tag = "local-calibforge-" + uuid.uuid4().hex
    with tempfile.TemporaryDirectory() as temp:
        for name, data in metadata.get("build_context", {}).items():
            path = Path(temp) / name
            if not path.resolve().is_relative_to(Path(temp).resolve()):
                raise ValueError("unsafe build context")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(base64.b64decode(data, validate=True))
        docker(
            "build",
            "-q",
            "-t",
            tag,
            "-f",
            "-",
            temp,
            data=metadata["dockerfile"].encode(),
            timeout=1200,
        )
    try:
        yield tag
    finally:
        docker("image", "rm", tag, check=False)


class Meter:
    """Measure the same sandbox before grading and again after grading."""

    def __init__(self, box, disk_gib):
        self.box = box
        self.disk_limit = disk_gib * 1024**3
        self.cores = 0.0
        self.disk = self.current_peak = self.samples = 0
        self.last = None
        self.before_grade = None
        self.failure = None
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.watch, daemon=True)

    def start(self):
        pid = docker("inspect", "--format", "{{.State.Pid}}", self.box.name).stdout
        path = Path(f"/proc/{int(pid)}/cgroup").read_text()
        entry = next((s[3:] for s in path.splitlines() if s.startswith("0::")), None)
        if not entry or entry == "/" or ".." in Path(entry).parts:
            raise RuntimeError("a private cgroup v2 is required")
        self.group = Path("/sys/fs/cgroup") / entry.lstrip("/")
        self.memory_counter = (
            "memory.peak" if (self.group / "memory.peak").exists() else "memory.current"
        )
        self.base_cpu = self.cpu_usage()
        self.base_disk = self.disk_usage()
        self.disk = self.base_disk
        self.disk_check()
        self.started = time.monotonic()

    def counters(self, name):
        return dict(
            line.split() for line in (self.group / name).read_text().splitlines()
        )

    def cpu_usage(self):
        return int(self.counters("cpu.stat")["usage_usec"])

    def disk_usage(self):
        # Include the image and seeded files. Overlay writable-layer size alone
        # misses dependencies. Never use df on the Docker host as a task peak.
        data = self.box.command(
            "du", "-sx", "--block-size=1", "/", timeout=120, check=False
        ).stdout
        fields = data.split()
        if not fields or not fields[0].isdigit() or int(fields[0]) <= 0:
            raise RuntimeError("missing disk usage counter")
        return int(fields[0])

    def disk_check(self):
        if self.disk >= self.disk_limit * 0.98:
            raise CeilingError()

    def sample(self):
        with self.lock:
            if self.failure:
                raise self.failure
            try:
                now = time.monotonic()
                cpu = self.cpu_usage()
                if self.last:
                    at, used = self.last
                    if now > at and cpu >= used:
                        self.cores = max(self.cores, (cpu - used) / 1e6 / (now - at))
                self.last = now, cpu
                self.samples += 1
                self.current_peak = max(
                    self.current_peak, int((self.group / "memory.current").read_text())
                )
                self.disk = max(self.disk, self.disk_usage())
                self.disk_check()
                peak = (
                    int((self.group / "memory.peak").read_text())
                    if self.memory_counter == "memory.peak"
                    else self.current_peak
                )
                limit = (self.group / "memory.max").read_text().strip()
                events = self.counters("memory.events")
                if int(events["oom_kill"]) or (
                    limit != "max" and peak >= int(limit) * 0.98
                ):
                    raise CeilingError()
            except (OSError, KeyError, ValueError) as exc:
                raise RuntimeError("incomplete cgroup v2 counters") from exc
            seconds = (self.cpu_usage() - self.base_cpu) / 1e6
            return dict(
                samples=self.samples,
                peak_cpu_cores=round(self.cores, 3),
                cpu_seconds=round(seconds, 2),
                cpu_avg_cores=round(
                    seconds / max(time.monotonic() - self.started, 1), 3
                ),
                peak_ram_mb=round(peak / 2**20, 1),
                peak_ram_task_mb=round(self.current_peak / 2**20, 1),
                peak_disk_mb=round(self.disk / 2**20, 1),
                disk_env_mb=round(self.base_disk / 2**20, 1),
            )

    def watch(self):
        try:
            while not self.stop.wait(1):
                self.sample()
        except Exception as error:  # noqa: BLE001 - propagate to the supervisor
            self.failure = error
            docker("kill", self.box.name, check=False)

    def finish(self, *, collect):
        self.stop.set()
        self.thread.join()
        if self.failure:
            raise self.failure
        full = self.sample()
        if not collect:
            return None
        if (
            min(
                full[k]
                for k in (
                    "cpu_seconds",
                    "peak_cpu_cores",
                    "peak_ram_mb",
                    "peak_disk_mb",
                )
            )
            <= 0
        ):
            raise RuntimeError("incomplete resource readout")
        return {
            **(self.before_grade or full),
            **{k + "_full": v for k, v in full.items()},
            "memory_counter": self.memory_counter,
        }


class Box:
    """Minimal sandbox interface for the shared grader. No host mounts or API keys."""

    def __init__(self, name):
        self.name = name

    def command(self, *args, data=None, timeout=60, check=True, env=None):
        flags = [arg for k, v in (env or {}).items() for arg in ("-e", f"{k}={v}")]
        return docker(
            "exec",
            "-i",
            *flags,
            self.name,
            *args,
            data=data,
            timeout=timeout,
            check=check,
        )

    async def exec(self, cmd, *, user="root", timeout=60, check=True, env=None):
        r = self.command("bash", "-c", cmd, timeout=timeout, check=check, env=env)
        return (
            r.returncode,
            r.stdout.decode(errors="replace"),
            r.stderr.decode(errors="replace"),
        )

    async def write_file(self, path, content, *, user="root"):
        data = content.encode() if isinstance(content, str) else content
        self.command("sh", "-c", 'cat > "$1"', "write", path, data=data)

    async def read_file(self, path, *, user="root"):
        return self.command("cat", "--", path, check=False).stdout.decode(
            errors="replace"
        )

    def send(self, keys, duration):
        if keys in ("C-c", "C-d"):
            self.command("tmux", "send-keys", "-t", "agent", keys)
        elif keys:
            self.command("tmux", "load-buffer", "-", data=keys.encode())
            self.command("tmux", "paste-buffer", "-d", "-t", "agent")
        time.sleep(duration)

    def screen(self):
        return self.command("tmux", "capture-pane", "-pt", "agent").stdout.decode(
            errors="replace"
        )[-6000:]


def episode(
    tag, metadata, size, network, budget, verifier_timeout, act, *, collect=True
):
    cpu, memory, disk = size
    name = "cf-" + uuid.uuid4().hex
    box = Box(name)
    meter = Meter(box, disk)
    workdir = metadata["workdir"]
    tmax = metadata["tmax"]
    try:
        docker(
            "run",
            "-d",
            "--name",
            name,
            "--cpus",
            str(cpu),
            "--memory",
            f"{memory}g",
            "--memory-swap",
            f"{memory}g",
            "--pids-limit",
            "512",
            "--security-opt",
            "no-new-privileges",
            "--network",
            network,
            "--user",
            "root",
            "--workdir",
            workdir,
            "--entrypoint",
            "sleep",
            tag,
            str(budget + verifier_timeout + 600),
        )
        if metadata.get("entrypoint"):
            docker("exec", "-d", name, "bash", "-c", metadata["entrypoint"])
        return asyncio.run(
            grade_episode(
                box,
                tmax,
                workdir,
                budget,
                verifier_timeout,
                act,
                meter,
                collect=collect,
            )
        )
    finally:
        docker("rm", "-fv", name, check=False)


async def grade_episode(
    box, tmax, workdir, budget, verifier_timeout, act, meter, *, collect=True
):
    await seed_workspace(box, tmax, dest=workdir)
    meter.start()
    baseline = await capture_baseline(box, tmax, workdir=workdir, timeout=60)
    meter.sample()
    meter.thread.start()
    try:
        actions, reward = await run_and_grade(
            box, tmax, workdir, budget, verifier_timeout, act, meter, baseline
        )
    finally:
        peaks = meter.finish(collect=collect and act is not None)
    return actions, reward, peaks


async def run_and_grade(
    box, tmax, workdir, budget, verifier_timeout, act, meter, baseline
):
    actions = []
    if act is not None:
        box.command(
            "tmux", "new-session", "-d", "-s", "agent", "-x", "160", "-y", "40", "bash"
        )
        actions = act(box, time.monotonic() + budget)
        if actions is None:
            # No submission. Preserve this attempt's peaks without fabricating a reward.
            return None, None
        meter.before_grade = meter.sample()
    diagnostics = {}
    reward = await grade_tmax(
        box,
        tmax,
        workdir=workdir,
        timeout_sec=verifier_timeout,
        baseline_digests=baseline,
        diagnostics=diagnostics,
        harbor_reward=True,
    )
    if "no space left" in str(diagnostics.get("tail", "")).lower():
        raise CeilingError()
    if "exit_code" not in diagnostics:
        raise RuntimeError("verifier did not run")
    # The trainer can map missing rewards to zero. An empty control needs
    # explicit evidence of a failing verdict.
    if diagnostics.get("reward_file") == "reward.json":
        try:
            verdict = json.loads(diagnostics["reward_json"])
            value = verdict.get(
                "reward", next(iter(verdict.values())) if len(verdict) == 1 else None
            )
            if type(value) not in (float, int) or value not in (0, 1):
                raise ValueError()
        except (AttributeError, ValueError, TypeError) as exc:
            raise RuntimeError("invalid reward JSON") from exc
    else:
        raw = await box.read_file(tmax["reward_path"])
        if not re.fullmatch(r"\s*(?:0(?:\.0+)?|1(?:\.0+)?)\s*", raw):
            raise RuntimeError("missing or invalid reward")
    return actions, reward
