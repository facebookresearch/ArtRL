# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Check untouched workspaces, audit tasks, profile solutions and verify replays."""

import json
import math
import os
import subprocess
import time
import tomllib
from dataclasses import dataclass, replace

from evolve.recorded_solution import parse_actions, REPLAY_TRIALS
from tmax.resource_sizing import HEADROOM

from .model import audit_task, SOLVE
from .sandbox import CeilingError, episode, image

TOP = (4, 8, 10)

EMPTY_TRIALS = 3


def record(model, instruction, turns, box, deadline):
    """Use the original Terminus-2 XML protocol and require real confirmation."""
    # Importing the parser loads Harbor's agent package. Keep its price lookup local.
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    from harness.agents.terminus_xml import SafeTerminusXMLParser

    parser = SafeTerminusXMLParser()
    prompt = SOLVE.format(instruction=instruction, terminal_state=box.screen())
    history = []
    actions = []
    pending = False
    offset = 0.0
    for step in range(1, turns + 1):
        if time.monotonic() >= deadline:
            return None
        history.append({"role": "user", "content": prompt})
        response = model(history)
        history.append({"role": "assistant", "content": response})
        if time.monotonic() >= deadline:
            return None
        result = parser.parse_response(response)
        if result.error:
            pending = False
            prompt = f"ERROR: {result.error}"
            continue
        for cmd in result.commands:
            keys = cmd.keystrokes
            if len(keys) > 32000 or not math.isfinite(cmd.duration) or cmd.duration < 0:
                return None
            wait = min(cmd.duration, 60)
            if time.monotonic() + wait > deadline:
                return None
            box.send(keys, wait)
            actions.append(
                dict(
                    step_id=step,
                    offset_sec=offset,
                    kind="terminal_action",
                    keystrokes=keys,
                    duration=wait,
                )
            )
            offset += wait
        if time.monotonic() >= deadline:
            return None
        if result.is_task_complete:
            actions.append(
                dict(
                    step_id=step,
                    offset_sec=offset,
                    kind="completion_marker",
                    keystrokes="",
                    duration=0,
                )
            )
            if pending and actions[-2]["kind"] == "completion_marker":
                if not any(a["kind"] == "terminal_action" for a in actions):
                    return None
                return parse_actions(json.dumps(actions))
            pending = True
            prompt = (
                f"Current terminal state:\n{box.screen()}\n\n"
                "Are you sure you want to mark the task as complete? "
                "This will trigger your solution to be graded and you won't be able to "
                "make any further corrections. If so, include "
                "<task_complete>true</task_complete> again."
            )
        else:
            pending = False
            prompt = box.screen()
            if result.warning:
                prompt = f"Previous response had warnings:\nWARNINGS: {result.warning}\n\n{prompt}"
    return None


def replay(actions, box, deadline):
    """Play the saved actions on the same terminal interface, without a model."""
    started = time.monotonic()
    for action in actions:
        now = time.monotonic()
        # Offsets include the durations already spent in box.send().
        wait = max(0, started + action["offset_sec"] - now)
        if now + wait + action["duration"] >= deadline:
            return None
        if wait:
            time.sleep(wait)
            if time.monotonic() >= deadline:
                return None
        if action["kind"] == "terminal_action":
            box.send(action["keystrokes"], action["duration"])
    return actions if time.monotonic() < deadline else None


def allocation(peaks, floor):
    return (
        max(floor[0], min(TOP[0], math.ceil(peaks["peak_cpu_cores"]))),
        max(floor[1], math.ceil(HEADROOM * peaks["peak_ram_mb"] / 1024)),
        max(floor[2], math.ceil(HEADROOM * peaks["peak_disk_mb"] / 1024)),
    )


def declared(env, name):
    value = env.get(name + "_mb")
    if value is not None:
        return math.ceil(float(value) / 1024)
    text = str(env.get(name, "1G")).upper().rstrip("B").rstrip("I")
    if not text or text[-1] not in ("G", "M"):
        raise ValueError("unsupported resource unit")
    return math.ceil(float(text[:-1]) / {"G": 1, "M": 1024}[text[-1]])


@dataclass
class SandboxRuns:
    """Share an image and retry budget within one phase, never a container."""

    tag: str
    metadata: dict
    size: tuple[int, int, int]
    network: str
    budget: int
    timeout: int
    retry_limit: int
    retries: int = 0

    def run(self, act=None, *, replay=False):
        while True:
            try:
                return episode(
                    self.tag,
                    self.metadata,
                    self.size,
                    self.network,
                    self.budget,
                    self.timeout,
                    act,
                    collect=act is not None and not replay,
                )
            except CeilingError:
                if replay or self.size == TOP:
                    raise
                self.size = TOP
            except (subprocess.TimeoutExpired, RuntimeError):
                if self.retries >= self.retry_limit:
                    raise
                self.retries += 1


def evaluate_task(model, metadata, audit, args) -> tuple[dict | None, str]:
    """Only three explicit zero rewards may reach the first model request."""
    cfg = tomllib.loads(audit["task.toml"])
    env = cfg.get("environment", {})
    budget = int(cfg.get("agent", {}).get("timeout_sec", 900))
    timeout = int(cfg.get("verifier", {}).get("timeout_sec", 600))
    floor = (
        math.ceil(float(env.get("cpus", 1))),
        declared(env, "memory"),
        declared(env, "storage"),
    )
    if (
        min(*floor, budget, timeout) <= 0
        or max(budget, timeout) > 7200
        or any(v > cap for v, cap in zip(floor, TOP, strict=True))
    ):
        raise ValueError("unsupported task requirements")
    initial = TOP if floor[1] == TOP[1] else (1, 1, 1)
    with image(metadata) as tag:
        controls = SandboxRuns(
            tag, metadata, initial, args.network, budget, timeout, args.retries
        )
        empty_rewards = []
        for _ in range(EMPTY_TRIALS):
            try:
                _, reward, _ = controls.run()
            except CeilingError:
                return None, "empty_resource_limit"
            if reward == 1:
                return None, "empty_passed"
            if reward != 0:
                raise RuntimeError("missing empty-workspace verdict")
            empty_rewards.append(reward)

        judgment = audit_task(model, audit, metadata)
        if judgment is None:
            return None, "audit_rejected"

        # A new phase prevents the control containers from affecting the
        # solver's limits, retry budget or exported resource measurements.
        live = SandboxRuns(
            tag, metadata, initial, args.network, budget, timeout, args.retries
        )
        solution = solve(model, audit["instruction.md"], live, args)
        if solution is None:
            return None, "validation_failed"

        attempts = solution["rollout_measurements"]
        peaks = {
            field: max(
                max(p[field], p.get(field + "_full", p[field])) for p in attempts
            )
            for field in (
                "peak_cpu_cores",
                "cpu_seconds",
                "peak_ram_mb",
                "peak_disk_mb",
            )
        }
        # A capped run gives only a lower bound. A cheaper retry cannot establish
        # that the original sandbox was large enough for exploration.
        expanded = live.size != initial
        cpus, memory, disk = allocation(peaks, live.size if expanded else floor)
        if memory > TOP[1] or disk > TOP[2]:
            return None, "resource_limit"

        # Use the exported allocation for every fresh container. A larger sandbox
        # could hide a solution that will fail during training.
        checks = replace(live, size=(cpus, memory, disk), retries=0)
        actions = parse_actions(solution["solution"])
        replay_rewards = []
        while len(replay_rewards) < REPLAY_TRIALS:
            before = checks.retries
            try:
                played, reward, _ = checks.run(
                    lambda box, deadline: replay(actions, box, deadline), replay=True
                )
            except CeilingError:
                return None, "replay_resource_limit"
            if played is None:
                return None, "replay_timeout"
            if reward != 1:
                return None, "replay_failed"
            if checks.retries != before:
                # An interrupted replay breaks the consecutive pass streak.
                replay_rewards.clear()
            replay_rewards.append(reward)

    return (
        dict(
            audit_verdict=judgment["verdict"],
            audit_tier=judgment["tier"],
            audit_json=json.dumps({"audit": judgment}, sort_keys=True),
            empty_rewards=empty_rewards,
            empty_reward=max(empty_rewards),
            empty_sandbox_retries=controls.retries,
            replay_rewards=replay_rewards,
            replay_sandbox_retries=checks.retries,
            attempts=len(attempts),
            sandbox_retries=live.retries,
            expanded=expanded,
            validated_test_timeout_s=timeout,
            req_cpus=cpus,
            req_memory_mb=memory * 1024,
            est_disk_mb=disk * 1024,
            resource_source="reference_rollout",
            memory_counter=attempts[-1]["memory_counter"],
            **peaks,
            **solution,
        ),
        "accepted",
    )


def solve(model, instruction, live, args) -> dict | None:
    """Grade in place. Keep every uncensored live attempt, including wrong answers."""
    readings = []
    for _ in range(args.attempts):
        try:
            actions, reward, resources = live.run(
                lambda box, deadline: record(
                    model, instruction, args.turns, box, deadline
                )
            )
        except CeilingError:
            return None
        readings.append({**resources, "reward": reward})
        if actions and reward == 1:
            return dict(
                solution=json.dumps(actions, ensure_ascii=False),
                solution_format="terminus_tmux_actions_v1",
                rollout_reward=reward,
                rollout_measurements=readings,
            )
    return None
