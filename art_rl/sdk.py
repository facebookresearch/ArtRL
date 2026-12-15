# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Lightweight, torch-free Python SDK for plugging ArtRL into any RL loop.

ArtRL decouples the RL trainer and sampler from the asynchronous Improver loop
through files under a single experiment root (see ``tmax/LAYOUT.md``):

- ``pool.sample(n)`` hot-reloads the latest published mix (``data/mix/live.jsonl``)
  and returns ``n`` task dicts.
- ``pool.report(task, rewards=..., traces=...)`` checks whether a rollout group
  is all-pass (``harder``) or all-fail (``easier``), writes rollout records under
  ``runs/<run>/rollouts/``, and atomically emits a signal JSON under
  ``runs/<run>/signals/`` for ``art-rl evolve --root <dir>`` (the async Improver)
  to consume.

Works with any RL framework (TorchTitan, Tinker, SkyRL, veRL, TRL, OpenRLHF, or a
custom loop) with zero GPU or PyTorch dependencies.
"""

from __future__ import annotations

import json
import os
import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from tmax import layout, rollout_record

__all__ = ["ArtRL"]


def _normalize_row(row: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(row)
    md = out.get("metadata")
    if not isinstance(md, dict):
        md = {}
    else:
        md = dict(md)
    md.setdefault("rev", 0)
    out["metadata"] = md
    if "label" not in out and "task_id" in out:
        out["label"] = str(out["task_id"])
    return out


def _task_id_and_rev(task: str | Mapping[str, Any]) -> tuple[str, int, str | None]:
    if isinstance(task, str):
        return task, 0, None
    label = task.get("label") or task.get("task_id") or task.get("id")
    if not label:
        raise ValueError("task dict must carry a non-empty 'label' or 'task_id'")
    md = task.get("metadata")
    rev = 0
    version: str | None = None
    if isinstance(md, Mapping):
        if md.get("rev") is not None:
            rev = int(md["rev"])
        if md.get("version") is not None:
            version = str(md["version"])
    return str(label), rev, version


def _normalize_turns(trace: Any) -> list[dict[str, Any]]:
    """Convert a user-supplied rollout trace into LAYOUT.md turn dicts."""
    if trace is None:
        return []
    if isinstance(trace, str):
        return [{"turn": 1, "raw": trace, "output": ""}]
    if isinstance(trace, Mapping):
        turn = dict(trace)
        turn.setdefault("turn", 1)
        turn.setdefault("output", "")
        return [turn]
    turns: list[dict[str, Any]] = []
    for idx, item in enumerate(trace, start=1):
        if isinstance(item, Mapping):
            entry = dict(item)
            entry.setdefault("turn", idx)
            entry.setdefault("output", "")
            turns.append(entry)
        else:
            turns.append({"turn": idx, "raw": str(item), "output": ""})
    return turns


def _read_seed_rows(
    seed_tasks: str | os.PathLike[str] | Sequence[Mapping[str, Any]],
) -> tuple[list[str], dict[str, Any] | None]:
    if isinstance(seed_tasks, (str, os.PathLike)):
        path = Path(seed_tasks)
        raw_rows = layout.read_jsonl(path, missing_ok=False)
        rows = [json.dumps(_normalize_row(r), ensure_ascii=False) for r in raw_rows]
        seed_mix: dict[str, Any] = {
            "path": str(path.resolve()),
            "sha256": layout.sha256_file(path),
            "inputs": None,
        }
        return rows, seed_mix
    rows = [json.dumps(_normalize_row(r), ensure_ascii=False) for r in seed_tasks]
    return rows, None


class ArtRL:
    """Trainer-side handle for an evolving ART-RL task pool."""

    def __init__(
        self,
        root: Path,
        *,
        run: str,
        harder_ratio: float = 1.0,
        easier_ratio: float = 0.0,
        reward_threshold: float = 0.5,
        seed: int | None = None,
    ) -> None:
        if not 0.0 <= easier_ratio < harder_ratio <= 1.0:
            raise ValueError(
                f"expected 0.0 <= easier_ratio ({easier_ratio}) < harder_ratio ({harder_ratio}) <= 1.0"
            )
        self.root = layout.Root(root.resolve())
        self.run = self.root.run(run)
        self.harder_ratio = float(harder_ratio)
        self.easier_ratio = float(easier_ratio)
        self.reward_threshold = float(reward_threshold)
        self._rng = random.Random(seed)
        self._tasks: list[dict[str, Any]] = []
        self._mix_version: int | None = None
        self._live_sig: tuple[int, int, int] | None = None
        self._group_counter = 0

        self._ensure_run_dir()
        self.reload()

    @classmethod
    def open(
        cls,
        root: str | os.PathLike[str],
        *,
        seed_tasks: str | os.PathLike[str] | Sequence[Mapping[str, Any]] | None = None,
        sources: Sequence[str | os.PathLike[str]] = (),
        run: str | None = None,
        purpose: str = "",
        harder_ratio: float = 1.0,
        easier_ratio: float = 0.0,
        reward_threshold: float = 0.5,
        seed: int | None = None,
    ) -> "ArtRL":
        """Open an existing experiment root, or initialize one from ``seed_tasks``.

        Args:
            root: Experiment root directory (``$ART_RL_ROOT``).
            seed_tasks: JSONL path or sequence of task dicts used to create
                ``v0001`` if ``root`` has not been initialized yet.
            sources: Optional corpus directories to symlink under ``data/sources/``.
            run: Run directory name under ``runs/`` (auto-generated when omitted).
            purpose: Optional description recorded in ``experiment.json``.
            harder_ratio: Minimum solve rate in a group that triggers a ``harder`` signal.
            easier_ratio: Maximum solve rate in a group that triggers an ``easier`` signal.
            reward_threshold: Reward strictly above this threshold counts as solved.
            seed: Optional RNG seed for ``sample()``.

        Returns:
            A ready-to-use ``ArtRL`` task pool handle.
        """
        root_path = Path(root).resolve()
        lr = layout.Root(root_path)
        if not lr.experiment_json.exists():
            if seed_tasks is None:
                raise FileNotFoundError(
                    f"{root_path} is not initialized (missing experiment.json); "
                    "pass seed_tasks=<jsonl path or list of task dicts> to initialize it."
                )
            for directory in (
                lr.data / "sources",
                lr.runs,
                lr.evals,
                lr.evolution.tasks,
                lr.logs,
            ):
                directory.mkdir(parents=True, exist_ok=True)
            rows, seed_mix = _read_seed_rows(seed_tasks)
            if not rows:
                raise ValueError("seed_tasks must contain at least one task")
            seed_version, _ = lr.mix.publish(rows)
            for src in sources:
                src_path = Path(src).resolve()
                link = lr.data / "sources" / src_path.name
                if not link.exists():
                    link.symlink_to(src_path)
            layout.write_json_atomic(
                lr.experiment_json,
                {
                    "name": root_path.name,
                    "created": layout.stamp(),
                    "profile": os.environ.get("TRL_PROFILE"),
                    "purpose": purpose,
                    "seed_mix_version": seed_version,
                    "seed_mix": seed_mix,
                    "forked_from": None,
                },
            )
        run_name = run or lr.new_run_name("sdk")
        return cls(
            root_path,
            run=run_name,
            harder_ratio=harder_ratio,
            easier_ratio=easier_ratio,
            reward_threshold=reward_threshold,
            seed=seed,
        )

    def _ensure_run_dir(self) -> None:
        self.run.path.mkdir(parents=True, exist_ok=True)
        self.run.signals.mkdir(parents=True, exist_ok=True)
        self.run.rollouts.mkdir(parents=True, exist_ok=True)
        if not self.run.launch_json.exists():
            live = self.root.mix.live_version()
            mix_version = live[0] if live else None
            mix_path = live[1] if live else None
            if mix_path is not None and not self.run.inputs_mix.exists():
                layout.link_or_copy(mix_path, self.run.inputs_mix)
            layout.write_json_atomic(
                self.run.launch_json,
                {
                    "run": self.run.name,
                    "created": layout.stamp(),
                    "mix_version": mix_version,
                    "mix_sha256": (
                        layout.sha256_file(mix_path) if mix_path is not None else None
                    ),
                    "sdk": True,
                },
            )

    @property
    def tasks(self) -> list[dict[str, Any]]:
        """Current task rows loaded from ``data/mix/live.jsonl``."""
        return list(self._tasks)

    @property
    def mix_version(self) -> int | None:
        """Version number of the currently loaded mix (``v1``, ``v2``, ...)."""
        return self._mix_version

    def __len__(self) -> int:
        return len(self._tasks)

    def reload(self) -> bool:
        """Reload ``data/mix/live.jsonl`` if a newer mix version has been published.

        Returns:
            ``True`` if tasks were loaded or updated, ``False`` if unchanged.
        """
        live_path = self.root.mix.live
        if not live_path.exists():
            return False
        st = live_path.stat()
        sig = (st.st_ino, st.st_mtime_ns, st.st_size)
        if self._live_sig == sig and self._tasks:
            return False
        text = self.root.mix.read_live()
        parsed = [json.loads(line) for line in text.splitlines() if line.strip()]
        live = self.root.mix.live_version()
        self._tasks = parsed
        self._mix_version = live[0] if live else self._mix_version
        self._live_sig = sig
        return True

    def get(self, task_id: str, *, reload: bool = False) -> dict[str, Any] | None:
        """Return the current row matching ``task_id``, optionally reloading first."""
        if reload:
            self.reload()
        for row in self._tasks:
            row_id = row.get("label") or row.get("task_id") or row.get("id")
            if row_id is not None and str(row_id) == task_id:
                return dict(row)
        return None

    def sync(
        self,
        tasks: Sequence[str | Mapping[str, Any]],
        *,
        reload: bool = True,
    ) -> list[dict[str, Any]]:
        """Hot-reload ``data/mix/live.jsonl`` and return latest rows for ``tasks``.

        External trainers keeping their own batch/DataLoader order can pass their
        current task dicts or IDs to pick up rewritten revisions in place.
        """
        if reload:
            self.reload()
        by_id: dict[str, dict[str, Any]] = {}
        for row in self._tasks:
            row_id = row.get("label") or row.get("task_id") or row.get("id")
            if row_id is not None:
                by_id[str(row_id)] = row
        out: list[dict[str, Any]] = []
        for item in tasks:
            tid, _, _ = _task_id_and_rev(item)
            if tid in by_id:
                out.append(dict(by_id[tid]))
            elif isinstance(item, Mapping):
                out.append(dict(item))
            else:
                raise KeyError(
                    f"task {tid!r} not found in live mix {self.root.mix.live}"
                )
        return out

    def sample(self, n: int, *, reload: bool = True) -> list[dict[str, Any]]:
        """Sample ``n`` tasks from the live pool, hot-reloading first by default.

        Args:
            n: Number of tasks to return.
            reload: Check for newly published mix versions before sampling.

        Returns:
            A list of ``n`` task dicts.
        """
        if n < 0:
            raise ValueError("n must be non-negative")
        if reload:
            self.reload()
        if n == 0:
            return []
        if not self._tasks:
            raise RuntimeError(f"no tasks found in {self.root.mix.live}")
        if n <= len(self._tasks):
            return [dict(t) for t in self._rng.sample(self._tasks, n)]
        picks = [dict(self._rng.choice(self._tasks)) for _ in range(n)]
        return picks

    def report(
        self,
        task: str | Mapping[str, Any],
        rewards: Sequence[float | int | bool],
        *,
        traces: Sequence[Any] | None = None,
        group: int | None = None,
        agent: str = "custom",
        infra_failed: Sequence[bool] | None = None,
        statuses: Sequence[str] | None = None,
        finish_reasons: Sequence[str] | None = None,
    ) -> Path | None:
        """Report a rollout group's rewards (and optional traces) for one task.

        Mixed groups carry gradient and emit no rewrite signal (returns ``None``).
        All-pass groups emit a ``harder`` signal; all-fail groups emit an
        ``easier`` signal under ``runs/<run>/signals/``. Attempts marked
        ``infra_failed=True`` (or status ``"error"`` / ``"infra_failed"``) are
        excluded from difficulty scoring so container crashes never emit fake
        ``easier`` signals.

        Args:
            task: Task dict returned by ``sample()`` or task ID string.
            rewards: Per-attempt rewards for the group.
            traces: Optional per-attempt rollout traces (string or list of turn dicts).
            group: Optional integer group ID (monotonically assigned when omitted).
            agent: Harness/agent name stamped on rollout record headers.
            infra_failed: Optional per-attempt boolean flags excluding crashed attempts.
            statuses: Optional per-attempt status strings (e.g. ``"completed"``, ``"error"``).
            finish_reasons: Per-attempt termination reasons for recorded traces.
                Only ``"submit"`` on a non-failed attempt marks it as submitted.
                If omitted, all non-failed attempts default to ``"submit"`` as before.

        Returns:
            Path to the written signal JSON, or ``None`` if the group is mixed or unscored.
        """
        if not rewards:
            raise ValueError("rewards must be non-empty")
        if traces is not None and len(traces) != len(rewards):
            raise ValueError(
                f"len(traces) ({len(traces)}) must equal len(rewards) ({len(rewards)})"
            )
        if infra_failed is not None and len(infra_failed) != len(rewards):
            raise ValueError(
                f"len(infra_failed) ({len(infra_failed)}) must equal len(rewards) ({len(rewards)})"
            )
        if statuses is not None and len(statuses) != len(rewards):
            raise ValueError(
                f"len(statuses) ({len(statuses)}) must equal len(rewards) ({len(rewards)})"
            )
        if finish_reasons is not None and len(finish_reasons) != len(rewards):
            raise ValueError(
                f"len(finish_reasons) ({len(finish_reasons)}) must equal len(rewards) ({len(rewards)})"
            )
        task_id, rev, version = _task_id_and_rev(task)
        failed_flags = [
            bool(infra_failed[i])
            if infra_failed is not None
            else (
                str(statuses[i]).lower() in ("error", "infra_failed")
                if statuses is not None
                else False
            )
            for i in range(len(rewards))
        ]
        scored_rewards = [r for r, failed in zip(rewards, failed_flags) if not failed]
        if not scored_rewards:
            return None
        total = len(scored_rewards)
        solved = sum(1 for r in scored_rewards if float(r) > self.reward_threshold)
        rate = solved / total

        if rate >= self.harder_ratio:
            direction = "harder"
        elif rate <= self.easier_ratio:
            direction = "easier"
        else:
            return None

        if group is None:
            self._group_counter += 1
            group_id = self._group_counter
        else:
            group_id = int(group)

        attempt_paths: list[str] = []
        if traces is not None:
            now = layout.stamp()
            for idx, (reward, trace, failed) in enumerate(
                zip(rewards, traces, failed_flags)
            ):
                rec_path = self.run.rollout_record(task_id, group_id, idx)
                turns = _normalize_turns(trace)
                status = (
                    str(statuses[idx])
                    if statuses is not None
                    else ("error" if failed else "completed")
                )
                reason = (
                    finish_reasons[idx]
                    if finish_reasons is not None
                    else ("error" if failed else "submit")
                )
                header = {
                    "task": task_id,
                    "rev": rev,
                    "version": version,
                    "run": self.run.name,
                    "group": group_id,
                    "rollout": idx,
                    "reward": float(reward),
                    "status": status,
                    "finish_reason": reason,
                    "submitted": not failed and reason == "submit",
                    "format_errors": 0,
                    "infra_failed": failed,
                    "error": "infra_failed" if failed else "",
                    "turns": len(turns),
                    "started": now,
                    "agent": agent,
                }
                rollout_record.write_record(rec_path, header, turns)
                attempt_paths.append(str(rec_path.relative_to(self.run.path)))

        sig_path = self.run.signal(task_id, group_id)
        payload: dict[str, Any] = {
            "task": task_id,
            "rev": rev,
            "version": version,
            "run": self.run.name,
            "group": group_id,
            "direction": direction,
            "solved": solved,
            "total": total,
            "created": layout.stamp(),
            "attempts": attempt_paths,
        }
        layout.write_json_atomic(sig_path, payload)
        return sig_path

    def status(self) -> dict[str, Any]:
        """Return a snapshot of the pool, pending signals, and evolve status."""
        evo_status: dict[str, Any] | None = None
        if self.root.evolution.status.exists():
            try:
                evo_status = json.loads(
                    self.root.evolution.status.read_text(encoding="utf-8")
                )
            except (OSError, ValueError):
                evo_status = None
        return {
            "root": str(self.root.path),
            "run": self.run.name,
            "mix_version": self._mix_version,
            "num_tasks": len(self._tasks),
            "pending_signals": len(self.run.signal_files()),
            "evolution": evo_status,
        }
