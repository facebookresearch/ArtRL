# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Countdown datasets for the trainer.

``CountdownMixDataset`` serves the training pool from ``<root>/mix/live.jsonl``.
Fixed-task RL and ART-RL use the same class on the same seed pool; the only
difference is whether a task author rewrites the mix while the run trains.

Hot reload: every ``reload_check_every`` draws the dataset reads
``<root>/mix/version``; when it moved, it re-reads the mix and replaces each row
whose ``rev`` went up, keeping the row's place in the epoch order. A replaced
task is also queued for re-insertion and served again within ``reinsert_window``
draws, so a rewrite reaches training in a few steps instead of one epoch later
(the delay that otherwise makes the method need many epochs). Re-insertions are
extra draws: the number of groups per step is unchanged, they take the slot of a
regular draw that is then served next.
"""

from __future__ import annotations

import json
import random
from collections import deque
from dataclasses import dataclass
from pathlib import Path

from torchtitan.config import Configurable


@dataclass(frozen=True, kw_only=True, slots=True)
class CountdownSample:
    numbers: tuple[int, ...]
    target: int
    label: str = ""
    rev: int = 0
    split: str = "train"
    """``train`` for the training pool, else the name of the validation set."""


def _sample(row: dict, split: str) -> CountdownSample:
    return CountdownSample(
        numbers=tuple(int(x) for x in row["numbers"]),
        target=int(row["target"]),
        label=str(row.get("label", "")),
        rev=int(row.get("rev", 0)),
        split=split,
    )


def read_rows(path: Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


class CountdownEvalDataset(Configurable):
    """Validation: the rows of one or more JSONL files, cycled in file order."""

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        paths: list[str]
        """``name=path`` entries; ``name`` tags each sample (its ``split``)."""

    def __init__(self, config: Config) -> None:
        self._samples: list[CountdownSample] = []
        for entry in config.paths:
            name, _, path = entry.partition("=")
            self._samples += [_sample(r, name) for r in read_rows(Path(path))]
        if not self._samples:
            raise ValueError("countdown validation set is empty")
        self._position = 0

    def __iter__(self):
        return self

    def __next__(self) -> CountdownSample:
        if self._position == len(self._samples):
            self._position = 0
        sample = self._samples[self._position]
        self._position += 1
        return sample


class CountdownMixDataset(Configurable):
    """Training: the live mix under ``root``, shuffled per epoch, hot-reloaded."""

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        root: str = ""
        """Experiment root holding ``mix/live.jsonl`` and ``mix/version``."""
        seed: int = 0
        reload_check_every: int = 64
        """Draws between checks of ``mix/version`` (one step's worth by default)."""
        reinsert_window: int = 256
        """Serve a rewritten task again within this many draws (0 = wait for the
        next epoch, as with no re-insertion)."""

    def __init__(self, config: Config) -> None:
        if not config.root:
            raise ValueError("CountdownMixDataset.Config.root is required")
        self._root = Path(config.root)
        self._cfg = config
        self._rng = random.Random(config.seed)
        self._version = self._read_version()
        rows = read_rows(self._root / "mix" / "live.jsonl")
        if not rows:
            raise ValueError(f"empty mix at {self._root}/mix/live.jsonl")
        self._labels = [r["label"] for r in rows]
        self._index = {lab: i for i, lab in enumerate(self._labels)}
        self._samples = [_sample(r, "train") for r in rows]
        self._order = list(range(len(rows)))
        self._rng.shuffle(self._order)
        self._position = 0
        self._draws = 0
        self._epoch = 0
        # (due draw, row index) for rewritten tasks waiting to be re-served
        self._reinsert: deque[tuple[int, int]] = deque()
        self._events: list[dict] = []

    def _read_version(self) -> int:
        try:
            return int((self._root / "mix" / "version").read_text().strip() or 0)
        except (FileNotFoundError, ValueError):
            return 0

    def _maybe_reload(self) -> None:
        version = self._read_version()
        if version == self._version:
            return
        try:
            rows = read_rows(self._root / "mix" / "live.jsonl")
        except (OSError, json.JSONDecodeError):
            return  # mid-publish; try again at the next check
        replaced = 0
        for row in rows:
            i = self._index.get(row["label"])
            if i is None or int(row.get("rev", 0)) <= self._samples[i].rev:
                continue
            self._samples[i] = _sample(row, "train")
            replaced += 1
            if self._cfg.reinsert_window > 0:
                due = self._draws + self._rng.randint(1, self._cfg.reinsert_window)
                self._reinsert.append((due, i))
        self._reinsert = deque(sorted(self._reinsert))
        self._version = version
        self._events.append(
            {
                "event": "mix_reload",
                "version": version,
                "replaced": replaced,
                "draws": self._draws,
            }
        )

    def __iter__(self):
        return self

    def __next__(self) -> CountdownSample:
        if self._draws % self._cfg.reload_check_every == 0:
            self._maybe_reload()
        self._draws += 1
        if self._reinsert and self._reinsert[0][0] <= self._draws:
            _, i = self._reinsert.popleft()
            return self._samples[i]
        if self._position == len(self._order):
            self._rng.shuffle(self._order)
            self._position = 0
            self._epoch += 1
        i = self._order[self._position]
        self._position += 1
        return self._samples[i]

    def drain_lineage_events(self) -> list[dict]:
        events, self._events = self._events, []
        return events

    def state_dict(self) -> dict:
        return {
            "rng_state": self._rng.getstate(),
            "order": list(self._order),
            "position": self._position,
            "draws": self._draws,
            "epoch": self._epoch,
        }

    def load_state_dict(self, state: dict) -> None:
        rng_state = state["rng_state"]
        if isinstance(rng_state, list):
            rng_state = (rng_state[0], tuple(rng_state[1]), rng_state[2])
        self._rng.setstate(rng_state)
        self._order = list(state["order"])
        self._position = int(state["position"])
        self._draws = int(state.get("draws", 0))
        self._epoch = int(state.get("epoch", 0))
