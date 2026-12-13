# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Countdown rollouter: scores groups, and records what the task author reads.

Training group with zero reward variance (all 0 or all 1 of k): one line in
``<root>/signals.jsonl`` with the task, its rev, the pass count, and example
answers (a passing one after all-pass, the failing ones after all-fail). The
trainer writes signals in both arms; only ART-RL runs an author that reads them.

Validation group: one line in ``<root>/val_results.jsonl`` with its set name,
task and rewards, so each validation set (in-distribution 4-number, harder
5-number) gets its own accuracy curve.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

from backbone.torchtitan.rl.environment import TokenEnv
from backbone.torchtitan.rl.examples.countdown.data import (
    CountdownEvalDataset,
    CountdownMixDataset,
    CountdownSample,
)
from backbone.torchtitan.rl.examples.countdown.env import CountdownEnv
from backbone.torchtitan.rl.examples.countdown.rubric import (
    completion_text,
    RewardCountdown,
)
from backbone.torchtitan.rl.examples.countdown.task import extract_answer
from backbone.torchtitan.rl.rollout.advantage import AdvantageEstimator
from backbone.torchtitan.rl.rollout.rollouter import Rollouter
from backbone.torchtitan.rl.rubrics import Rubric


def _append(path: Path, row: dict) -> None:
    line = json.dumps(row) + "\n"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.write(fd, line.encode())
    finally:
        os.close(fd)


class CountdownRollouter(Rollouter):
    @dataclass(kw_only=True, slots=True)
    class Config(Rollouter.Config):
        root: str = ""
        """Experiment root; signals and validation records are written here."""
        train_dataset: CountdownMixDataset.Config = field(
            default_factory=CountdownMixDataset.Config
        )
        validation_dataset: CountdownEvalDataset.Config = field(
            default_factory=lambda: CountdownEvalDataset.Config(paths=[])
        )
        rubric: Rubric.Config = field(
            default_factory=lambda: Rubric.Config(
                reward_fns=[RewardCountdown.Config(weight=1.0)], error_reward=0.0
            )
        )
        message_env: CountdownEnv.Config = field(default_factory=CountdownEnv.Config)
        token_env: TokenEnv.Config = field(
            default_factory=lambda: TokenEnv.Config(
                max_rollout_tokens=512, max_num_turns=1
            )
        )
        advantage: AdvantageEstimator.Config = field(
            default_factory=lambda: AdvantageEstimator.Config(
                should_std_normalize=False
            )
        )

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self._root = Path(config.root) if config.root else None
        if self._root is not None:
            self._root.mkdir(parents=True, exist_ok=True)

    async def score_group(self, rollouts, env_input):
        outputs = await super().score_group(rollouts, env_input)
        if self._root is None or not isinstance(env_input, CountdownSample):
            return outputs
        rewards = [float(o.reward) for o in outputs]
        versions = [
            t.max_policy_version
            for r in rollouts
            for t in r.turns
            if t.max_policy_version is not None
        ]
        version = max(versions) if versions else None
        base = {
            "label": env_input.label,
            "rev": env_input.rev,
            "numbers": list(env_input.numbers),
            "target": env_input.target,
            "rewards": rewards,
            "policy_version": version,
            "time": time.time(),
        }
        if env_input.split != "train":
            _append(self._root / "val_results.jsonl", {"set": env_input.split, **base})
            return outputs
        passed = sum(1 for x in rewards if x > 0)
        if os.getenv("CD_TRAIN_FEEDBACK") == "1":
            texts = [completion_text(r) for r in rollouts]
            _append(
                self._root / "train_feedback.jsonl",
                {
                    "label": env_input.label,
                    "rev": env_input.rev,
                    "numbers": list(env_input.numbers),
                    "target": env_input.target,
                    "solved": passed,
                    "version": version,
                    "missing_answer": sum(not extract_answer(t) for t in texts),
                    "success": next(
                        (extract_answer(t) for t, r in zip(texts, rewards) if r > 0),
                        None,
                    ),
                    "failure_tail": next(
                        (t[-220:] for t, r in zip(texts, rewards) if r <= 0), None
                    ),
                },
            )
        if passed in (0, len(rewards)):
            texts = [completion_text(r) for r in rollouts]
            answers = [extract_answer(t) for t in texts]
            if passed:
                examples = [answers[0]]
            else:
                examples = [a for a in answers if a][:4]
            _append(
                self._root / "signals.jsonl",
                {
                    **base,
                    "kind": "all_pass" if passed else "all_fail",
                    "k": len(rewards),
                    "answers": examples,
                    # Whole attempts (tails) for an author that reads rollouts.
                    "traces": [t[-900:] for t in texts[: 2 if passed else 3]],
                },
            )
        return outputs
