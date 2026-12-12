# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Binary Countdown reward on the full completion text."""

from __future__ import annotations

from dataclasses import dataclass

from backbone.torchtitan.rl.examples.countdown.data import CountdownSample
from backbone.torchtitan.rl.examples.countdown.task import score
from backbone.torchtitan.rl.rollout import Rollout
from backbone.torchtitan.rl.rubrics import RewardFn


def completion_text(rollout: Rollout) -> str:
    if not rollout.turns:
        return ""
    message = rollout.turns[-1].completion_message or {}
    # The renderer may split a <think> block into a reasoning field; scoring the
    # whole text is robust to either parse.
    return "".join(
        str(message.get(key) or "")
        for key in ("reasoning_content", "reasoning", "content")
    )


class RewardCountdown(RewardFn):
    @dataclass(kw_only=True, slots=True)
    class Config(RewardFn.Config):
        pass

    async def __call__(self, rollout: Rollout, env_input: CountdownSample) -> float:
        return score(
            completion_text(rollout), list(env_input.numbers), env_input.target
        )
