# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The policy on Tinker: Inkling 2 Mini (chat, thinks before it answers) or Inkling 2
Mini Base (pretrained only, prompted as ``User: ...\\n\\nAssistant:``), their prompt
formats, and sampling with the per-token logprobs the loss needs."""

from __future__ import annotations

import asyncio
import dataclasses

MODELS = {
    "mini-free": "thinkingmachines/Inkling-2-Mini:peft:65536:free",
    "mini": "thinkingmachines/Inkling-2-Mini",
    "mini-base": "thinkingmachines/Inkling-2-Mini-Base",
}


async def wait(future):
    """Await a Tinker future (awaitable, or with a blocking ``.result()``)."""
    if hasattr(future, "__await__"):
        return await future
    return await asyncio.to_thread(future.result)


def resolve(model: str) -> str:
    return MODELS.get(model, model)


def is_base(model: str) -> bool:
    return resolve(model).split(":")[0].endswith("-Base")


@dataclasses.dataclass
class Attempt:
    tokens: list[int]
    logprobs: list[float]
    text: str  # the visible answer (thinking excluded)
    thinking_chars: int
    stop_reason: str


class Chat:
    """Prompt tokens for one user message, and the visible text of a completion."""

    def __init__(self, model: str, effort: float | None = None) -> None:
        from tml_renderers import renderers

        self.base = is_base(model)
        self.renderer = (
            renderers.Inkling2RoleColon()
            if self.base
            else renderers.Inkling2(effort=effort)
        )
        self.tokenizer = self.renderer.tokenizer

    def render(self, user_text: str):
        from tml_renderers import chat

        msgs = chat.OpenAIMessage.from_openai_chat_dicts(
            [{"role": "user", "content": user_text}]
        )
        spans, parser = self.renderer.render_for_completion(msgs)
        return [t for s in spans for t in s.span.tokens], parser

    def stop(self) -> list:
        stop = self.renderer.stop()
        return [stop] if isinstance(stop, (str, int)) else list(stop)

    def parse(self, parser, tokens: list[int]) -> tuple[str, int]:
        if self.base:
            text = self.tokenizer.decode(list(tokens))
            return text.split("\n\nUser:")[0], 0
        from tml_renderers import chat

        try:
            msgs = list(parser.parse_tokens(list(tokens)))
        except ValueError as e:
            msgs = list(getattr(e, "completed_messages", []) or [])
        text, thinking = [], 0
        for m in msgs:
            c = m.content
            if isinstance(c, chat.Text):
                text.append(c.text)
            elif isinstance(c, chat.Thinking):
                thinking += len(c.text)
        return "\n".join(text), thinking


class Sampler:
    def __init__(self, chat_: Chat, concurrency: int, context: int = 65536) -> None:
        self.chat = chat_
        self.sem = asyncio.Semaphore(concurrency)
        self.context = context
        self.client = None
        self.refresh = (
            None  # async () -> a fresh sampling client of the current weights
        )
        self.tokens = {"prefill": 0, "sample": 0}

    async def sample(
        self,
        user_text: str,
        n: int,
        *,
        max_tokens: int,
        temperature: float = 1.0,
        client=None,
    ):
        import tinker

        client = client or self.client
        ids, parser = self.chat.render(user_text)
        params = tinker.SamplingParams(
            max_tokens=min(max_tokens, self.context - len(ids) - 1),
            temperature=temperature,
            stop=self.chat.stop(),
        )
        async with self.sem:
            for attempt in range(6):
                try:
                    resp = await wait(
                        client.sample(
                            prompt=tinker.ModelInput.from_ints(ids),
                            num_samples=n,
                            sampling_params=params,
                        )
                    )
                    break
                except Exception as e:  # transient service errors: back off and retry
                    if attempt == 5:
                        raise
                    if (
                        "poisoned" in str(e)
                        and self.refresh is not None
                        and client is self.client
                    ):
                        # An idle sampling client is closed by the service: make a new one
                        # from the same weights.
                        self.client = await self.refresh()
                        client = self.client
                    await asyncio.sleep(5 * 2**attempt)
        out = []
        for seq in resp.sequences:
            toks = list(seq.tokens)
            text, thinking = self.chat.parse(parser, toks)
            out.append(
                Attempt(
                    tokens=toks,
                    logprobs=[float(x) for x in (seq.logprobs or [0.0] * len(toks))],
                    text=text,
                    thinking_chars=thinking,
                    stop_reason=str(seq.stop_reason),
                )
            )
        self.tokens["prefill"] += len(ids) * n
        self.tokens["sample"] += sum(len(a.tokens) for a in out)
        return ids, out
