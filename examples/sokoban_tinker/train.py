# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The trainer: group RL on Sokoban boards with LoRA on Tinker.

    python -m examples.sokoban_tinker.train --root exp/sokoban-artrl --steps 60

Each step re-reads the root's live mix (``mix/live.jsonl``; the author process
replaces rows in it and bumps ``mix/version``), takes the next ``--groups`` boards of the
current epoch, samples ``--k`` solutions of each with the current weights, grades them
exactly (replay the moves), and takes one Adam step with Tinker's ``importance_sampling``
loss on advantage ``reward - group mean``. A group that all solved or all failed has zero
advantage; the trainer appends it to ``signals.jsonl`` (with the attempts' moves and the
tail of their reasoning) for the author and trains on the rest. The trainer never waits
on the author: with no author running (Fixed-task RL) it is the same program on a mix
that never changes.

Files under ``--root`` (all JSON lines unless noted):
``mix/live.jsonl`` + ``mix/version`` (text), ``signals.jsonl``, ``train_feedback.jsonl``
(one row per trained group: label, board, rev, solved), ``steps.jsonl``, ``evals.jsonl``,
``trainer_done`` (marker), ``state.json`` (the last saved Tinker state, for ``--resume``).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import time
from collections import Counter
from pathlib import Path

from examples.sokoban_tinker import game, prompt
from examples.sokoban_tinker.model import Chat, resolve, Sampler, wait


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def append_jsonl(path: Path, row: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")


class LiveMix:
    """Rows served in epochs (every label once, shuffled); a row the author replaced is
    served in its new form at its label's next turn."""

    def __init__(self, root: Path, seed: int) -> None:
        self.root = root
        self.rng = random.Random(seed)
        self.version = None
        self.rows: dict[str, dict] = {}
        self.queue: list[str] = []
        self.epoch = 0

    def refresh(self) -> bool:
        v = (self.root / "mix" / "version").read_text().strip()
        if v == self.version:
            return False
        self.version = v
        self.rows = {
            r["label"]: r for r in read_jsonl(self.root / "mix" / "live.jsonl")
        }
        return True

    def take(self, n: int) -> list[dict]:
        out = []
        while len(out) < n:
            if not self.queue:
                self.queue = sorted(self.rows)
                self.rng.shuffle(self.queue)
                self.epoch += 1
            label = self.queue.pop()
            if label in self.rows:
                out.append(self.rows[label])
        return out

    def state(self) -> dict:
        return {"queue": self.queue, "epoch": self.epoch, "rng": self.rng.getstate()}

    def restore(self, st: dict) -> None:
        self.queue, self.epoch = st["queue"], st["epoch"]
        s = st["rng"]
        self.rng.setstate((s[0], tuple(s[1]), s[2]))


def tail(text: str, n: int = 400) -> str:
    return text[-n:] if len(text) > n else text


async def sample_groups(
    sampler: Sampler, rows: list[dict], k: int, max_tokens: int, temperature: float
):
    async def one(row):
        ids, atts = await sampler.sample(
            prompt.render(row["board"]),
            k,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        rewards = [game.grade(row["board"], a.text) for a in atts]
        return row, ids, atts, rewards

    return await asyncio.gather(*(one(r) for r in rows))


async def evaluate(
    sampler: Sampler, rows: list[dict], k: int, max_tokens: int, temperature: float
) -> dict:
    got = await sample_groups(sampler, rows, k, max_tokens, temperature)
    by_band: dict[str, list[float]] = {}
    cut: dict[str, list[int]] = {}
    done: dict[str, list[float]] = {}
    toks: dict[str, list[int]] = {}
    per = {}
    for row, _, atts, rewards in got:
        b = row["band"]
        by_band.setdefault(b, []).extend(rewards)
        per[row["id"]] = int(sum(rewards))
        for a, r in zip(atts, rewards):
            truncated = a.stop_reason == "length"
            cut.setdefault(b, []).append(int(truncated))
            toks.setdefault(b, []).append(len(a.tokens))
            if not truncated:
                done.setdefault(b, []).append(r)
    return {
        "acc": {b: round(statistics.mean(v), 4) for b, v in by_band.items()},
        "acc_all": round(statistics.mean(x for v in by_band.values() for x in v), 4),
        # truncated: share of samples that hit the token limit; acc_finished: solve
        # rate among the samples that did not; tokens: mean sampled tokens.
        "truncated": {b: round(statistics.mean(v), 4) for b, v in cut.items()},
        "acc_finished": {
            b: round(statistics.mean(done[b]), 4) if done.get(b) else None
            for b in by_band
        },
        "tokens": {b: round(statistics.mean(v)) for b, v in toks.items()},
        "per_board": per,
        "k": k,
        "max_tokens": max_tokens,
    }


def build_datums(tinker, groups, adv_scale: str):
    """Datums for the mixed groups: prompt tokens masked out, ``advantages`` on the
    completion tokens. Tinker's ``importance_sampling`` sums over tokens, so advantages
    are divided by the batch's completion-token count (a token-mean loss)."""
    import numpy as np

    mixed = [(ids, atts, rs) for _, ids, atts, rs in groups if max(rs) != min(rs)]
    total = sum(len(a.tokens) for _, atts, _ in mixed for a in atts) or 1
    data = []
    for ids, atts, rs in mixed:
        mean = sum(rs) / len(rs)
        for a, r in zip(atts, rs):
            n = len(a.tokens)
            if n == 0 or r == mean:
                continue
            adv = (
                (r - mean) / total
                if adv_scale == "token"
                else (r - mean) / (n * len(mixed) * len(atts))
            )
            toks = ids + a.tokens
            target = toks[1:]
            logp = [0.0] * (len(ids) - 1) + a.logprobs
            advs = [0.0] * (len(ids) - 1) + [adv] * n
            data.append(
                tinker.Datum(
                    model_input=tinker.ModelInput.from_ints(toks[:-1]),
                    loss_fn_inputs={
                        "target_tokens": tinker.TensorData.from_numpy(
                            np.asarray(target, dtype=np.int64)
                        ),
                        "logprobs": tinker.TensorData.from_numpy(
                            np.asarray(logp, dtype=np.float32)
                        ),
                        "advantages": tinker.TensorData.from_numpy(
                            np.asarray(advs, dtype=np.float32)
                        ),
                    },
                )
            )
    return data


async def train(args) -> None:
    import tinker

    root = Path(args.root)
    model = resolve(args.model)
    evalset = read_jsonl(Path(args.eval_set)) if args.eval_set else []
    mix = LiveMix(root, args.seed)
    mix.refresh()
    chat = Chat(model, effort=args.effort)
    sampler = Sampler(chat, args.concurrency, context=args.context)
    svc = tinker.ServiceClient(user_metadata={"run": root.name})
    state = (
        json.loads((root / "state.json").read_text())
        if args.resume and (root / "state.json").exists()
        else None
    )
    if state:
        training = await wait(
            svc.create_training_client_from_state_with_optimizer(state["path"])
        )
        mix.restore(state["mix"])
        first = state["step"] + 1
        print(f"[train] resumed from step {state['step']}", flush=True)
    else:
        training = await wait(
            svc.create_lora_training_client(
                base_model=model, rank=args.rank, seed=args.seed
            )
        )
        first = 0
    sampler.client = await wait(training.save_weights_and_get_sampling_client())

    async def refresh():
        return await wait(training.save_weights_and_get_sampling_client())

    sampler.refresh = refresh
    adam = tinker.AdamParams(learning_rate=args.lr, beta1=0.9, beta2=0.95, eps=1e-8)
    (root / "launch.json").write_text(
        json.dumps({**vars(args), "model": model}, indent=1)
    )
    done_evals = {e["step"] for e in read_jsonl(root / "evals.jsonl")}

    async def do_eval(step: int) -> None:
        if not evalset or step in done_evals:
            return
        t0 = time.monotonic()
        rec = {
            "step": step,
            **await evaluate(
                sampler, evalset, args.eval_k, args.max_tokens, args.eval_temperature
            ),
        }
        rec["secs"] = round(time.monotonic() - t0, 1)
        append_jsonl(root / "evals.jsonl", rec)
        done_evals.add(step)
        print(
            f"[eval] step={step} all={rec['acc_all']} {rec['acc']} "
            f"truncated={rec['truncated']} secs={rec['secs']}",
            flush=True,
        )

    wide = read_jsonl(Path(args.wide_eval_set)) if args.wide_eval_set else []
    done_wide = {e["step"] for e in read_jsonl(root / "evals_wide.jsonl")}

    async def do_wide_eval(step: int) -> None:
        """At the first and last step, evaluate on a second set at a larger token limit:
        how much of a gain survives when the answer no longer has to fit the training
        limit."""
        if not wide or step in done_wide:
            return
        t0 = time.monotonic()
        rec = {
            "step": step,
            **await evaluate(
                sampler,
                wide,
                args.eval_k,
                args.wide_eval_max_tokens,
                args.eval_temperature,
            ),
        }
        rec["secs"] = round(time.monotonic() - t0, 1)
        append_jsonl(root / "evals_wide.jsonl", rec)
        done_wide.add(step)
        print(
            f"[eval-wide] step={step} all={rec['acc_all']} {rec['acc']} "
            f"truncated={rec['truncated']} secs={rec['secs']}",
            flush=True,
        )

    for step in range(first, args.steps):
        if step == 0:
            await do_wide_eval(0)
        if args.eval_every and step % args.eval_every == 0:
            await do_eval(step)
        t0 = time.monotonic()
        reloaded = mix.refresh()
        rows = mix.take(args.groups)
        groups = await sample_groups(
            sampler, rows, args.k, args.max_tokens, args.temperature
        )
        t_sample = time.monotonic() - t0
        kinds = Counter()
        for row, _, atts, rs in groups:
            solved = int(sum(rs))
            kind = (
                "mixed"
                if 0 < solved < len(rs)
                else ("all_solved" if solved else "all_failed")
            )
            kinds[kind] += 1
            append_jsonl(
                root / "train_feedback.jsonl",
                {
                    "step": step,
                    "label": row["label"],
                    "rev": row.get("rev", 0),
                    "board": row["board"],
                    "boxes": row.get("boxes"),
                    "opt_moves": row.get("moves"),
                    "solved": solved,
                    "k": len(rs),
                },
            )
            if kind != "mixed":
                append_jsonl(
                    root / "signals.jsonl",
                    {
                        "step": step,
                        "label": row["label"],
                        "rev": row.get("rev", 0),
                        "kind": "harder" if solved else "easier",
                        "board": row["board"],
                        "attempts": [
                            {
                                "moves": game.parse_answer(a.text),
                                "solved": bool(r),
                                "tail": tail(a.text),
                            }
                            for a, r in zip(atts, rs)
                        ][: args.signal_attempts],
                    },
                )
        data = build_datums(tinker, groups, args.adv_scale)
        metrics = None
        if data:
            fb = training.forward_backward(data, "importance_sampling")
            op = training.optim_step(adam)
            res = await wait(fb)
            await wait(op)
            metrics = getattr(res, "metrics", None)
            sampler.client = await wait(training.save_weights_and_get_sampling_client())
        all_rs = [x for _, _, _, rs in groups for x in rs]
        rec = {
            "step": step,
            "mix_version": mix.version,
            "reloaded": reloaded,
            "epoch": mix.epoch,
            **{k: kinds.get(k, 0) for k in ("mixed", "all_solved", "all_failed")},
            "train_acc": round(statistics.mean(all_rs), 4),
            "rewrites_trained": sum(1 for r, *_ in groups if r.get("rev", 0) > 0),
            "datums": len(data),
            "mean_tokens": round(
                statistics.mean(len(a.tokens) for _, _, atts, _ in groups for a in atts)
            ),
            "stop": dict(
                Counter(a.stop_reason for _, _, atts, _ in groups for a in atts)
            ),
            "boxes": dict(Counter(r.get("boxes") for r, *_ in groups)),
            "metrics": metrics,
            "tokens": dict(sampler.tokens),
            "sample_secs": round(t_sample, 1),
            "secs": round(time.monotonic() - t0, 1),
        }
        append_jsonl(root / "steps.jsonl", rec)
        print(
            f"[step] {step} v{mix.version} acc={rec['train_acc']} mixed={rec['mixed']} solved={rec['all_solved']} "
            f"failed={rec['all_failed']} rewrites={rec['rewrites_trained']} toks={rec['mean_tokens']} secs={rec['secs']}",
            flush=True,
        )
        # Off by default: a training state is several GB of Tinker checkpoint storage, and
        # the free storage plan closes every training client of the organization when full.
        if args.save_every and (step + 1) % args.save_every == 0:
            saved = await wait(training.save_state(f"{root.name}-s{step}"))
            (root / "state.json").write_text(
                json.dumps({"step": step, "path": saved.path, "mix": mix.state()})
            )
    await do_eval(args.steps)
    await do_wide_eval(args.steps)
    try:
        saved = await wait(training.save_weights_for_sampler(f"{root.name}-final"))
        (root / "final_weights.json").write_text(json.dumps({"path": saved.path}))
    except Exception as e:  # noqa: BLE001 - the run's results do not depend on it
        print(f"[train] could not save final sampler weights: {e!r}", flush=True)
    (root / "trainer_done").write_text(time.strftime("%Y-%m-%dT%H:%M:%S"))
    print(f"[train] done tokens={sampler.tokens}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--model", default="mini-free")
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--groups", type=int, default=32)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--lr", type=float, default=4e-5)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--context", type=int, default=65536)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--effort", type=float, default=None)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--eval-set", default=None)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--eval-k", type=int, default=4)
    ap.add_argument("--eval-temperature", type=float, default=1.0)
    ap.add_argument(
        "--wide-eval-set",
        default=None,
        help="boards evaluated at the first and last step at --wide-eval-max-tokens",
    )
    ap.add_argument("--wide-eval-max-tokens", type=int, default=32768)
    ap.add_argument("--adv-scale", choices=["token", "seq"], default="token")
    ap.add_argument("--signal-attempts", type=int, default=8)
    ap.add_argument("--save-every", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    asyncio.run(train(args))


if __name__ == "__main__":
    main()
