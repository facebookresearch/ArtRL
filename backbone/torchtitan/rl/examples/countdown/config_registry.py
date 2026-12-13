# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Qwen3-0.6B on Countdown, Fixed-task RL vs ART-RL.

The recipe is the score-centering paper's on-policy Countdown setting (Marek &
Ryabinin, arXiv 2609.20807, Appendix B): REINFORCE with group-centered rewards,
plain SGD, 64 prompts x 8 completions per step, 512 tokens, temperature 1. The
paper uses +1/-1 rewards at lr 1e-2; this engine centers 0/1 rewards, so lr 2e-2
gives the identical gradient.

Both arms run this one config on their own experiment root (``CD_ROOT``, built by
``prepare.py``): Fixed-task RL with no author, ART-RL with ``author.py`` rewriting
the root's mix while the run trains. Knobs, from the environment:

- ``CD_ROOT`` (required): experiment root.
- ``CD_MODEL`` (required): local Qwen3-0.6B HF checkpoint directory
  (``hf download Qwen/Qwen3-0.6B --local-dir DIR``).
- ``CD_STEPS`` (default 600), ``CD_PROMPTS`` (64), ``CD_LR`` (2e-2), ``CD_SEED`` (0).
- ``CD_VAL_INTERVAL`` (25), ``CD_VAL_K`` (4 samples per validation problem).
- ``CD_GEN_MEM`` (0.25): fraction of the GPU vLLM may take (shared boxes).
- ``CD_MAX_NORM`` (inf): gradient-norm clip; finite values guard against collapse.
- ``CD_SEQ_LEN`` (8192): tokens per trainer microbatch; lower it to fit a shared GPU.
- ``CD_WANDB`` (0): 1 logs to W&B (``WANDB_MODE=offline`` works without a key).

Place a run with ``RL_GPUS=<trainer>,<generator>`` (the same index twice puts
both on one GPU).
"""

from __future__ import annotations

import os
from pathlib import Path

from torchtitan.components.checkpoint import CheckpointManager
from torchtitan.components.lr_scheduler import LRSchedulersContainer
from torchtitan.components.optimizer import OptimizersContainer, ParamGroupConfig
from torchtitan.config import (
    CompileConfig,
    DebugConfig,
    ParallelismConfig,
    TrainingConfig,
)
from torchtitan.models.qwen3 import model_registry

from backbone.torchtitan.rl.actors.generator import (
    SamplingConfig,
    VLLMCudagraphConfig,
    VLLMGenerator,
)
from backbone.torchtitan.rl.actors.trainer import PolicyTrainer
from backbone.torchtitan.rl.components.batcher import BatchConfig, Batcher
from backbone.torchtitan.rl.components.training_sample_builder import (
    TrainingSampleBuilder,
)
from backbone.torchtitan.rl.controller import (
    AsyncLoopConfig,
    Controller,
    ValidationConfig,
)
from backbone.torchtitan.rl.examples.countdown.data import (
    CountdownEvalDataset,
    CountdownMixDataset,
    read_rows,
)
from backbone.torchtitan.rl.examples.countdown.rollouter import CountdownRollouter
from backbone.torchtitan.rl.losses import GRPOLoss
from backbone.torchtitan.rl.models.cast_linear import LMHeadCastConverter
from backbone.torchtitan.rl.models.vllm_registry import InferenceParallelismConfig
from backbone.torchtitan.rl.observability.metrics import MetricsProcessor
from backbone.torchtitan.rl.renderer import RendererConfig

GROUP_SIZE = 8
MAX_TOTAL_TOKENS = 512
MAX_RESPONSE_TOKENS = 384


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _require(name: str) -> str:
    value = os.environ.get(name, "")
    if not value:
        raise ValueError(f"{name} is required (see this module's docstring)")
    return value


def rl_countdown_qwen3_0_6b() -> Controller.Config:
    """Countdown on the mix under ``CD_ROOT``; the same config for both arms."""
    root = _env("CD_ROOT", "")
    if not root:
        raise ValueError("CD_ROOT is required (an experiment root from prepare.py)")
    root_path = Path(root)
    steps = int(_env("CD_STEPS", "600"))
    prompts = int(_env("CD_PROMPTS", "64"))
    lr = float(_env("CD_LR", "2e-2"))
    seed = int(_env("CD_SEED", "0"))
    eval_paths = sorted((root_path / "eval").glob("*.jsonl"))
    if not eval_paths:
        raise ValueError(f"no validation sets under {root_path}/eval")
    num_val = sum(len(read_rows(p)) for p in eval_paths)
    return Controller.Config(
        model_spec=model_registry(
            "0.6B", attn_backend="varlen", converters=[LMHeadCastConverter.Config()]
        ),
        hf_assets_path=_require("CD_MODEL"),
        dump_folder=str(root_path / "trainer"),
        async_loop=AsyncLoopConfig(
            num_training_steps=steps,
            num_groups_per_train_step=prompts,
            group_size=GROUP_SIZE,
            # On-policy: rollouts are at most one version old.
            max_offpolicy_steps=1,
            max_active_rollout_groups=prompts,
            # Zero-variance groups add tokens to the denominator, not gradient
            # (the paper keeps them).
            training_sample_builder=TrainingSampleBuilder.Config(
                drop_zero_std_reward_groups=False
            ),
            validation=ValidationConfig(
                num_samples=num_val,
                interval=int(_env("CD_VAL_INTERVAL", "25")),
                group_size=int(_env("CD_VAL_K", "4")),
                temperature=1.0,
            ),
            batcher=Batcher.Config(
                batch=BatchConfig(
                    local_batch_size=1, seq_len=int(_env("CD_SEQ_LEN", "8192"))
                )
            ),
        ),
        compile=CompileConfig(enable=True, backend="aot_eager"),
        rollouter=CountdownRollouter.Config(
            root=str(root_path),
            train_dataset=CountdownMixDataset.Config(
                root=str(root_path),
                seed=seed,
                reload_check_every=prompts,
                reinsert_window=int(_env("CD_REINSERT_WINDOW", str(4 * prompts))),
            ),
            validation_dataset=CountdownEvalDataset.Config(
                paths=[f"{p.stem}={p}" for p in eval_paths]
            ),
        ),
        renderer=RendererConfig(name="qwen3", enable_thinking=False),
        metrics=MetricsProcessor.Config(
            enable_wandb=_env("CD_WANDB", "0") == "1",
            enable_tensorboard=True,
            wandb_project=_env("WANDB_PROJECT", "artrl-countdown"),
        ),
        trainer=PolicyTrainer.Config(
            optimizer=OptimizersContainer.Config(
                param_groups=[
                    ParamGroupConfig(
                        pattern=r".*",
                        optimizer_name="SGD",
                        # Fused SGD has no DTensor sharding strategy.
                        optimizer_kwargs={"lr": lr, "fused": False, "foreach": True},
                    )
                ]
            ),
            lr_scheduler=LRSchedulersContainer.Config(
                warmup_steps=0, min_lr_factor=1.0
            ),
            training=TrainingConfig(max_norm=float(_env("CD_MAX_NORM", "inf"))),
            parallelism=ParallelismConfig(
                data_parallel_shard_degree=1, tensor_parallel_degree=1
            ),
            checkpoint=CheckpointManager.Config(
                enable=True,
                initial_load_in_hf=True,
                interval=int(_env("CD_CKPT_INTERVAL", "100000")),
                last_save_model_only=True,
            ),
            loss=GRPOLoss.Config(),
        ),
        generator=VLLMGenerator.Config(
            model_dtype="bfloat16",
            gpu_memory_limit=float(_env("CD_GEN_MEM", "0.25")),
            parallelism=InferenceParallelismConfig(
                data_parallel_degree=1, tensor_parallel_degree=1
            ),
            cudagraph=VLLMCudagraphConfig(enable=True),
            checkpoint=CheckpointManager.Config(enable=False),
            debug=DebugConfig(seed=seed or None),
            sampling=SamplingConfig(
                temperature=1.0, top_p=1.0, max_tokens=MAX_RESPONSE_TOKENS
            ),
        ),
    )
