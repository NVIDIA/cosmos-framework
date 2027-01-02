# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Run Klein full or low-rank updates through the standard CF Trainer."""

from __future__ import annotations

import math

import torch

from cosmos_framework.checkpoint.dcp import DummyCheckpointer
from cosmos_framework.configs.base.config import TrainingConfig
from cosmos_framework.configs.core import LazyCall as L
from cosmos_framework.configs.core import LazyDict
from cosmos_framework.trainer.pipelines.diffusers.distributed import (
    agree_training_setup,
    configure_sharding,
    sharding_contract,
)
from cosmos_framework.trainer.pipelines.diffusers.executor import DiffusersExecutor
from cosmos_framework.trainer.pipelines.diffusers.klein import klein_blocks
from cosmos_framework.trainer.pipelines.diffusers.pipeline import (
    DiffusersPipeline,
    DiffusersPipelineConfig,
    TrainingRuntime,
)
from cosmos_framework.trainer.trainer import Trainer


def _constant_lr(step: int) -> float:
    return 1.0


def klein_training_config(
    stage: str,
    *,
    max_steps: int,
    learning_rate: float | None = None,
    accumulation_steps: int = 1,
    upstream_parity: bool = False,
) -> TrainingConfig:
    """Build the embedded-session recipe. The caller owns persistence and process setup."""
    if stage not in {"full", "lora"}:
        raise ValueError("Expected stage='full' or stage='lora'")
    if type(max_steps) is not int or type(accumulation_steps) is not int or max_steps < 1 or accumulation_steps < 1:
        raise ValueError("Training requires positive step counts")
    full = stage == "full"
    # Match the upstream full-training optimizer only for reference replay.
    single_tensor = full and upstream_parity
    lr = learning_rate if learning_rate is not None else (1e-5 if full else 1e-4)
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("Expected a finite positive learning rate")
    config = TrainingConfig(
        model_parallel=None,
        model=LazyDict({}),
        executor=LazyDict(L(DiffusersExecutor)(), flags={"allow_objects": True}),
        optimizer=LazyDict(
            L(torch.optim.AdamW)(
                lr=lr,
                weight_decay=0.01 if full else 1e-4,
                foreach=False if single_tensor else None,
                fused=False if single_tensor else None,
            ),
            flags={"allow_objects": True},
        ),
        scheduler=LazyDict(L(torch.optim.lr_scheduler.LambdaLR)(lr_lambda=_constant_lr), flags={"allow_objects": True}),
        dataloader_train=None,
        dataloader_val=None,
    )
    config.trainer.max_iter = max_steps
    config.trainer.grad_accum_iter = accumulation_steps
    config.trainer.callbacks = LazyDict({})
    # The worker owns placement and any FSDP2 wrapping. Avoid a second DDP wrapper.
    config.trainer.distributed_parallelism = "fsdp"
    config.trainer.grad_scaler_args = {"enabled": False}
    config.trainer.straggler_detection.enabled = False
    config.trainer.run_validation = False
    config.trainer.timeout_period = 0
    config.checkpoint.type = {"_target_": DummyCheckpointer}
    config.checkpoint.load_from_object_store.enabled = False
    config.checkpoint.save_to_object_store.enabled = False
    return config


def create_klein_trainer(
    runtime: TrainingRuntime,
    *,
    max_steps: int,
    learning_rate: float | None = None,
    accumulation_steps: int = 1,
    fsdp: bool = False,
) -> Trainer:
    """Initialize an embedded trainer on the worker's final device, then call trainer.finalize() when done.

    For multi-GPU training, set the local CUDA device and initialize the default process group
    before constructing the runtime. All ranks must use the same snapshot and opt in with fsdp=True.
    """
    with agree_training_setup() as contract:
        config = klein_training_config(
            runtime.spec.stage,
            max_steps=max_steps,
            learning_rate=learning_rate,
            accumulation_steps=accumulation_steps,
            upstream_parity=getattr(runtime.spec, "training_recipe", None) == "klein-upstream",
        )
        lora = runtime.spec.stage == "lora"
        policy = DiffusersPipelineConfig(max_grad_norm=1.0 if lora else None)
        pipeline = DiffusersPipeline(runtime, config=policy)
        blocks = klein_blocks(runtime.trainable_module) if fsdp else []
        contract.update(
            fsdp=fsdp, max_steps=max_steps, accumulation_steps=accumulation_steps, learning_rate=config.optimizer["lr"]
        )
        contract.update(sharding_contract(pipeline, blocks, fsdp=fsdp, replicate_frozen=lora))
    if fsdp:
        configure_sharding(pipeline, blocks, replicate_frozen=lora)
    trainer = Trainer(config, embedded=True)
    trainer.initialize(pipeline, executor=DiffusersExecutor(pipeline), device=None, restore=False)
    return trainer
