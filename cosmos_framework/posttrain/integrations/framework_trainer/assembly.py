# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Execution configuration for an application-owned training session."""

from cosmos_framework.checkpoint.dcp import DummyCheckpointer
from cosmos_framework.configs.base.config import TrainingConfig
from cosmos_framework.configs.core import LazyDict


def execution_config(grad_accum: int) -> TrainingConfig:
    config = TrainingConfig(
        model=LazyDict({}),
        optimizer=LazyDict({}),
        scheduler=LazyDict({}),
        dataloader_train=None,
        dataloader_val=None,
    )
    config.trainer.callbacks = LazyDict({})
    config.trainer.distributed_parallelism = "fsdp"
    config.trainer.grad_accum_iter = grad_accum
    config.trainer.grad_scaler_args = {"enabled": False}
    config.trainer.straggler_detection.enabled = False
    # Compiling Newton-Schulz helpers can involve more than eight distinct matrix shapes.
    config.trainer.compile_config.recompile_limit = 100
    config.checkpoint.type = {"_target_": DummyCheckpointer}
    config.checkpoint.load_from_object_store.enabled = False
    config.checkpoint.save_to_object_store.enabled = False
    return config
