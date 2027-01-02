# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Register only the task's trainable module as a child of the CF pipeline."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

import torch

from cosmos_framework.configs.base.defaults.ema import EMAConfig
from cosmos_framework.parallelism.mesh import ParallelDims
from cosmos_framework.runtime.backends.task import TaskRuntime, TrainingResult
from cosmos_framework.trainer.pipelines.base import PipelineBase


class TrainingRuntime(TaskRuntime, Protocol):
    @property
    def trainable_module(self) -> torch.nn.Module: ...

    @property
    def spec(self) -> Any: ...


@dataclass
class DiffusersPipelineConfig:
    max_grad_norm: float | None = None
    ema: EMAConfig = field(default_factory=lambda: EMAConfig(enabled=False))


class DiffusersPipeline(PipelineBase):
    """Register the primary module once, with non-trainable components held by the runtime."""

    parallel_dims: ParallelDims | None

    def __init__(self, runtime: TrainingRuntime, *, config: DiffusersPipelineConfig | None = None) -> None:
        super().__init__()
        self.config: DiffusersPipelineConfig = config if config is not None else DiffusersPipelineConfig()
        if self.config.ema.enabled:
            raise ValueError("Diffusers training does not maintain EMA weights")
        if isinstance(runtime, torch.nn.Module) or runtime.spec.mode != "train":
            raise ValueError("Expected a training runtime that does not register parameters itself")
        self.runtime: TrainingRuntime = runtime
        # Keep the existing DCP key for the primary module, independent of its upstream name.
        self.transformer: torch.nn.Module = runtime.trainable_module
        if not any(p.requires_grad for p in self.transformer.parameters()):
            raise ValueError("No parameters selected for training")
        self.training = self.transformer.training

    def prepare_inputs(self, samples: Mapping[str, Any]) -> dict[str, Any]:
        if self.transformer is not self.runtime.trainable_module:
            raise RuntimeError("The registered Transformer and runtime must share the same module")
        actual = next(self.transformer.parameters()).device
        expected = self.runtime.spec.device
        if actual.type != expected.type or (expected.index is not None and actual.index != expected.index):
            raise RuntimeError("Build the Diffusers runtime on the worker's final device")
        return self.runtime.prepare_inputs(samples)

    def training_forward(self, batch: dict[str, Any]) -> TrainingResult:
        """Delegate the supervised forward without moving or registering the upstream pipeline."""
        return self.runtime.forward_train(batch)
