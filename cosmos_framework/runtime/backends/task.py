# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Shared task-facing interfaces. An upstream payload can be a module or a pipeline."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar, Protocol

import torch


@dataclass(frozen=True)
class TrainingResult:
    """A model-specific forward result and its graph-connected scalar loss."""

    output: Any
    loss: torch.Tensor


class TaskAdapter(Protocol):
    """A stateless task implementation. The backend owns the model and processor."""

    tasks: ClassVar[tuple[str, ...]]

    supports_inference: ClassVar[bool]

    supports_training: ClassVar[bool]

    training_stages: ClassVar[tuple[str, ...]]

    def build_model(self, spec: Any) -> Any: ...

    def build_processor(self, spec: Any, model: Any) -> Any: ...

    def prepare_inputs(self, samples: Mapping[str, Any], processor: Any, *, config: Any) -> Mapping[str, Any]: ...

    def predict(self, model: Any, batch: dict[str, Any], options: dict[str, Any]) -> Any: ...

    def postprocess(self, raw: Any) -> Any: ...

    def configure_training(self, model: Any, stage: str | None) -> None: ...

    def forward_train(self, model: Any, batch: dict[str, Any]) -> Any: ...

    def compute_loss(self, output: Any, batch: dict[str, Any]) -> torch.Tensor: ...


class TaskRuntime(Protocol):
    """Common caller surface for inference and supervised training."""

    def prepare_inputs(self, samples: Mapping[str, Any]) -> dict[str, Any]: ...

    def predict(self, batch: dict[str, Any], **options: Any) -> Any: ...

    def forward_train(self, batch: dict[str, Any]) -> TrainingResult: ...


def validate_task_request(adapter: TaskAdapter, *, task: str, mode: str, stage: str | None) -> None:
    """Reject unsupported combinations before resolving or loading the model."""
    if mode not in ("inference", "train"):
        raise ValueError(f"Unsupported mode={mode!r}")
    supported = adapter.supports_inference if mode == "inference" else adapter.supports_training
    if mode == "train" and task not in getattr(adapter, "training_tasks", adapter.tasks):
        raise ValueError(f"Unsupported training task={task!r} for {type(adapter).__name__}")
    if not supported or task not in adapter.tasks:
        raise ValueError(f"Unsupported request for {type(adapter).__name__}: task={task!r}, mode={mode!r}")
    if mode == "train" and adapter.training_stages:
        if stage not in adapter.training_stages:
            raise ValueError(f"Expected stage in {adapter.training_stages}, got {stage!r}")
    elif stage is not None:
        raise ValueError(f"Unexpected stage={stage!r} in mode={mode!r}")


def training_result(output: Any, loss: torch.Tensor, *, training: bool) -> TrainingResult:
    """Validate supervised losses while allowing evaluation under no_grad."""
    if not isinstance(loss, torch.Tensor) or loss.ndim != 0:
        raise ValueError("Adapter must return a scalar training loss")
    if training and torch.is_grad_enabled() and not loss.requires_grad:
        raise ValueError("Training loss must retain its gradient graph")
    return TrainingResult(output, loss)
