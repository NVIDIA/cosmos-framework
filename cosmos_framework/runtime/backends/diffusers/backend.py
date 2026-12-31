# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Task runtime for an upstream Diffusers pipeline, with a single load per worker."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

import torch
from torch import nn

from cosmos_framework.runtime.backends.diffusers.snapshot import (
    resolve_snapshot,
    training_snapshot_digest,
)
from cosmos_framework.runtime.backends.llm import resolve_dtype
from cosmos_framework.runtime.backends.task import (
    TaskAdapter,
    TrainingResult,
    training_result,
    validate_task_request,
)
from cosmos_framework.runtime.device import to


class DiffusersAdapter(TaskAdapter, Protocol):
    """The Adapter checks pipeline-specific classes and configuration before loading weights."""

    def validate_snapshot(self, path: Path) -> None: ...

    def primary_module(self, model: Any) -> nn.Module: ...


@dataclass
class DiffusersSpec:
    """The Adapter selects the upstream class and the Backend controls how it is initialized."""

    path: Path
    task: str
    device: torch.device
    dtype: torch.dtype
    mode: Literal["inference", "train"]
    stage: str | None
    training_recipe: str | None = field(default=None, init=False)
    snapshot_digest: str | None = field(default=None, init=False)
    _loaded: bool = field(default=False, repr=False, init=False)

    def load(self, pipeline_cls: Any) -> Any:
        """Load the complete local pipeline in the reference precision before placing it."""
        if self._loaded:
            raise RuntimeError("This Diffusers specification already loaded a pipeline")
        self._loaded = True
        pipeline = pipeline_cls.from_pretrained(
            str(self.path),
            torch_dtype=self.dtype,
            local_files_only=True,
            use_safetensors=True,
        )
        return pipeline.to(self.device)


@dataclass(frozen=True)
class GeneralDiffusersBackend:
    """Keep the upstream pipeline outside the module tree. CF registers its trainable module."""

    spec: DiffusersSpec
    model: Any
    processor: Any
    adapter: DiffusersAdapter

    @property
    def trainable_module(self) -> nn.Module:
        return self.adapter.primary_module(self.model)

    def prepare_inputs(self, samples: Mapping[str, Any]) -> dict[str, Any]:
        batch = dict(self.adapter.prepare_inputs(samples, self.processor, config=self.model.config))
        # The executor coordinates preparation failures before any sharded forward.
        return to(batch, device=self.spec.device) if self.spec.mode == "train" else batch

    @torch.inference_mode()
    def predict(self, batch: dict[str, Any], **options: Any) -> Any:
        if not self.adapter.supports_inference or self.trainable_module.training:
            raise RuntimeError("Prediction requires an inference-capable adapter and a model in eval mode")
        if self.spec.mode != "inference":
            raise RuntimeError("Prediction requires mode='inference' with inference preprocessing")
        raw = self.adapter.predict(self.model, to(batch, device=self.spec.device), options)
        return self.adapter.postprocess(raw)

    def forward_train(self, batch: dict[str, Any]) -> TrainingResult:
        if self.spec.mode != "train":
            raise RuntimeError("Supervised forward requires mode='train'")
        output = self.adapter.forward_train(self.model, batch)
        loss = self.adapter.compute_loss(output, batch)
        return training_result(output, loss, training=self.trainable_module.training)


def _select_adapter(adapter: str | DiffusersAdapter) -> DiffusersAdapter:
    if isinstance(adapter, str):
        if adapter != "klein":
            raise ValueError(f"Unknown Diffusers adapter {adapter!r}")
        from cosmos_framework.runtime.backends.diffusers.klein import KleinAdapter

        return KleinAdapter()
    if isinstance(adapter, (nn.Module, type)) or not callable(getattr(adapter, "validate_snapshot", None)):
        raise TypeError("Use a stateless Diffusers adapter instance with validate_snapshot(path)")
    return adapter


def build_diffusers(
    *,
    backend: str = "diffusers",
    pretrained_model_name_or_path: str | Path,
    task: str = "text-to-image",
    adapter: str | DiffusersAdapter = "klein",
    mode: Literal["inference", "train"] = "inference",
    stage: str | None = None,
    revision: str | None = None,
    local_files_only: bool = False,
    device: str = "cpu",
    dtype: str = "float32",
) -> GeneralDiffusersBackend:
    """Build one worker's task runtime from a pinned Hub snapshot or an offline directory."""
    if backend != "diffusers":
        raise ValueError(f"Expected backend='diffusers', got {backend!r}")
    selected = _select_adapter(adapter)
    validate_task_request(selected, task=task, mode=mode, stage=stage)
    precision = resolve_dtype(dtype)
    target = torch.device(device)
    if target.type not in ("cpu", "cuda"):
        raise ValueError(f"Unsupported target device: {target}")
    if target.type == "cuda" and (
        not torch.cuda.is_available() or (target.index is not None and target.index >= torch.cuda.device_count())
    ):
        raise ValueError(f"Unavailable target device: {target}")
    path = resolve_snapshot(pretrained_model_name_or_path, revision=revision, local_files_only=local_files_only)
    selected.validate_snapshot(path)
    spec = DiffusersSpec(path, task, target, precision, mode, stage)
    if mode == "train":
        spec.snapshot_digest = training_snapshot_digest(path)
    model = selected.build_model(spec)
    if not spec._loaded:
        raise TypeError("The adapter must use spec.load()")
    module = selected.primary_module(model)
    if not isinstance(module, nn.Module):
        raise TypeError("The adapter must select a primary torch.nn.Module")
    processor = selected.build_processor(spec, model)
    if mode == "train":
        selected.configure_training(model, stage=stage)
    else:
        module.eval()
    return GeneralDiffusersBackend(spec, model, processor, selected)
