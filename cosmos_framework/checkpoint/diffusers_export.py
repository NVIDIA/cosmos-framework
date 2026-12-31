# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Export a materialized training runtime for upstream Diffusers inference.

This writes inference artifacts. Use CF's distributed checkpointer for optimizer,
scheduler, RNG, and data state when resuming training.
"""

from __future__ import annotations

import inspect
import os
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch.distributed.fsdp import FSDPModule, FullyShardedDataParallel
from torch.distributed.tensor import DTensor

from cosmos_framework.runtime.backends.diffusers.snapshot import validate_snapshot

if TYPE_CHECKING:
    from cosmos_framework.runtime.backends.diffusers.backend import GeneralDiffusersBackend


_LORA_FILENAME = "pytorch_lora_weights.safetensors"


def _check_local_model(runtime: GeneralDiffusersBackend) -> None:
    if int(os.environ.get("WORLD_SIZE", "1")) != 1 or (
        torch.distributed.is_initialized() and torch.distributed.get_world_size() != 1
    ):
        raise RuntimeError("Diffusers export requires a single worker")
    wrappers = (FSDPModule, FullyShardedDataParallel, torch.nn.parallel.DistributedDataParallel)
    for component in runtime.model.components.values():
        if not isinstance(component, torch.nn.Module):
            continue
        if any(isinstance(module, wrappers) for module in component.modules()):
            raise RuntimeError("Restore the checkpoint on an unwrapped model before export")
        if any(t.is_meta or isinstance(t, DTensor) for t in chain(component.parameters(), component.buffers())):
            raise RuntimeError("Diffusers export requires materialized, unsharded weights")


def _lora_weights(runtime: GeneralDiffusersBackend) -> dict[str, torch.Tensor]:
    module = runtime.trainable_module
    configs = getattr(module, "peft_config", None)
    if not configs or len(configs) != 1 or not callable(getattr(runtime.model, "save_lora_weights", None)):
        raise ValueError("Expected a pipeline supporting exactly one LoRA adapter")
    name, config = next(iter(configs.items()))
    # The plain Diffusers weight format infers alpha from rank. Do not lose custom scaling.
    if (
        getattr(config, "peft_type", None) != "LORA"
        or config.r != config.lora_alpha
        or config.use_rslora
        or config.use_dora
        or config.rank_pattern
        or config.alpha_pattern
        or config.bias != "none"
        or config.modules_to_save
    ):
        raise ValueError("Only standard LoRA with alpha equal to rank is supported")
    from peft import get_peft_model_state_dict

    weights = get_peft_model_state_dict(module, adapter_name=name)
    if not weights or any(not key.endswith((".lora_A.weight", ".lora_B.weight")) for key in weights):
        raise ValueError("Expected only LoRA A/B weights")
    return {
        key: value.detach().to(device="cpu", dtype=runtime.spec.dtype).contiguous() for key, value in weights.items()
    }


def _prepare_lora(
    runtime: GeneralDiffusersBackend,
) -> tuple[str, dict[str, torch.Tensor]]:
    module = runtime.trainable_module
    names = [name for name, part in runtime.model.components.items() if part is module]
    if len(names) != 1:
        raise ValueError("LoRA export requires a unique pipeline component for the primary module")
    component = names[0]
    layers = _lora_weights(runtime)
    argument = f"{component}_lora_layers"
    # Some pipelines accept arbitrary kwargs but only serialize explicitly named components.
    if argument not in inspect.signature(runtime.model.save_lora_weights).parameters:
        raise ValueError(f"Pipeline does not support LoRA export for {component!r}")
    return component, layers


def _validate_lora(path: Path, component: str, layers: dict[str, torch.Tensor]) -> None:
    """Check the exact component key set and stored tensors without loading a second model."""
    from safetensors import safe_open

    expected = {f"{component}.{key}": value for key, value in layers.items()}
    with safe_open(str(path / _LORA_FILENAME), framework="pt", device="cpu") as artifact:
        keys = set(artifact.keys())
        if keys != expected.keys():
            raise ValueError(
                f"LoRA export key mismatch: missing={sorted(expected.keys() - keys)}, "
                f"unexpected={sorted(keys - expected.keys())}"
            )
        for key, value in expected.items():
            actual = artifact.get_tensor(key)
            if actual.dtype != value.dtype or not torch.equal(actual, value):
                raise ValueError(f"LoRA export tensor mismatch: {key}")


def export_diffusers(runtime: GeneralDiffusersBackend, destination: str | Path) -> Path:
    """Write a new upstream snapshot (full) or load_lora_weights directory (LoRA).

    Export the existing pipeline in place, preserving master parameter precision.
    Only the LoRA inference artifact is cast to the runtime's requested dtype.
    A directory containing .export-incomplete must not be used for inference.
    """
    stage = runtime.spec.stage
    if runtime.spec.mode != "train" or stage not in ("full", "lora"):
        raise ValueError("Expected a full or LoRA training runtime")
    path = Path(destination).expanduser()
    if path.resolve().is_relative_to(runtime.spec.path.resolve()):
        raise ValueError("Export outside the original Diffusers snapshot")
    _check_local_model(runtime)
    if stage == "full" and getattr(runtime.trainable_module, "peft_config", None):
        raise ValueError("Full export requires a primary module without attached adapters")
    lora = _prepare_lora(runtime) if stage == "lora" else None
    path.mkdir(parents=True, exist_ok=False)
    pending = path / ".export-incomplete"
    pending.touch(exist_ok=False)
    if lora is not None:
        component, layers = lora
        runtime.model.save_lora_weights(
            str(path),
            **{f"{component}_lora_layers": layers.copy()},
            safe_serialization=True,
            weight_name=_LORA_FILENAME,
        )
        _validate_lora(path, component, layers)
    else:
        runtime.model.save_pretrained(str(path), safe_serialization=True)
        validate_snapshot(path)
        runtime.adapter.validate_snapshot(path)
    pending.unlink()
    return path
