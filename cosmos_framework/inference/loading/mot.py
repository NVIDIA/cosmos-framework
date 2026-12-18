# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Inference composition of the published-family factory and checkpoint reader."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

from cosmos_framework.checkpoint.formats.diffusers import DiffusersSnapshot as DiffusersSnapshot
from cosmos_framework.checkpoint.formats.diffusers import _checkpoint_plan
from cosmos_framework.checkpoint.formats.diffusers import (
    _diffusers_to_net_key as _diffusers_to_net_key,
)
from cosmos_framework.checkpoint.formats.diffusers import (
    load_diffusers_weights as load_diffusers_weights,
)

if TYPE_CHECKING:
    import torch

    from cosmos_framework.parallelism.mesh import ParallelDims
    from cosmos_framework.trainer.pipelines.mot.config import MoTPipelineConfig


def build_mot_network(
    snapshot: DiffusersSnapshot,
    *,
    device: str | torch.device = "meta",
    dtype: torch.dtype | None = None,
    include_visual: bool = False,
    pipeline_config: MoTPipelineConfig | None = None,
) -> torch.nn.Module:
    """Compose the canonical MoT network from the snapshot's resolved pipeline configuration."""
    from cosmos_framework.runtime.manifests.mot_hf import build_mot_network as build_network

    config = pipeline_config or _pipeline_config_from_snapshot(snapshot, dtype=dtype, include_visual=include_visual)
    if dtype is not None and config.precision != str(dtype).removeprefix("torch."):
        raise ValueError("Compute dtype must agree with the resolved pipeline configuration.")
    return build_network(config, device=device)


def _pipeline_config_from_snapshot(
    snapshot: DiffusersSnapshot, *, dtype: torch.dtype | None = None, include_visual: bool = False
) -> MoTPipelineConfig:
    from cosmos_framework.inference.config.hf import pipeline_config_from_hf

    scheduler_path = snapshot.path / "scheduler/scheduler_config.json"
    return pipeline_config_from_hf(
        snapshot.config,
        snapshot.transformer,
        snapshot.vae,
        json.loads(scheduler_path.read_text()) if scheduler_path.exists() else None,
        precision=str(dtype).removeprefix("torch.") if dtype is not None else None,
        include_visual=include_visual,
    )


def _inference_parallel_dims(
    device: torch.device,
    *,
    dp_shard_size: int,
    cp_size: int,
    cfgp_size: int,
    lb: int = 1,
    fsdp_cpu_offload: bool = False,
    fsdp_separate_reasoner_mlp: bool = False,
) -> ParallelDims | None:
    import torch.distributed as dist

    from cosmos_framework.parallelism.mesh import ParallelDims

    degrees = {"dp_shard_size": dp_shard_size, "cp_size": cp_size, "cfgp_size": cfgp_size}
    for name, degree in degrees.items():
        if type(degree) is not int or degree < 1:
            raise ValueError(f"{name} must be a positive integer, got {degree!r}.")
    if fsdp_cpu_offload and dp_shard_size == 1:
        raise ValueError("FSDP CPU offload requires dp_shard_size > 1.")
    if all(degree == 1 for degree in degrees.values()):
        return None
    if not dist.is_initialized():
        raise ValueError("Distributed loading requires an initialized torch.distributed process group.")
    world_size = dist.get_world_size()
    for name, degree in degrees.items():
        if degree > world_size or world_size % degree:
            raise ValueError(f"{name}={degree} must divide the initialized world size {world_size}.")
    if device.type != "cuda" and dp_shard_size > 1:
        raise ValueError("FSDP inference loading requires a CUDA device.")
    return ParallelDims(
        world_size=world_size,
        dp_shard=dp_shard_size,
        dp_replicate=world_size // dp_shard_size,
        cp=cp_size,
        cfgp=cfgp_size,
        lb=lb,
        enable_inference_mode=True,
        fsdp_cpu_offload=fsdp_cpu_offload,
        fsdp_separate_reasoner_mlp=fsdp_separate_reasoner_mlp,
    )


def load_mot_network(
    source: str | Path | DiffusersSnapshot,
    *,
    device: str | torch.device = "cuda",
    dtype: torch.dtype | None = None,
    revision: str | None = None,
    local_files_only: bool = False,
    include_visual: bool = False,
    dp_shard_size: int = 1,
    cp_size: int = 1,
    cfgp_size: int = 1,
    pipeline_config: MoTPipelineConfig | None = None,
) -> torch.nn.Module:
    """Completely load a published Nano, Edge or Super denoiser; nontrivial degrees need the caller's process group."""
    import torch

    from cosmos_framework.inference.loading.catalog import resolve_public_model
    from cosmos_framework.inference.loading.compile import apply_original_compiler_settings
    from cosmos_framework.inference.loading.quantization import (
        finalize_published_quantization,
        prepare_published_quantization,
    )

    device = torch.device(device)
    if device.type == "meta":
        raise ValueError("Loading weights requires a materialized device, not meta.")
    snapshot = (
        source
        if isinstance(source, DiffusersSnapshot)
        else DiffusersSnapshot.from_pretrained(
            resolve_public_model(source), revision=revision, local_files_only=local_files_only
        )
    )
    if include_visual and snapshot.family == "nemotron":
        from cosmos_framework.checkpoint.formats.huggingface import _load_bundled_vision_tower

        if _load_bundled_vision_tower(str(snapshot.path)) is None:
            raise FileNotFoundError("Edge visual loading requires a vision_encoder bundle in the selected snapshot.")
    config = pipeline_config or _pipeline_config_from_snapshot(snapshot, dtype=dtype, include_visual=include_visual)
    # legacy: projects/cosmos3/cosmos3/models/omni_mot_model.py:OmniMoTModel.set_up_parallelism (the VAE work-sharing
    # group size comes from config.parallelism; the degrees are the caller's).
    parallel_dims = _inference_parallel_dims(
        device,
        dp_shard_size=dp_shard_size,
        cp_size=cp_size,
        cfgp_size=cfgp_size,
        lb=config.parallelism.vae_load_balance_group_size,
        fsdp_cpu_offload=config.parallelism.fsdp_cpu_offload,
        fsdp_separate_reasoner_mlp=config.parallelism.fsdp_separate_reasoner_mlp,
    )
    dtype = getattr(torch, config.precision) if dtype is None else dtype
    if dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError(f"Unsupported inference compute dtype: {dtype!r}")
    model = build_mot_network(snapshot, dtype=dtype, include_visual=include_visual, pipeline_config=config)
    # legacy: projects/cosmos3/cosmos3/models/omni_mot_model.py:OmniMoTModel.build_net
    model.pad_for_cuda_graphs = bool(config.compile.use_cuda_graphs)
    prepare_published_quantization(model, snapshot, dp_shard_size=dp_shard_size)
    _checkpoint_plan(model, snapshot)
    if config.parallelism.fsdp_cpu_offload:
        # Initialize buffers before FSDP materializes and offloads each decoder block.
        model.init_weights(buffer_device=device)
    if parallel_dims is not None or config.compile.enabled:
        from cosmos_framework.runtime.manifests.mot_hf import parallelize_inference_network

        model = parallelize_inference_network(
            model,
            parallel_dims,
            device,
            compile_config=config.compile,
            attention_io_layout=config.attention_io_layout,
        )
    # legacy: packages/cosmos3/cosmos3/model.py:Cosmos3OmniModel.before_load_model
    apply_original_compiler_settings()
    if config.parallelism.inference_cpu_initialization:
        from cosmos_framework.inference.optimization.component_offload import (
            materialize_inference_net_on_cpu,
        )

        materialize_inference_net_on_cpu(model, buffer_device=device)
    elif config.parallelism.fsdp_cpu_offload:
        from cosmos_framework.runtime.manifests.mot import materialize_non_offloaded_state

        materialize_non_offloaded_state(model, device=device)
    else:
        model.to_empty(device=device)
        model.init_weights(buffer_device=device)
    load_diffusers_weights(model, snapshot)
    finalize_published_quantization(model, snapshot)
    model.language_model._local_checkpoint_dir = str(snapshot.path)
    if include_visual and hasattr(model.language_model, "_ensure_vision_tower"):
        model.language_model._ensure_vision_tower()
    model.inference_dtype = dtype
    return model
