# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Inference composition of the published-family factory and checkpoint reader."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import TYPE_CHECKING, Literal, get_args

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

    from cosmos_framework.configs.base.defaults.compile import CompileConfig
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
    ep_size: int = 1,
    lb: int = 1,
    fsdp_separate_reasoner_mlp: bool = False,
) -> ParallelDims | None:
    import torch.distributed as dist

    from cosmos_framework.parallelism.mesh import ParallelDims

    degrees = {"dp_shard_size": dp_shard_size, "cp_size": cp_size, "cfgp_size": cfgp_size, "ep_size": ep_size}
    for name, degree in degrees.items():
        if type(degree) is not int or degree < 1:
            raise ValueError(f"{name} must be a positive integer, got {degree!r}.")
    if cp_size % ep_size:
        # EP groups are contiguous ranks inside the innermost (CP) axis, so this keeps each in one CFG branch.
        raise ValueError("ep_size must divide cp_size; EP cannot cross CFG branches or inference replicas.")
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
        ep=ep_size,
        lb=lb,
        enable_inference_mode=True,
        fsdp_separate_reasoner_mlp=fsdp_separate_reasoner_mlp,
    )


MoEBackendChoice = Literal["native", "flash_infer_hopper_mega_moe"]
"""Inference choice for routed experts; ``None`` keeps the default described in :func:`reconfigure_moe_backend`."""

MOE_BACKENDS: tuple[str, ...] = get_args(MoEBackendChoice)


def reconfigure_moe_backend(model: torch.nn.Module, compile_config: CompileConfig, moe_backend: str | None) -> None:
    """Apply the inference MoE backend to every routed expert of a model whose loader wrote canonical weights.

    Both checkpoint formats load canonical rows: :func:`load_mot_network` (Diffusers) and ``load_model_from_checkpoint``
    (DCP) call this on their eval-mode model after loading, before the first forward. Each expert then applies the
    backend itself (``MoEExperts.reconfigure_moe_backend``); Hopper MegaMoE experts reorder their local ``gate_up_proj``
    shards in place for the kernel and are inference-only from then on.

    Unset keeps each routed expert's configured backend (``native`` unless the model config chose another). An explicit
    choice applies to every routed expert: ``native`` forces native execution, and ``flash_infer_hopper_mega_moe`` raises
    instead of falling back. Both run BF16, so an explicit choice also resets an NVFP4 expert's precision; its weights
    are stored canonically and only a quantized backend's packing quantizes them. Either way each expert keeps the
    native grouped GEMM its loader selected (``MoEBackendConfig.grouped_gemm``, from ``model.config.moe``).
    """
    from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.interface import MoEExperts
    from cosmos_framework.runtime.logging import log

    if moe_backend is not None and moe_backend not in MOE_BACKENDS:
        raise ValueError(f"moe_backend must be one of {MOE_BACKENDS} or None, got {moe_backend!r}.")
    # Both CUDA-graph routes exclude backends
    # that cannot be captured.
    use_cuda_graphs = compile_config.use_cuda_graphs or compile_config.ar_post_saturation_mode == "cuda-graph"
    reordered = 0
    for module in model.modules():
        if isinstance(module, MoEExperts):
            config = module.backend_config
            if moe_backend is not None:
                config = dataclasses.replace(config, backend=moe_backend, precision="bf16")
            reordered += module.reconfigure_moe_backend(config, use_cuda_graphs=use_cuda_graphs)
    if reordered:
        log.info(f"Reordered {reordered} MoE experts into the Hopper MegaMoE row order")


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
    ep_size: int = 1,
    pipeline_config: MoTPipelineConfig | None = None,
    moe_backend: str | None = None,
) -> torch.nn.Module:
    """Completely load a published Nano, Edge or Super denoiser; nontrivial degrees need the caller's process group.

    ``moe_backend`` selects the routed-expert backend (:data:`MOE_BACKENDS`); ``None`` keeps the configured backends.
    """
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
        ep_size=ep_size,
        lb=config.parallelism.vae_load_balance_group_size,
        fsdp_separate_reasoner_mlp=config.parallelism.fsdp_separate_reasoner_mlp,
    )
    dtype = getattr(torch, config.precision) if dtype is None else dtype
    if dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError(f"Unsupported inference compute dtype: {dtype!r}")
    model = build_mot_network(snapshot, dtype=dtype, include_visual=include_visual, pipeline_config=config)
    if config.parallelism.inference_cpu_initialization:
        from cosmos_framework.inference.optimization.component_offload import (
            reject_unsupported_offload_network,
        )

        reject_unsupported_offload_network(model)
    # The native experts' grouped GEMM (``model.config.moe.grouped_gemm``), before compile so the compiled forward sees
    # it. A config trained with quack on SM100 keeps torch._grouped_mm (with a warning) where quack cannot run.
    from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.interface import (
        configure_moe_grouped_gemm,
    )

    configure_moe_grouped_gemm(model, config.moe.grouped_gemm)
    # legacy: projects/cosmos3/cosmos3/models/omni_mot_model.py:OmniMoTModel.build_net
    model.pad_for_cuda_graphs = bool(config.compile.use_cuda_graphs)
    prepare_published_quantization(model, snapshot, dp_shard_size=dp_shard_size)
    _checkpoint_plan(model, snapshot)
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
    else:
        model.to_empty(device=device)
        model.init_weights(buffer_device=device)
    load_diffusers_weights(model, snapshot)
    finalize_published_quantization(model, snapshot)
    reconfigure_moe_backend(model, config.compile, moe_backend)
    model.language_model._local_checkpoint_dir = str(snapshot.path)
    if include_visual and hasattr(model.language_model, "_ensure_vision_tower"):
        model.language_model._ensure_vision_tower()
    model.inference_dtype = dtype
    return model
