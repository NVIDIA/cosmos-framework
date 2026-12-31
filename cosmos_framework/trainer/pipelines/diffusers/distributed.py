# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Explicit FSDP2 setup for a preloaded Diffusers module."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.fsdp import FSDPModule

from cosmos_framework.parallelism import context
from cosmos_framework.parallelism.mesh import ParallelDims
from cosmos_framework.parallelism.strategies.fsdp import shard_blocks_then_root
from cosmos_framework.trainer.pipelines.diffusers.pipeline import DiffusersPipeline


def _shard_modules(root: nn.Module, blocks: list[nn.Module], dims: ParallelDims, *, replicate_frozen: bool) -> None:
    if replicate_frozen:
        # Match rank zero even when the adapter initialized trainable parameters with rank-local RNG.
        frozen = {name for name, p in root.named_parameters() if not p.requires_grad}
        context.sync_model_states(root, params_and_buffers_to_ignore=frozen, broadcast_buffers=False)
        # CF's ignored_params applies to the root of each call. Keep frozen BF16 tensors
        # replicated instead of grouping them with potentially FP32 trainable factors.
        for unit in [*blocks, root]:
            shard_blocks_then_root(
                unit,
                (),
                dims,
                param_dtype=None,
                reduce_dtype=torch.float32,
                ignored_params=[p for p in unit.parameters() if not p.requires_grad],
            )
    else:
        # Preserve FP32 masters and the single-worker forward's native autocast context.
        shard_blocks_then_root(root, blocks, dims, param_dtype=None, reduce_dtype=torch.float32)


@contextmanager
def agree_on_inputs(transformer: nn.Module) -> Iterator[None]:
    """Finish rank-local preprocessing on every worker before any FSDP all-gather."""
    if not isinstance(transformer, FSDPModule) or context.get_world_size() == 1:
        yield
        return
    # Allocate before encoding so even a failed allocation during encoding can be reported.
    failed = torch.zeros((), dtype=torch.int32, device=next(transformer.parameters()).device)
    reason = None
    try:
        yield
    except Exception as exc:  # noqa: BLE001 - all peers must participate before raising
        reason = f"{type(exc).__name__}: {exc}"
        failed.fill_(1)
    dist.all_reduce(failed, op=dist.ReduceOp.MAX)
    if failed.item():
        errors = context.all_gather_object(reason)
        details = "; ".join(f"rank {i}: {message}" for i, message in enumerate(errors) if message)
        raise RuntimeError(f"Invalid distributed training input: {details}")


@contextmanager
def agree_training_setup() -> Iterator[dict[str, Any]]:
    """Gather local validation failures and configuration before creating any mesh or training state."""
    contract: dict[str, Any] = {}
    if context.get_world_size() == 1:
        yield contract
        return
    error = None
    try:
        yield contract
    except Exception as exc:  # noqa: BLE001 - peers need a serializable reason before entering FSDP
        error = f"{type(exc).__name__}: {exc}"
    records = context.all_gather_object((contract, error))
    failures = [f"rank {rank}: {reason}" for rank, (_, reason) in enumerate(records) if reason]
    if failures:
        raise RuntimeError("Invalid distributed training setup: " + ", ".join(failures))
    differences = {k for peer, _ in records for k in peer.keys() | contract.keys() if peer.get(k) != contract.get(k)}
    if differences:
        raise ValueError(f"Ranks disagree on distributed training configuration: {sorted(differences)}")


def sharding_contract(
    pipeline: DiffusersPipeline, blocks: list[nn.Module], *, fsdp: bool, replicate_frozen: bool
) -> dict[str, Any]:
    """Validate local placement and the exact set of parameters each rank will shard."""
    world = context.get_world_size()
    if int(os.environ.get("WORLD_SIZE", world)) != world:
        raise RuntimeError("WORLD_SIZE does not match the initialized process group")
    if type(fsdp) is not bool:
        raise ValueError("fsdp must be a boolean")
    if world > 1 and not fsdp:
        raise RuntimeError("Distributed training requires explicit FSDP2 sharding with fsdp=True")
    root = pipeline.transformer
    if any(isinstance(module, FSDPModule) for module in root.modules()):
        raise ValueError("The Transformer is already sharded")
    if not fsdp:
        return {}
    if not dist.is_initialized():
        raise RuntimeError("FSDP2 requires an initialized process group")
    if not torch.cuda.is_available():
        raise ValueError("FSDP2 requires CUDA")
    device = torch.device("cuda", torch.cuda.current_device())
    spec = pipeline.runtime.spec
    if spec.device not in (device, torch.device("cuda")) or any(p.device != device for p in root.parameters()):
        raise ValueError("Place the Transformer on the worker's current CUDA device before sharding")
    names = {module: name for name, module in root.named_modules()}
    if len(set(blocks)) != len(blocks) or any(block is root or block not in names for block in blocks):
        raise ValueError("Expected distinct child modules for FSDP2")
    params = [(name, list(p.shape), str(p.dtype), p.requires_grad) for name, p in root.named_parameters()]
    return {
        "stage": spec.stage,
        "task": getattr(spec, "task", None),
        "dtype": str(getattr(spec, "dtype", None)),
        "snapshot_digest": getattr(spec, "snapshot_digest", None),
        "blocks": [names[block] for block in blocks],
        "replicate_frozen": replicate_frozen,
        "max_grad_norm": pipeline.config.max_grad_norm,
        "training_recipe": getattr(spec, "training_recipe", None),
        "parameter_layout": hashlib.sha256(json.dumps(params).encode()).hexdigest(),
    }


def configure_sharding(pipeline: DiffusersPipeline, blocks: list[nn.Module], *, replicate_frozen: bool) -> None:
    """Shard the validated Transformer before optimizer creation."""
    world = context.get_world_size()
    dims = ParallelDims(world_size=world, dp_shard=world, dp_replicate=1)
    dims.build_meshes(device_type="cuda")
    _shard_modules(pipeline.transformer, blocks, dims, replicate_frozen=replicate_frozen)
    pipeline.parallel_dims = dims
