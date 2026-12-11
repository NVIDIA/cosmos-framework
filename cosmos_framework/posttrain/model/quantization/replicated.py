# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Replicated native adapters. Packed weights and quantizer metadata stay local."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar

import torch
import torch.distributed as dist

# The action family builders are shared by training, evaluation, rollout and export.
# Only the action SFT entrypoint owns the matching gradient reduction and rank-local cursor.
_action_replicated = ContextVar("action_sft_replicated", default=False)


@contextmanager
def action_replica_construction(enabled: bool):
    token = _action_replicated.set(enabled)
    try:
        yield
    finally:
        _action_replicated.reset(token)


def action_replicas_enabled() -> bool:
    return _action_replicated.get()


def adapter_topology(replicated: bool) -> dict:
    world = dist.get_world_size() if dist.is_initialized() else 1
    if (world > 1) != replicated:
        raise ValueError("multi-rank adapter training requires explicit replicated placement on every rank")
    return {"strategy": "replicated" if replicated else "single_device", "world_size": world}


def valid_adapter_topology(value) -> bool:
    if not isinstance(value, dict) or set(value) != {"strategy", "world_size"}:
        return False
    world = value["world_size"]
    return type(world) is int and world >= 1 and value["strategy"] == ("single_device" if world == 1 else "replicated")


@torch.no_grad()
def synchronize_initial_parameters(codec) -> None:
    from cosmos_framework.posttrain.utils.dist import rank_identical
    from cosmos_framework.posttrain.utils.identity import canonical_json_sha256

    rank_identical(canonical_json_sha256(codec.metadata(), context="replica initialization"), "adapter identity")
    for parameter in codec.parameters.values():
        dist.broadcast(parameter, src=0)


# The identifier is part of exact resume. Inference only needs the committed tensors.
GRADIENT_REDUCTION = "rank-ordered-mean-v1"
_BUCKET_BYTES = 8 * 1024 * 1024


def adapter_training_contract(identity: dict, world_size: int) -> dict:
    """Include the gradient arithmetic in exact-resume checks for replicated training."""
    if world_size > 1:
        return {**identity, "replicated_gradient_reduction": GRADIENT_REDUCTION}
    return identity


def _average_bucket(views, packed, exchange, world):
    """Route each block to its owner, add in global rank order, then replicate the mean."""
    used = sum(view.numel() for view in views)
    padded = ((used + world - 1) // world) * world
    block = packed[:padded]
    offset = 0
    for view in views:
        block.narrow(0, offset, view.numel()).copy_(view)
        offset += view.numel()
    block[used:].zero_()
    received = exchange[:padded]
    dist.all_to_all_single(received, block)
    contributions = received.view(world, -1).unbind()
    mean = contributions[0]
    for contribution in contributions[1:]:
        mean.add_(contribution)
    mean.div_(world)
    dist.all_gather_into_tensor(block, mean)
    offset = 0
    for view in views:
        view.copy_(block.narrow(0, offset, view.numel()))
        offset += view.numel()


def _average_dtype_group(gradients, world):
    first = gradients[0]
    total = sum(grad.numel() for grad in gradients)
    if not total:
        return
    capacity = min(total, max(world, _BUCKET_BYTES // first.element_size()))
    capacity = ((capacity + world - 1) // world) * world
    packed = first.new_empty(capacity)
    exchange = torch.empty_like(packed)
    views = []
    used = 0
    for gradient in gradients:
        flat = gradient.view(-1)
        start = 0
        while start < flat.numel():
            count = min(capacity - used, flat.numel() - start)
            views.append(flat.narrow(0, start, count))
            used += count
            start += count
            if used == capacity:
                _average_bucket(views, packed, exchange, world)
                views.clear()
                used = 0
    if views:
        _average_bucket(views, packed, exchange, world)


@torch.no_grad()
def average_trainable_gradients(parameters) -> None:
    """Average only trainables, with the same FP additions on every physical placement.

    NCCL may change the arithmetic order of an all-reduce when a resumed allocation
    has different links. Both data-movement collectives below preserve rank order.
    The two bounded staging buffers are shared by many small adapter tensors.
    """
    parameters = list(parameters)
    present = torch.tensor([p.grad is not None for p in parameters], device=parameters[0].device, dtype=torch.int32)
    dist.all_reduce(present)
    by_dtype = {}
    for parameter, count in zip(parameters, present.tolist(), strict=True):
        if not count:
            continue
        if parameter.grad is None:
            parameter.grad = torch.zeros_like(parameter, memory_format=torch.contiguous_format)
        elif not parameter.grad.is_contiguous():
            parameter.grad = parameter.grad.contiguous()
        by_dtype.setdefault(parameter.grad.dtype, []).append(parameter.grad)
    for gradients in by_dtype.values():
        _average_dtype_group(gradients, dist.get_world_size())
