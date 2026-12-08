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


@torch.no_grad()
def average_trainable_gradients(parameters) -> None:
    """Average in canonical order, preserving AdamW's grad=None for globally unused weights."""
    parameters = list(parameters)
    present = torch.tensor([p.grad is not None for p in parameters], device=parameters[0].device, dtype=torch.int32)
    dist.all_reduce(present)
    world = dist.get_world_size()
    for parameter, count in zip(parameters, present.tolist(), strict=True):
        if not count:
            continue
        if parameter.grad is None:
            parameter.grad = torch.zeros_like(parameter)
        dist.all_reduce(parameter.grad)
        parameter.grad.div_(world)
