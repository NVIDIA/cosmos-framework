# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# The original NVIDIA source is also available under Apache-2.0.
"""Storage-independent state ports for embedded and standalone training execution."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any

import torch
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
    get_optimizer_state_dict,
    set_model_state_dict,
    set_optimizer_state_dict,
)

if TYPE_CHECKING:
    from cosmos_framework.trainer.optimization.optimizer_factory import OptimizersContainer


def model_state_dict(
    model: torch.nn.Module, *, full_state_dict: bool = False, cpu_offload: bool = False
) -> dict[str, Any]:
    """Expose canonical model FQNs; the caller owns snapshot durability and publication."""
    return get_model_state_dict(  # [*parameter] values
        model, options=StateDictOptions(full_state_dict=full_state_dict, cpu_offload=cpu_offload)
    )


def restore_model_state_dict(
    model: torch.nn.Module, state: dict[str, Any], *, full_state_dict: bool = False, strict: bool = True
) -> None:
    set_model_state_dict(
        model,
        model_state_dict=state,
        options=StateDictOptions(full_state_dict=full_state_dict, strict=strict),
    )


def optimizer_state_dict(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | OptimizersContainer,
    *,
    full_state_dict: bool = False,
    cpu_offload: bool = False,
) -> dict[str, Any]:
    """Read optimizer-owned state without consuming a cold optimizer's first update.

    Native containers keep their own flattened DCP schema. A plain optimizer uses
    Torch's FQN state protocol, also used by application-owned checkpoint stores.
    Custom state outside ``state_dict`` remains the optimizer owner's responsibility.
    """
    if not isinstance(optimizer, torch.optim.Optimizer):
        if full_state_dict or cpu_offload:
            raise ValueError("Native optimizer containers expose sharded checkpoint state")
        return optimizer.state_dict()

    initialize = getattr(optimizer, "initialize_state_for_checkpoint", None)
    if callable(initialize):
        initialize()
    initial = optimizer.state_dict()
    pristine = not initial["state"] and not any("step" in group for group in initial["param_groups"])
    original = copy.deepcopy(initial) if pristine else None
    gradients = (
        [(parameter, parameter.grad) for group in optimizer.param_groups for parameter in group["params"]]
        if pristine
        else []
    )  # [*parameter], [*gradient]
    try:
        if pristine:
            for group in optimizer.param_groups:
                group["lr"] = 0.0
            for parameter, _gradient in gradients:
                parameter.grad = None
        state = get_optimizer_state_dict(  # [*optimizer-state] values
            model,
            optimizer,
            options=StateDictOptions(full_state_dict=full_state_dict, cpu_offload=cpu_offload),
        )
        if pristine and state:
            # Torch shapes cold state with a synthetic step. Neither the live optimizer
            # nor the saved snapshot may inherit that step or its invented moments.
            state["state"] = {}
            state["param_groups"] = [
                {**previous, "params": group["params"]}
                for group, previous in zip(state["param_groups"], initial["param_groups"])
            ]
        return state
    finally:
        if original is not None:
            optimizer.load_state_dict(original)
            for parameter, gradient in gradients:
                parameter.grad = gradient  # [*gradient]


def restore_optimizer_state_dict(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | OptimizersContainer,
    state: dict[str, Any],
    *,
    full_state_dict: bool = False,
) -> None:
    if not isinstance(optimizer, torch.optim.Optimizer):
        if full_state_dict:
            raise ValueError("Native optimizer containers expose sharded checkpoint state")
        optimizer.load_state_dict(state)
        return
    if not state["state"]:
        # With no moments to reshard, the optimizer's public loader restores group
        # options directly. The full-state setter otherwise materializes a probe
        # step even though the checkpoint explicitly records a pristine optimizer.
        optimizer.load_state_dict(state)
        return
    set_optimizer_state_dict(
        model, optimizer, optim_state_dict=state, options=StateDictOptions(full_state_dict=full_state_dict)
    )
