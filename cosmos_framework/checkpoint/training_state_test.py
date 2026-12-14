# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# The original NVIDIA source is also available under Apache-2.0.
"""Cold optimizer capture does not invent a training update."""

import copy

import pytest
import torch

from cosmos_framework.checkpoint.training_state import (
    optimizer_state_dict,
    restore_optimizer_state_dict,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _step(model: torch.nn.Module, optimizer: torch.optim.Optimizer) -> None:
    optimizer.zero_grad(set_to_none=True)
    inputs = torch.arange(6, dtype=torch.float32).reshape(2, 3) / 6  # [2,3]
    loss = model(inputs).square().mean()  # []
    loss.backward()
    optimizer.step()


def _assert_same_parameters(left: torch.nn.Module, right: torch.nn.Module) -> None:
    for actual, expected in zip(left.parameters(), right.parameters()):  # [*parameter]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_cold_optimizer_checkpoint_does_not_consume_first_update() -> None:
    model = torch.nn.Linear(3, 2)
    control = copy.deepcopy(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    control_optimizer = torch.optim.AdamW(control.parameters(), lr=0.01)
    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter)  # [*parameter]
    gradients = tuple(parameter.grad for parameter in model.parameters())  # [*gradient]

    state = optimizer_state_dict(model, optimizer, full_state_dict=True)

    assert state["state"] == {} and optimizer.state == {}
    assert all(parameter.grad is gradient for parameter, gradient in zip(model.parameters(), gradients))
    _assert_same_parameters(model, control)
    restore_optimizer_state_dict(model, optimizer, state, full_state_dict=True)
    _step(model, optimizer)
    _step(control, control_optimizer)
    _assert_same_parameters(model, control)
    for actual, expected in zip(optimizer.state.values(), control_optimizer.state.values()):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
