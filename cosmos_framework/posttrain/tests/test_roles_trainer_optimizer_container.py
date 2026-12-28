# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""The posttrain trainer drives its optimizer through the framework's ``OptimizersContainer``.

A single optimizer retains its raw ``self.opt`` and checkpoint layout on both backends.
Only the framework trainer can also step multiple disjoint optimizers for one role.
"""

from __future__ import annotations

import pytest
import torch

from cosmos_framework.trainer.optimization.optimizer_factory import OptimizersContainer
from cosmos_framework.posttrain.algorithm.sft import make_objective
from cosmos_framework.posttrain.integrations.framework_trainer.trainer import FrameworkTrainer
from cosmos_framework.posttrain.roles.trainer.factory import causal_trainer_type
from cosmos_framework.posttrain.tests.helpers.sft_objective import MemoryPacker, Policy, sample_batch

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.mark.parametrize("backend", ["posttrain", "framework"])
def test_the_trainer_wraps_its_optimizer_in_the_framework_container(backend: str) -> None:
    packer = MemoryPacker()
    policy = Policy()
    optimizer = torch.optim.AdamW(policy.parameters(), lr=0.03)
    trainer = causal_trainer_type(backend)(policy, make_objective(packer), optimizer, grad_accum=1)
    assert isinstance(trainer.optimizers, OptimizersContainer) and trainer.optimizers.optimizers == [optimizer]
    assert trainer.opt is optimizer
    before = {name: value.detach().clone() for name, value in policy.state_dict().items()}
    assert trainer.train(sample_batch(packer))["optim/update_outcome"] == "applied"
    assert any(not torch.equal(before[name], value) for name, value in policy.state_dict().items())
    # The next window's first attempt clears the gradients through the container (set_to_none).
    trainer._begin_update_attempt()
    assert all(parameter.grad is None for parameter in policy.parameters())


@pytest.mark.parametrize("backend", ["posttrain", "framework"])
def test_a_container_may_be_handed_in_and_must_hold_one_optimizer(backend: str) -> None:
    packer = MemoryPacker()
    policy = Policy()
    optimizer = torch.optim.AdamW(policy.parameters(), lr=0.03)
    container = OptimizersContainer.from_optimizers(policy, [optimizer])
    trainer = causal_trainer_type(backend)(policy, make_objective(packer), container, grad_accum=1)
    assert trainer.optimizers is container and trainer.opt is optimizer
    assert trainer.train(sample_batch(packer))["optim/update_outcome"] == "applied"

    # Rebinding `opt` rebuilds the container around the new optimizer: the two can never point at different ones, and
    # the replacement is the optimizer that steps (the framework backend's execution session is rebound too).
    swapped = torch.optim.AdamW(policy.parameters(), lr=0.01)
    steps_before = int(next(iter(optimizer.state.values()))["step"])
    trainer.opt = swapped
    assert trainer.opt is swapped and trainer.optimizers.optimizers == [swapped]
    if backend == "framework":
        assert isinstance(trainer, FrameworkTrainer)
        assert trainer.execution.optimizer is swapped
    assert trainer.train(sample_batch(packer))["optim/update_outcome"] == "applied"
    assert all(int(swapped.state[p]["step"]) == 1 for p in policy.parameters()), "the replacement stepped"
    assert int(next(iter(optimizer.state.values()))["step"]) == steps_before, "the replaced optimizer did not"

    two = Policy()
    parameters = list(two.parameters())
    first = torch.optim.AdamW(parameters[:1], lr=0.03)
    rest = torch.optim.AdamW(parameters[1:], lr=0.03)
    split = OptimizersContainer.from_optimizers(two, [first, rest])
    if backend == "posttrain":
        with pytest.raises(NotImplementedError, match="one optimizer"):
            causal_trainer_type(backend)(two, make_objective(packer), split, grad_accum=1)
        return

    # The container partitions the policy across two optimizers. Both must advance on the same update.
    paired = causal_trainer_type(backend)(two, make_objective(packer), split, grad_accum=1)
    assert paired.optimizers is split
    assert paired.train(sample_batch(packer))["optim/update_outcome"] == "applied"
    assert int(first.state[parameters[0]]["step"]) == 1
    assert all(int(rest.state[p]["step"]) == 1 for p in parameters[1:])


@pytest.mark.parametrize("backend", ["posttrain", "framework"])
def test_parameters_optimized_outside_the_policy_module_still_build_a_trainer(backend: str) -> None:
    """A recipe may optimize tensors that are not under `model.net` (a head, a value network, an adapter's own
    parameters): the container is rooted at a module that owns them all, so construction keeps working."""
    packer = MemoryPacker()
    policy = Policy()
    outside = torch.nn.Parameter(torch.zeros(3))
    optimizer = torch.optim.AdamW([*policy.parameters(), outside], lr=0.03)
    trainer = causal_trainer_type(backend)(policy, make_objective(packer), optimizer, grad_accum=1)
    assert trainer.opt is optimizer and trainer.optimizers.optimizers == [optimizer]
    assert any(parameter is outside for parameter in trainer.optimizers.model.parameters())
    assert trainer.train(sample_batch(packer))["optim/update_outcome"] == "applied"
