# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pytest
import torch

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

from cosmos_framework.generation.diffusion.solvers.fixed_step import FixedStepSampler
from cosmos_framework.inference.sampling.diffusion_policy import EDMSampler, UniPCSampler


def test_fixed_step_invokes_callback_per_step() -> None:
    calls: list[tuple[int, int]] = []
    sampler = FixedStepSampler(t_list=[1.0, 0.6, 0.3, 0.0])
    noise = torch.randn(8)
    sampler(
        lambda latent, timestep: torch.zeros_like(latent),
        noise,
        seed=0,
        step_callback=lambda i, n: calls.append((i, n)),
    )
    assert calls == [(0, 3), (1, 3), (2, 3)]


def test_unipc_invokes_callback_per_step() -> None:
    calls: list[tuple[int, int]] = []
    sampler = UniPCSampler(tensor_kwargs={"device": torch.device("cpu")})
    noise = torch.randn(4, 1, 2, 2)
    sampler(
        lambda latent, timestep: torch.zeros_like(latent),
        noise,
        num_steps=5,
        seed=0,
        step_callback=lambda i, n: calls.append((i, n)),
    )
    assert calls == [(i, 5) for i in range(5)]


def test_edm_invokes_callback_per_step_before_evaluations() -> None:
    calls: list[tuple[int, int]] = []
    evaluations: list[int] = []

    def x0_fn(noisy: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        evaluations.append(len(calls))
        return torch.zeros_like(noisy)

    sampler = EDMSampler()
    sampler(
        x0_fn,
        torch.randn(1, 4),
        num_steps=6,
        step_callback=lambda i, n: calls.append((i, n)),
    )
    num_steps = calls[-1][1]
    assert [c[0] for c in calls] == list(range(num_steps))
    # every model evaluation happened after at least one callback
    assert min(evaluations) >= 1


def test_edm_rk_multi_eval_callback_once_per_step_before_evaluations() -> None:
    """RK solvers (e.g. 2mid) evaluate the model more than once per step; the
    callback must still fire exactly once per step, before all of that step's
    evaluations — so a per-step precision switch covers every evaluation."""
    calls: list[tuple[int, int]] = []
    evals_per_step: dict[int, int] = {}

    def x0_fn(noisy: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        assert calls, "model evaluated before any step callback"
        evals_per_step[calls[-1][0]] = evals_per_step.get(calls[-1][0], 0) + 1
        return torch.zeros_like(noisy)

    sampler = EDMSampler()
    sampler(
        x0_fn,
        torch.randn(1, 4),
        num_steps=6,
        solver_option="2mid",
        step_callback=lambda i, n: calls.append((i, n)),
    )
    num_steps = calls[-1][1]
    # exactly one callback per step, in order
    assert [c[0] for c in calls] == list(range(num_steps))
    # the RK 2mid branch ran multiple evaluations per step, all attributed to
    # the step whose callback had already fired
    assert all(count >= 2 for step, count in evals_per_step.items() if step < num_steps - 1), evals_per_step


def test_callback_default_none_keeps_behavior() -> None:
    sampler = FixedStepSampler(t_list=[1.0, 0.5, 0.0])
    noise = torch.randn(8)
    out_a = sampler(lambda latent, timestep: torch.zeros_like(latent), noise, seed=1)
    out_b = sampler(lambda latent, timestep: torch.zeros_like(latent), noise, seed=1, step_callback=lambda i, n: None)
    torch.testing.assert_close(out_a, out_b)
