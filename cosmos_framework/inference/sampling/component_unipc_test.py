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

import numpy as np
import pytest
import torch

from cosmos_framework.generation.diffusion.solvers.unipc import FlowUniPCMultistepScheduler
from cosmos_framework.inference.sampling.component_unipc import (
    ComponentSchedule,
    component_timestep_grids,
    sample_component_unipc,
)
from cosmos_framework.inference.sampling.diffusion_policy import UniPCSampler, UniPCSamplerConfig

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.mark.parametrize("shift", [1.0, 5.0])
@pytest.mark.parametrize("num_steps", [1, 7])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_equal_shifts_match_legacy_unipc(shift: float, num_steps: int, dtype: torch.dtype) -> None:
    noise = [torch.linspace(-1, 1, 8, dtype=dtype), torch.linspace(-2, 2, 11, dtype=dtype)]  # [8], [11]
    sampler = UniPCSampler(tensor_kwargs={"device": torch.device("cpu")})

    def velocity(values: list[torch.Tensor], timestep: torch.Tensor) -> list[torch.Tensor]:  # B x [N_i], [1,1]
        # Every component depends on all the others, so this checks joint evolution.
        return [0.2 * value.sin() + 0.1 * value.mean() + timestep.item() / 5000 for value in values]  # B x [N_i]

    def joint_velocity(
        values: list[torch.Tensor],
        timesteps: list[torch.Tensor],  # B x [N_i], K x [1,1]
    ) -> list[torch.Tensor]:  # B x [N_i]
        torch.testing.assert_close(timesteps[0], timesteps[1])
        return velocity(values, timesteps[0])

    expected = sampler(velocity, noise, num_steps=num_steps, shift=shift, seed=[3, 7])  # B x [N_i]
    actual = sample_component_unipc(
        joint_velocity,
        noise,
        cfg=sampler.cfg,
        schedule=ComponentSchedule(lengths=[(3, 5), (7, 4)], shifts=(shift, shift)),
        num_steps=num_steps,
    )  # B x [N_i]
    for result, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(result, reference, rtol=0, atol=0)


def test_unequal_shifts_match_individual_samplers_with_one_joint_call_per_step() -> None:
    lengths = [(2, 3, 4), (5, 2, 3)]
    shifts = (1.0, 3.0, 5.0)
    seeds = [3, 7]
    noise = [torch.linspace(-1, 1, sum(parts), dtype=torch.float64) for parts in lengths]  # B x [N_i]
    sampler = UniPCSampler(tensor_kwargs={"device": torch.device("cpu")})
    callbacks: list[tuple[int, int]] = []
    model_timesteps: list[tuple[int, ...]] = []

    def velocity(value: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:  # [N_ik], [1,1] -> [N_ik]
        return 0.2 * value.sin() + timestep.item() / 5000  # [N_ik]

    def joint_velocity(
        values: list[torch.Tensor],
        timesteps: list[torch.Tensor],  # B x [N_i], K x [1,1]
    ) -> list[torch.Tensor]:  # B x [N_i]
        assert callbacks[-1] == (len(model_timesteps), 7)
        model_timesteps.append(tuple(int(t.item()) for t in timesteps))
        return [
            torch.cat([velocity(part, t) for part, t in zip(value.split(sizes), timesteps, strict=True)])
            for value, sizes in zip(values, lengths, strict=True)
        ]  # B x [N_i]

    actual = sample_component_unipc(
        joint_velocity,
        noise,
        cfg=sampler.cfg,
        schedule=ComponentSchedule(lengths=lengths, shifts=shifts),
        num_steps=7,
        step_callback=lambda step, count: callbacks.append((step, count)),
    )  # B x [N_i]
    assert callbacks == [(step, 7) for step in range(7)]
    assert len(model_timesteps) == 7
    assert any(len(set(timesteps)) == 3 for timesteps in model_timesteps)
    for sample, result, sizes, seed in zip(noise, actual, lengths, seeds, strict=True):
        for source, output, shift in zip(sample.split(sizes), result.split(sizes), shifts, strict=True):
            expected = sampler(velocity, source, num_steps=7, shift=shift, seed=seed)  # [N_ik]
            torch.testing.assert_close(output, expected, rtol=0, atol=0)


@pytest.mark.parametrize("shifts", [(0.0,), (-1.0,), (float("inf"),), (float("nan"),), ()])
def test_invalid_shifts_fail_before_velocity_evaluation(shifts: tuple[float, ...]) -> None:
    def velocity(values: list[torch.Tensor], timesteps: list[torch.Tensor]) -> list[torch.Tensor]:
        pytest.fail("Invalid schedules must fail before evaluating the model")

    with pytest.raises(ValueError, match="positive and finite"):
        sample_component_unipc(
            velocity,
            [torch.zeros(3)],  # 1 x [3]
            cfg=UniPCSamplerConfig(),
            schedule=ComponentSchedule(lengths=[(3,)], shifts=shifts),
            num_steps=3,
        )


@pytest.mark.parametrize("radar_shift", [5.0, 2.0, 0.5, 0.25])
def test_component_grids_warp_the_same_base_steps(radar_shift: float) -> None:
    """Each grid is the same base steps u_k warped by its own shift: sigma = S*u / (1 + (S-1)*u)."""
    num_steps = 35
    cfg = UniPCSamplerConfig()
    vision_grid, radar_grid = component_timestep_grids(cfg, (5.0, radar_shift), num_steps, torch.device("cpu"))
    assert vision_grid.shape == radar_grid.shape == (num_steps,)
    reference = FlowUniPCMultistepScheduler(num_train_timesteps=cfg.num_train_timesteps, shift=cfg.shift)
    base = np.linspace(reference.sigma_max, reference.sigma_min, num_steps + 1)[:-1]  # [num_steps]
    for shift, grid in ((5.0, vision_grid), (radar_shift, radar_grid)):
        sigma = shift * base / (1 + (shift - 1) * base)  # [num_steps]
        expected = torch.from_numpy(sigma * cfg.num_train_timesteps).to(torch.int64)  # [num_steps]
        torch.testing.assert_close(grid, expected, rtol=0, atol=0)
    if radar_shift == 5.0:
        torch.testing.assert_close(radar_grid, vision_grid, rtol=0, atol=0)
    else:
        # The warps compose (S_r = r * S_v), and a smaller shift spends more of the base steps at low noise.
        assert bool((radar_grid[1:] < vision_grid[1:]).all()) == (radar_shift < 5.0)


def test_component_grids_are_the_grids_the_sampler_steps_through() -> None:
    cfg = UniPCSamplerConfig()
    shifts = (5.0, 0.5)
    seen: list[tuple[float, ...]] = []

    def velocity(values: list[torch.Tensor], timesteps: list[torch.Tensor]) -> list[torch.Tensor]:
        seen.append(tuple(float(t) for t in timesteps))
        return [0.1 * value for value in values]  # B x [N_i]

    sample_component_unipc(
        velocity,
        [torch.linspace(-1, 1, 6, dtype=torch.float64)],  # 1 x [6]
        cfg=cfg,
        schedule=ComponentSchedule(lengths=[(4, 2)], shifts=shifts),
        num_steps=9,
    )
    grids = component_timestep_grids(cfg, shifts, 9, torch.device("cpu"))  # 2 x [9]
    assert seen == [tuple(float(grid[step]) for grid in grids) for step in range(9)]
