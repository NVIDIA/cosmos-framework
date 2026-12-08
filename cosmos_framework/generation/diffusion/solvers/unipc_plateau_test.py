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

import math

import numpy as np
import pytest
import torch

from cosmos_framework.generation.diffusion.solvers.unipc import (
    PLATEAU_START_LOGIT,
    FlowUniPCMultistepScheduler,
    plateau_sigmas,
)
from cosmos_framework.inference.sampling.component_unipc import (
    ComponentSchedule,
    component_timestep_grids,
    sample_component_unipc,
)
from cosmos_framework.inference.sampling.diffusion_policy import UniPCSampler, UniPCSamplerConfig

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

EDGES = (-1.35, 5.65)


def _plateau_mass_above(x: float, clean: float, noisy: float) -> float:
    """Unnormalized plateau mass above logit(sigma) = x."""
    if x >= noisy:
        return math.exp(noisy - x)
    if x >= clean:
        return 1.0 + noisy - x
    return noisy - clean + 2.0 - math.exp(x - clean)


def _stock_first_sigma(shift: float) -> float:
    sigma_max = FlowUniPCMultistepScheduler().sigma_max
    return shift * sigma_max / (1 + (shift - 1) * sigma_max)


def test_plateau_default_start_is_the_shift_6_start() -> None:
    # Equal as the float32 sigma the solver stores (the stock start uses the float32 sigma_max 0.999).
    assert np.float32(plateau_sigmas(*EDGES, 50)[0]) == np.float32(_stock_first_sigma(6.0))
    assert PLATEAU_START_LOGIT == pytest.approx(8.6985, abs=1e-4)


def test_plateau_sigmas_are_equal_mass_quantiles() -> None:
    clean, noisy = EDGES
    sigmas = plateau_sigmas(clean, noisy, 50)  # [50]
    assert sigmas.shape == (50,)
    assert np.all(np.diff(sigmas) < 0)
    total = noisy - clean + 2.0
    for k, sigma in enumerate(sigmas[1:], start=1):
        x = math.log(sigma / (1 - sigma))
        assert _plateau_mass_above(x, clean, noisy) / total == pytest.approx(k / 50, abs=1e-9)
    # Against the shift-6 grid (6 / 14 / 27 / 3), steps move from the middle to both ends.
    counts = [int(((sigmas > lo) & (sigmas <= hi)).sum()) for lo, hi in ((0.98, 1), (0.9, 0.98), (0.3, 0.9), (0, 0.3))]
    assert counts == [16, 9, 17, 8]


def test_plateau_sigmas_reject_inverted_edges() -> None:
    with pytest.raises(ValueError, match="noisy_edge > clean_edge"):
        plateau_sigmas(2.0, 1.0, 10)


@pytest.mark.parametrize("start_logit", [4.6, 7.3])
def test_plateau_rejects_a_start_below_the_second_quantile(start_logit: float) -> None:
    # The second quantile of [-1.35, 5.65] at 50 steps is logit 7.36.
    scheduler = FlowUniPCMultistepScheduler()
    with pytest.raises(ValueError, match=r"start_logit above 7\.36"):
        scheduler.set_timesteps(50, device="cpu", plateau_schedule=(*EDGES, start_logit))


@pytest.mark.parametrize("start_logit", [20.0, float("nan")])
def test_plateau_rejects_a_start_that_is_not_below_sigma_1(start_logit: float) -> None:
    # Logit 20 rounds to sigma = 1 in float32, where log(1 - sigma) is infinite.
    assert np.float32(1.0 / (1.0 + math.exp(-20.0))) == 1.0
    with pytest.raises(ValueError, match=r"outside \(0, 1\)"):
        FlowUniPCMultistepScheduler().set_timesteps(50, device="cpu", plateau_schedule=(*EDGES, start_logit))


def test_plateau_accepts_the_highest_finite_start() -> None:
    sigmas = plateau_sigmas(*EDGES, 50, 16.0)
    assert np.float32(sigmas[0]) < 1.0


def test_plateau_start_logit_moves_only_the_first_step() -> None:
    default = plateau_sigmas(*EDGES, 50)
    custom = plateau_sigmas(*EDGES, 50, 8.0)
    assert custom[0] == pytest.approx(1.0 / (1.0 + math.exp(-8.0)), rel=1e-12)
    np.testing.assert_array_equal(custom[1:], default[1:])
    with pytest.raises(ValueError, match="clean_edge, noisy_edge"):
        FlowUniPCMultistepScheduler().set_timesteps(50, device="cpu", plateau_schedule=(1.0,))


@pytest.mark.parametrize("shift", [1.0, 6.0, 10.0])
def test_plateau_timesteps_are_continuous_sigmas(shift: float) -> None:
    scheduler = FlowUniPCMultistepScheduler()
    scheduler.set_timesteps(50, device="cpu", shift=shift, plateau_schedule=EDGES)
    assert scheduler.timesteps.dtype == torch.float32
    assert scheduler.timesteps.shape == (50,)
    assert scheduler.sigmas.shape == (51,) and scheduler.sigmas[-1].item() == 0.0
    torch.testing.assert_close(scheduler.timesteps, (scheduler.sigmas[:-1].double() * 1000).float(), rtol=0, atol=0)
    # The shift is ignored: every shift walks the same plateau grid.
    expected = plateau_sigmas(*EDGES, 50)
    np.testing.assert_allclose(scheduler.sigmas[:-1].numpy(), expected.astype(np.float32), rtol=0, atol=0)
    assert (scheduler.timesteps != scheduler.timesteps.floor()).sum() > 40  # not truncated
    assert scheduler.begin_index == 0


def test_default_grid_keeps_integer_timesteps() -> None:
    scheduler = FlowUniPCMultistepScheduler()
    scheduler.set_timesteps(50, device="cpu", shift=6.0)
    assert scheduler.timesteps.dtype == torch.int64
    assert scheduler.begin_index is None


def test_plateau_schedule_refuses_other_grids() -> None:
    scheduler = FlowUniPCMultistepScheduler()
    with pytest.raises(ValueError, match="plateau_schedule replaces the default grid"):
        scheduler.set_timesteps(4, device="cpu", sigmas=[0.9, 0.6, 0.3, 0.1], plateau_schedule=EDGES)
    with pytest.raises(ValueError, match="plateau_schedule replaces the default grid"):
        scheduler.set_timesteps(4, device="cpu", use_kerras_sigma=True, plateau_schedule=EDGES)


def test_sampler_config_validates_edges() -> None:
    assert UniPCSamplerConfig().validated_plateau_schedule() is None
    assert UniPCSamplerConfig(plateau_schedule=[-1.35, 5.65]).validated_plateau_schedule() == EDGES
    assert UniPCSamplerConfig(plateau_schedule=[-1.35, 5.65, 8]).validated_plateau_schedule() == (*EDGES, 8.0)
    with pytest.raises(ValueError, match="clean_edge, noisy_edge"):
        UniPCSamplerConfig(plateau_schedule=[1.0]).validated_plateau_schedule()


def test_samplers_walk_the_plateau_grid_with_continuous_timesteps() -> None:
    cfg = UniPCSamplerConfig(plateau_schedule=list(EDGES))
    sampler = UniPCSampler(cfg=cfg, tensor_kwargs={"device": torch.device("cpu")})
    noise = [torch.linspace(-1, 1, 8, dtype=torch.float64), torch.linspace(-2, 2, 11, dtype=torch.float64)]
    seen: list[float] = []

    def velocity(values: list[torch.Tensor], timestep: torch.Tensor) -> list[torch.Tensor]:  # B x [N_i], [1,1]
        seen.append(timestep.item())
        return [0.2 * value.sin() + 0.1 * value.mean() + timestep.item() / 5000 for value in values]

    expected = sampler(velocity, noise, num_steps=12, shift=6.0, seed=[3, 7])  # B x [N_i]
    grid = torch.from_numpy(plateau_sigmas(*EDGES, 12).astype(np.float32)).double() * 1000
    np.testing.assert_allclose(seen, grid.float().numpy(), rtol=0, atol=0)

    actual = sample_component_unipc(
        lambda values, timesteps: velocity(values, timesteps[0]),
        noise,
        cfg=cfg,
        schedule=ComponentSchedule(lengths=[(3, 5), (7, 4)], shifts=(6.0, 6.0)),
        num_steps=12,
    )  # B x [N_i]
    for result, reference in zip(actual, expected, strict=True):
        assert torch.isfinite(result).all()
        torch.testing.assert_close(result, reference, rtol=0, atol=0)


def test_plateau_refuses_per_component_shifts() -> None:
    # Radar (shift_radar) or actions (shift_action) on their own shift would silently share the vision grid.
    cfg = UniPCSamplerConfig(plateau_schedule=list(EDGES))
    with pytest.raises(ValueError, match="does not support per-component shifts"):
        component_timestep_grids(cfg, (5.0, 0.162), 12, torch.device("cpu"))
    with pytest.raises(ValueError, match="does not support per-component shifts"):
        sample_component_unipc(
            lambda values, timesteps: values,
            [torch.zeros(8, dtype=torch.float64)],
            cfg=cfg,
            schedule=ComponentSchedule(lengths=[(3, 5)], shifts=(5.0, 0.162)),
            num_steps=12,
        )
    # Without a plateau schedule the per-component shifts keep working.
    vision, radar = component_timestep_grids(UniPCSamplerConfig(), (5.0, 0.162), 12, torch.device("cpu"))
    assert (radar < vision).all()
