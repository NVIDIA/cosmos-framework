# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import pytest
import torch

from cosmos_framework.generation.diffusion.schedules import TrainTimeSampler, TrainTimeWeight


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("distribution", ["uniform", "logitnormal", "waver"])
def test_train_time_sampler_shape_and_range(distribution):
    sampler = TrainTimeSampler(distribution=distribution)
    sigma = sampler(batch_size=64, device=torch.device("cpu"), dtype=torch.float32, shifts=torch.ones(64))
    assert sigma.shape == (64,)
    assert torch.all(sigma >= 0) and torch.all(sigma <= 1)


@pytest.mark.L0
@pytest.mark.CPU
def test_train_time_sampler_shift_moves_mass_up():
    generator = torch.Generator().manual_seed(0)
    sampler = TrainTimeSampler(distribution="uniform")
    unshifted = sampler(batch_size=4096, generator=generator, shifts=torch.full((4096,), 1.0))
    generator = torch.Generator().manual_seed(0)
    shifted = sampler(batch_size=4096, generator=generator, shifts=torch.full((4096,), 3.0))
    # t' = s*t / (1 + (s-1)*t) is monotone and >= t for s > 1, so the mean must increase.
    assert shifted.mean() > unshifted.mean()


@pytest.mark.L0
@pytest.mark.CPU
def test_train_time_weight_uniform_is_ones():
    weight = TrainTimeWeight(None, "uniform")
    t = torch.rand(8)
    out = weight(t, {"device": "cpu", "dtype": torch.float32})
    assert torch.equal(out, torch.ones_like(t))
