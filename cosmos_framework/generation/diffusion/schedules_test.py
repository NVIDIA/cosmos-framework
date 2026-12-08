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
