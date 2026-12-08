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

from __future__ import annotations

import pytest
import torch

from cosmos_framework.evaluation.tokenizer.radar.dit_proxy.flow import (
    euler_sample,
    flow_loss,
    frame_times,
    sample_train_time,
    sampling_times,
    shift_time,
)


@pytest.mark.L0
@pytest.mark.CPU
def test_time_schedules() -> None:
    t = torch.linspace(0, 1, 11)
    shifted = shift_time(t, 5.0)
    assert shifted[0] == 0 and shifted[-1] == 1 and torch.all(shifted[1:] > shifted[:-1]) and torch.all(shifted >= t)
    times = sampling_times(8, 5.0)
    assert times.shape == (9,) and times[0] == 1 and times[-1] == 0 and torch.all(times[1:] < times[:-1])
    draws = sample_train_time(20000, 5.0, torch.Generator().manual_seed(0))
    assert draws.min() > 0 and draws.max() < 1
    # logit-normal median 0.5 -> shifted median 5*0.5/(1+4*0.5)
    assert abs(float(draws.median()) - 2.5 / 3.0) < 0.02


@pytest.mark.L0
@pytest.mark.CPU
def test_frame_times_and_loss_ignores_prefix() -> None:
    tf = frame_times(torch.tensor([0.3, 0.7]), torch.tensor([2, 0]), 4)
    assert torch.equal(tf, torch.tensor([[0.0, 0.0, 0.3, 0.3], [0.7, 0.7, 0.7, 0.7]]))
    torch.manual_seed(0)
    x, noise = torch.randn(2, 3, 4, 2, 2), torch.randn(2, 3, 4, 2, 2)
    prefix, t = torch.tensor([2, 0]), torch.tensor([0.3, 0.7])

    def oracle(_: torch.Tensor, __: torch.Tensor) -> torch.Tensor:
        return noise - x

    def oracle_wrong_on_prefix(x_t: torch.Tensor, tf_: torch.Tensor) -> torch.Tensor:
        return torch.where((tf_ == 0)[:, None, :, None, None], torch.full_like(x_t, 99.0), noise - x)

    assert float(flow_loss(oracle, x, prefix, t, noise)) == 0.0
    assert float(flow_loss(oracle_wrong_on_prefix, x, prefix, t, noise)) == 0.0

    def zero(x_t: torch.Tensor, _: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(x_t)

    gen = torch.ones(2, 1, 4, 1, 1)
    gen[0, :, :2] = 0
    expected = (((noise - x) ** 2) * gen).sum() / (gen.sum() * 3 * 2 * 2)
    assert torch.allclose(flow_loss(zero, x, prefix, t, noise), expected)


@pytest.mark.L0
@pytest.mark.CPU
def test_euler_sampler_recovers_point_mass_and_keeps_prefix() -> None:
    torch.manual_seed(0)
    target = torch.randn(1, 3, 5, 2, 2)
    clean = target.clone()
    clean[:, :, 2:] = 123.0  # never read: only the prefix of `clean` conditions the sampler

    def point_mass_velocity(x_t: torch.Tensor, tf: torch.Tensor) -> torch.Tensor:
        # exact velocity of x_t = t n + (1 - t) x* for the Dirac data distribution at `target`
        t = tf[:, None, :, None, None]
        return torch.where(t > 0, (x_t - target) / t.clamp_min(1e-12), torch.zeros_like(x_t))

    out = euler_sample(
        point_mass_velocity, clean, prefix=2, steps=7, shift=5.0, generator=torch.Generator().manual_seed(3)
    )
    assert torch.allclose(out[:, :, :2], target[:, :, :2])
    assert torch.allclose(out[:, :, 2:], target[:, :, 2:], atol=1e-5)


@pytest.mark.L0
@pytest.mark.CPU
def test_masked_flow_matches_prefix_flow_and_keeps_known_frames() -> None:
    from cosmos_framework.evaluation.tokenizer.radar.dit_proxy.flow import (
        alternate_mask,
        flow_loss,
        masked_euler_sample,
        masked_flow_loss,
    )

    torch.manual_seed(0)
    model = lambda x, t: x * 0.5 + t[:, None, :, None, None]  # noqa: E731
    x = torch.randn(2, 3, 5, 4, 4)
    noise = torch.randn_like(x)
    t = torch.tensor([0.3, 0.7])
    prefix = torch.tensor([2, 2])
    known = torch.arange(5)[None].repeat(2, 1) < 2
    assert torch.allclose(masked_flow_loss(model, x, known, t, noise), flow_loss(model, x, prefix, t, noise))
    mask = alternate_mask(5)
    assert mask.tolist() == [True, False, True, False, True]
    out = masked_euler_sample(model, x, mask, steps=4, shift=5.0, generator=torch.Generator().manual_seed(1))
    assert torch.equal(out[:, :, mask], x[:, :, mask]) and not torch.allclose(out[:, :, ~mask], x[:, :, ~mask])
