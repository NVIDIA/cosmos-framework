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

from cosmos_framework.evaluation.tokenizer.radar.dit_proxy.latent_stats import (
    LatentStats,
    high_frequency_fraction,
    patch_tokens,
    spectrum_summary,
    wiener_nmse,
)


@pytest.mark.L0
@pytest.mark.CPU
def test_wiener_nmse_closed_form() -> None:
    identity = torch.ones(16)
    for t in (0.25, 0.5, 0.75):
        assert wiener_nmse(identity, t) == pytest.approx(t**2 / ((1 - t) ** 2 + t**2))
    # a low-rank spectrum (energy in few directions) is easier to denoise than a flat one
    low_rank = torch.tensor([15.0] + [1e-6] * 15)
    assert wiener_nmse(low_rank, 0.5) < wiener_nmse(identity, 0.5)


@pytest.mark.L0
@pytest.mark.CPU
def test_high_frequency_fraction_orders_smooth_and_white() -> None:
    torch.manual_seed(0)
    white = torch.randn(8, 4, 32, 32)
    smooth = torch.nn.functional.avg_pool2d(torch.randn(8, 4, 40, 40), 9, stride=1)[:, :, :32, :32]
    hf_white, hf_smooth = high_frequency_fraction(white), high_frequency_fraction(smooth)
    fy = torch.fft.fftfreq(32)[:, None]
    fx = torch.fft.fftfreq(32)[None, :]
    expected_white = float(((torch.sqrt(fy**2 + fx**2) / 0.5) > 0.5).float().mean())
    assert hf_white == pytest.approx(expected_white, abs=0.02)
    assert hf_smooth < 0.2 * hf_white  # a 9x9 box filter keeps ~12% through its sidelobes


@pytest.mark.L0
@pytest.mark.CPU
def test_latent_stats_on_ar1_sequences() -> None:
    torch.manual_seed(0)
    stats = LatentStats(channels=6, patch=2)
    rho = 0.8
    for _ in range(12):
        z = torch.empty(16, 6, 8, 8)
        z[0] = torch.randn(6, 8, 8)
        for t in range(1, 16):
            z[t] = rho * z[t - 1] + (1 - rho**2) ** 0.5 * torch.randn(6, 8, 8)
        z[:, 5] *= 0.01  # one dead channel
        stats.add_clip(z)
    out = stats.summary()
    assert out["dead_channels"] == 1 and out["hot_channels"] == 0
    assert out["channel_std_median"] == pytest.approx(1.0, abs=0.05)
    assert abs(out["excess_kurtosis_median"]) < 0.2
    assert out["lag1_correlation_mean"] == pytest.approx(rho, abs=0.05)
    assert out["one_step_ridge_r2"] == pytest.approx(rho**2, abs=0.05)
    assert out["channel_pca"]["dimension"] == 6 and out["token_pca"]["dimension"] == 24
    assert patch_tokens(torch.zeros(2, 6, 8, 8), 2).shape == (2 * 16, 24)


@pytest.mark.L0
@pytest.mark.CPU
def test_collapsed_latents_report_undefined_statistics() -> None:
    """Regression: zero-variance latents gave a NaN participation ratio, one PCA component and NaN Wiener / R^2."""
    stats = LatentStats(channels=4, patch=2)
    for _ in range(3):
        stats.add_clip(torch.full((6, 4, 8, 8), 0.5))
    out = stats.summary()
    for pca in (out["channel_pca"], out["token_pca"]):
        assert pca["participation_ratio"] is pca["components_90"] is pca["components_99"] is None
    assert out["token_pca"]["dimension"] == 16
    assert all(v is None for v in out["wiener_nmse"].values())
    assert out["one_step_ridge_r2"] is None and out["one_step_copy_r2"] is None
    assert spectrum_summary(torch.zeros(3))["participation_ratio"] is None and wiener_nmse(torch.zeros(3), 0.5) is None
