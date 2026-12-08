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

from cosmos_framework.trainer.pipelines.tokenizer.radar.loss import (
    RadarVAELoss,
    balanced_focal_loss_with_logits,
)


def _loss_inputs() -> dict[str, object]:
    target = torch.zeros(1, 5, 1, 1, 2)
    reconstructions = torch.zeros(1, 6, 1, 1, 2)
    reconstructions[0, 0, 0, 0] = torch.tensor([1.0, 99.0])
    reconstructions[0, 1, 0, 0] = torch.tensor([3.0, 99.0])
    posterior = torch.zeros(1, 1, 1, 1, 1)
    return {
        "reconstructions": reconstructions,
        "target": target,
        "posteriors": (posterior, posterior),
        "valid_mask": torch.tensor([[[[[1.0, 0.0]]]]]),
    }


@pytest.mark.L0
@pytest.mark.CPU
def test_radar_vae_loss_tracks_and_weights_reconstruction_channels() -> None:
    loss_fn = RadarVAELoss(
        recon_weight=1.0,
        channel_weights=(3.0, 1.0, 0.0, 0.0, 0.0),
        kl_weight=0.0,
        validity_weight=0.0,
        gradient_weight=0.0,
    )

    total, metrics = loss_fn(**_loss_inputs())

    torch.testing.assert_close(metrics["loss_elevation_recon"], torch.tensor(1.0))
    torch.testing.assert_close(metrics["loss_radiometric_a_recon"], torch.tensor(3.0))
    torch.testing.assert_close(metrics["loss_recon"], torch.tensor(1.5))
    torch.testing.assert_close(total, torch.tensor(1.5))


@pytest.mark.L0
@pytest.mark.CPU
def test_equal_channel_weights_preserve_combined_reconstruction_mean() -> None:
    loss_fn = RadarVAELoss(kl_weight=0.0, validity_weight=0.0, gradient_weight=0.0)

    total, metrics = loss_fn(**_loss_inputs())

    torch.testing.assert_close(metrics["loss_elevation_recon"], torch.tensor(1.0))
    torch.testing.assert_close(metrics["loss_radiometric_a_recon"], torch.tensor(3.0))
    torch.testing.assert_close(metrics["loss_recon"], torch.tensor(0.8))
    torch.testing.assert_close(total, torch.tensor(0.8))


@pytest.mark.L0
@pytest.mark.CPU
def test_mask_bce_uses_logits() -> None:
    loss_fn = RadarVAELoss(
        recon_weight=0.0, kl_weight=0.0, validity_weight=1.0, validity_loss_type="bce", gradient_weight=0.0
    )
    inputs = _loss_inputs()
    reconstructions = inputs["reconstructions"]
    assert isinstance(reconstructions, torch.Tensor)
    reconstructions[0, 5, 0, 0] = torch.tensor([8.0, -8.0])

    _, metrics = loss_fn(**inputs)

    assert float(metrics["loss_validity"]) < 0.01


@pytest.mark.L0
@pytest.mark.CPU
def test_focal_dice_validity_rewards_a_correct_occupancy_grid() -> None:
    loss_fn = RadarVAELoss(recon_weight=0.0, kl_weight=0.0, validity_weight=1.0, gradient_weight=0.0)
    inputs = _loss_inputs()
    reconstructions = inputs["reconstructions"]
    assert isinstance(reconstructions, torch.Tensor)
    reconstructions[0, 5, 0, 0] = torch.tensor([8.0, -8.0])

    _, metrics = loss_fn(**inputs)

    assert float(metrics["loss_validity"]) < 0.01
    assert float(metrics["loss_validity_dice"]) < 0.01
    assert float(metrics["loss_validity_focal"]) < 0.01


@pytest.mark.L0
@pytest.mark.CPU
def test_focal_dice_penalizes_the_collapsed_all_empty_prediction() -> None:
    """A sparse grid predicted empty everywhere must cost much more than BCE charges.

    Plain BCE is minimized by the class prior, which is why occupancy never
    trained: at this sparsity the all-empty solution is nearly free.
    """
    occupancy = torch.zeros(1, 1, 1, 64, 64)
    occupancy[0, 0, 0, 0, :8] = 1.0  # 8 of 4096 cells, ~0.2% like real radar
    target = torch.zeros(1, 5, 1, 64, 64)
    posterior = torch.zeros(1, 1, 1, 1, 1)
    # The collapsed solution: every logit pinned at the class prior.
    prior_logit = torch.logit(torch.tensor(8.0 / 4096.0))
    reconstructions = torch.zeros(1, 6, 1, 64, 64)
    reconstructions[:, 5] = prior_logit

    common = dict(
        reconstructions=reconstructions,
        target=target,
        posteriors=(posterior, posterior),
        valid_mask=occupancy,
    )
    bce_loss = RadarVAELoss(
        recon_weight=0.0, kl_weight=0.0, validity_weight=1.0, validity_loss_type="bce", gradient_weight=0.0
    )
    focal_dice_loss = RadarVAELoss(recon_weight=0.0, kl_weight=0.0, validity_weight=1.0, gradient_weight=0.0)

    _, bce_metrics = bce_loss(**common)
    _, focal_dice_metrics = focal_dice_loss(**common)

    assert float(bce_metrics["loss_validity"]) < 0.02
    assert float(focal_dice_metrics["loss_validity"]) > 0.9
    assert float(focal_dice_metrics["loss_validity"]) > 40 * float(bce_metrics["loss_validity"])


@pytest.mark.L0
@pytest.mark.CPU
def test_soft_dice_is_scale_invariant_across_occupancy_rates() -> None:
    """Dice charges the same for the same relative overlap, so one weight covers
    both radar and the ~20x denser map grids."""
    from cosmos_framework.trainer.pipelines.tokenizer.radar.loss import soft_dice_loss

    losses = []
    for occupied in (8, 160):
        # Index the flattened grid so the occupied count is exact rather than
        # clamped by the 64-wide azimuth axis.
        occupancy = torch.zeros(1, 1, 1, 64, 64)
        occupancy.view(-1)[:occupied] = 1.0
        # Predict exactly half of the occupied cells, saturated so the empty
        # cells contribute no probability mass to the denominator.
        logits = torch.full_like(occupancy, -30.0)
        logits.view(-1)[: occupied // 2] = 30.0
        losses.append(float(soft_dice_loss(logits, occupancy, smooth=1e-6)))

    assert losses[0] == pytest.approx(losses[1], abs=1e-3)
    assert losses[0] == pytest.approx(1.0 / 3.0, abs=1e-3)


@pytest.mark.L0
@pytest.mark.CPU
def test_gradient_loss_normalizes_per_channel() -> None:
    """The gradient term must not scale with the channel count.

    It previously summed five channels of penalty but divided by a
    single-channel ``mask.sum()``, inflating the term fivefold.
    """
    from cosmos_framework.trainer.pipelines.tokenizer.radar.loss import multiscale_gradient_loss

    torch.manual_seed(0)
    mask = torch.ones(1, 1, 1, 8, 8)
    target = torch.zeros(1, 5, 1, 8, 8)
    prediction = torch.randn(1, 5, 1, 8, 8)

    one_channel = multiscale_gradient_loss(
        prediction[:, :1], target[:, :1], mask.expand_as(target[:, :1]), num_scales=2
    )
    five_channels = multiscale_gradient_loss(prediction, target, mask.expand_as(target), num_scales=2)

    # Five channels of comparable error average to the same per-channel cost.
    assert float(five_channels) == pytest.approx(float(one_channel), rel=0.6)
    assert float(five_channels) < 2.0 * float(one_channel)


@pytest.mark.L0
@pytest.mark.CPU
def test_radar_vae_loss_rejects_an_unknown_validity_loss() -> None:
    with pytest.raises(ValueError, match="Unsupported validity_loss_type"):
        RadarVAELoss(validity_loss_type="tversky")


@pytest.mark.L0
@pytest.mark.CPU
def test_radar_vae_loss_rejects_an_unknown_recon_reduction() -> None:
    with pytest.raises(ValueError, match="Unsupported recon_reduction"):
        RadarVAELoss(recon_reduction="masked")


@pytest.mark.L0
@pytest.mark.CPU
def test_radar_vae_loss_rejects_invalid_channel_weights() -> None:
    with pytest.raises(ValueError):
        RadarVAELoss(channel_weights=(0.0, 0.0, 0.0, 0.0, 0.0))
    with pytest.raises(ValueError):
        RadarVAELoss(channel_weights=(-1.0, 1.0, 1.0, 1.0, 1.0))


@pytest.mark.L0
@pytest.mark.CPU
def test_focalbal_accepts_a_negative_alpha_as_no_class_weighting() -> None:
    loss_fn = RadarVAELoss(
        recon_weight=0.0,
        kl_weight=0.0,
        validity_weight=1.0,
        validity_loss_type="focalbal",
        focal_alpha=-1.0,
        gradient_weight=0.0,
    )
    inputs = _loss_inputs()
    reconstructions = inputs["reconstructions"]
    assert isinstance(reconstructions, torch.Tensor)
    reconstructions[0, 5, 0, 0] = torch.tensor([0.5, 1.0])

    _, metrics = loss_fn(**inputs)

    logits = reconstructions[:, 5:6]
    occupancy = inputs["valid_mask"]
    unweighted = balanced_focal_loss_with_logits(logits, occupancy, alpha=-1.0, gamma=2.0)
    torch.testing.assert_close(metrics["loss_validity_focalbal"], unweighted)
    # alpha=0.5 halves every cell's weight, so no weighting is exactly twice that.
    half = balanced_focal_loss_with_logits(logits, occupancy, alpha=0.5, gamma=2.0)
    torch.testing.assert_close(metrics["loss_validity_focalbal"], 2.0 * half)
    with pytest.raises(ValueError):
        RadarVAELoss(validity_loss_type="focalbal", focal_alpha=float("nan"))
