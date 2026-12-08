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

import math

import pytest
import torch

from cosmos_framework.trainer.pipelines.tokenizer.lidar.loss import LidarVAELoss, kl_divergence


@pytest.mark.L0
@pytest.mark.CPU
def test_kl_divergence_survives_a_wide_posterior_in_float16() -> None:
    """A log-variance past 11.09 overflows float16's ``exp``; the term must not.

    An inf here is unrecoverable rather than merely large: it survives being
    multiplied by the KL weight, so it poisons the total loss, and with no
    gradient scaler to detect it and skip the step it lands in the weights.
    """
    mu = torch.zeros(1, 2, 1, 2, 2, dtype=torch.float16)
    log_var = torch.full((1, 2, 1, 2, 2), 20.0, dtype=torch.float16)
    # Guards against a vacuous test: the naive float16 form really does overflow.
    assert torch.isinf(log_var.exp()).all()

    loss = kl_divergence(mu, log_var)

    assert torch.isfinite(loss)
    expected = torch.tensor(0.5 * (math.exp(20.0) - 1.0 - 20.0))
    torch.testing.assert_close(loss, expected, rtol=1e-5, atol=0.0)


def _loss_inputs() -> dict[str, object]:
    target = torch.zeros(1, 2, 1, 1, 2)
    reconstructions = torch.tensor([[[[[1.0, 99.0]]], [[[3.0, 99.0]]]]])
    posterior = torch.zeros(1, 1, 1, 1, 1)
    return {
        "reconstructions": reconstructions,
        "target": target,
        "posteriors": (posterior, posterior),
        "valid_mask": torch.tensor([[[[[1.0, 0.0]]]]]),
    }


@pytest.mark.L0
@pytest.mark.CPU
def test_lidar_vae_loss_tracks_and_weights_reconstruction_channels() -> None:
    loss_fn = LidarVAELoss(
        recon_weight=1.0,
        range_weight=3.0,
        intensity_weight=1.0,
        kl_weight=0.0,
        validity_weight=0.0,
    )

    total, metrics = loss_fn(**_loss_inputs())

    torch.testing.assert_close(metrics["loss_range_recon"], torch.tensor(1.0))
    torch.testing.assert_close(metrics["loss_intensity_recon"], torch.tensor(3.0))
    torch.testing.assert_close(metrics["loss_recon"], torch.tensor(1.5))
    torch.testing.assert_close(total, torch.tensor(1.5))


@pytest.mark.L0
@pytest.mark.CPU
def test_equal_channel_weights_preserve_combined_reconstruction_mean() -> None:
    loss_fn = LidarVAELoss(kl_weight=0.0, validity_weight=0.0)

    total, metrics = loss_fn(**_loss_inputs())

    torch.testing.assert_close(metrics["loss_recon"], torch.tensor(2.0))
    torch.testing.assert_close(total, torch.tensor(2.0))


@pytest.mark.L0
@pytest.mark.CPU
def test_all_rays_reduction_matches_lidargen_and_scales_with_ray_drop() -> None:
    """LiDARGen masks the error, then averages over every ray including dropped ones.

    One of the two rays here returned, so each channel reads exactly half what
    the per-valid-ray reduction gives. That factor is the whole difference, and
    carrying it is what keeps this term commensurate with the geometric ones,
    which use the source reductions unchanged.
    """
    per_ray = LidarVAELoss(kl_weight=0.0, validity_weight=0.0, recon_reduction="masked_mean_all_rays")
    per_valid_ray = LidarVAELoss(kl_weight=0.0, validity_weight=0.0)

    _, metrics = per_ray(**_loss_inputs())
    _, baseline = per_valid_ray(**_loss_inputs())

    # (mask * err).mean(): range (1*1 + 99*0)/2, intensity (3*1 + 99*0)/2. The
    # dropped ray's error of 99 is zeroed by the mask, never averaged in.
    torch.testing.assert_close(metrics["loss_range_recon"], torch.tensor(0.5))
    torch.testing.assert_close(metrics["loss_intensity_recon"], torch.tensor(1.5))
    torch.testing.assert_close(metrics["loss_range_recon"] * 2.0, baseline["loss_range_recon"])


@pytest.mark.L0
@pytest.mark.CPU
def test_lidar_vae_loss_rejects_an_unknown_recon_reduction() -> None:
    with pytest.raises(ValueError, match="Unsupported recon_reduction"):
        LidarVAELoss(recon_reduction="masked")


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(("range_weight", "intensity_weight"), [(-1.0, 1.0), (1.0, -1.0), (0.0, 0.0)])
def test_lidar_vae_loss_rejects_invalid_channel_weights(range_weight: float, intensity_weight: float) -> None:
    with pytest.raises(ValueError):
        LidarVAELoss(range_weight=range_weight, intensity_weight=intensity_weight)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(("point_weight", "gradient_weight"), [(-1.0, 0.0), (0.0, -1.0)])
def test_lidar_vae_loss_rejects_negative_geometric_weights(point_weight: float, gradient_weight: float) -> None:
    with pytest.raises(ValueError):
        LidarVAELoss(point_weight=point_weight, gradient_weight=gradient_weight)


def _geometric_loss_fn(**overrides: float) -> LidarVAELoss:
    """A loss that scores only the term under test."""
    weights: dict[str, float] = {"recon_weight": 0.0, "kl_weight": 0.0, "validity_weight": 0.0}
    return LidarVAELoss(**(weights | overrides))  # type: ignore[arg-type]


@pytest.mark.L0
@pytest.mark.CPU
def test_point_loss_scores_metric_displacement_of_returning_rays_only() -> None:
    """A (3, 4, 0) m displacement on the one valid ray, averaged over the grid.

    The masked ray is given a wild displacement on purpose: the mask has to
    zero it, because a dropped ray's "position" is whatever the affine maps its
    fill value to and carries no supervision.
    """
    loss_fn = _geometric_loss_fn(point_weight=1.0)
    recon_points = torch.tensor([[[[[3.0, 4.0, 0.0], [100.0, 100.0, 100.0]]]]])  # [1,1,1,2,3]
    inputs = {
        "reconstructions": torch.zeros(1, 2, 1, 1, 2),
        "target": torch.zeros(1, 2, 1, 1, 2),
        "posteriors": (torch.zeros(1, 1, 1, 1, 1), torch.zeros(1, 1, 1, 1, 1)),
        "valid_mask": torch.tensor([[[[[1.0, 0.0]]]]]),
        "recon_points": recon_points,
        "target_points": torch.zeros_like(recon_points),
    }

    total, metrics = loss_fn(**inputs)

    # (3 + 4 + 0) metres of masked error spread over the 2x3 point grid.
    torch.testing.assert_close(metrics["loss_point"], torch.tensor(7.0 / 6.0))
    torch.testing.assert_close(total, torch.tensor(7.0 / 6.0))


@pytest.mark.L0
@pytest.mark.CPU
def test_point_loss_requires_unprojected_points() -> None:
    loss_fn = _geometric_loss_fn(point_weight=1.0)

    with pytest.raises(ValueError, match="recon_points"):
        loss_fn(**_loss_inputs())


@pytest.mark.L0
@pytest.mark.CPU
def test_gradient_loss_charges_an_edge_twice_as_the_source_recipe_does() -> None:
    """Pin both the gradient arithmetic and the recipe's doubled accumulation.

    One corner of the range channel is off by 0.5, inside smooth-L1's quadratic
    regime, so each of the two finite differences that touch it costs
    ``0.5 * 0.5**2``. Normalizing by the four valid rays gives 0.0625, and the
    total is twice that because the recipe this port reproduces adds its final
    term a second time.
    """
    loss_fn = _geometric_loss_fn(gradient_weight=1.0, gradient_scales=1)
    reconstructions = torch.zeros(1, 2, 1, 2, 2)
    reconstructions[0, 0, 0, 1, 1] = 0.5

    total, metrics = loss_fn(
        reconstructions=reconstructions,
        target=torch.zeros(1, 2, 1, 2, 2),
        posteriors=(torch.zeros(1, 1, 1, 1, 1), torch.zeros(1, 1, 1, 1, 1)),
        valid_mask=torch.ones(1, 1, 1, 2, 2),
    )

    torch.testing.assert_close(metrics["loss_gradient"], torch.tensor(0.0625))
    torch.testing.assert_close(total, torch.tensor(0.125))


@pytest.mark.L0
@pytest.mark.CPU
def test_gradient_loss_ignores_error_across_dropped_rays() -> None:
    """A discontinuity is only structure when both of its rays returned.

    Invalid rays sit at the affine's near edge, so an unmasked gradient term
    would read every raydrop boundary as an edge to sharpen.
    """
    loss_fn = _geometric_loss_fn(gradient_weight=1.0)
    reconstructions = torch.zeros(1, 2, 1, 2, 2)
    reconstructions[0, 0, 0, 1, 1] = 0.5
    valid_mask = torch.ones(1, 1, 1, 2, 2)
    valid_mask[0, 0, 0, 1, 1] = 0.0

    _, metrics = loss_fn(
        reconstructions=reconstructions,
        target=torch.zeros(1, 2, 1, 2, 2),
        posteriors=(torch.zeros(1, 1, 1, 1, 1), torch.zeros(1, 1, 1, 1, 1)),
        valid_mask=valid_mask,
    )

    torch.testing.assert_close(metrics["loss_gradient"], torch.tensor(0.0))


@pytest.mark.L0
@pytest.mark.CPU
def test_geometric_terms_stay_out_of_the_total_when_disabled() -> None:
    """The pre-V1.2 objective is unchanged, so existing recipes cannot drift."""
    loss_fn = LidarVAELoss(kl_weight=0.0, validity_weight=0.0)

    total, metrics = loss_fn(**_loss_inputs())

    assert not loss_fn.needs_points
    torch.testing.assert_close(metrics["loss_point"], torch.tensor(0.0))
    torch.testing.assert_close(metrics["loss_gradient"], torch.tensor(0.0))
    torch.testing.assert_close(total, metrics["loss_recon"])
