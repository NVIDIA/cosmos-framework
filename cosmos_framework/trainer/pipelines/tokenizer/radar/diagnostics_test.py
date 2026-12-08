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

from cosmos_framework.trainer.pipelines.tokenizer.radar.diagnostics import reconstruction_diagnostics
from cosmos_framework.trainer.pipelines.tokenizer.radar.loss import (
    SOURCE_GRADIENT_TERM_COUNT,
    RadarVAELoss,
)


@pytest.mark.L0
@pytest.mark.CPU
def test_counts_empty_frames_and_weighted_loss_conservation() -> None:
    recon = torch.zeros(1, 6, 2, 2, 2)
    recon[:, 5] = -10
    mask = torch.zeros(1, 1, 2, 2, 2)
    mask[0, 0, 0, 0, 0] = 1
    recon[0, 5, 0, 0, 0] = 10
    objective = RadarVAELoss(gradient_weight=0.1)
    metrics = {"loss_" + name: torch.tensor(2.0) for name in ["recon", "kl", "validity", "gradient"]}
    result = reconstruction_diagnostics(recon, mask, metrics, objective)
    prefix = "train-video_rec/debug_"
    assert result[prefix + "mean_sample_recall"] == 1
    assert result[prefix + "mean_sample_precision"] == 1
    assert result[prefix + "frame_1_tp_count"] == 0
    assert result[prefix + "weighted_gradient"] == 2 * SOURCE_GRADIENT_TERM_COUNT * 0.1
    assert all(torch.isfinite(value) for value in result.values())


@pytest.mark.L0
@pytest.mark.CPU
def test_real_loss_conservation_and_modality_counts() -> None:
    objective = RadarVAELoss(gradient_weight=0.1)
    reconstruction = torch.randn(2, 6, 2, 4, 4)
    mask = torch.ones(2, 1, 2, 4, 4)
    target = torch.zeros(2, 5, 2, 4, 4)
    posterior = (torch.ones(2, 2, 2, 1, 1), torch.zeros(2, 2, 2, 1, 1))
    total, metrics = objective(
        reconstructions=reconstruction,
        target=target,
        posteriors=posterior,
        valid_mask=mask,
        validity_logits=reconstruction[:, 5:6],
    )
    before = reconstruction.clone()
    rng_before = torch.get_rng_state()
    result = reconstruction_diagnostics(reconstruction, mask, metrics, objective, ["radar", "map"])
    prefix = "train-video_rec/debug_"
    weighted = sum(result[prefix + "weighted_" + name] for name in ["recon", "kl", "validity", "gradient"])
    torch.testing.assert_close(weighted, total)
    torch.testing.assert_close(reconstruction, before)
    assert torch.equal(torch.get_rng_state(), rng_before)
    assert result[prefix + "radar_target_count"] == 32
    assert result[prefix + "map_target_count"] == 32
    for kind in ["tp", "target", "predicted"]:
        assert (
            result[prefix + "radar_" + kind + "_count"] + result[prefix + "map_" + kind + "_count"]
            == 2 * result[prefix + "mean_sample_" + kind + "_count"]
        )


@pytest.mark.L0
@pytest.mark.CPU
def test_mean_sample_counts_do_not_grow_with_the_batch() -> None:
    """Regression: the mean_sample_* counts were batch totals, so doubling the batch doubled them."""
    objective = RadarVAELoss()
    recon = torch.randn(1, 6, 2, 4, 4)
    recon[0, 0, 0, 0, 0] = float("nan")
    mask = (torch.rand(1, 1, 2, 4, 4) > 0.5).float()
    metrics = {"loss_" + name: torch.tensor(1.0) for name in ["recon", "kl", "validity", "gradient"]}
    one = reconstruction_diagnostics(recon, mask, metrics, objective)
    four = reconstruction_diagnostics(recon.repeat(4, 1, 1, 1, 1), mask.repeat(4, 1, 1, 1, 1), metrics, objective)
    for key, value in one.items():
        if "mean_sample_" in key:
            torch.testing.assert_close(four[key], value, msg=key)
