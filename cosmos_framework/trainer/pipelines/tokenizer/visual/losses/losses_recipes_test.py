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
"""Tests for loss functions: the unit of losses_test.py that reads a UniAE recipe constant.

`TestLPIPSWithDiscriminator.test_native_video_lpips_resolution_budget_preserves_minimum_coverage` reads
`S3_T64_RECON_256_PIXEL_BUDGET` from the recipes' `base` package, whose `__init__` reaches the retained datasets
(MR-O Q-72), so it runs from this module of the RF-020C retained-originals boundary (RF-024T P3 U2, decision
D-U2-17); the class's two fixtures it uses are repeated here unchanged.
"""

import pytest
import torch

from cosmos_framework.configs.base.experiment.tokenizer.visual.base.recon_helpers import (
    S3_T64_RECON_256_PIXEL_BUDGET,
)


@pytest.mark.L0
class TestLPIPSWithDiscriminator:
    """Tests for combined LPIPSWithDiscriminator loss."""

    @pytest.fixture(autouse=True)
    def _force_single_process(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Keep these unit tests off any leaked distributed code path."""
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)

    @pytest.fixture
    def loss_model(self):
        """Create LPIPSWithDiscriminator model with minimal config."""
        from cosmos_framework.trainer.pipelines.tokenizer.visual.losses.sparse_gan_loss import (
            LPIPSWithDiscriminator,
        )

        return LPIPSWithDiscriminator(
            kl_weight=1e-6,
            pixel_weight=1.0,
            perceptual_weight=0.0,  # Disable for faster tests
            clip_weight=0.0,  # Disable for faster tests
            gram_weight=0.0,
            use_disc_loss=False,
            use_itc_loss=False,
            use_itd_loss=False,
            use_post_itd_loss=False,
            normalize_loss=True,
        )

    def test_native_video_lpips_resolution_budget_preserves_minimum_coverage(self, loss_model) -> None:
        """Production budgets should cover every aligned manifest resolution."""
        loss_model.video_perceptual_min_frames = 4
        loss_model.video_perceptual_max_frames = None
        loss_model.video_perceptual_target_stride_frames = None
        loss_model.video_perceptual_max_total_pixels = 3 * 32 * 256 * 256
        loss_model.perceptual_max_pixels_per_forward = 32 * 256 * 256
        loss_model.video_perceptual_chunk_frames = 96

        expected_budget_by_resolution: dict[tuple[int, int], tuple[int, int]] = {
            (240, 432): (60, 20),
            (320, 320): (61, 20),
            (384, 288): (56, 18),
            (288, 384): (56, 18),
            (432, 240): (60, 20),
            (480, 864): (15, 5),
            (640, 640): (15, 5),
            (752, 560): (14, 4),
            (560, 752): (14, 4),
            (864, 480): (15, 5),
            (720, 1280): (6, 2),
            (960, 960): (6, 2),
            (1120, 832): (6, 2),
            (832, 1120): (6, 2),
            (1280, 720): (6, 2),
        }

        assert S3_T64_RECON_256_PIXEL_BUDGET == 320 * 320
        for (height, width), (expected_selected_frames, expected_chunk_frames) in expected_budget_by_resolution.items():
            frame_pixels = height * width
            assert loss_model._resolve_video_perceptual_num_frames(96, frame_pixels) == expected_selected_frames
            assert (
                loss_model._resolve_perceptual_chunk_frames(
                    height=height,
                    width=width,
                    configured_frames=96,
                )
                == expected_chunk_frames
            )
