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

import numpy as np
import pytest

from cosmos_framework.evaluation.tokenizer.radar.image import (
    image_frame_stats,
    summarize_image,
    unit_range,
)


@pytest.mark.L0
@pytest.mark.CPU
def test_identity_and_constant_offset() -> None:
    rng = np.random.default_rng(0)
    reference = rng.random((32, 32)) * 0.8
    occupied = np.zeros((32, 32), bool)
    occupied[16, 16] = occupied[0, 0] = True
    same = summarize_image([image_frame_stats(reference, reference, occupied)])
    assert same["psnr_full_grid_db"] is None
    assert same["ssim_full_grid_mean_over_scans"] == pytest.approx(1.0)
    shifted = summarize_image([image_frame_stats(reference, reference + 0.1, occupied)])
    assert shifted["psnr_full_grid_db"] == pytest.approx(20.0)
    assert shifted["psnr_reference_occupied_cells_db"] == pytest.approx(20.0)
    # The border cell is excluded from the occupied-centre SSIM, the centre is kept.
    assert image_frame_stats(reference, reference, occupied)["ssim_at_reference_occupied_centres_count"] == 1


@pytest.mark.L0
@pytest.mark.CPU
def test_empty_occupancy_and_unit_range() -> None:
    reference = np.zeros((16, 16))
    summary = summarize_image([image_frame_stats(reference, reference + 0.5, np.zeros((16, 16), bool))])
    assert summary["mse_reference_occupied_cells"] is None
    assert summary["ssim_at_reference_occupied_centres"] is None
    np.testing.assert_allclose(unit_range(np.array([-1.0, 0.0, 1.0]), signed=True), [0.0, 0.5, 1.0])
    np.testing.assert_allclose(unit_range(np.array([0.0, 1.0]), signed=False), [0.0, 1.0])
