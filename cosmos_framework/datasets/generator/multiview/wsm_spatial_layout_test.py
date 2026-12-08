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

"""Native-mask equivalence for decoder-interleaved and planar RGB storage."""

import numpy as np
import pytest
import torch

from cosmos_framework.datasets.generator.multiview.wsm_spatial import (
    _classify_wsm_frame_torch,
    _cpu_palette_flags,
    classify_wsm_frame,
    native_wsm_presence,
    palette_lut,
)
from cosmos_framework.datasets.generator.multiview.wsm_spatial_config import WSMMaskConfig

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.mark.parametrize("target_hw", [(32, 64), (32, 32)])
def test_interleaved_native_masks_match_planar_and_torch(target_hw: tuple[int, int]) -> None:
    config = WSMMaskConfig()
    frames = torch.zeros(5, 3, 48, 96, dtype=torch.uint8)  # [T,C,H,W]
    frames[:, :, 12:36, 12:36] = 105  # [T,C,H_box,W_box]
    frames[:, :, 20:28, 20:28] = 150  # [T,C,H_face,W_face]
    frames[4, :, 8, 20] = torch.tensor([220, 20, 20], dtype=torch.uint8)  # [3]
    frames[1, :, 8, 40] = torch.tensor([240, 50, 50], dtype=torch.uint8)  # [3]
    frames[2, :, 8, 60] = torch.tensor([8, 2, 255], dtype=torch.uint8)  # [3]
    interleaved = frames.permute(0, 2, 3, 1).contiguous().permute(0, 3, 1, 2)  # [T,C,H,W]
    assert not interleaved.is_contiguous()
    original = interleaved.clone()  # [T,C,H,W]
    for frame in interleaved:
        expected = _classify_wsm_frame_torch(frame, config)  # [H,W]
        actual = classify_wsm_frame(frame, config)  # [H,W]
        assert torch.equal(actual, expected)
    expected_presence = native_wsm_presence(frames, (32, 64), target_hw, config)  # [G,T,LH,LW]
    actual_presence = native_wsm_presence(interleaved, (32, 64), target_hw, config)  # [G,T,LH,LW]
    assert torch.equal(actual_presence, expected_presence)
    assert torch.equal(interleaved, original)


def test_cached_predicates_match_scalar_rules_for_every_rgb_color() -> None:
    config = WSMMaskConfig()
    labels = (
        palette_lut(config.color_tolerance, config.color_margin, torch.device("cpu")).numpy().reshape(256, 256, 256)
    )
    flags = _cpu_palette_flags(config.color_tolerance, config.color_margin, config.background_max).reshape(
        256, 256, 256
    )
    green, blue = np.meshgrid(np.arange(256, dtype=np.int16), np.arange(256, dtype=np.int16), indexing="ij")
    for red in range(256):
        high = np.maximum(red, np.maximum(green, blue))
        housing = np.zeros(green.shape, dtype=np.bool_)
        for level in (60, 105, 200):
            housing |= np.maximum(abs(red - level), np.maximum(np.abs(green - level), np.abs(blue - level))) <= 8
        assert np.array_equal(flags[red] & 7, labels[red])
        assert np.array_equal((flags[red] & 8) != 0, (labels[red] == 3) & (high <= 20 + config.color_tolerance))
        assert np.array_equal((flags[red] & 16) != 0, (labels[red] == 4) & (high <= 150 + config.color_tolerance))
        assert np.array_equal((flags[red] & 32) != 0, housing)
        assert np.array_equal((flags[red] & 64) != 0, high <= config.background_max)


@pytest.mark.parametrize(
    "tolerance,margin,background,radius", [(2.5, 0.0, 0, 1), (12.0, 4.0, 3, 16), (32.0, 16.0, 19, 32)]
)
def test_cached_classifier_matches_reference_with_policy_changes(
    tolerance: float, margin: float, background: int, radius: int
) -> None:
    config = WSMMaskConfig(
        color_tolerance=tolerance, color_margin=margin, background_max=background, achromatic_housing_radius=radius
    )
    generator = torch.Generator().manual_seed(523)
    rgb = torch.randint(256, (3, 96, 128), dtype=torch.uint8, generator=generator)  # [3,H,W]
    rgb[:, :12, :12] = 105  # [3,H_box,W_box]
    rgb[:, :5, :5] = 150  # [3,H_face,W_face]
    rgb[:, -12:, -12:] = 60  # [3,H_box,W_box]
    rgb[:, -5:, -5:] = 20  # [3,H_face,W_face]
    rgb[:, 40:45, 50:55] = 19  # [3,H_face,W_face], background may override a dark-face candidate
    expected = _classify_wsm_frame_torch(rgb, config)  # [H,W]
    assert torch.equal(classify_wsm_frame(rgb, config), expected)
    # Exercise the no-candidate path after the configured LUT has been cached.
    rgb.zero_()  # [3,H,W]
    assert torch.equal(classify_wsm_frame(rgb, config), _classify_wsm_frame_torch(rgb, config))


@pytest.mark.parametrize("radius", [1, 16, 32])
def test_morphology_crop_retains_outermost_housing_support(radius: int) -> None:
    config = WSMMaskConfig(achromatic_housing_radius=radius)
    rgb = torch.zeros(3, 96, 128, dtype=torch.uint8)  # [3,H,W]
    rgb[:, 47:50, 63:66] = 20  # [3,H_face,W_face]
    rgb[:, 48:50, 66 + radius] = 105  # [3,H_housing], outermost contributor to the right face edge
    expected = _classify_wsm_frame_torch(rgb, config)  # [H,W]
    assert expected[48, 65] == 3
    assert torch.equal(classify_wsm_frame(rgb, config), expected)
