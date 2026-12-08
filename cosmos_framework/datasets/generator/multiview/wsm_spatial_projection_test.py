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

"""Exact packed projection against the original float-plane implementation."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from cosmos_framework.datasets.generator.multiview.wsm_spatial import _pool_class_bits

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _reference(
    labels: np.ndarray, resize_hw: tuple[int, int], target_hw: tuple[int, int], factor: int
) -> torch.Tensor:  # returns [G,LH,LW]
    groups = torch.arange(6)[:, None, None]  # [G,1,1]
    planes = (torch.from_numpy(labels)[None] == groups).float()  # [G,H,W]
    height, width = target_hw
    if resize_hw == target_hw:
        pooled = F.adaptive_max_pool2d(planes, (height // factor, width // factor))  # [G,LH,LW]
    else:
        resized = F.adaptive_max_pool2d(planes, resize_hw)  # [G,RH,RW]
        top, left = round((resize_hw[0] - height) / 2), round((resize_hw[1] - width) / 2)
        cropped = resized[:, top : top + height, left : left + width]  # [G,H_out,W_out]
        pooled = F.max_pool2d(cropped, factor)  # [G,LH,LW]
    return pooled > 0  # [G,LH,LW]


def _assert_matches(labels: np.ndarray, resize_hw: tuple[int, int], target_hw: tuple[int, int], factor: int) -> None:
    packed = _pool_class_bits(labels, resize_hw, target_hw, factor)
    class_bits = np.left_shift(np.uint8(1), np.arange(6, dtype=np.uint8))[:, None, None]
    actual = torch.from_numpy((packed[None] & class_bits) != 0)  # [G,LH,LW]
    assert torch.equal(actual, _reference(labels, resize_hw, target_hw, factor))


@pytest.mark.parametrize(
    ("source_hw", "resize_hw", "target_hw", "factor"),
    [
        ((11, 17), (10, 14), (8, 12), 4),  # fractional downsampling with odd source sizes
        ((3, 5), (13, 15), (8, 12), 4),  # upsampling, repeated source boundaries, round-to-even crop
        ((19, 11), (14, 13), (12, 8), 4),  # mixed up/down scaling across axes
        ((9, 13), (8, 12), (8, 12), 4),  # uncropped non-divisible direct adaptive pooling
        ((3, 5), (8, 12), (8, 12), 4),  # uncropped upsampling
    ],
)
def test_every_pixel_survives_exactly_its_reference_footprint(
    source_hw: tuple[int, int], resize_hw: tuple[int, int], target_hw: tuple[int, int], factor: int
) -> None:
    # A single target avoids dense random masks hiding off-by-one boundary errors.
    labels = np.zeros(source_hw, dtype=np.uint8)
    for pixel in range(labels.size):
        labels.fill(0)
        labels.flat[pixel] = 1 + pixel % 5
        _assert_matches(labels, resize_hw, target_hw, factor)


def test_sparse_random_geometries_match_all_class_planes() -> None:
    rng = np.random.default_rng(193)
    for _ in range(80):
        factor = int(rng.integers(1, 9))
        source_hw = tuple(int(x) for x in rng.integers(1, 100, size=2))
        target_hw = tuple(int(x) * factor for x in rng.integers(1, 8, size=2))
        resize_hw = tuple(t + int(extra) for t, extra in zip(target_hw, rng.integers(0, 15, size=2), strict=True))
        labels = np.zeros(source_hw, dtype=np.uint8)
        positions = rng.integers(0, labels.size, size=max(1, labels.size // 30))
        labels.flat[positions] = rng.integers(1, 6, size=len(positions), dtype=np.uint8)
        _assert_matches(labels, resize_hw, target_hw, factor)


@pytest.mark.parametrize("target_hw", [(720, 1280), (480, 832)])
def test_full_resolution_sparse_targets_match_reference(target_hw: tuple[int, int]) -> None:
    source_hw = (1084, 1924)
    scale = max(t / s for t, s in zip(target_hw, source_hw, strict=True))
    resize_hw = tuple(int(np.ceil(s * scale)) for s in source_hw)
    rng = np.random.default_rng(582)
    labels = np.zeros(source_hw, dtype=np.uint8)
    # Sparse one-pixel targets exercise tiny objects, image edges and crop boundaries.
    positions = rng.integers(0, labels.size, size=700)
    labels.flat[positions] = rng.integers(1, 6, size=len(positions), dtype=np.uint8)
    labels[0, :] = 2
    labels[-1, :] = 3
    labels[:, 0] = 4
    labels[:, -1] = 5
    _assert_matches(labels, resize_hw, target_hw, 16)
