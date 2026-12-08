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

"""Tests for VLM-to-tokenizer image-VQA row adaptation."""

from __future__ import annotations

import pytest

from cosmos_framework.data.tokenizer.visual.media_budget import (
    allocate_integer_row_budget,
    resolve_predecoded_video_frame_size,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_allocate_integer_row_budget_is_exact_deterministic_and_fail_closed() -> None:
    assert allocate_integer_row_budget(8192, 2, weights=[1.0, 3.0], min_per_item=16) == [2048, 6144]
    assert allocate_integer_row_budget(8192, 2, weights=[1.0, float("nan")], min_per_item=16) == [4096, 4096]
    assert allocate_integer_row_budget(5, 2) == [3, 2]
    assert allocate_integer_row_budget(100, 2, weights=[1e-9, 1.0], min_per_item=16) == [16, 84]
    assert allocate_integer_row_budget(31, 2, min_per_item=16) is None


def test_predecoded_video_frame_size_fits_single_frame_inside_allocated_cap() -> None:
    resized_height, resized_width = resolve_predecoded_video_frame_size(
        2048,
        2048,
        frame_count=1,
        max_video_tokens=3072,
        min_video_tokens=16,
        patch_size=16,
        temporal_patch_size=1,
        merge_size=2,
    )

    assert resized_height < 2048
    assert resized_width < 2048
    assert resized_height % 32 == resized_width % 32 == 0
    assert resized_height * resized_width // 32**2 <= 3072


@pytest.mark.parametrize(
    ("height", "width", "expected_size"),
    [
        (720, 1280, (704, 1280)),
        (1080, 1920, (1056, 1920)),
        (100, 100, (96, 96)),
    ],
)
def test_predecoded_video_frame_size_aligns_under_budget_sources_downward(
    height: int,
    width: int,
    expected_size: tuple[int, int],
) -> None:
    """Frozen downstream geometry must already be valid on the merged grid."""
    assert (
        resolve_predecoded_video_frame_size(
            height,
            width,
            frame_count=1,
            max_video_tokens=12_288,
            min_video_tokens=16,
            patch_size=16,
            temporal_patch_size=1,
            merge_size=2,
        )
        == expected_size
    )


def test_predecoded_video_frame_size_does_not_upscale_small_frames_before_temporal_capping() -> None:
    """A clip-level cap should retain four 64-square frames instead of enlarging one."""
    resized_height, resized_width = resolve_predecoded_video_frame_size(
        64,
        64,
        frame_count=8,
        max_video_tokens=16,
        min_video_tokens=16,
        patch_size=16,
        temporal_patch_size=1,
        merge_size=2,
    )

    pooled_tokens_per_frame = resized_height * resized_width // 32**2
    assert (resized_height, resized_width) == (64, 64)
    assert 16 // pooled_tokens_per_frame == 4
