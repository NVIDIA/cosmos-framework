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

"""Differential coverage for source-index timing and invalid metadata."""

from copy import deepcopy

import pytest
from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor

from cosmos_framework.data.reasoner.processors.video_source_metadata import (
    calculate_video_timestamps,
    validate_source_video_metadata,
)

pytestmark = [pytest.mark.L1, pytest.mark.CPU]


@pytest.mark.parametrize("indices,fps", [([0, 8, 20, 30], 30.0), ([30, 38, 49], 29.97), ([7, 7, 8], 24.0), ([3], 2.0)])
@pytest.mark.parametrize("temporal_patch_size", [1, 2, 3])
def test_timestamps_match_installed_qwen(indices: list[int], fps: float, temporal_patch_size: int) -> None:
    original = indices.copy()
    expected = Qwen3VLProcessor._calculate_timestamps(None, indices.copy(), fps, temporal_patch_size)
    assert calculate_video_timestamps(indices, fps, temporal_patch_size) == expected
    assert indices == original


@pytest.mark.parametrize(
    "update",
    [
        {"fps": 0},
        {"fps": float("nan")},
        {"fps": float("inf")},
        {"fps": True},
        {"total_num_frames": 0},
        {"total_num_frames": True},
        {"frames_indices": [1]},
        {"frames_indices": [-1, 1]},
        {"frames_indices": [0, 10]},
        {"frames_indices": [2, 1]},
        {"frames_indices": [0, True]},
        {"frames_indices": [0, 1.5]},
    ],
)
def test_invalid_metadata_fails_before_rendering(update: dict) -> None:
    with pytest.raises(ValueError):
        validate_source_video_metadata({"fps": 30.0, "total_num_frames": 10, "frames_indices": [0, 9]} | update, 2)


def test_source_metadata_does_not_alias_upstream_padding() -> None:
    metadata = {"fps": 30.0, "total_num_frames": 100, "frames_indices": [30, 40, 50]}
    original = deepcopy(metadata)
    validated = validate_source_video_metadata(metadata, 3)
    Qwen3VLProcessor._calculate_timestamps(None, validated["frames_indices"], validated["fps"], 2)
    assert metadata == original


def test_whole_video_uses_source_endpoint_instead_of_sample_count() -> None:
    times = calculate_video_timestamps([0, 40, 79, 119], 30.0, 1)
    assert [f"{time:.1f}" for time in times] == ["0.0", "1.3", "2.6", "4.0"]
