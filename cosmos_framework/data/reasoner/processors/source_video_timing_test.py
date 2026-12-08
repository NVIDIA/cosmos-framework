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

"""Timing-record contracts only; encoded-video and native processor checks live separately."""

from copy import deepcopy

import pytest
import torch

from cosmos_framework.data.reasoner.processors.source_video_timing import (
    SOURCE_VIDEO_TIMING_KEY,
    SourceVideoTiming,
    build_source_video_timing,
    reject_source_pts_temporal_augmentation,
    validate_source_video_timing,
    validate_video_timestamp_mode,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _timing() -> SourceVideoTiming:
    pts = torch.tensor([10.0, 10.4, 10.4, 11.7], dtype=torch.float64)  # [4]
    durations = torch.tensor([0.1, 0.2, 0.2, 0.3], dtype=torch.float64)  # [4]
    return build_source_video_timing([0, 3, 3, 9], pts, durations, "a" * 64)


def test_nonuniform_pts_and_duplicates_keep_their_actual_clock() -> None:
    record = _timing()
    timestamps = validate_source_video_timing(record, 4)
    assert timestamps == pytest.approx([0.0, 0.4, 0.4, 1.7])
    assert record["pts_seconds"] == [10.0, 10.4, 10.4, 11.7]
    assert record["duration_seconds"] == [0.1, 0.2, 0.2, 0.3]
    assert record["pts_dtype"] == "torch.float64"
    assert record["origin_pts_seconds"] == 10.0
    # The last frame's end is not its timestamp or a count / synthetic FPS estimate.
    assert record["pts_seconds"][-1] + record["duration_seconds"][-1] == 12.0


def test_native_float32_precision_is_recorded_without_inventing_precision() -> None:
    pts = torch.tensor([10000.0, 10000.123], dtype=torch.float32)  # [2]
    durations = torch.tensor([0.1, 0.1], dtype=torch.float32)  # [2]
    before = torch.get_rng_state()  # [S]
    record = build_source_video_timing([30, 33], pts, durations, "b" * 64)
    after = torch.get_rng_state()  # [S]
    assert record["pts_dtype"] == "torch.float32"
    assert record["pts_seconds"] == pts.tolist()
    assert validate_source_video_timing(record, 2) == [0.0, float(pts[1]) - float(pts[0])]
    assert torch.equal(before, after)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("pts_seconds", [10.0]),
        ("pts_seconds", [10.0, float("nan"), 10.4, 11.7]),
        ("pts_seconds", [10.0, 10.4, 10.3, 11.7]),
        ("duration_seconds", [0.1, -0.2, -0.2, 0.3]),
        ("duration_seconds", [0.1, 0.2, 0.3, 0.3]),
        ("frame_indices", [0, 3, 2, 9]),
        ("frame_indices", [0, 3, 3, -1]),
        ("frame_indices", [0, 3, 3, True]),
        ("origin_pts_seconds", 0.0),
        ("clock", "synchronized_sensor_capture"),
        ("time_unit", "nanoseconds"),
        ("pts_dtype", "torch.int64"),
        ("source_sha256", "unverified"),
    ],
)
def test_invalid_record_fails_instead_of_falling_back(field: str, value: object) -> None:
    record = dict(_timing())
    record[field] = value
    with pytest.raises(ValueError, match="source_pts"):
        validate_source_video_timing(record, 4)


@pytest.mark.parametrize("record", [None, {}, []])
def test_missing_record_is_rejected(record: object) -> None:
    with pytest.raises(ValueError, match="source_pts"):
        validate_source_video_timing(record, 4)


@pytest.mark.parametrize("num_frames", [0, 3, 5])
def test_frame_count_mismatch_is_rejected(num_frames: int) -> None:
    with pytest.raises(ValueError, match="source_pts"):
        validate_source_video_timing(_timing(), num_frames)


def test_integer_or_wrong_shape_decoder_metadata_is_rejected() -> None:
    pts = torch.tensor([0, 1], dtype=torch.int64)  # [2]
    durations = torch.ones(2, dtype=torch.float64)  # [2]
    with pytest.raises(ValueError, match="CPU floating tensor"):
        build_source_video_timing([0, 1], pts, durations, "a" * 64)
    with pytest.raises(ValueError, match="CPU floating tensor"):
        build_source_video_timing([0], durations, durations, "a" * 64)


def test_legacy_media_passes_and_source_pts_temporal_augmentation_is_rejected() -> None:
    media = {"video_1": {"videos": [], "fps": 4.0}}
    before = deepcopy(media)
    reject_source_pts_temporal_augmentation(media)
    assert media == before
    with pytest.raises(ValueError, match="temporal-localization"):
        reject_source_pts_temporal_augmentation({"video_1": {SOURCE_VIDEO_TIMING_KEY: _timing()}})


def test_unknown_mode_is_rejected() -> None:
    validate_video_timestamp_mode("legacy_fps")
    validate_video_timestamp_mode("source_pts")
    with pytest.raises(ValueError, match="video_timestamp_mode"):
        validate_video_timestamp_mode("capture_time")
