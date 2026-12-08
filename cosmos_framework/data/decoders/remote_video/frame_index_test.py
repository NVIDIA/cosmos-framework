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

"""Tests for remote video frame indexes."""

from __future__ import annotations

import struct

import pytest

from cosmos_framework.data.decoders.remote_video import frame_index
from cosmos_framework.data.decoders.remote_video.frame_index import MP4FrameIndex
from cosmos_framework.data.decoders.remote_video.mp4 import iter_boxes

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_media_range_does_not_read_ahead_into_adjacent_moov() -> None:
    """Read-ahead should stop when moov begins exactly where the selected media ends."""
    index = MP4FrameIndex(
        mappings=b"",
        frame_count=1,
        moov_offset=150,
        moov=b"",
        presentation_to_decode_sample=(0,),
        key_frame_samples=frozenset({0}),
        sample_durations=(1,),
        composition_offsets=(0,),
        sample_offsets=(100,),
        sample_sizes=(50,),
        sample_description_indices=(1,),
    )

    assert index.media_range(0, 1, file_size=300, read_ahead_bytes=64) == (100, 150)


def test_sample_layout_accepts_second_sample_description() -> None:
    """stsc may reference any valid 1-based sample description from stsd."""

    def make_box(box_type: bytes, payload: bytes) -> bytes:
        return struct.pack(">I4s", len(payload) + 8, box_type) + payload

    def make_full_box(box_type: bytes, payload: bytes) -> bytes:
        return make_box(box_type, b"\x00\x00\x00\x00" + payload)

    stsc = make_full_box(b"stsc", struct.pack(">IIII", 1, 1, 2, 2))
    stco = make_full_box(b"stco", struct.pack(">II", 1, 1_000))
    data = make_box(b"stbl", stsc + stco)
    stbl = next(iter_boxes(data, 0, len(data)))

    offsets, description_indices = frame_index._parse_sample_layout(
        data,
        stbl,
        sample_sizes=[10, 20],
        sample_description_count=2,
    )

    assert offsets == [1_000, 1_010]
    assert description_indices == [2, 2]
