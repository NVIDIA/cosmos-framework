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

import pytest

from cosmos_framework.data.generator.processors.video_frame_sampling import smart_nframes_with_factor

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_model_frame_factor_allows_odd_nemotron_frame_count() -> None:
    frames = smart_nframes_with_factor(
        {"fps": 4.0},
        total_frames=370,
        video_fps=25.0,
        frame_factor=1,
    )

    assert frames == 59


def test_model_frame_factor_preserves_temporal_patch_multiple() -> None:
    frames = smart_nframes_with_factor(
        {"fps": 4.0},
        total_frames=370,
        video_fps=25.0,
        frame_factor=2,
    )

    assert frames == 58


def test_model_frame_factor_floors_max_frames_to_factor() -> None:
    frames = smart_nframes_with_factor(
        {"fps": 30.0, "max_frames": 59},
        total_frames=370,
        video_fps=25.0,
        frame_factor=2,
    )

    assert frames == 58


def test_model_frame_factor_rejects_non_positive_factor() -> None:
    with pytest.raises(ValueError, match="frame_factor must be positive"):
        smart_nframes_with_factor(
            {"fps": 4.0},
            total_frames=370,
            video_fps=25.0,
            frame_factor=0,
        )
