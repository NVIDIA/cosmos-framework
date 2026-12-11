# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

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
