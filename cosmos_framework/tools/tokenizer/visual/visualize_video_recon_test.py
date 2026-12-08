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

from __future__ import annotations  # noqa: I001 - preserve source import order

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cosmos_framework.tools.tokenizer.visual.visualize_video_recon import (
    compute_resampled_frame_indices,
    resize_video_for_tokenizer_comparison,
    video_tensor_to_uint8,
)

pytestmark = [pytest.mark.L1, pytest.mark.CPU]


def test_resize_video_for_tokenizer_comparison_aligns_spatial_size() -> None:
    video = torch.zeros((2, 90, 160, 3), dtype=torch.uint8)

    resized, output_shape = resize_video_for_tokenizer_comparison(video, short_size=48)

    assert output_shape == (48, 96)
    assert tuple(resized.shape) == (2, 48, 96, 3)
    assert resized.dtype == torch.uint8


def test_resize_video_for_tokenizer_comparison_rejects_nonpositive_short_size() -> None:
    video = torch.zeros((1, 32, 32, 3), dtype=torch.uint8)

    with pytest.raises(ValueError, match="short_size must be positive"):
        resize_video_for_tokenizer_comparison(video, short_size=0)


def test_video_tensor_to_uint8_returns_expected_shape_and_dtype() -> None:
    video = torch.tensor(
        [
            [
                [[0.0, 0.5], [1.0, 0.25]],
                [[0.0, 0.5], [1.0, 0.25]],
                [[0.0, 0.5], [1.0, 0.25]],
            ]
        ],
        dtype=torch.float32,
    )

    frames = video_tensor_to_uint8(video)

    assert frames.shape == (1, 2, 2, 3)
    assert frames.dtype == np.uint8
    assert frames[0, 0, 0, 0] == 0
    assert frames[0, 0, 1, 0] == 128
    assert frames[0, 1, 0, 0] == 255


def test_compute_resampled_frame_indices_downsamples_over_full_video() -> None:
    indices = compute_resampled_frame_indices(
        total_frames=90,
        input_fps=30.0,
        target_fps=10,
    )

    assert indices == list(range(0, 90, 3))


def test_compute_resampled_frame_indices_falls_back_to_all_frames_for_invalid_input_fps() -> None:
    indices = compute_resampled_frame_indices(
        total_frames=10,
        input_fps=0.0,
        target_fps=16,
    )

    assert indices == list(range(10))


def test_compute_resampled_frame_indices_keeps_all_frames_when_input_and_target_fps_match() -> None:
    indices = compute_resampled_frame_indices(
        total_frames=12,
        input_fps=24.0,
        target_fps=12,
    )

    assert indices == [0, 2, 4, 6, 8, 10]


def test_compute_resampled_frame_indices_keeps_all_frames_when_fps_already_matches() -> None:
    indices = compute_resampled_frame_indices(
        total_frames=6,
        input_fps=16.0,
        target_fps=16,
    )

    assert indices == [0, 1, 2, 3, 4, 5]


def test_load_video_as_tensor_uses_probe_and_selected_frames(monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmos_framework.tools.tokenizer.visual import visualize_video_recon

    calls: dict[str, object] = {}

    def fake_probe_video(source: str, **_: object) -> SimpleNamespace:
        calls["probe"] = source
        return SimpleNamespace(num_frames=8, average_fps=24.0, height=4, width=5)

    def fake_decode_frames_nhwc_uint8(
        source: str,
        indices: list[int],
        **_: object,
    ) -> tuple[np.ndarray, SimpleNamespace]:
        calls["decode"] = (source, indices)
        frames = np.stack([np.full((4, 5, 3), index, dtype=np.uint8) for index in indices], axis=0)  # [T,H,W,C]
        return frames, fake_probe_video(source)

    monkeypatch.setattr(visualize_video_recon, "probe_video", fake_probe_video)
    monkeypatch.setattr(visualize_video_recon, "decode_frames_nhwc_uint8", fake_decode_frames_nhwc_uint8)

    video = visualize_video_recon.load_video_as_tensor("sample.mp4", target_fps=12)  # [T,H,W,C]

    assert calls["probe"] == "sample.mp4"
    assert calls["decode"] == ("sample.mp4", [0, 2, 4, 6])
    assert tuple(video.shape) == (4, 4, 5, 3)
    assert video.dtype == torch.uint8
