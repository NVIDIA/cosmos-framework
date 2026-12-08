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

"""The standalone reasoner's conditioning medium: the original's image open and video frame sampling."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torchvision.io
from PIL import Image

from cosmos_framework.inference.preprocessing import reasoner_media

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _decoded_clip(monkeypatch: pytest.MonkeyPatch, total_frames: int, info: dict[str, Any]) -> list[tuple[str, str]]:
    """Stand in for the container decode: frame ``i`` is a flat 2x2 gray of level ``i``."""
    reads: list[tuple[str, str]] = []
    frames = torch.arange(total_frames, dtype=torch.uint8).view(-1, 1, 1, 1).expand(-1, 2, 2, 3)  # [T,2,2,3]

    def read_video(path: str, pts_unit: str) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        reads.append((path, pts_unit))
        return frames, torch.empty(0), info

    monkeypatch.setattr(torchvision.io, "read_video", read_video)
    return reads


def _levels(video: dict[str, Any]) -> list[int]:
    assert all(frame.mode == "RGB" and frame.size == (2, 2) for frame in video["frames"])
    return [frame.getpixel((0, 0))[0] for frame in video["frames"]]


def test_video_is_sampled_uniformly_toward_two_fps_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    reads = _decoded_clip(monkeypatch, 90, {"video_fps": 30.0})
    video = reasoner_media.decode_reasoner_video("clip.mp4", None)
    assert reads == [("clip.mp4", "sec")]
    # smart_nframes: 90 frames / 30 fps * 2 fps = 6 frames; torch.linspace(0, 89, 6).round() picks them.
    assert _levels(video) == [0, 18, 36, 53, 71, 89]
    assert video["fps"] == pytest.approx(6 / 90 * 30.0) and set(video) == {"frames", "fps"}


def test_video_fps_overrides_the_sampling_rate(monkeypatch: pytest.MonkeyPatch) -> None:
    _decoded_clip(monkeypatch, 90, {"video_fps": 30.0})
    video = reasoner_media.decode_reasoner_video("clip.mp4", 4.0)
    assert _levels(video) == [0, 8, 16, 24, 32, 40, 49, 57, 65, 73, 81, 89]
    assert video["fps"] == pytest.approx(4.0)


def test_short_clip_keeps_the_frames_qwen_allows_and_reports_their_rate(monkeypatch: pytest.MonkeyPatch) -> None:
    _decoded_clip(monkeypatch, 3, {"video_fps": 30.0})
    video = reasoner_media.decode_reasoner_video("clip.mp4", None)
    # smart_nframes floors to its frame factor (2) under the clip's own length: the first and the last frame.
    assert _levels(video) == [0, 2]
    assert video["fps"] == pytest.approx(2 / 3 * 30.0)


def test_missing_source_rate_counts_as_one_fps(monkeypatch: pytest.MonkeyPatch) -> None:
    _decoded_clip(monkeypatch, 8, {})
    video = reasoner_media.decode_reasoner_video("clip.mp4", 0.5)
    # 8 frames at 1 fps sampled toward 0.5 fps: 4 frames at 4 / 8 * 1 fps.
    assert _levels(video) == [0, 2, 5, 7]
    assert video["fps"] == pytest.approx(0.5)


def test_empty_decode_fails_like_the_original(monkeypatch: pytest.MonkeyPatch) -> None:
    _decoded_clip(monkeypatch, 0, {"video_fps": 30.0})
    with pytest.raises(ValueError) as refused:
        reasoner_media.decode_reasoner_video("clip.mp4", None)
    assert str(refused.value) == "Decoded zero frames from reasoner video: clip.mp4"


def test_media_of_a_request_is_an_rgb_image_a_sampled_video_or_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert reasoner_media.load_reasoner_media(SimpleNamespace(vision_path=None, video_fps=None)) == (None, None)
    Image.new("LA", (4, 3), (200, 128)).save(tmp_path / "gray.png")
    image, video = reasoner_media.load_reasoner_media(SimpleNamespace(vision_path=tmp_path / "gray.png", video_fps=7.0))
    assert video is None and image.mode == "RGB" and image.size == (4, 3) and image.getpixel((0, 0)) == (200, 200, 200)
    reads = _decoded_clip(monkeypatch, 90, {"video_fps": 30.0})
    image, video = reasoner_media.load_reasoner_media(SimpleNamespace(vision_path=tmp_path / "CLIP.MP4", video_fps=4.0))
    assert image is None and len(video["frames"]) == 12 and reads == [(str(tmp_path / "CLIP.MP4"), "sec")]
