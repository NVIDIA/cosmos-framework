# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The standalone reasoner's conditioning medium: the original's image open and video frame sampling."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image

from cosmos_framework.inference.preprocessing import reasoner_media
from cosmos_framework.inference.preprocessing.control_media_test import write_ffv1_video

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _decoded_clip(monkeypatch: pytest.MonkeyPatch, total_frames: int, info: dict[str, float]) -> list[str]:
    """Stand in for the container decode: frame ``i`` is a flat 2x2 gray of level ``i``."""
    reads: list[str] = []
    frames = torch.arange(total_frames, dtype=torch.uint8).view(-1, 1, 1, 1).expand(-1, 2, 2, 3)  # [T,2,2,3]

    def read_video_frames(path: str) -> tuple[torch.Tensor, dict[str, float]]:
        reads.append(path)
        return frames, info

    monkeypatch.setattr(reasoner_media, "read_video_frames", read_video_frames)
    return reads


def _levels(video: dict[str, Any]) -> list[int]:
    assert all(frame.mode == "RGB" and frame.size == (2, 2) for frame in video["frames"])
    return [frame.getpixel((0, 0))[0] for frame in video["frames"]]


def test_video_is_sampled_uniformly_toward_two_fps_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    reads = _decoded_clip(monkeypatch, 90, {"video_fps": 30.0})
    video = reasoner_media.decode_reasoner_video("clip.mp4", None)
    assert reads == ["clip.mp4"]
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


def test_a_real_clip_is_decoded_and_sampled(tmp_path: Path) -> None:
    """No stand-in: the clip goes through the TorchCodec decode, which needs no ``torchvision.io.read_video``."""
    pytest.importorskip("torchcodec")
    path = tmp_path / "levels.mkv"
    levels = np.arange(0, 240, 30, dtype=np.uint8)  # [8]
    write_ffv1_video(path, np.broadcast_to(levels[:, None, None, None], (8, 2, 2, 3)).copy(), fps=4)  # [T,H,W,3]
    video = reasoner_media.decode_reasoner_video(str(path), None)
    # 8 lossless frames at 4 fps sampled toward 2 fps: frames 0, 2, 5 and 7 at 4 / 8 * 4 fps.
    assert _levels(video) == [0, 60, 150, 210]
    assert video["fps"] == pytest.approx(2.0)


def test_media_of_a_request_is_an_rgb_image_a_sampled_video_or_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert reasoner_media.load_reasoner_media(SimpleNamespace(vision_path=None, video_fps=None)) == (None, None)
    Image.new("LA", (4, 3), (200, 128)).save(tmp_path / "gray.png")
    image, video = reasoner_media.load_reasoner_media(SimpleNamespace(vision_path=tmp_path / "gray.png", video_fps=7.0))
    assert video is None and image.mode == "RGB" and image.size == (4, 3) and image.getpixel((0, 0)) == (200, 200, 200)
    reads = _decoded_clip(monkeypatch, 90, {"video_fps": 30.0})
    image, video = reasoner_media.load_reasoner_media(SimpleNamespace(vision_path=tmp_path / "CLIP.MP4", video_fps=4.0))
    assert image is None and len(video["frames"]) == 12 and reads == [str(tmp_path / "CLIP.MP4")]
