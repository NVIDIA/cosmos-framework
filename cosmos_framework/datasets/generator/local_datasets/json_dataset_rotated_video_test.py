# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The JSON SFT loader buckets a rotated (portrait phone) clip by the upright size ffmpeg decodes it at."""

from __future__ import annotations

import json
import random
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from cosmos_framework.datasets.generator.local_datasets.json_dataset import SFTDataset
from cosmos_framework.datasets.generator.utils import VIDEO_RES_SIZE_INFO

pytestmark = [
    pytest.mark.L0,
    pytest.mark.CPU,
    pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="needs ffmpeg"),
]


class _Tokenizer:
    def tokenize_text(self, caption: str, **kwargs: object) -> list[int]:
        return [1, 2, 3]


def _portrait_phone_clip(tmp_path: Path) -> Path:
    """A 64x36 landscape bitstream with a 90 degree display rotation: shown and decoded as 36x64 portrait."""
    stored, rotated = tmp_path / "stored.mp4", tmp_path / "portrait.mp4"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=64x36:rate=24", "-frames:v", "61"]
        + ["-c:v", "libx264", "-pix_fmt", "yuv420p", str(stored)],
        check=True,
    )
    tagged = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-display_rotation", "90", "-i", str(stored), "-c", "copy", str(rotated)],
        capture_output=True,
    )
    if tagged.returncode != 0:
        pytest.skip("this ffmpeg cannot write a display rotation (-display_rotation needs ffmpeg 6.1+)")
    return rotated


def test_a_rotated_clip_lands_in_the_portrait_bucket(tmp_path: Path) -> None:
    clip = _portrait_phone_clip(tmp_path)
    dataset = SFTDataset({}, {}, {}, num_video_frames=61, resolution="256")
    dataset._processor = _Tokenizer()
    window = {"start_frame": 0, "end_frame": 60, "caption": "a test pattern", "caption_weights": {"caption": 1.0}}

    random.seed(0)
    np.random.seed(0)
    sample = dataset.process_one_sample("portrait", {"t2w_windows": [window]}, str(clip))

    assert sample is not None
    target_w, target_h = VIDEO_RES_SIZE_INFO["256"]["9,16"]
    assert sample["video"].shape == (3, 61, target_h, target_w)  # [C,T,H,W], portrait
    caption = json.loads(sample["ai_caption"])
    assert caption["aspect_ratio"] == "9,16"
    assert caption["resolution"] == {"H": target_h, "W": target_w}
