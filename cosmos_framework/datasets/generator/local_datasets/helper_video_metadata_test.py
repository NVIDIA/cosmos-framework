# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""``get_video_metadata`` reports the size ffmpeg decodes a clip at, rotated clips included.

Covers both copies of the local-datasets helper (``cosmos_framework.data`` and ``cosmos_framework.datasets``).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from cosmos_framework.data.generator.local_datasets import helper as data_helper
from cosmos_framework.datasets.generator.local_datasets import helper as datasets_helper

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_HELPERS = pytest.mark.parametrize("helper", [data_helper, datasets_helper], ids=["data", "datasets"])
_NEEDS_FFMPEG = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="needs ffmpeg"
)


def _fake_ffprobe(monkeypatch: pytest.MonkeyPatch, helper: ModuleType, **stream_extra: object) -> None:
    stream = {"width": 1920, "height": 1080, "r_frame_rate": "30/1", "nb_frames": "120", **stream_extra}
    payload = json.dumps({"streams": [stream]})
    monkeypatch.setattr(
        helper.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args, 0, stdout=payload, stderr=""),
    )


@_HELPERS
@pytest.mark.parametrize(
    ("stream_extra", "expected_wh"),
    [
        ({}, (1920, 1080)),
        ({"side_data_list": [{"side_data_type": "Display Matrix", "rotation": -90}]}, (1080, 1920)),
        ({"side_data_list": [{"side_data_type": "Display Matrix", "rotation": 90}]}, (1080, 1920)),
        ({"side_data_list": [{"side_data_type": "Display Matrix", "rotation": 180}]}, (1920, 1080)),
        ({"side_data_list": [{"side_data_type": "Display Matrix", "rotation": -270}]}, (1080, 1920)),
        ({"tags": {"rotate": "270"}}, (1080, 1920)),  # older ffprobe
        ({"tags": {"rotate": "0"}}, (1920, 1080)),
    ],
)
def test_rotation_swaps_width_and_height_by_quarter_turns(
    monkeypatch: pytest.MonkeyPatch, helper: ModuleType, stream_extra: dict, expected_wh: tuple[int, int]
) -> None:
    _fake_ffprobe(monkeypatch, helper, **stream_extra)
    meta = helper.get_video_metadata("clip.mp4")
    assert (meta["width"], meta["height"]) == expected_wh
    assert meta["fps"] == 30.0 and meta["total_frames"] == 120


def _write_clips(tmp_path: Path) -> tuple[Path, Path]:
    """Write a 64x36 clip and a copy of its bitstream tagged with a 90 degree display rotation."""
    plain, rotated = tmp_path / "plain.mp4", tmp_path / "rotated.mp4"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=64x36:rate=24", "-frames:v", "61"]
        + ["-c:v", "libx264", "-pix_fmt", "yuv420p", str(plain)],
        check=True,
    )
    tagged = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-display_rotation", "90", "-i", str(plain), "-c", "copy", str(rotated)],
        capture_output=True,
    )
    if tagged.returncode != 0:
        pytest.skip("this ffmpeg cannot write a display rotation (-display_rotation needs ffmpeg 6.1+)")
    return plain, rotated


@_NEEDS_FFMPEG
@_HELPERS
def test_a_rotated_clip_decodes_upright_at_its_probed_size(tmp_path: Path, helper: ModuleType) -> None:
    plain, rotated = _write_clips(tmp_path)

    meta = helper.get_video_metadata(str(rotated))
    assert (meta["width"], meta["height"]) == (36, 64)

    # Without scale_hw the decoder sizes its frame buffer from the probed size.
    upright = next(iter(helper.ffmpeg_decode_video(str(rotated))))
    assert upright.shape == (64, 36, 3)
    stored = next(iter(helper.ffmpeg_decode_video(str(plain))))
    # Same bitstream turned a quarter turn counterclockwise; chroma resampling leaves small differences.
    assert np.abs(np.rot90(stored).astype(int) - upright.astype(int)).mean() < 25
