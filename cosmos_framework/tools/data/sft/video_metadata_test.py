# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""``probe_video_metadata`` reports the size ffmpeg decodes a clip at, rotated clips included."""

from __future__ import annotations

import json
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

from cosmos_framework.tools.data.sft import video_metadata
from cosmos_framework.tools.data.sft.video_metadata import probe_video_metadata

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _fake_ffprobe(monkeypatch: pytest.MonkeyPatch, **stream_extra: object) -> None:
    stream = {
        "codec_type": "video",
        "width": 1920,
        "height": 1080,
        "avg_frame_rate": "30/1",
        "nb_frames": "120",
        **stream_extra,
    }
    payload = json.dumps({"streams": [stream], "format": {"duration": "4.0"}})
    monkeypatch.setattr(
        video_metadata.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args, 0, stdout=payload, stderr=""),
    )


@pytest.mark.parametrize(
    ("stream_extra", "expected_wh"),
    [
        ({}, (1920, 1080)),
        ({"side_data_list": [{"side_data_type": "Display Matrix", "rotation": -90}]}, (1080, 1920)),
        ({"side_data_list": [{"side_data_type": "Display Matrix", "rotation": 90}]}, (1080, 1920)),
        ({"side_data_list": [{"side_data_type": "Display Matrix", "rotation": 180}]}, (1920, 1080)),
        ({"tags": {"rotate": "270"}}, (1080, 1920)),  # older ffprobe
        ({"tags": {"rotate": "0"}}, (1920, 1080)),
    ],
)
def test_rotation_swaps_width_and_height_by_quarter_turns(
    monkeypatch: pytest.MonkeyPatch, stream_extra: dict, expected_wh: tuple[int, int]
) -> None:
    _fake_ffprobe(monkeypatch, **stream_extra)
    meta = probe_video_metadata("clip.mp4")
    assert (meta["width"], meta["height"]) == expected_wh
    assert meta["total_frames"] == 120 and meta["fps"] == 30.0 and meta["duration"] == 4.0


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="needs ffmpeg")
def test_probed_size_matches_the_frames_ffmpeg_decodes(tmp_path: Path) -> None:
    plain, rotated = tmp_path / "plain.mp4", tmp_path / "rotated.mp4"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=64x32:rate=10", "-t", "1"]
        + ["-c:v", "libx264", "-pix_fmt", "yuv420p", str(plain)],
        check=True,
    )
    tagged = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-display_rotation", "90", "-i", str(plain), "-c", "copy", str(rotated)],
        capture_output=True,
    )
    if tagged.returncode != 0:
        pytest.skip("this ffmpeg cannot write a display rotation (-display_rotation needs ffmpeg 6.1+)")

    frame = tmp_path / "frame.png"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(rotated), "-frames:v", "1", str(frame)], check=True)
    decoded_wh = struct.unpack(">II", frame.read_bytes()[16:24])  # PNG IHDR: width, height

    meta = probe_video_metadata(rotated)
    assert (meta["width"], meta["height"]) == decoded_wh == (32, 64)
