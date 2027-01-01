# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from __future__ import annotations

import json
import shutil
import subprocess

import pytest

from cosmos_framework.tools.multiview_auto import multiview_collage
from cosmos_framework.tools.multiview_auto.multiview_collage import (
    _MADS_11VIEW_CAMERA_CELLS,
    MAX_GIF_BYTES,
    _parse_ffmpeg_size,
    _parse_ffprobe_size,
    cell_xy,
    choose_camera_grid,
    choose_vehicle_cells,
    collect_views,
    find_sample_dirs,
    gif_target_width,
    make_collage,
    tile_filter,
    tile_size,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_grid_near_4x3() -> None:
    expected = {
        1: (1, 1),
        2: (2, 1),
        3: (2, 2),
        4: (2, 2),
        5: (3, 2),
        6: (3, 2),
        7: (3, 3),
        8: (3, 3),
        9: (3, 3),
        10: (4, 3),
        11: (4, 3),
    }
    for n, grid in expected.items():
        assert choose_camera_grid(n) == grid


def test_mads_cameras_use_vehicle_spatial_cells() -> None:
    cameras = [
        "camera_left_fisheye_200fov",
        "camera_front_fisheye_200fov",
        "camera_front_wide_120fov",
        "camera_right_fisheye_200fov",
        "camera_cross_left_120fov",
        "camera_front_tele_30fov",
        "camera_cross_right_120fov",
        "camera_rear_left_70fov",
        "camera_rear_right_70fov",
        "camera_rear_fisheye_200fov",
        "camera_rear_tele_30fov",
    ]
    rows, cols, cells = choose_vehicle_cells(cameras)
    assert (rows, cols) == (4, 4)
    assert cells == _MADS_11VIEW_CAMERA_CELLS
    assert cells["camera_left_fisheye_200fov"] == (0, 0.5)
    assert cells["camera_front_fisheye_200fov"] == (0, 1.5)
    assert cells["camera_right_fisheye_200fov"] == (0, 2.5)
    assert cells["camera_cross_left_120fov"] == (1, 0)
    assert cells["camera_front_wide_120fov"] == (1, 1)
    assert cells["camera_front_tele_30fov"] == (1, 2)
    assert cells["camera_cross_right_120fov"] == (1, 3)
    assert cells["camera_rear_left_70fov"] == (2, 0.5)
    assert cells["camera_rear_tele_30fov"] == (2, 1.5)
    assert cells["camera_rear_right_70fov"] == (2, 2.5)
    assert cells["camera_rear_fisheye_200fov"] == (3, 1.5)
    assert len(set(cells.values())) == len(cameras)
    origins = {cell_xy(row, col, 320, 180) for row, col in cells.values()}
    assert origins == {
        (160, 0),
        (480, 0),
        (800, 0),
        (0, 180),
        (320, 180),
        (640, 180),
        (960, 180),
        (160, 360),
        (480, 360),
        (800, 360),
        (480, 540),
    }


def test_seven_mads_cameras_pack_tight_3x3() -> None:
    cameras = [
        "camera_front_wide_120fov",
        "camera_cross_right_120fov",
        "camera_rear_right_70fov",
        "camera_rear_tele_30fov",
        "camera_rear_left_70fov",
        "camera_cross_left_120fov",
        "camera_front_tele_30fov",
    ]
    rows, cols, cells = choose_vehicle_cells(cameras)
    assert (rows, cols) == (3, 3)
    assert cells == {
        "camera_front_wide_120fov": (0, 1),
        "camera_cross_left_120fov": (1, 0),
        "camera_front_tele_30fov": (1, 1),
        "camera_cross_right_120fov": (1, 2),
        "camera_rear_left_70fov": (2, 0),
        "camera_rear_tele_30fov": (2, 1),
        "camera_rear_right_70fov": (2, 2),
    }


def test_mads_subsets_drop_missing_camera_tiles() -> None:
    one = choose_vehicle_cells(["camera_front_wide_120fov"])
    assert one[:2] == (1, 1)
    assert one[2] == {"camera_front_wide_120fov": (0, 0)}

    four = choose_vehicle_cells(
        [
            "camera_front_wide_120fov",
            "camera_cross_right_120fov",
            "camera_rear_tele_30fov",
            "camera_cross_left_120fov",
        ]
    )
    assert four[:2] == (2, 3)
    assert four[2]["camera_cross_left_120fov"] == (0, 0)
    assert four[2]["camera_front_wide_120fov"] == (0, 1)
    assert four[2]["camera_cross_right_120fov"] == (0, 2)
    assert four[2]["camera_rear_tele_30fov"] == (1, 1)

    eight = choose_vehicle_cells(
        [
            "camera_front_wide_120fov",
            "camera_cross_right_120fov",
            "camera_rear_right_70fov",
            "camera_rear_tele_30fov",
            "camera_rear_left_70fov",
            "camera_cross_left_120fov",
            "camera_front_tele_30fov",
            "camera_front_fisheye_200fov",
        ]
    )
    assert eight[:2] == (3, 3)
    assert eight[2]["camera_front_fisheye_200fov"] == (0, 0)
    assert eight[2]["camera_front_wide_120fov"] == (0, 1)
    assert eight[2]["camera_rear_tele_30fov"] == (2, 1)

    ten = [
        "camera_left_fisheye_200fov",
        "camera_front_fisheye_200fov",
        "camera_front_wide_120fov",
        "camera_right_fisheye_200fov",
        "camera_cross_left_120fov",
        "camera_front_tele_30fov",
        "camera_cross_right_120fov",
        "camera_rear_left_70fov",
        "camera_rear_right_70fov",
        "camera_rear_tele_30fov",
    ]
    ten_layout = choose_vehicle_cells(ten)
    assert ten_layout[:2] == (3, 4)
    assert len(set(ten_layout[2].values())) == 10

    for rows, cols, cells in (one, four, eight, ten_layout):
        occupied = set(cells.values())
        for row in range(rows):
            assert any(r == row for r, _ in occupied)
        for col in range(cols):
            assert any(c == col for _, c in occupied)
        assert (rows, cols) != (4, 4)


def test_unknown_cameras_pack_near_4x3() -> None:
    rows, cols, cells = choose_vehicle_cells(["cam_a", "cam_b", "cam_c"])
    assert (rows, cols) == (2, 2)
    assert cells == {"cam_a": (0, 0), "cam_b": (0, 1), "cam_c": (1, 0)}


def test_gif_target_width_keeps_full_size_when_under_budget() -> None:
    assert gif_target_width(1280, MAX_GIF_BYTES - 1, MAX_GIF_BYTES) == 1280


def test_gif_target_width_scales_area_when_over_budget() -> None:
    width = gif_target_width(1280, 40 * 1024 * 1024, MAX_GIF_BYTES)
    assert 160 <= width < 1280
    assert width % 2 == 0


def test_tile_size_matches_first_view_aspect() -> None:
    assert tile_size(320, 1920, 1080) == (320, 180)
    assert tile_size(320, 1000, 1000) == (320, 320)
    fit = tile_filter(320, 180)
    assert "force_original_aspect_ratio=decrease" in fit
    assert "pad=320:180" in fit


def _ffprobe_json(**stream: object) -> str:
    return json.dumps({"programs": [], "streams": [stream] if stream else []})


def test_parse_ffprobe_size_reads_the_first_video_stream() -> None:
    assert _parse_ffprobe_size(_ffprobe_json(width=1920, height=1080)) == (1920, 1080)


@pytest.mark.parametrize("rotation", [90, -90, 270, -270])
def test_parse_ffprobe_size_turns_a_quarter_rotated_stream_upright(rotation: int) -> None:
    # FFmpeg 5+ reports the display matrix as side data; ffprobe prints it for phone clips.
    stream = {"width": 1920, "height": 1080, "side_data_list": [{"rotation": rotation}]}
    assert _parse_ffprobe_size(_ffprobe_json(**stream)) == (1080, 1920)


def test_parse_ffprobe_size_reads_the_legacy_rotate_tag() -> None:
    # FFmpeg 4 reports the same rotation as a stream tag.
    assert _parse_ffprobe_size(_ffprobe_json(width=1920, height=1080, tags={"rotate": "90"})) == (1080, 1920)
    assert _parse_ffprobe_size(_ffprobe_json(width=1920, height=1080, tags={"rotate": "180"})) == (1920, 1080)


def test_parse_ffprobe_size_returns_none_so_video_size_can_fall_back() -> None:
    # ffprobe exits 0 with no stream on a file with no video stream; the caller then uses ffmpeg,
    # whose error names the file.
    assert _parse_ffprobe_size("") is None
    assert _parse_ffprobe_size(_ffprobe_json()) is None
    assert _parse_ffprobe_size(_ffprobe_json(width="N/A", height="N/A")) is None
    assert _parse_ffprobe_size("not json") is None


_FFMPEG_BANNER = """\
Input #0, mov,mp4,m4a,3gp,3g2,mj2, from '/runs/1280x720/vision_view0_camera_front_wide_120fov.mp4':
  Metadata:
    major_brand     : isom
  Duration: 00:00:01.00, start: 0.000000, bitrate: 21 kb/s
  Stream #0:0[0x1](und): Video: h264 (High) (avc1 / 0x31637661), yuv420p(progressive), 64x32 [SAR 1:1 DAR 2:1], 10 fps
    Metadata:
      handler_name    : VideoHandler
    Side data:
      Display Matrix: rotation of 90.00 degrees
  Stream #0:1[0x2](und): Audio: aac (LC) (mp4a / 0x6134706D), 48000 Hz, stereo, fltp, 2 kb/s
At least one output file must be specified
"""


def test_parse_ffmpeg_size_reads_the_video_stream_not_the_path() -> None:
    # The fallback used to take the first NNNxNNN anywhere in the banner, here the run directory.
    assert _parse_ffmpeg_size(_FFMPEG_BANNER) == (32, 64)
    assert _parse_ffmpeg_size(_FFMPEG_BANNER.replace("rotation of 90.00", "rotation of 180.00")) == (64, 32)


def test_parse_ffmpeg_size_reads_the_ffmpeg4_rotation() -> None:
    banner = """\
  Stream #0:0(und): Video: h264 (avc1 / 0x31637661), yuv420p(tv, bt709), 1920x1080, 30 fps (default)
    Metadata:
      rotate          : 90
      handler_name    : VideoHandler
    Side data:
      displaymatrix: rotation of -90.00 degrees
"""
    assert _parse_ffmpeg_size(banner) == (1080, 1920)


def test_parse_ffmpeg_size_ignores_other_streams_and_files_without_video() -> None:
    banner = """\
  Stream #0:0: Video: h264, yuv420p, 640x480, 30 fps
  Stream #0:1: Video: h264, yuv420p, 320x240, 30 fps
    Side data:
      Display Matrix: rotation of 90.00 degrees
"""
    assert _parse_ffmpeg_size(banner) == (640, 480)
    assert _parse_ffmpeg_size("  Stream #0:0: Audio: aac, 48000 Hz\n") is None
    assert _parse_ffmpeg_size("") is None


def _rotated_clip(path, rotation: int) -> None:
    """64x32 coded clip shown at ``rotation`` degrees, as a phone records a portrait video."""
    ffmpeg = multiview_collage._ffmpeg()
    raw = path.with_name("raw.mp4")
    encode = ["-f", "lavfi", "-i", "testsrc=size=64x32:rate=10", "-t", "0.5", "-pix_fmt", "yuv420p", str(raw)]
    subprocess.run([ffmpeg, "-v", "error", "-y", *encode], check=True)
    tag = [ffmpeg, "-v", "error", "-y", "-display_rotation", str(rotation), "-i", str(raw), "-c", "copy", str(path)]
    if subprocess.run(tag, capture_output=True).returncode != 0:
        pytest.skip("this ffmpeg has no -display_rotation (FFmpeg 6.1+)")
    raw.unlink()


@pytest.fixture(params=["ffprobe", "ffmpeg"])
def probe(request, monkeypatch) -> str:
    """Probe with ffprobe, or with the ffmpeg fallback as when only imageio-ffmpeg is installed."""
    try:
        multiview_collage._ffmpeg()
    except RuntimeError:
        pytest.skip("requires ffmpeg")
    if request.param == "ffprobe" and shutil.which("ffprobe") is None:
        pytest.skip("requires ffprobe")
    if request.param == "ffmpeg":
        which = shutil.which
        monkeypatch.setattr(multiview_collage.shutil, "which", lambda name: None if name == "ffprobe" else which(name))
    return request.param


def test_video_size_is_the_upright_size_ffmpeg_decodes(tmp_path, probe: str) -> None:
    clip = tmp_path / "640x480" / "vision_view0_camera_front_wide_120fov.mp4"
    clip.parent.mkdir()
    _rotated_clip(clip, 90)
    assert multiview_collage._video_size(clip) == (32, 64)


def test_collage_tiles_follow_a_rotated_first_view(tmp_path, probe: str) -> None:
    # A portrait first view sets a portrait tile, instead of being shrunk into a landscape one.
    _rotated_clip(tmp_path / "vision_view0_camera_front_wide_120fov.mp4", 90)
    (out,) = make_collage(tmp_path, tile_width=64, labels=False)
    assert multiview_collage._video_size(out) == (64, 128)


def test_find_sample_dirs(tmp_path) -> None:
    sample = tmp_path / "clip" / "0"
    sample.mkdir(parents=True)
    (sample / "vision_view00_camera_front.mp4").write_bytes(b"x")
    (sample / "vision_view01_camera_left.mp4").write_bytes(b"x")
    (sample / "control_view00_camera_front.mp4").write_bytes(b"x")
    (sample / "vision_view00_camera_front_preview.mp4").write_bytes(b"x")
    assert find_sample_dirs(tmp_path) == [sample]
    assert [idx for idx, _, _ in collect_views(sample)] == [0, 1]
    assert [idx for idx, _, _ in collect_views(sample, "control")] == [0]

    other = tmp_path / "clip_b" / "0"
    other.mkdir(parents=True)
    (other / "vision_view00_camera_front.mp4").write_bytes(b"x")
    assert find_sample_dirs(tmp_path) == [sample, other]
