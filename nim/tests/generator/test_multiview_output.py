# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

import json
import subprocess
import sys

import numpy as np
import pytest

from cosmos3_serving.generator import multiview
from cosmos3_serving.generator.multiview import (
    MultiviewLayout,
    build_multiview_json,
    resolve_multiview_layout,
    split_camera_major_frames,
    trim_camera_major_frames,
)


def test_importing_multiview_does_not_load_the_video_encoder():
    # The HTTP process parses multiview responses with this module.
    code = (
        "import sys, cosmos3_serving.generator.multiview; "
        "loaded = {'imageio_ffmpeg'} & set(sys.modules); "
        "assert not loaded, loaded"
    )
    subprocess.run(
        [sys.executable, "-c", code],
        check=True,
    )


def test_multiview_trimming_preserves_each_camera_boundary():
    frames = np.arange(11 * 201).reshape(-1, 1, 1, 1)
    trimmed = trim_camera_major_frames(
        frames, num_views=11, generated_frames_per_view=201,
        requested_frames_per_view=200,
    )
    assert trimmed.shape == (2200, 1, 1, 1)
    for camera in range(11):
        np.testing.assert_array_equal(
            trimmed[camera * 200 : (camera + 1) * 200],
            frames[camera * 201 : camera * 201 + 200],
        )


def test_multiview_trimming_rejects_incomplete_camera_output():
    with pytest.raises(RuntimeError, match="camera metadata"):
        trim_camera_major_frames(
            np.zeros((2200, 1, 1, 1)), num_views=11,
            generated_frames_per_view=201, requested_frames_per_view=200,
        )




CAMERAS = ["camera_front_wide_120fov", "camera_cross_right_120fov"]
VIDEO_ARGS = {"multiview": {"views": [{"camera_key": c, "prompt": "p"} for c in CAMERAS]}}


def test_layout_prefers_engine_metadata_and_falls_back_to_the_request():
    metadata = {"multiview": {"cameras": CAMERAS[::-1], "frames_per_view": 5, "fps": 12.5}}
    assert resolve_multiview_layout(
        video_extra_args=VIDEO_ARGS, diffusion_metadata=metadata,
        fallback_frames_per_view=9, fallback_fps=30.0,
    ) == MultiviewLayout(CAMERAS[::-1], 5, 12.5)
    layout = resolve_multiview_layout(
        video_extra_args=VIDEO_ARGS, diffusion_metadata=None,
        fallback_frames_per_view=9, fallback_fps=30.0,
    )
    assert layout == MultiviewLayout(CAMERAS, 9, 30.0)
    assert layout.total_frames == 18


def test_split_rejects_a_frame_count_that_would_slice_short_clips():
    with pytest.raises(RuntimeError, match="camera metadata"):
        split_camera_major_frames(np.zeros((3, 1, 1, 3)), cameras=CAMERAS, frames_per_view=2)


def test_build_multiview_json_describes_one_staged_file_per_camera(monkeypatch, tmp_path):
    frames = np.arange(4 * 2 * 3 * 3, dtype=np.uint8).reshape(4, 2, 3, 3)
    names = iter(["a.mp4", "b.mp4"])
    monkeypatch.setattr(multiview, "encode_video_frames", lambda *a, **kw: b"v")

    def stage(data):
        path = tmp_path / next(names)
        path.write_bytes(data)
        return str(path)

    monkeypatch.setattr(multiview, "write_media_file", stage)
    result = build_multiview_json(
        frames, layout=MultiviewLayout(CAMERAS, 2, 10.0), diffusion_metadata=None, crf=30
    )
    output = json.loads(result.item())
    assert [v["camera_key"] for v in output["videos"]] == CAMERAS
    assert output["frames_per_view"] == 2 and output["width"] == 3 and output["height"] == 2
    assert "lidar" not in output


def _staging(monkeypatch, tmp_path, fail_on=None):
    written = []

    def stage(data):
        if fail_on is not None and len(written) == fail_on:
            raise OSError("no space left on device")
        path = tmp_path / f"{len(written)}.mp4"
        path.write_bytes(data)
        written.append(path)
        return str(path)

    monkeypatch.setattr(multiview, "encode_video_frames", lambda *a, **kw: b"v")
    monkeypatch.setattr(multiview, "write_media_file", stage)
    return written


def test_build_multiview_json_removes_written_cameras_when_staging_fails(monkeypatch, tmp_path):
    written = _staging(monkeypatch, tmp_path, fail_on=1)
    with pytest.raises(OSError):
        build_multiview_json(
            np.zeros((4, 2, 3, 3), np.uint8), layout=MultiviewLayout(CAMERAS, 2, 10.0),
            diffusion_metadata=None, crf=30,
        )
    assert len(written) == 1 and not written[0].exists()


def test_build_multiview_json_removes_written_cameras_when_lidar_descriptor_is_incomplete(
    monkeypatch, tmp_path
):
    written = _staging(monkeypatch, tmp_path)
    with pytest.raises(KeyError):
        build_multiview_json(
            np.zeros((4, 2, 3, 3), np.uint8), layout=MultiviewLayout(CAMERAS, 2, 10.0),
            diffusion_metadata={"lidar": {"path": "/tmp/lidar"}}, crf=30,
        )
    assert len(written) == 2 and not any(path.exists() for path in written)


def test_unlink_staged_files_tolerates_empty_and_missing_paths(tmp_path):
    kept = tmp_path / "kept"
    gone = tmp_path / "gone"
    kept.write_bytes(b"x")
    multiview.unlink_staged_files(["", str(tmp_path / "missing"), str(gone)])
    assert kept.exists()


def test_staged_paths_are_found_in_malformed_output_too():
    raw = {"videos": [{"path": "/a"}, "junk", {"b64_video": "x"}, {"path": ""}], "lidar": {"path": "/l"}}
    assert multiview.staged_paths_in_output(raw) == ["/a", "/l"]
    assert multiview.staged_paths_in_output(None) == []
    assert multiview.staged_lidar_path({"lidar": {"path": "/l"}}) == "/l"
    assert multiview.staged_lidar_path(None) == ""


def test_multiview_encode_uses_the_fifteen_minute_timeout_and_frame_bound(monkeypatch, tmp_path):
    seen = {}

    def encode(frames, **kwargs):
        seen.update(kwargs)
        assert len(list(frames)) == 2
        return b"mp4"

    monkeypatch.setattr(multiview, "encode_video_frames", encode)
    monkeypatch.setattr(multiview, "write_media_file", lambda data: str(tmp_path / "v.mp4"))
    frames = np.zeros((2, 2, 3, 3), np.uint8)
    build_multiview_json(
        frames, layout=MultiviewLayout(["camera_front_wide_120fov"], 2, 10.0),
        diffusion_metadata=None, crf=30,
    )
    assert seen["timeout"] == multiview.MULTIVIEW_ENCODE_TIMEOUT_SECONDS == 900
    assert (seen["width"], seen["height"], seen["fps"], seen["crf"]) == (3, 2, 10.0, 30)
    assert seen["max_encoded_bytes"] == frames.nbytes
