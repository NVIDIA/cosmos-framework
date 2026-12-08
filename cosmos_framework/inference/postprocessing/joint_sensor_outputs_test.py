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

"""The joint sensor savers (retirement row 14): the file set and manifest of each mode (``inference.py:5031-5400``), the
radar grid file (``transfer.py:4161``), the camera streams in unit range per camera (:5129) and the boards' geometry."""

from __future__ import annotations

import tarfile
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch
from botocore.exceptions import ClientError, EndpointConnectionError
from safetensors.torch import load_file

from cosmos_framework.inference.pipelines.joint_sensor_transfer import (
    JointCamLidarGenerationOutput,
    JointCamLidarRadarGenerationOutput,
    JointCamRadarGenerationOutput,
)
from cosmos_framework.inference.postprocessing import ar_multiview_joint_outputs as ar_outputs
from cosmos_framework.inference.postprocessing import joint_sensor_outputs as outputs
from cosmos_framework.inference.postprocessing import lidar_preview as preview

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

CAMERAS = ["camera_cross_left_120fov", "camera_front_wide_120fov"]
V, F, H, W = 2, 3, 8, 8


def _sample(tmp_path: Path) -> SimpleNamespace:
    return SimpleNamespace(
        multiview=SimpleNamespace(
            views=[SimpleNamespace(camera_key=key) for key in CAMERAS], camera_keys=list(CAMERAS)
        ),
        output_dir=tmp_path / "out",
        video_save_quality=5,
        vision_extension=".mp4",
        model_dump=lambda mode: {"name": "joint"},
        name="joint",
        seed=0,
        # a prepared tensor control carries no real scans; the RadarBench clip is opt-in and off by default
        radar=SimpleNamespace(control_path=str(tmp_path / "control.pt"), write_radar_bench_clip=False),
    )


def _cam_lidar(*, with_outputs: bool = True) -> JointCamLidarGenerationOutput:
    return JointCamLidarGenerationOutput(
        prompt=["Left caption", "Front caption"],
        output_video=torch.full((1, 3, V * F, H, W), 0.25) if with_outputs else None,
        output_lidar=torch.full((1, 3, 2, 4, 6), 1.5) if with_outputs else None,
        control_video=torch.full((3, V * F, H, W), 200, dtype=torch.uint8),
        control_lidar=torch.ones(1, 3, 2, 4, 6),
        fps=30.0,
        lidar_fps=10.0,
        original_hw=(H, W),
        sample_n_views=V,
        num_video_frames_per_view=F,
        lidar_frame_ids=torch.tensor([0, 3]),
    )


def _cam_radar() -> JointCamRadarGenerationOutput:
    return JointCamRadarGenerationOutput(
        prompt=["Left caption", "Front caption"],
        output_video=torch.full((1, 3, V * F, H, W), 0.25),
        output_radar=torch.rand(1, 6, 2, 4, 4),
        control_video=torch.full((3, V * F, H, W), 200, dtype=torch.uint8),
        control_radar=torch.rand(1, 6, 2, 4, 4),
        fps=30.0,
        radar_fps=20.0,
        original_hw=(H, W),
        sample_n_views=V,
        num_video_frames_per_view=F,
        radar_frame_ids=torch.tensor([0, 2]),
        doppler_ambiguity=torch.tensor([12.5, 12.5]),
    )


def _tri() -> JointCamLidarRadarGenerationOutput:
    lidar, radar = _cam_lidar(), _cam_radar()
    return JointCamLidarRadarGenerationOutput(
        prompt=["Left caption", "Front caption"],
        output_video=lidar.output_video,  # type: ignore[arg-type]
        output_lidar=lidar.output_lidar,  # type: ignore[arg-type]
        output_radar=radar.output_radar,
        control_video=lidar.control_video,  # type: ignore[arg-type]
        control_lidar=lidar.control_lidar,
        control_radar=radar.control_radar,
        fps=30.0,
        lidar_fps=10.0,
        radar_fps=20.0,
        original_hw=(H, W),
        sample_n_views=V,
        num_video_frames_per_view=F,
        lidar_frame_ids=lidar.lidar_frame_ids,
        radar_frame_ids=radar.radar_frame_ids,
        doppler_ambiguity=radar.doppler_ambiguity,
    )


@pytest.fixture
def recorded(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """The encoders replaced by recorders: the file set and manifest are the facts under test, not the codecs."""
    seen: dict[str, Any] = {"vision": [], "videos": [], "lidar": [], "surround": []}

    def save_vision(
        view: torch.Tensor, output_file: Path, *, fps: float, sample_args: Any, encoder_threads: int | None
    ) -> list[Path]:
        seen["vision"].append(
            (output_file.name, tuple(view.shape), float(view.min()), float(view.max()), fps, encoder_threads)
        )
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_bytes(b"v")
        return [output_file]

    def save_img_or_video(
        video: torch.Tensor, base: str, fps: float = 24, quality: int | None = None, **_: Any
    ) -> None:
        seen["videos"].append((Path(base).name, tuple(video.shape), fps, quality))
        Path(base + ".mp4").write_bytes(b"m")

    def save_lidar(
        transfer_output: Any, output_dir: Path, *, fps: float, video_save_quality: int, range_projection: Any
    ) -> list[Path]:
        seen["lidar"].append((tuple(transfer_output.output_video.shape), sorted(transfer_output.control_videos), fps))
        files = [output_dir / "lidar.safetensors", output_dir / "lidar_range.mp4"]
        for path in files:
            path.write_bytes(b"l")
        return files

    def surround(
        camera_videos: dict[str, torch.Tensor],
        lidar_video: torch.Tensor,
        output_dir: Path,
        *,
        fps: float,
        video_save_quality: int,
    ) -> Path:
        seen["surround"].append((sorted(camera_videos), tuple(lidar_video.shape), fps))
        path = output_dir / "cam_lidar_stack.mp4"
        path.write_bytes(b"s")
        return path

    monkeypatch.setattr(outputs, "_save_vision", save_vision)
    monkeypatch.setattr(outputs, "save_img_or_video", save_img_or_video)
    monkeypatch.setattr(outputs, "save_lidar_transfer_outputs", save_lidar)
    monkeypatch.setattr(outputs, "save_cam_lidar_surround_preview", surround)
    monkeypatch.setattr(
        outputs,
        "render_lidar_angled_bev_video",
        lambda clip, **_: torch.zeros(clip.shape[1], 3, 16, 16, dtype=torch.uint8).numpy(),
    )
    monkeypatch.setattr(
        outputs,
        "_render_radar_bev_video",
        lambda: lambda clip, doppler_ambiguity=None: torch.zeros(clip.shape[2], 3, 16, 16, dtype=torch.uint8).numpy(),
    )
    monkeypatch.setattr(
        outputs.joint_sensor_requests,
        "joint_lidar_range_projection",
        lambda pipeline: SimpleNamespace(to_dict=lambda: {"model_width": 1808}),
    )
    return seen


def test_the_camera_streams_are_saved_per_camera_in_unit_range_with_the_thread_budget(
    tmp_path: Path, recorded: dict[str, Any]
) -> None:
    sample = _sample(tmp_path)
    sample.output_dir.mkdir(parents=True)
    guarded: list[str] = []

    def guardrail(name: str, view: torch.Tensor) -> torch.Tensor:
        guarded.append(name)
        return view

    files, vision, control = outputs.save_joint_camera_streams(
        sample,  # type: ignore[arg-type]
        output_video=torch.full((1, 3, V * F, H, W), -0.5),  # [-1, 1] range -> (1 + x) / 2
        control_video=torch.full((3, V * F, H, W), 255, dtype=torch.uint8),  # uint8 -> / 255
        sample_n_views=V,
        num_video_frames_per_view=F,
        fps=30.0,
        run_video_guardrail=guardrail,
    )
    names = [entry[0] for entry in recorded["vision"]]
    assert names == [
        "vision_view00_camera_cross_left_120fov.mp4",
        "vision_view01_camera_front_wide_120fov.mp4",
        "control_view00_camera_cross_left_120fov.mp4",
        "control_view01_camera_front_wide_120fov.mp4",
    ]
    assert all(shape == (3, F, H, W) for _, shape, *_ in recorded["vision"])
    assert [(lo, hi) for _, _, lo, hi, _, _ in recorded["vision"]] == [
        (0.25, 0.25),
        (0.25, 0.25),
        (1.0, 1.0),
        (1.0, 1.0),
    ]
    assert {entry[4] for entry in recorded["vision"]} == {30} and len({entry[5] for entry in recorded["vision"]}) == 1
    assert guarded == [f"{sample.output_dir}/{key}" for key in CAMERAS]  # the generated views only, labelled by camera
    assert len(files) == 4 and list(vision) == CAMERAS and list(control) == CAMERAS
    with pytest.raises(ValueError, match="Expected 2 camera views, got 3"):
        outputs.save_joint_camera_streams(
            sample,  # type: ignore[arg-type]
            output_video=torch.zeros(1, 3, 3 * F, H, W),
            control_video=torch.zeros(3, 3 * F, H, W, dtype=torch.uint8),
            sample_n_views=3,
            num_video_frames_per_view=F,
            fps=30.0,
        )


def test_the_radar_grid_file_carries_the_grid_occupancy_ids_and_ambiguity(tmp_path: Path) -> None:
    grid = torch.rand(1, 6, 2, 4, 4)
    path = outputs.save_radar_bev_grid(
        grid,
        tmp_path / "radar.safetensors",
        frame_ids=torch.tensor([0, 2]),
        doppler_ambiguity=torch.tensor([12.5, 13.0]),
    )
    tensors = load_file(str(path))
    assert set(tensors) == {"grid", "occupancy", "frame_ids", "doppler_ambiguity"}
    assert torch.equal(tensors["grid"], grid[0]) and tuple(tensors["occupancy"].shape) == (2, 4, 4)
    assert tensors["occupancy"].dtype == torch.uint8 and tensors["frame_ids"].tolist() == [0, 2]
    assert tensors["doppler_ambiguity"].tolist() == [12.5, 13.0]
    with pytest.raises(ValueError, match="radar frame_ids has 1 entries for 2 scans"):
        outputs.save_radar_bev_grid(
            grid, tmp_path / "x.safetensors", frame_ids=torch.tensor([0]), doppler_ambiguity=None
        )
    with pytest.raises(ValueError, match="doppler_ambiguity has 1 entries for 2 scans"):
        outputs.save_radar_bev_grid(
            grid, tmp_path / "x.safetensors", frame_ids=torch.tensor([0, 2]), doppler_ambiguity=torch.tensor([1.0])
        )
    with pytest.raises(ValueError, match=r"Expected decoded radar \[1,6,T,H,W\]"):
        outputs.save_radar_bev_grid(
            grid[0], tmp_path / "x.safetensors", frame_ids=torch.tensor([0, 2]), doppler_ambiguity=None
        )


def test_each_mode_writes_legacys_file_set_and_manifest(tmp_path: Path, recorded: dict[str, Any]) -> None:
    sample = _sample(tmp_path)
    sample.output_dir.mkdir(parents=True)
    pipeline = SimpleNamespace()
    lidar = outputs.save_joint_sensor_outputs(sample, _cam_lidar(), pipeline=pipeline)  # type: ignore[arg-type]
    (lidar_output,) = lidar.outputs
    assert lidar_output.content["prompt"] == ["Left caption", "Front caption"]
    assert set(lidar_output.content) == {
        "prompt",
        "multiview_cameras",
        "vision_files_by_camera",
        "control_files_by_camera",
        "lidar_file",
        "lidar_range_projection",
    }
    assert lidar_output.content["lidar_file"].endswith("lidar.safetensors")
    assert lidar_output.content["lidar_range_projection"] == {"model_width": 1808}
    assert [path.name for path in lidar_output.files][-3:] == [
        "lidar.safetensors",
        "lidar_range.mp4",
        "cam_lidar_stack.mp4",
    ]
    assert recorded["lidar"] == [((1, 3, 2, 4, 6), ["lidar"], 10.0)] and recorded["surround"][0][0] == CAMERAS
    assert lidar.args == {"name": "joint"}

    radar = outputs.save_joint_sensor_outputs(sample, _cam_radar(), pipeline=pipeline)  # type: ignore[arg-type]
    (radar_output,) = radar.outputs
    assert set(radar_output.content) == {
        "prompt",
        "multiview_cameras",
        "vision_files_by_camera",
        "control_files_by_camera",
        "radar_file",
        "radar_fps",
        "radar_frame_ids",
    }
    assert "radar_bench_clip" not in radar_output.content  # opt-in: nothing is written or named by default
    assert radar_output.content["radar_fps"] == 20.0 and radar_output.content["radar_frame_ids"] == [0, 2]
    assert [path.name for path in radar_output.files][-4:] == [
        "radar.safetensors",
        "radar_bev.mp4",
        "control_radar.mp4",
        "cam_radar_stack.mp4",
    ]
    assert [name for name, *_ in recorded["videos"]][-3:] == ["radar_bev", "control_radar", "cam_radar_stack"]
    assert recorded["videos"][-3][2:] == (20.0, 5) and recorded["videos"][-1][2:] == (
        30.0,
        5,
    )  # sensor clock vs camera clock

    tri = outputs.save_joint_sensor_outputs(sample, _tri(), pipeline=pipeline)  # type: ignore[arg-type]
    (tri_output,) = tri.outputs
    assert set(tri_output.content) == {
        "prompt",
        "multiview_cameras",
        "vision_files_by_camera",
        "control_files_by_camera",
        "lidar_file",
        "lidar_range_projection",
        "radar_file",
        "radar_fps",
        "radar_frame_ids",
    }
    assert [path.name for path in tri_output.files][-1] == "cam_lidar_radar_stack.mp4"
    assert "cam_lidar_stack.mp4" not in [path.name for path in tri_output.files]  # one board, not the two pairwise ones


def test_the_radar_bench_clip_is_opt_in_and_registered_in_the_sample_files(
    tmp_path: Path, recorded: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    sample = _sample(tmp_path)
    sample.output_dir.mkdir(parents=True)
    sample.radar = SimpleNamespace(control_path="s3://bucket/clip/radar_bev.tar", write_radar_bench_clip=False)
    calls: list[dict[str, Any]] = []

    def write(output_radar: torch.Tensor, **kwargs: Any) -> Path:
        calls.append({"shape": tuple(output_radar.shape), **kwargs})
        return kwargs["output_dir"] / "radar_bench_clip.npz"

    monkeypatch.setattr(outputs, "write_generated_radar_clip", write)
    # default off: the archive is not re-read and nothing is written or named, even for a radar_bev archive control
    for joint_output in (_cam_radar(), _tri()):
        (output,) = outputs.save_joint_sensor_outputs(sample, joint_output, pipeline=SimpleNamespace()).outputs  # type: ignore[arg-type]
        assert "radar_bench_clip" not in output.content and "radar_bench_error" not in output.content
        assert "radar_bench_clip.npz" not in [path.name for path in output.files]
    assert calls == []

    sample.radar.write_radar_bench_clip = True
    for joint_output in (_cam_radar(), _tri()):
        (output,) = outputs.save_joint_sensor_outputs(sample, joint_output, pipeline=SimpleNamespace()).outputs  # type: ignore[arg-type]
        assert output.content["radar_bench_clip"] == str(sample.output_dir / "radar_bench_clip.npz")
        assert "radar_bench_error" not in output.content
        assert output.files[-1] == sample.output_dir / "radar_bench_clip.npz"  # registered, after every other file
        assert output.files[-2].name in {"cam_radar_stack.mp4", "cam_lidar_radar_stack.mp4"}
    assert [call["control_path"] for call in calls] == ["s3://bucket/clip/radar_bev.tar"] * 2
    assert calls[0]["camera_frame_ids"] == [0, 2] and calls[0]["clip_id"] == "joint"
    assert calls[0]["metadata"] == {"radar_fps": 20.0, "seed": 0}

    # a prepared tensor control carries no real scans: opted in, but nothing to pair
    sample.radar = SimpleNamespace(control_path=str(tmp_path / "control.pt"), write_radar_bench_clip=True)
    (output,) = outputs.save_joint_sensor_outputs(sample, _cam_radar(), pipeline=SimpleNamespace()).outputs  # type: ignore[arg-type]
    assert output.content["radar_bench_clip"] is None and "radar_bench_error" not in output.content
    assert len(calls) == 2


@pytest.mark.parametrize(
    "error",
    [
        ValueError("scan scan_000001.npz carries no ego_speed_mps"),
        tarfile.ReadError("truncated header"),
        zipfile.BadZipFile("File is not a zip file"),
        EOFError("No data left in file"),
        FileNotFoundError("radar_bev.tar"),
        KeyError("ego_speed_mps"),
        ClientError({"Error": {"Code": "NoSuchKey", "Message": "The key does not exist"}}, "GetObject"),
        EndpointConnectionError(endpoint_url="https://s3.example"),
    ],
    ids=[
        "no_ego",
        "bad_tar",
        "bad_npz",
        "empty_npz",
        "missing_archive",
        "missing_key",
        "s3_client_error",
        "s3_connection",
    ],
)
def test_a_radar_bench_clip_that_cannot_be_built_is_named_in_the_manifest_not_fatal(
    tmp_path: Path, recorded: dict[str, Any], monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    sample = _sample(tmp_path)
    sample.output_dir.mkdir(parents=True)
    sample.radar = SimpleNamespace(control_path="s3://bucket/clip/radar_bev.tar", write_radar_bench_clip=True)

    def refuse(output_radar: torch.Tensor, **kwargs: Any) -> Path:
        raise error

    monkeypatch.setattr(outputs, "write_generated_radar_clip", refuse)
    (output,) = outputs.save_joint_sensor_outputs(sample, _cam_radar(), pipeline=SimpleNamespace()).outputs  # type: ignore[arg-type]
    assert output.content["radar_bench_clip"] is None
    assert output.content["radar_bench_error"] == f"{type(error).__name__}: {error}"
    assert [path.name for path in output.files][-1] == "cam_radar_stack.mp4"  # the finished generation is kept


def test_the_radar_boards_lay_out_rows_for_few_cameras_and_the_split_surround_for_a_rig() -> None:
    cameras = {key: torch.rand(3, F, 16, 24) for key in CAMERAS}
    rows = outputs._stack_cam_radar_rows(cameras, torch.rand(3, F, 10, 10))
    cell_h, cell_w = outputs._preview_cell_hw(16, 24, rows=2, cols=2)
    assert tuple(rows.shape) == (3, F, 2 * cell_h, 2 * cell_w)  # one camera cell per column, the radar row below
    rig = {
        key: torch.rand(3, F, 16, 24)
        for key in (
            "camera_cross_left_120fov",
            "camera_front_wide_120fov",
            "camera_front_tele_30fov",
            "camera_cross_right_120fov",
            "camera_rear_left_70fov",
            "camera_rear_tele_30fov",
            "camera_rear_right_70fov",
        )
    }
    board = outputs._stack_cam_lidar_radar_surround(rig, torch.rand(3, F, 10, 10), torch.rand(3, 1, 12, 12))
    assert board.ndim == 4 and board.shape[:2] == (3, F)
    assert outputs._surround_sensor_half_aspect(rig) == pytest.approx(24 / 16 / 2.0)
    with pytest.raises(ValueError, match="cam\\+radar row preview requires at least one camera view"):
        outputs._stack_cam_radar_rows({}, torch.rand(3, F, 10, 10))
    with pytest.raises(ValueError, match=r"Each cam\+lidar\+radar surround panel must be \[3,T,H,W\]"):
        outputs._stack_cam_lidar_radar_surround(rig, torch.rand(F, 10, 10), torch.rand(3, 1, 12, 12))


def test_the_lidar_stream_wraps_as_the_lidar_transfer_output_and_refuses_missing_outputs() -> None:
    wrapped = outputs.joint_lidar_as_transfer_output(_cam_lidar())
    assert tuple(wrapped.output_video.shape) == (1, 3, 2, 4, 6) and list(wrapped.control_videos) == ["lidar"]
    assert (wrapped.fps, wrapped.original_hw) == (10.0, (4, 6)) and wrapped.lidar_frame_ids.tolist() == [0, 3]  # type: ignore[union-attr]
    with pytest.raises(ValueError, match="needs the collected outputs of the replica's output rank"):
        outputs.joint_lidar_as_transfer_output(_cam_lidar(with_outputs=False))
    with pytest.raises(ValueError, match="The joint cam\\+LiDAR stack needs the collected outputs"):
        outputs.save_joint_cam_lidar_stack(_cam_lidar(with_outputs=False), Path("/nonexistent"), video_save_quality=5)


_MADS_SEVEN_CAMERAS = [
    "camera_front_wide_120fov",
    "camera_cross_right_120fov",
    "camera_rear_right_70fov",
    "camera_rear_tele_30fov",
    "camera_rear_left_70fov",
    "camera_cross_left_120fov",
    "camera_front_tele_30fov",
]


@pytest.mark.parametrize(
    ("saver", "camera_keys"),
    [
        ("cam_lidar", _MADS_SEVEN_CAMERAS),
        ("cam_radar", _MADS_SEVEN_CAMERAS),  # the surround board
        ("cam_radar", ["camera_front_wide_120fov", "camera_front_tele_30fov"]),  # the row board
        ("cam_lidar_radar", _MADS_SEVEN_CAMERAS),
    ],
)
def test_preview_boards_composed_in_chunks_encode_the_whole_clip_board(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, saver: str, camera_keys: list[str]
) -> None:
    torch.manual_seed(0)
    num_frames = 5
    views = [torch.rand(3, num_frames, 8, 16) for _ in camera_keys]  # each [3,F,H,W] in [0, 1]
    # Only frame 0 decides these two views' conversion branch, so a chunk that picked its own branch would differ.
    views[0][:, 0] *= 255  # a view in [0, 255]
    views[1][:, 0] = views[1][:, 0] * 2 - 1  # a view in [-1, 1]
    lidar_bev = torch.rand(3, 7, 12, 12)  # [3,F_lidar,H_bev,W_bev], more frames, so the cameras are stretched
    radar_bev = torch.rand(3, 4, 10, 14)  # [3,F_radar,H_bev,W_bev]
    joint_output = SimpleNamespace(
        output_video=torch.cat(views, dim=1).unsqueeze(0),  # [1,3,V*F,H,W]
        output_lidar=torch.zeros(1, 3, 7, 4, 8),
        output_radar=torch.zeros(1, 6, 4, 4, 8),
        doppler_ambiguity=None,
        fps=10.0,
        sample_n_views=len(camera_keys),
        num_video_frames_per_view=num_frames,
    )
    written: list[torch.Tensor] = []
    for module in (outputs, ar_outputs):  # the cam+LiDAR board is saved by the AR module
        monkeypatch.setattr(module, "_lidar_clip_to_video", lambda clip, render: lidar_bev)
        monkeypatch.setattr(module, "save_img_or_video", lambda sample, path, **kwargs: written.append(sample))
    monkeypatch.setattr(outputs, "_render_radar_bev_video", lambda: None)
    monkeypatch.setattr(outputs, "_radar_clip_to_video", lambda clip, render, doppler_ambiguity=None: radar_bev)
    monkeypatch.setattr(ar_outputs, "_PREVIEW_BOARD_FRAMES_PER_CHUNK", 2)  # chunks of 2, 2 and 1 frames
    save = {
        "cam_lidar": outputs.save_joint_cam_lidar_stack,
        "cam_radar": outputs.save_joint_cam_radar_stack,
        "cam_lidar_radar": outputs.save_joint_cam_lidar_radar_stack,
    }[saver]

    save(cast(Any, joint_output), tmp_path, video_save_quality=5, camera_keys=camera_keys)

    # The whole-clip board each saver built before, quantized as save_img_or_video quantized it.
    panels = {key: preview._camera_clip_to_unit(view) for key, view in zip(camera_keys, views, strict=True)}
    if saver == "cam_lidar":
        board = preview._stack_cam_lidar_surround(panels, lidar_bev)  # [3,F,H_board,W_board]
    elif saver == "cam_radar" and len(camera_keys) <= outputs._CAM_RADAR_ROW_LAYOUT_MAX_VIEWS:
        board = outputs._stack_cam_radar_rows(panels, radar_bev)  # [3,F,H_board,W_board]
    elif saver == "cam_radar":
        board = preview._stack_cam_lidar_surround(panels, radar_bev)  # [3,F,H_board,W_board]
    else:
        board = outputs._stack_cam_lidar_radar_surround(panels, lidar_bev, radar_bev)  # [3,F,H_board,W_board]
    expected = (board.clamp(0, 1).float().numpy() * 255).astype(np.uint8).transpose(1, 2, 3, 0)  # [F,H,W,3]
    (sample,) = written  # [3,F,H_board,W_board] uint8
    frames = sample.permute(1, 2, 3, 0)  # [F,H_board,W_board,3]
    assert sample.dtype == torch.uint8 and frames.is_contiguous()
    np.testing.assert_array_equal(frames.numpy(), expected)
