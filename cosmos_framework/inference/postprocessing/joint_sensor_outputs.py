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

"""The savers and manifests of the bidirectional joint sensor routes (retirement map item 3a, row 14).

Legacy (``inference.py:5031-5400``, ``transfer.py:2869-2934`` / ``:4161-4335``): the camera streams through the multiview
save jobs (``_save_joint_camera_streams`` :5129 -- ``_camera_clip_to_unit`` per view, vision and control, one
``{artifact}_view{ii:02d}_{camera}.mp4`` each), the LiDAR file set (``save_lidar_transfer_outputs``: ``lidar.safetensors``,
``lidar_range.mp4``, ``lidar_intensity.mp4``, ``lidar_bev.mp4``, ``control_lidar.mp4``, ``lidar_stack.mp4``), the radar file
set (``save_radar_transfer_outputs``: ``radar.safetensors``, ``radar_bev.mp4``, ``control_radar.mp4``), the boards
(``cam_lidar_stack.mp4``, ``cam_radar_stack.mp4``, ``cam_lidar_radar_stack.mp4``) and the ``sample_outputs.json`` content
(``multiview_cameras``, ``vision_files_by_camera``, ``control_files_by_camera``, ``lidar_file``, ``lidar_range_projection``,
``radar_file``, ``radar_fps``, ``radar_frame_ids``). The LiDAR savers are the causal joint writer's twins
(``ar_multiview_joint_outputs``); the camera files are written by the route's per-camera saver with legacy's thread budget.

Beyond legacy, opt-in (``radar.write_radar_bench_clip``, default off): when the radar control is a radar_bev archive (which
also holds the real scans of the window), the radar modes also write ``radar_bench_clip.npz`` (``radar_bench_clips``:
generated and real scans as RadarBench point clouds), name it ``radar_bench_clip`` in the manifest and list it in the
sample's files. The generated radar artifact is ``radar.safetensors`` with its frame IDs; the paired clip re-reads the input
archive, so it is an evaluation-side product that a generation run only writes on request. It is the legacy RadarBench
format only (legacy metrics); the Strict F1 / ceiling v2 inputs come from an evaluation-side adapter in RadarBench (follow-up).

Declared difference (O2, as every multiview writer on the route): legacy sharded the camera saves across the replica's
ranks and staged them transactionally; the route's single writing rank saves every camera from the output rank's
collected views, so under a multi-rank replica the x264 thread count in the camera files follows the writer's CPU budget.
"""

from __future__ import annotations

import tarfile
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from botocore.exceptions import BotoCoreError, ClientError
from safetensors.torch import save_file

from cosmos_framework.data.generator.processors.multiview import (
    iter_multiview_video_by_view,
    safe_multiview_camera_name,
)
from cosmos_framework.data.tokenizer.radar.grid import CHANNEL_NAMES as RADAR_CHANNEL_NAMES
from cosmos_framework.data.tokenizer.radar.grid import MASK as RADAR_MASK_CHANNEL
from cosmos_framework.data.tokenizer.radar.grid import NUM_CHANNELS as RADAR_NUM_CHANNELS
from cosmos_framework.inference.pipelines.joint_sensor_transfer import (
    JointCamLidarGenerationOutput,
    JointCamLidarRadarGenerationOutput,
    JointCamRadarGenerationOutput,
    JointSensorOutput,
)
from cosmos_framework.inference.postprocessing.ar_multiview_joint_outputs import (
    LidarGenerationOutput,
    _compose_preview_board,
    save_cam_lidar_surround_preview,
    save_lidar_transfer_outputs,
)
from cosmos_framework.inference.postprocessing.lidar_preview import (
    _camera_aspect,
    _camera_clip_to_unit,
    _fit_panel_in_cell,
    _lidar_clip_to_video,
    _paste_panel,
    _preview_cell_hw,
    _stack_cam_lidar_surround,
    _stretch_temporal,
    _surround_layout,
)
from cosmos_framework.inference.postprocessing.lidar_render import render_lidar_angled_bev_video
from cosmos_framework.inference.postprocessing.media import _save_vision, save_img_or_video
from cosmos_framework.inference.postprocessing.multiview_outputs import save_thread_budget
from cosmos_framework.inference.postprocessing.radar_bench_clips import write_generated_radar_clip
from cosmos_framework.inference.postprocessing.sensor_kpi_dumps import (
    save_lidar_kpi_dump,
    save_radar_kpi_dump,
    save_surround_radar_kpi_dumps,
)
from cosmos_framework.inference.preprocessing import joint_sensor_requests
from cosmos_framework.inference.preprocessing.omni_requests import OmniSampleArgs, TransferHintKey
from cosmos_framework.inference.preprocessing.requests import SampleOutput, SampleOutputs
from cosmos_framework.model.tokenizer.lidar.validity_math import validity_mask
from cosmos_framework.runtime.logging import log

# transfer.py:2490: at or below this many cameras the surround board is mostly empty cells, so the cam+radar preview lays
# the views out in rows instead; the 7- and 11-view recipes stay on the board.
_CAM_RADAR_ROW_LAYOUT_MAX_VIEWS = 2
_MADS_SURROUND_SKIP_KEYS = frozenset({"camera_front_tele_30fov"})

VideoGuardrail = Callable[[str, torch.Tensor], torch.Tensor]


# --- the camera streams (inference.py:5129-5217) ---------------------------------------------------------------------------------


def save_joint_camera_streams(
    sample: OmniSampleArgs,
    *,
    output_video: torch.Tensor,  # [1,C,V*F,H,W] or [C,V*F,H,W]
    control_video: torch.Tensor,  # [1,C,V*F,H,W] or [C,V*F,H,W]
    sample_n_views: int,
    num_video_frames_per_view: int,
    fps: float,
    run_video_guardrail: VideoGuardrail | None = None,
    vision_value_range: tuple[float, float] | None = None,
) -> tuple[list[Path], dict[str, list[str]], dict[str, list[str]]]:
    """Present every joint mode's camera jobs to the per-camera saver: ``_camera_clip_to_unit`` picks its branch from the
    value range of everything it converts at once (all the views together, as legacy), the generated views pass the video
    guardrail per camera, the controls are saved in unit range (``control_in_unit_range=True``)."""
    assert sample.multiview is not None and sample.output_dir is not None
    if sample_n_views != len(sample.multiview.views):
        raise ValueError(f"Expected {len(sample.multiview.views)} camera views, got {sample_n_views}.")
    output_dir: Path = sample.output_dir
    prepared: list[tuple[str, str, int, torch.Tensor]] = []
    for artifact, video in (("vision", output_video), ("control", control_video)):
        # (max, min) picks the conversion; a known range (the given cameras are in [-1, 1]) is passed in, since a bright
        # given clip's own extrema (all pixels >= 128 -> min >= 0) would be read as unit range and darkened.
        value_range = (
            vision_value_range
            if artifact == "vision" and vision_value_range is not None
            else (float(video.max()), float(video.min()))
        )
        for index, pixels in enumerate(
            iter_multiview_video_by_view(
                video, sample_n_views=sample_n_views, num_video_frames_per_view=num_video_frames_per_view
            )
        ):  # pixels: [C,F,H,W]
            camera_key = sample.multiview.views[index].camera_key
            view = _camera_clip_to_unit(pixels.detach().cpu(), value_range=value_range)  # [C,F,H,W] in [0, 1]
            if artifact == "vision" and run_video_guardrail is not None:
                view = run_video_guardrail(f"{output_dir}/{camera_key}", view)
            prepared.append((artifact, camera_key, index, view.cpu()))
    _, encoder_threads = save_thread_budget(len(prepared))
    files: list[Path] = []
    by_camera: dict[str, dict[str, list[str]]] = {"vision": {}, "control": {}}
    for artifact, camera_key, index, view in prepared:
        output_file = (
            output_dir / f"{artifact}_{safe_multiview_camera_name(camera_key, index)}{sample.vision_extension}"
        )
        written = _save_vision(
            view, output_file, fps=int(round(fps)), sample_args=sample, encoder_threads=encoder_threads
        )
        by_camera[artifact][camera_key] = [str(path) for path in written]
        files.extend(written)
    return files, by_camera["vision"], by_camera["control"]


# --- LiDAR (transfer.py:2869-2897, :3578-3588) -----------------------------------------------------------------------------------


def joint_lidar_as_transfer_output(joint_output: JointCamLidarGenerationOutput) -> LidarGenerationOutput:
    """Wrap the LiDAR stream so ``save_lidar_transfer_outputs`` can write the usual artifacts."""
    if joint_output.output_lidar is None:
        raise ValueError("Saving the joint LiDAR stream needs the collected outputs of the replica's output rank.")
    return LidarGenerationOutput(
        output_video=joint_output.output_lidar,
        control_videos={TransferHintKey.LIDAR.value: joint_output.control_lidar},
        fps=joint_output.lidar_fps,
        original_hw=(joint_output.output_lidar.shape[-2], joint_output.output_lidar.shape[-1]),
        lidar_frame_ids=joint_output.lidar_frame_ids,
    )


def _camera_panels(
    output_video: torch.Tensor, *, sample_n_views: int, num_video_frames_per_view: int, camera_keys: list[str] | None
) -> dict[str, torch.Tensor]:
    # Views of the collected video: the boards read them a chunk at a time, so no contiguous copy is needed.
    camera_views = list(
        iter_multiview_video_by_view(
            output_video, sample_n_views=sample_n_views, num_video_frames_per_view=num_video_frames_per_view
        )
    )  # list[[3,F,H,W]]
    keys = camera_keys or [f"view_{index:02d}" for index in range(len(camera_views))]
    if len(keys) != len(camera_views):
        raise ValueError(f"camera_keys length {len(keys)} != number of camera views {len(camera_views)}")
    return dict(zip(keys, camera_views, strict=True))


def save_joint_cam_lidar_stack(
    joint_output: JointCamLidarGenerationOutput,
    output_dir: Path,
    *,
    video_save_quality: int,
    camera_keys: list[str] | None = None,
) -> list[Path]:
    """Write ``cam_lidar_stack.mp4``: cameras around LiDAR BEV. Runs on the output rank only."""
    if joint_output.output_video is None or joint_output.output_lidar is None:
        raise ValueError("The joint cam+LiDAR stack needs the collected outputs of the replica's output rank.")
    output_dir.mkdir(parents=True, exist_ok=True)
    camera_videos = _camera_panels(
        joint_output.output_video,
        sample_n_views=joint_output.sample_n_views,
        num_video_frames_per_view=joint_output.num_video_frames_per_view,
        camera_keys=camera_keys,
    )
    return [
        save_cam_lidar_surround_preview(
            camera_videos,
            joint_output.output_lidar,
            output_dir,
            fps=joint_output.fps,
            video_save_quality=video_save_quality,
        )
    ]


# --- radar (transfer.py:3591-3606, :4161-4335) -----------------------------------------------------------------------------------


def _radar_clip_to_video(
    clip: torch.Tensor, render: Callable[..., object], *, doppler_ambiguity: torch.Tensor | None = None
) -> torch.Tensor:
    """Colorize a radar polar clip to ``[3,T,H,W]`` in ``[0, 1]``; ``doppler_ambiguity`` turns the stored phase back into
    m/s so the colour means the same speed from one scan to the next."""
    frames = render(clip.detach().float().cpu(), doppler_ambiguity=doppler_ambiguity)
    return torch.from_numpy(frames).permute(1, 0, 2, 3).float() / 255.0  # type: ignore[arg-type]


def _render_radar_bev_video() -> Callable[..., object]:
    # function-level: the renderer lives with the radar tokenizer evaluation tools (legacy imported it the same way)
    from cosmos_framework.evaluation.tokenizer.radar.visualize import render_radar_bev_video

    return render_radar_bev_video


def save_radar_bev_grid(
    output_radar: torch.Tensor,  # [1,6,T,H,W]
    output_file: Path,
    *,
    frame_ids: torch.Tensor,  # [T]
    doppler_ambiguity: torch.Tensor | None,  # [T]
) -> Path:
    """Save the decoded polar grid, its resolved occupancy, and each scan's provenance (:4161). The full six-channel grid
    is written because the grid is what the tokenizer defines; ``doppler_ambiguity`` travels with it because the folding
    velocity is a property of the scan rather than of the grid."""
    if output_radar.ndim != 5 or output_radar.shape[0] != 1 or output_radar.shape[1] != RADAR_NUM_CHANNELS:
        raise ValueError(f"Expected decoded radar [1,{RADAR_NUM_CHANNELS},T,H,W], got {tuple(output_radar.shape)}")
    grid = output_radar[0].detach().float().cpu()  # [6,T,H,W]
    num_scans = int(grid.shape[1])
    if int(frame_ids.numel()) != num_scans:
        raise ValueError(f"radar frame_ids has {int(frame_ids.numel())} entries for {num_scans} scans")
    occupancy = validity_mask(grid[RADAR_MASK_CHANNEL : RADAR_MASK_CHANNEL + 1])  # [1,T,H,W]
    tensors = {
        "grid": grid.contiguous(),  # [6,T,H,W]
        "occupancy": occupancy[0].to(dtype=torch.uint8).contiguous(),  # [T,H,W]
        "frame_ids": frame_ids.reshape(-1).to(dtype=torch.int64).cpu().contiguous(),  # [T]
    }
    if doppler_ambiguity is not None:
        if int(doppler_ambiguity.numel()) != num_scans:
            raise ValueError(f"doppler_ambiguity has {int(doppler_ambiguity.numel())} entries for {num_scans} scans")
        tensors["doppler_ambiguity"] = doppler_ambiguity.reshape(-1).float().cpu().contiguous()  # [T]
    output_file.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(output_file), metadata={"channel_names": ",".join(RADAR_CHANNEL_NAMES)})
    log.info(f"Saved radar grid to '{output_file}'")
    return output_file


def save_radar_transfer_outputs(
    joint_output: JointCamRadarGenerationOutput, output_dir: Path, *, video_save_quality: int
) -> list[Path]:
    """Save generated radar as Safetensors plus the generated and control BEV previews (:4198)."""
    render = _render_radar_bev_video()
    output_dir.mkdir(parents=True, exist_ok=True)
    files: list[Path] = [
        save_radar_bev_grid(
            joint_output.output_radar,
            output_dir / "radar.safetensors",
            frame_ids=joint_output.radar_frame_ids,
            doppler_ambiguity=joint_output.doppler_ambiguity,
        )
    ]
    # Both panels resolve phase against the clip's own folding velocity, so generated and control read on the same
    # metric colour scale as the training previews.
    panel_saves = [
        (
            output_dir / "radar_bev.mp4",
            _radar_clip_to_video(joint_output.output_radar, render, doppler_ambiguity=joint_output.doppler_ambiguity),
        ),
        (
            output_dir / f"control_{TransferHintKey.RADAR.value}.mp4",
            _radar_clip_to_video(joint_output.control_radar, render, doppler_ambiguity=joint_output.doppler_ambiguity),
        ),
    ]
    for path, video in panel_saves:
        save_img_or_video(video, str(path.with_suffix("")), fps=joint_output.radar_fps, quality=video_save_quality)
        files.append(path)
    log.info(f"Saved radar previews to '{output_dir}'")
    return files


def _stack_cam_radar_rows(camera_videos: dict[str, torch.Tensor], radar_bev: torch.Tensor) -> torch.Tensor:
    """Cameras side by side on the top row, the radar BEV centered on the row below (:2656)."""
    panels = [*camera_videos.values(), radar_bev]
    if not camera_videos:
        raise ValueError("cam+radar row preview requires at least one camera view")
    if any(panel.ndim != 4 or panel.shape[0] != 3 for panel in panels):
        raise ValueError("Each cam+radar row panel must be [3,T,H,W]")
    num_frames = max(panel.shape[1] for panel in panels)
    camera_videos = {key: _stretch_temporal(panel, num_frames) for key, panel in camera_videos.items()}
    radar_bev = _stretch_temporal(radar_bev, num_frames)
    cols = len(camera_videos)
    first_camera = next(iter(camera_videos.values()))
    cell_h, cell_w = _preview_cell_hw(int(first_camera.shape[2]), int(first_camera.shape[3]), rows=2, cols=cols)
    canvas = first_camera.new_zeros(3, num_frames, 2 * cell_h, cols * cell_w)
    for index, panel in enumerate(camera_videos.values()):
        _paste_panel(canvas, panel, (0, index, 0, index), cell_h=cell_h, cell_w=cell_w)
    # Fitting the radar to the whole second row centers it: the fit preserves aspect and pads both sides.
    canvas[:, :, cell_h:, :] = _fit_panel_in_cell(radar_bev, height=cell_h, width=cols * cell_w)
    return canvas


def _stack_cam_lidar_radar_surround(
    camera_videos: dict[str, torch.Tensor], lidar_bev: torch.Tensor, radar_bev: torch.Tensor
) -> torch.Tensor:
    """LiDAR and radar BEVs side by side in the middle, camera views in the cells around them (:2694)."""
    camera_videos = {key: panel for key, panel in camera_videos.items() if key not in _MADS_SURROUND_SKIP_KEYS}
    panels = [*camera_videos.values(), lidar_bev, radar_bev]
    if any(panel.ndim != 4 or panel.shape[0] != 3 for panel in panels):
        raise ValueError("Each cam+lidar+radar surround panel must be [3,T,H,W]")
    num_frames = max(panel.shape[1] for panel in panels)
    camera_videos = {key: _stretch_temporal(panel, num_frames) for key, panel in camera_videos.items()}
    lidar_bev = _stretch_temporal(lidar_bev, num_frames)
    radar_bev = _stretch_temporal(radar_bev, num_frames)
    rows, cols, sensor_span, camera_cells = _surround_layout(list(camera_videos))
    first_camera = next(iter(camera_videos.values()))
    cell_h, cell_w = _preview_cell_hw(int(first_camera.shape[2]), int(first_camera.shape[3]), rows=rows, cols=cols)
    canvas = first_camera.new_zeros(3, num_frames, rows * cell_h, cols * cell_w)
    row0, col0, row1, col1 = sensor_span
    y0, y1 = row0 * cell_h, (row1 + 1) * cell_h
    x0, x1 = col0 * cell_w, (col1 + 1) * cell_w
    x_mid = x0 + (x1 - x0) // 2
    canvas[:, :, y0:y1, x0:x_mid] = _fit_panel_in_cell(lidar_bev, height=y1 - y0, width=x_mid - x0)
    canvas[:, :, y0:y1, x_mid:x1] = _fit_panel_in_cell(radar_bev, height=y1 - y0, width=x1 - x_mid)
    for key, panel in camera_videos.items():
        row, col = camera_cells[key]
        _paste_panel(canvas, panel, (row, col, row, col), cell_h=cell_h, cell_w=cell_w)
    return canvas


def _surround_sensor_half_aspect(camera_panels: dict[str, torch.Tensor]) -> float:
    """Width/height of one sensor's half of the split center region (:2735)."""
    return _camera_aspect(camera_panels) / 2.0


def save_joint_cam_radar_stack(
    joint_output: JointCamRadarGenerationOutput,
    output_dir: Path,
    *,
    video_save_quality: int,
    camera_keys: list[str] | None = None,
) -> list[Path]:
    """Write ``cam_radar_stack.mp4``: cameras beside or around the radar BEV (:4250)."""
    render = _render_radar_bev_video()
    output_dir.mkdir(parents=True, exist_ok=True)
    cameras = _camera_panels(
        joint_output.output_video,
        sample_n_views=joint_output.sample_n_views,
        num_video_frames_per_view=joint_output.num_video_frames_per_view,
        camera_keys=camera_keys,
    )  # each [3,F,H,W]
    radar_panel = _radar_clip_to_video(
        joint_output.output_radar, render, doppler_ambiguity=joint_output.doppler_ambiguity
    )  # [3,F_radar,H_bev,W_bev]
    layout = _stack_cam_radar_rows if len(cameras) <= _CAM_RADAR_ROW_LAYOUT_MAX_VIEWS else _stack_cam_lidar_surround
    board = _compose_preview_board(
        cameras, [radar_panel], lambda panels, sensors: layout(panels, *sensors)
    )  # [3,F,H_preview,W_preview] uint8
    stack_file = output_dir / "cam_radar_stack.mp4"
    save_img_or_video(board, str(stack_file.with_suffix("")), fps=joint_output.fps, quality=video_save_quality)
    log.info(f"Saved joint cam+radar preview to '{stack_file}'")
    return [stack_file]


def save_joint_cam_lidar_radar_stack(
    joint_output: JointCamLidarRadarGenerationOutput,
    output_dir: Path,
    *,
    video_save_quality: int,
    camera_keys: list[str] | None = None,
) -> list[Path]:
    """Write ``cam_lidar_radar_stack.mp4``: cameras around the LiDAR and radar BEVs (:4292)."""
    render = _render_radar_bev_video()
    output_dir.mkdir(parents=True, exist_ok=True)
    cameras = _camera_panels(
        joint_output.output_video,
        sample_n_views=joint_output.sample_n_views,
        num_video_frames_per_view=joint_output.num_video_frames_per_view,
        camera_keys=camera_keys,
    )  # each [3,F,H,W]
    lidar_bev = _lidar_clip_to_video(
        joint_output.output_lidar,
        # Render straight to the half-region's aspect so the board pastes it without letterboxing.
        lambda clip: render_lidar_angled_bev_video(clip, aspect_ratio=_surround_sensor_half_aspect(cameras)),
    )  # [3,F_lidar,H_bev,W_bev]
    radar_bev = _radar_clip_to_video(
        joint_output.output_radar, render, doppler_ambiguity=joint_output.doppler_ambiguity
    )  # [3,F_radar,H_bev,W_bev]
    board = _compose_preview_board(
        cameras, [lidar_bev, radar_bev], lambda panels, sensors: _stack_cam_lidar_radar_surround(panels, *sensors)
    )  # [3,F,H_preview,W_preview] uint8
    stack_file = output_dir / "cam_lidar_radar_stack.mp4"
    save_img_or_video(board, str(stack_file.with_suffix("")), fps=joint_output.fps, quality=video_save_quality)
    log.info(f"Saved joint cam+lidar+radar surround preview to '{stack_file}'")
    return [stack_file]


# --- the three arms' file sets and manifests (inference.py:5031-5127, :5219-5400) ----------------------------------------------


def _camera_files(
    sample: OmniSampleArgs, joint_output: Any, *, run_video_guardrail: VideoGuardrail | None
) -> tuple[list[Path], dict[str, list[str]], dict[str, list[str]]]:
    if joint_output.output_video is None or joint_output.control_video is None:
        raise ValueError("Saving the joint camera streams needs the collected outputs of the replica's output rank.")
    return save_joint_camera_streams(
        sample,
        output_video=joint_output.output_video,
        control_video=joint_output.control_video,
        sample_n_views=joint_output.sample_n_views,
        num_video_frames_per_view=joint_output.num_video_frames_per_view,
        fps=joint_output.fps,
        run_video_guardrail=run_video_guardrail,
        # RGB-to-sensor: the saved cameras are the given clips, in the decoder's [-1, 1] range.
        vision_value_range=(1.0, -1.0) if getattr(sample.multiview, "camera_given", False) else None,
    )


def save_radar_bench_clip(
    sample: OmniSampleArgs, joint_output: JointCamRadarGenerationOutput, output_dir: Path
) -> tuple[dict[str, str | None], list[Path]]:
    """The manifest entries and written files of ``radar_bench_clip.npz``; nothing unless ``radar.write_radar_bench_clip``.

    Opt-in, written for a radar_bev archive control (it holds the real scans). Runs after every other file of the sample is
    saved; a clip that cannot be built (an archive without per-scan ego speeds, an unreadable TAR or NPZ member, an object-store read error on an s3:// control) is logged
    and named in ``radar_bench_error`` rather than failing the finished generation. A written clip is returned so the
    caller registers it in ``SampleOutput.files``.
    """
    if sample.radar is None or not sample.radar.write_radar_bench_clip:
        return {}, []
    control_path = sample.radar.control_path
    if control_path is None or Path(str(control_path).rsplit("/", 1)[-1]).suffix.lower() != ".tar":
        log.info("Radar control is not a radar_bev archive: no real scans to pair, no RadarBench clip written.")
        return {"radar_bench_clip": None}, []
    try:
        path = write_generated_radar_clip(
            joint_output.output_radar,
            control_path=str(control_path),
            camera_frame_ids=joint_output.radar_frame_ids.tolist(),
            clip_id=sample.name,
            output_dir=output_dir,
            metadata={"radar_fps": joint_output.radar_fps, "seed": sample.seed},
            upright=joint_sensor_requests.front_radar_upside_down(sample.radar),
        )
    except (
        OSError,
        KeyError,
        ValueError,
        EOFError,
        tarfile.TarError,
        zipfile.BadZipFile,
        # a non-local (s3://) radar control is read through boto3: a missing key / no access / dropped connection
        ClientError,
        BotoCoreError,
    ) as error:
        log.error(f"RadarBench clip not written for {sample.name!r}: {error}")
        return {"radar_bench_clip": None, "radar_bench_error": f"{type(error).__name__}: {error}"}, []
    log.info(f"Saved RadarBench clip to '{path}'")
    return {"radar_bench_clip": str(path)}, [path]


def save_joint_sensor_outputs(
    sample: OmniSampleArgs,
    joint_output: JointSensorOutput,
    *,
    pipeline: Any,
    run_video_guardrail: VideoGuardrail | None = None,
) -> SampleOutputs:
    """The writing rank's file set and manifest of one joint sensor sample, per mode exactly as legacy's three arms."""
    assert sample.multiview is not None and sample.output_dir is not None
    output_dir: Path = sample.output_dir
    cameras = sample.multiview.camera_keys
    quality = sample.video_save_quality
    files, vision_files_by_camera, control_files_by_camera = _camera_files(
        sample, joint_output, run_video_guardrail=run_video_guardrail
    )
    content: dict[str, Any] = {
        "prompt": joint_output.prompt,
        "multiview_cameras": list(cameras),
        "vision_files_by_camera": vision_files_by_camera,
        "control_files_by_camera": control_files_by_camera,
    }
    # A request that leaves the front radar out (a corner subset) has no front scans: no radar.safetensors, previews,
    # boards or front KPI dump; its corners are saved below.
    front = not isinstance(joint_output, JointCamLidarGenerationOutput) and joint_output.output_radar is not None
    if isinstance(joint_output, JointCamLidarRadarGenerationOutput) and not front:
        range_projection = joint_sensor_requests.joint_lidar_range_projection(pipeline)
        lidar_files = save_lidar_transfer_outputs(
            joint_lidar_as_transfer_output(joint_output.as_cam_lidar()),
            output_dir,
            fps=joint_output.lidar_fps,
            video_save_quality=quality,
            range_projection=range_projection,
        )
        files.extend(lidar_files)
        files.extend(
            save_joint_cam_lidar_stack(
                joint_output.as_cam_lidar(), output_dir, video_save_quality=quality, camera_keys=cameras
            )
        )
        content.update({"lidar_file": str(lidar_files[0]), "lidar_range_projection": range_projection.to_dict()})
    elif isinstance(joint_output, JointCamRadarGenerationOutput) and not front:
        pass
    elif isinstance(joint_output, JointCamLidarRadarGenerationOutput):
        # Both sensors are re-presented as the pairwise results, so each writes exactly the artifacts its own joint mode
        # would have written; one board carries the cameras and both sensors.
        range_projection = joint_sensor_requests.joint_lidar_range_projection(pipeline)
        lidar_files = save_lidar_transfer_outputs(
            joint_lidar_as_transfer_output(joint_output.as_cam_lidar()),
            output_dir,
            fps=joint_output.lidar_fps,
            video_save_quality=quality,
            range_projection=range_projection,
        )
        radar_files = save_radar_transfer_outputs(joint_output.as_cam_radar(), output_dir, video_save_quality=quality)
        files.extend(lidar_files)
        files.extend(radar_files)
        files.extend(
            save_joint_cam_lidar_radar_stack(joint_output, output_dir, video_save_quality=quality, camera_keys=cameras)
        )
        content.update(
            {
                "lidar_file": str(lidar_files[0]),
                "lidar_range_projection": range_projection.to_dict(),
                "radar_file": str(radar_files[0]),
                "radar_fps": joint_output.radar_fps,
                "radar_frame_ids": joint_output.radar_frame_ids.tolist(),
            }
        )
    elif isinstance(joint_output, JointCamLidarGenerationOutput):
        range_projection = joint_sensor_requests.joint_lidar_range_projection(pipeline)
        lidar_files = save_lidar_transfer_outputs(
            joint_lidar_as_transfer_output(joint_output),
            output_dir,
            fps=joint_output.lidar_fps,
            video_save_quality=quality,
            range_projection=range_projection,
        )
        stack_files = save_joint_cam_lidar_stack(
            joint_output, output_dir, video_save_quality=quality, camera_keys=cameras
        )
        files.extend(lidar_files)
        files.extend(stack_files)
        content.update({"lidar_file": str(lidar_files[0]), "lidar_range_projection": range_projection.to_dict()})
    else:
        radar_files = save_radar_transfer_outputs(joint_output, output_dir, video_save_quality=quality)
        files.extend(radar_files)
        files.extend(
            save_joint_cam_radar_stack(joint_output, output_dir, video_save_quality=quality, camera_keys=cameras)
        )
        content.update(
            {
                "radar_file": str(radar_files[0]),
                "radar_fps": joint_output.radar_fps,
                "radar_frame_ids": joint_output.radar_frame_ids.tolist(),
            }
        )
    # Last, after every other file of the sample is on disk.
    if not front:
        clip_entries, clip_files = {}, []
    elif isinstance(joint_output, JointCamLidarRadarGenerationOutput):
        clip_entries, clip_files = save_radar_bench_clip(sample, joint_output.as_cam_radar(), output_dir)
    elif isinstance(joint_output, JointCamRadarGenerationOutput):
        clip_entries, clip_files = save_radar_bench_clip(sample, joint_output, output_dir)
    else:
        clip_entries, clip_files = {}, []
    content.update(clip_entries)
    files.extend(clip_files)
    # The opt-in KPI dumps (radar.write_kpi_dump / lidar.write_kpi_dump), in the training sampler's layout.
    if isinstance(joint_output, (JointCamLidarRadarGenerationOutput, JointCamRadarGenerationOutput)):
        radar_output = (
            joint_output.as_cam_radar()
            if isinstance(joint_output, JointCamLidarRadarGenerationOutput)
            else joint_output
        )
        if front:
            kpi_entries, kpi_files = save_radar_kpi_dump(sample, radar_output, pipeline=pipeline, output_dir=output_dir)
            content.update(kpi_entries)
            files.extend(kpi_files)
        # Surround radar: each corner's generated grid beside radar.safetensors, then its KPI dump.
        if radar_output.surround:
            corner_files = {
                corner.name: save_radar_bev_grid(
                    corner.output_radar,
                    output_dir / f"radar_{corner.name}.safetensors",
                    frame_ids=corner.frame_ids,
                    doppler_ambiguity=corner.true_ambiguity,
                )
                for corner in radar_output.surround
            }
            content["surround_radar_files"] = {name: str(path) for name, path in corner_files.items()}
            files.extend(corner_files.values())
            kpi_entries, kpi_files = save_surround_radar_kpi_dumps(
                sample, radar_output, pipeline=pipeline, output_dir=output_dir
            )
            content.update(kpi_entries)
            files.extend(kpi_files)
    if isinstance(joint_output, (JointCamLidarRadarGenerationOutput, JointCamLidarGenerationOutput)):
        lidar_output = (
            joint_output.as_cam_lidar()
            if isinstance(joint_output, JointCamLidarRadarGenerationOutput)
            else joint_output
        )
        kpi_entries, kpi_files = save_lidar_kpi_dump(sample, lidar_output, pipeline=pipeline, output_dir=output_dir)
        content.update(kpi_entries)
        files.extend(kpi_files)
    if getattr(sample.multiview, "camera_given", False):
        # RGB-to-sensor: the camera files are the given clips, unchanged; only the range sensors were generated.
        content["camera_given"] = True
    return SampleOutputs(args=sample.model_dump(mode="json"), outputs=[SampleOutput(content=content, files=files)])
