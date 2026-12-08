# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Decode and save of the joint camera + LiDAR causal route (RF-032-4 T4d J2/J3, plan section 12).

Moved from main T ``packages/cosmos3/cosmos3/transfer.py``: ``_decode_joint_outputs`` (:3154-3230), ``joint_lidar_sweep_ids``
(:453-467), ``save_lidar_transfer_outputs`` (:2777-2855), ``save_cam_lidar_surround_preview`` (:2876-2910) and the five fields of
``TransferGenerationOutput`` (:118-140) the LiDAR saver reads; the LiDAR arm of ``save_causal_multiview_outputs``
(``scripts/inference_simulation.py:708-740``: sweep IDs from the camera clock, ``lidar.pt``, ``lidar_file`` / ``lidar_range_projection``
in the manifest) and ``generate_joint_chunk``'s result assembly (:659-687) become :func:`run`. Hosted units reused: the preview
helpers (``lidar_preview.py``), ``lidar_outputs.save_lidar_range_view``, ``media.save_img_or_video``, the visualization renderers
(``evaluation/visualization/lidar_{range,bev}_view``), ``processors/multiview`` (``MultiviewDecode``, ``iter_multiview_video_by_view``),
``replica_partition`` (``WorkUnit``, ``run_units_locally``) and the camera save of ``ar_multiview_outputs``.

Declared adaptations (task record RF-032-4, T4d section):
- L1 ``model.decode`` / ``model.decode_lidar`` / ``model.replica_partitioner`` are the ``decode_rgb`` / ``decode_lidar`` callables and the
  ``partitioner`` the caller passes (the inferencer's, as ``ar_outputs.run``); the causal caller's ``decode_rgb`` is the ``[0, 1]`` camera
  decode (``ar_multiview_outputs._decode_rgb``), as the original's ``lambda latent: _decode_rgb(model, latent)``.
- L2 ``_lidar_range_projection(model)`` is the loaded LiDAR tokenizer's ``range_projection`` (``loading/lidar.py`` /
  ``LidarTokenizerV1Interface``), passed by the caller; ``lidar_fps`` is the model config's (``lidar_fps or 10.0``).
- L3 the saver's input is :class:`LidarGenerationOutput` (the five ``TransferGenerationOutput`` fields it reads); the renderers come from
  the shipping home ``inference/postprocessing/lidar_render.py`` (D-T4d-5a) instead of the original's lazy ``callbacks`` imports.
- L4 the manifest keys travel through ``content`` (``lidar_file``, ``lidar_range_projection``), the camera files through
  ``ar_multiview_outputs.save_causal_multiview_outputs``; the per-rank save transaction is the single-writer gate (O2); a
  ``save_latents`` sample (:681-684, :743-750) writes ``latents.pt`` -- one ``{"vision_latent", "lidar_latent"}`` entry, the sampler's targets.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import torch

from cosmos_framework.data.generator.conditioning.replica_partition import WorkUnit, run_units_locally
from cosmos_framework.data.generator.processors.multiview import (
    MultiviewDecode,
    iter_multiview_video_by_view,
)
from cosmos_framework.data.tokenizer.lidar.range_projection import LidarRangeProjectionConfig
from cosmos_framework.inference.postprocessing.ar_multiview_outputs import (
    _decode_rgb,
    rolling_prompt_receipt,
    save_causal_multiview_outputs,
    save_latents_file,
)
from cosmos_framework.inference.postprocessing.lidar_outputs import save_lidar_range_view
from cosmos_framework.inference.postprocessing.lidar_preview import (
    _as_cthw,
    _camera_aspect,
    _camera_clip_to_unit,
    _lidar_clip_to_video,
    _stack_cam_lidar_surround,
    _stack_lidar_preview_panels,
    _stretch_temporal,
)
from cosmos_framework.inference.postprocessing.lidar_render import (
    render_lidar_angled_bev_video,
    render_lidar_intensity_video,
    render_lidar_range_video,
)
from cosmos_framework.inference.postprocessing.media import _to_writer_uint8, save_img_or_video
from cosmos_framework.runtime.logging import log


@dataclass
class LidarGenerationOutput:
    """The ``TransferGenerationOutput`` fields the LiDAR saver reads (transfer.py:118-140): metric range / intensity / validity channels
    for the generated clip, the LiDAR controls at model width, the sweep rate, the model grid size and the source sweep IDs."""

    output_video: torch.Tensor  # [1,3,T,H,W_out]
    control_videos: dict[str, torch.Tensor]  # Each value: [1,C,T,H,W]
    fps: float
    original_hw: tuple[int, int]
    lidar_frame_ids: torch.Tensor | None = None  # [T]


def joint_lidar_sweep_ids(num_sweeps: int, *, camera_fps: float, lidar_fps: float) -> torch.Tensor:
    """Camera-clock source ID of every sweep, ``[T]``.

    A 10 Hz sweep against a 30 fps camera is an exact stride, so the IDs follow from
    the two rates and a control that carries no IDs of its own can still be placed on
    the camera clock. Radar has no such closed form -- its 20 Hz cycle advances the
    camera ID by 1 or 2 alternately -- which is why only LiDAR may synthesize these.
    """
    if num_sweeps < 1:
        raise ValueError(f"num_sweeps must be positive, got {num_sweeps}")
    if camera_fps <= 0 or lidar_fps <= 0:
        raise ValueError(f"camera_fps and lidar_fps must be positive, got {camera_fps}, {lidar_fps}")
    stride = camera_fps / lidar_fps
    return torch.tensor([round(index * stride) for index in range(num_sweeps)], dtype=torch.int64)


def _decode_joint_outputs(
    decode_rgb: Callable[[torch.Tensor], torch.Tensor],
    decode_lidar: Callable[[torch.Tensor], torch.Tensor],
    vision_latent: torch.Tensor,  # [B,C,V*T_latent,H,W]
    lidar_latent: torch.Tensor,  # [B,C,T_lidar,H,W]
    *,
    sample_n_views: int,
    output_camera_frames: int,
    partitioner: Any = None,
    broadcast_outputs: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor | None, dict[int, torch.Tensor]]:
    """Decode every camera view and the LiDAR clip once across the replica, onto its output rank.

    Each view is decoded exactly as before, ``decode_rgb(view)`` trimmed to the output frame count, and
    assembled camera-major on the CPU; the LiDAR clip is ``decode_lidar``. Views and LiDAR are assigned
    round-robin in that order. Only the output rank receives the complete clips for the preview and LiDAR saving.

    Returns:
        ``output_video [B,C,V*F,H,W]`` and ``output_lidar [B,C,T_lidar,H,W]`` on CPU on the output
        rank (``None`` on the other ranks), and inside a replica this rank's own decoded cameras,
        left on the device: view v at key v. Outside one that is empty,
        so each view is freed once it is on the host.

    The interactive causal caller can use decoded RGB from one caption-conditioned
    segment to condition the next. Every CP rank needs those pixels to prepare
    the next segment's inputs, so ``broadcast_outputs=True`` delivers complete
    decoded outputs to every rank rather than only rank zero.
    Broadcast mode does not retain an additional device copy for distributed saving.
    """
    if vision_latent.ndim != 5:
        raise ValueError(f"Joint camera latents must have shape [B,C,V*T,H,W], got {tuple(vision_latent.shape)}.")

    def decode_view(view_latent: torch.Tensor) -> torch.Tensor:  # [B,C,T_latent,H,W] -> [B,C,F,H,W]
        return decode_rgb(view_latent)[:, :, :output_camera_frames]  # [B,C,F,H,W]  (L1)

    camera = MultiviewDecode(decode_view, vision_latent, sample_n_views, output_camera_frames, assemble_on_cpu=True)

    local_decoded: dict[int, torch.Tensor] = {}

    def decode_camera(index: int, unit: WorkUnit) -> torch.Tensor:  # returns [B,C,F,H,W]
        """Keep this rank's own camera decode for distributed camera saving."""
        decoded = unit.run()  # [B,C,F,H,W]
        if partitioner is not None and not broadcast_outputs:
            local_decoded[index] = decoded  # [B,C,F,H,W]
        return decoded

    units = [WorkUnit(run=partial(decode_camera, index, unit)) for index, unit in enumerate(camera.units)]
    units.append(WorkUnit(run=lambda: decode_lidar(lidar_latent)))  # [B,C,T_lidar,H,W]

    output_lidar: torch.Tensor | None = None

    def collect(index: int, decoded: torch.Tensor) -> None:
        nonlocal output_lidar
        if index == sample_n_views:
            output_lidar = decoded.cpu()  # [B,C,T_lidar,H,W]
        else:
            camera.collect(index, decoded)

    if partitioner is None:
        run_units_locally(units, collect)
    else:
        partitioner.run(units, collect_on=None if broadcast_outputs else 0, on_collected=collect, label="joint decode")
    return camera.result(), output_lidar, local_decoded


def save_lidar_transfer_outputs(
    transfer_output: LidarGenerationOutput,
    output_dir: Path,
    *,
    fps: float,
    video_save_quality: int,
    range_projection: LidarRangeProjectionConfig,
) -> list[Path]:
    """Save generated LiDAR as Safetensors plus range, intensity, BEV, and stacked videos.

    The Safetensors file and the BEV render are both filtered by
    ``DEFAULT_RANGE_SMOOTHING``, so a metric computed off the file scores the same
    geometry the preview shows. The range and intensity videos stay raw, which is
    where the unfiltered generation can still be read.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    files: list[Path] = []
    raw_file = save_lidar_range_view(
        transfer_output.output_video,
        output_dir / "lidar.safetensors",
        range_projection=range_projection,
        frame_ids=transfer_output.lidar_frame_ids,
    )
    files.append(raw_file)

    range_video = _lidar_clip_to_video(transfer_output.output_video, render_lidar_range_video)
    intensity_video = _lidar_clip_to_video(transfer_output.output_video, render_lidar_intensity_video)
    bev_video = _lidar_clip_to_video(transfer_output.output_video, render_lidar_angled_bev_video)
    control_videos = {
        hint_key: _lidar_clip_to_video(control_video, render_lidar_range_video)
        for hint_key, control_video in transfer_output.control_videos.items()
    }

    panel_saves = [
        (output_dir / "lidar_range.mp4", range_video),
        (output_dir / "lidar_intensity.mp4", intensity_video),
        (output_dir / "lidar_bev.mp4", bev_video),
    ]
    for hint_key, control_video in control_videos.items():
        panel_saves.append((output_dir / f"control_{hint_key}.mp4", control_video))

    for path, video in panel_saves:
        save_img_or_video(video, str(path.with_suffix("")), fps=fps, quality=video_save_quality)
        files.append(path)
        if path.name.startswith("control_"):
            log.info(f"Saved LiDAR control video to '{path}'")

    stack_file = output_dir / "lidar_stack.mp4"
    save_img_or_video(
        _stack_lidar_preview_panels(
            [*control_videos.values(), range_video, intensity_video],
            bev_video,
        ),
        str(stack_file.with_suffix("")),
        fps=fps,
        quality=video_save_quality,
    )
    files.append(stack_file)
    log.info(f"Saved stacked LiDAR preview to '{stack_file}'")

    return files


# Frames of a camera + sensor preview board composed at a time. At 720p cameras on a 4K board a
# chunk's float panels and board take about 1-2 GB, where a whole 297-frame clip took 57-111 GiB.
_PREVIEW_BOARD_FRAMES_PER_CHUNK = 8


def _compose_preview_board(
    camera_videos: dict[str, torch.Tensor],  # each [3,F,H,W] or [1,3,F,H,W], in a range _camera_clip_to_unit reads
    sensor_panels: list[torch.Tensor],  # each [3,F_sensor,H_sensor,W_sensor] in [0, 1]
    stack: Callable[[dict[str, torch.Tensor], list[torch.Tensor]], torch.Tensor],
) -> torch.Tensor:  # [3,F_board,H_board,W_board] uint8
    """Lay a camera + sensor preview board out ``_PREVIEW_BOARD_FRAMES_PER_CHUNK`` frames at a time, as uint8.

    ``stack`` lays out one chunk -- unit-range camera panels and the sensor panels, all of the same
    length -- as a float ``[3,t,H_board,W_board]`` board. Only the uint8 board and one chunk of float
    panels are held, instead of a float copy of every camera clip and of the whole board. Each chunk
    takes the whole clip's conversion branch and temporal stretch and is quantized as
    ``save_img_or_video`` quantizes a float board, so the frames are the ones the whole-clip board
    would give. The result is a view of a ``[F_board,H_board,W_board,3]`` array, the writer's layout,
    so saving it copies nothing.
    """
    cameras = {key: _as_cthw(view) for key, view in camera_videos.items()}  # each [3,F,H,W]
    # _camera_clip_to_unit picks its branch from the whole clip's (max, min); every chunk must take that branch.
    value_ranges = {key: (float(view.max()), float(view.min())) for key, view in cameras.items()}
    panels = [*cameras.values(), *sensor_panels]
    num_frames = max(panel.shape[1] for panel in panels)
    # Stretching each panel's frame indices gives the source frame of every board frame,
    # the same nearest-neighbour choice _stretch_temporal makes on the whole clip.
    sources = [
        _stretch_temporal(torch.arange(panel.shape[1]).view(1, -1, 1, 1), num_frames).flatten()  # [F_board]
        for panel in panels
    ]
    camera_sources = dict(zip(cameras, sources[: len(cameras)], strict=True))
    sensor_sources = sources[len(cameras) :]
    board: torch.Tensor | None = None  # [F_board,H_board,W_board,3] uint8
    for start in range(0, num_frames, _PREVIEW_BOARD_FRAMES_PER_CHUNK):
        frames = slice(start, start + _PREVIEW_BOARD_FRAMES_PER_CHUNK)
        camera_chunks = {
            key: _camera_clip_to_unit(view[:, camera_sources[key][frames]], value_range=value_ranges[key])
            for key, view in cameras.items()
        }  # each [3,t,H,W]
        sensor_chunks = [
            panel[:, source[frames]] for panel, source in zip(sensor_panels, sensor_sources, strict=True)
        ]  # each [3,t,H_sensor,W_sensor]
        chunk = stack(camera_chunks, sensor_chunks)  # [3,t,H_board,W_board]
        pixels = torch.from_numpy(_to_writer_uint8(chunk, "c t h w -> t h w c"))  # [t,H_board,W_board,3]
        if board is None:
            board = torch.empty((num_frames, *pixels.shape[1:]), dtype=torch.uint8)  # [F_board,H_board,W_board,3]
        board[frames] = pixels
    assert board is not None  # num_frames >= 1, so the loop ran
    return board.permute(3, 0, 1, 2)  # [3,F_board,H_board,W_board]


def save_cam_lidar_surround_preview(
    camera_videos: dict[str, torch.Tensor],  # each [3,F,H,W]
    lidar_video: torch.Tensor,  # [1,3,F_lidar,Hl,Wl]
    output_dir: Path,
    *,
    fps: float,
    video_save_quality: int,
) -> Path:
    """Save the shared surround preview without concatenating all camera clips in memory.

    The board is composed a chunk of frames at a time (``_compose_preview_board``).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    cameras = {key: _as_cthw(view) for key, view in camera_videos.items()}  # each [3,F,H,W]
    lidar_bev = _lidar_clip_to_video(
        lidar_video,
        # The LiDAR cell span is square in cells, so the region it fills has
        # the camera's aspect. Render straight to that and the surround
        # board pastes it without letterboxing the middle of the preview.
        lambda clip: render_lidar_angled_bev_video(clip, aspect_ratio=_camera_aspect(cameras)),
    )  # [3,F_lidar,H_bev,W_bev]
    board = _compose_preview_board(
        cameras, [lidar_bev], lambda panels, sensors: _stack_cam_lidar_surround(panels, *sensors)
    )  # [3,F,H_preview,W_preview] uint8
    stack_file = output_dir / "cam_lidar_stack.mp4"
    save_img_or_video(
        board,
        str(stack_file.with_suffix("")),
        fps=fps,
        quality=video_save_quality,
    )
    log.info(f"Saved joint cam+lidar surround preview to '{stack_file}'")
    return stack_file


def run(
    request: Any,
    *,
    vision_latent: torch.Tensor,  # [1,Cv,V*Tv,Hv,Wv], the joint sampler's camera target
    lidar_latent: torch.Tensor,  # [1,Cl,Tl,Hl,Wl], the joint sampler's LiDAR target
    lidar_control: torch.Tensor,  # [Cl,F_lidar,Hl,Wl], the request's LiDAR control before sampling rewrote the batch
    decode: Callable[[torch.Tensor], torch.Tensor],
    decode_lidar: Callable[[torch.Tensor], torch.Tensor],
    range_projection: LidarRangeProjectionConfig,
    lidar_fps: float,
    writer: bool,
    caption_chunks: Sequence[Mapping[str, Any]],
    rolling_prompt_schedule: Any | None = None,
    output_range: str = "[-1,1]",
    content: dict[str, Any] | None = None,
    run_text_guardrail: Callable[[str, str], None] | None = None,
    partitioner: Any = None,
) -> list[Path]:
    """Decode both sensors on every rank (``broadcast_outputs=True``, the causal caller's contract) and save the joint sample on the
    writing rank: the camera clips and receipts (``ar_multiview_outputs.save_causal_multiview_outputs``), then the LiDAR arm of
    ``save_causal_multiview_outputs`` (:708-740): ``lidar.safetensors`` + previews + ``control_lidar.mp4`` + ``lidar_stack.mp4``
    (``save_lidar_transfer_outputs``), ``cam_lidar_stack.mp4``, ``lidar.pt`` (the decoded clip), ``latents.pt`` (both sampler targets,
    ``save_latents`` only), ``lidar_file`` and ``lidar_range_projection`` in ``content``."""
    sample = request.sample
    num_views = len(sample.multiview.views)
    output_frames = int(request.total_frames)
    video, decoded_lidar, _ = _decode_joint_outputs(
        lambda latent: _decode_rgb(decode, latent, output_range=output_range),
        decode_lidar,
        vision_latent,
        lidar_latent,
        sample_n_views=num_views,
        output_camera_frames=output_frames,
        partitioner=partitioner,
        broadcast_outputs=True,
    )  # [1,3,V*F,H,W], [1,Cl,F_lidar,Hl,Wl]
    assert video is not None and decoded_lidar is not None
    if not writer:
        return []
    videos = list(
        iter_multiview_video_by_view(video[0], sample_n_views=num_views, num_video_frames_per_view=output_frames)
    )  # list[[3,F,H,W]]
    rolling_prompt = (
        rolling_prompt_receipt(
            rolling_prompt_schedule, num_frames=output_frames, fps=sample.fps, caption_chunks=caption_chunks
        )
        if rolling_prompt_schedule is not None
        else None
    )
    outputs = save_causal_multiview_outputs(
        sample,
        videos=videos,
        caption_chunks=caption_chunks,
        rolling_prompt=rolling_prompt,
        run_text_guardrail=run_text_guardrail,
    )
    files = list(outputs.outputs[0].files)
    manifest = dict(outputs.outputs[0].content)
    output_dir: Path = sample.output_dir
    cameras = list(sample.multiview.camera_keys)
    # Joint preparation validates a zero-origin camera clock, including
    # any source sweep IDs. Preserve that clock in the benchmark artifact.
    frame_ids = joint_lidar_sweep_ids(
        decoded_lidar.shape[2], camera_fps=float(sample.fps), lidar_fps=float(lidar_fps)
    )  # [F_lidar]
    lidar_files = save_lidar_transfer_outputs(
        LidarGenerationOutput(
            output_video=decoded_lidar,
            control_videos={"lidar": lidar_control.unsqueeze(0)},
            fps=float(lidar_fps),
            original_hw=tuple(decoded_lidar.shape[-2:]),
            lidar_frame_ids=frame_ids,
        ),
        output_dir,
        fps=float(lidar_fps),
        video_save_quality=sample.video_save_quality,
        range_projection=range_projection,
    )
    lidar_files.append(
        save_cam_lidar_surround_preview(
            dict(zip(cameras, videos, strict=True)),
            decoded_lidar,
            output_dir,
            fps=sample.multiview.output_fps or sample.fps,
            video_save_quality=sample.video_save_quality,
        )
    )
    lidar_pt = output_dir / "lidar.pt"
    torch.save(decoded_lidar, lidar_pt)
    files.extend([*lidar_files, lidar_pt])
    if getattr(sample, "save_latents", False):  # :681-684 -- [1,Cv,V*Tv,Hv,Wv], [1,Cl,Tl,Hl,Wl]
        latents = {"vision_latent": vision_latent.detach().cpu(), "lidar_latent": lidar_latent.detach().cpu()}
        files.append(save_latents_file([latents], output_dir))
    rolling = manifest.pop("rolling_prompt", None)  # legacy publishes the LiDAR keys before rolling_prompt (:757-764)
    manifest["lidar_file"] = str(lidar_files[0])
    manifest["lidar_range_projection"] = range_projection.to_dict()
    if rolling is not None:
        manifest["rolling_prompt"] = rolling
    if content is not None:
        content.update(manifest)
    return files
