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

"""LiDAR on the multiview causal arm (RF-032-4 T4d J4, admission side).

Legacy's joint camera + LiDAR row runs through the causal entry's ``prepare_joint_batch`` (``inference_simulation.py:561-642``), which
reads the request's LiDAR control with ``transfer.py``'s request-side helpers (``load_lidar_transfer_control`` :431-640,
``_conform_lidar_control_width``, ``joint_lidar_num_sweeps`` / ``joint_lidar_sweep_ids`` :444-467) and checks the sweep count and the
source-id alignment before the model. This module ports those helpers over the route's rangemap readers
(``data/tokenizer/lidar/preprocessing``) and runs the checks at admission, with legacy's texts; the result rides on
``ARRequest.multiview.lidar`` for A's joint prep arm and D's joint loop (T4d J5). One declared narrowing: the range projection is read from
the published config's ``lidar_tokenizer.range_projection`` (legacy read it off the constructed tokenizer, which the route does not build).
LiDAR prefix conditioning (``lidar.condition_path`` / ``lidar_condition_path``) is read here through ``lidar_prefix`` (legacy
``_load_joint_lidar_condition`` / the prepared-tensor arm, inference_simulation.py:590-600); the tokenizer facts legacy checks for it are
checked on the loaded tokenizer in the prep arm (retirement row 2, 2026-11-09).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from cosmos_framework.data.tokenizer.lidar.preprocessing import (
    circular_pad_range_video_3ch,
    list_rangemap_sweep_ids,
    load_lidar_rangeview_directory,
    load_prepared_lidar_video_3ch,
    prepare_lidar_video_3ch,
    resize_range_video_width,
)
from cosmos_framework.data.tokenizer.lidar.range_projection import LidarRangeProjectionConfig
from cosmos_framework.inference.loading.lidar import projection_from_config
from cosmos_framework.runtime.io.tokenizer.lidar_paths import is_remote_uri

JOINT_LIDAR_REQUEST_FIELDS = frozenset({"lidar", "lidar_condition_path", "num_lidar_condition_frames"})
"""Admitted with a multiview block when the recognised student carries a LiDAR tokenizer (the joint arm); ``joint_generation`` is an AR field."""

_LIDAR_TENSOR_SUFFIXES = {".pt", ".pth"}


@dataclasses.dataclass(frozen=True)
class LidarARInputs:
    """The LiDAR side of an admitted joint camera + LiDAR sample (names shared with Sessions D and A, 2026-10-30)."""

    control_path: str
    control: torch.Tensor
    """``[3, T_lidar, H, W_model]`` float32 on the CPU: the request's control sweeps on the model's range-view canvas."""
    frame_ids: tuple[int, ...] | None
    """The tar's source frame ids (camera clock); None for tensor clips, which record none."""
    num_lidar_sweeps: int
    """``joint_lidar_num_sweeps(total_frames, camera_fps, lidar_fps)``: the sweeps generated for the per-view horizon."""
    sweep_ids: tuple[int, ...]
    """``joint_lidar_sweep_ids``: the camera-clock id of every sweep (the exact 30 fps / 10 Hz stride)."""
    lidar_fps: float
    camera_fps: float
    condition: torch.Tensor | None
    """``[3, T_prefix, H, W_model]`` measured prefix sweeps (``lidar_prefix``; one sweep on the causal path), None without a prefix."""
    prefix_sweeps: int
    range_projection: LidarRangeProjectionConfig
    control_weight: float
    """Legacy's ``1.0 if sample.wsm is None or sample.wsm.weight is None else float(sample.wsm.weight)``."""


def _read(config: Any, name: str, default: Any = None) -> Any:
    if config is None:
        return default
    value = config.get(name, default) if isinstance(config, Mapping) else getattr(config, name, default)
    return default if value is None else value


# --- transfer.py:444-467 ---------------------------------------------------------------------------------------------


def joint_lidar_num_sweeps(num_camera_frames: int, *, camera_fps: float, lidar_fps: float) -> int:
    """Map camera frames on the 30 Hz clock to 10 Hz LiDAR sweeps."""
    if num_camera_frames < 1:
        raise ValueError(f"num_camera_frames must be positive, got {num_camera_frames}")
    if camera_fps <= 0 or lidar_fps <= 0:
        raise ValueError(f"camera_fps and lidar_fps must be positive, got {camera_fps}, {lidar_fps}")
    return max(1, round(num_camera_frames * lidar_fps / camera_fps))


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


# --- transfer.py:469-640, the request-side control reader over the route's rangemap readers ------------------------------


def _as_lidar_control_uri(control_path: str | Path) -> str:
    """Keep object-store URIs as strings.

    ``Path("s3://bucket/key")`` stringifies to ``s3:/bucket/key``, which then fails
    ``is_remote_uri`` and is opened as a local file.
    """
    return control_path if isinstance(control_path, str) else str(control_path)


def _lidar_control_suffix(path_str: str) -> str:
    return Path(path_str.rsplit("/", 1)[-1]).suffix.lower()


def _coerce_lidar_clip(tensor: torch.Tensor, *, max_frames: int | None) -> torch.Tensor:
    """Accept ``[C,T,H,W]``, ``[T,C,H,W]``, or batched ``[1,...]`` metric clips."""
    if tensor.ndim == 5:
        if tensor.shape[0] != 1:
            raise ValueError(f"Expected one LiDAR clip, got shape {tuple(tensor.shape)}")
        tensor = tensor[0]
    if tensor.ndim != 4:
        raise ValueError(f"Expected LiDAR clip [C,T,H,W] or [T,C,H,W], got {tuple(tensor.shape)}")
    if tensor.shape[0] in (1, 3):
        clip = tensor
    elif tensor.shape[1] in (1, 3):
        clip = tensor.permute(1, 0, 2, 3)
    else:
        raise ValueError(f"Expected a 1- or 3-channel LiDAR clip, got {tuple(tensor.shape)}")
    if max_frames is not None:
        clip = clip[:, :max_frames]
    return clip.float().contiguous()


def load_lidar_transfer_control(
    control_path: str | Path,
    *,
    max_frames: int | None,
    range_projection: LidarRangeProjectionConfig,
    min_source_frame_id: int = 0,
    max_source_frame_id: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Load a tokenizer-ready ``[C,T,H,W]`` clip and optional source frame IDs.

    ``min_source_frame_id`` / ``max_source_frame_id``: a MADS rangemap ``.tar`` reads only its sweeps inside those source
    frames (a joint request's window); the other formats carry no source ids and accept neither.

    Accepts a prepared ``.pt`` tensor, a MADS rangemap ``.tar``, or a directory of
    sparse ``*.lidar_{row,col,range}.npz`` frames. HD-map controls have no
    intensity, so tar/directory loads give every occupied ray unit intensity.
    Object-store URIs (``s3://...``) are passed through as strings so rangemap
    helpers can fetch them remotely.
    """
    path_str = _as_lidar_control_uri(control_path)
    remote = is_remote_uri(path_str)
    if (min_source_frame_id or max_source_frame_id is not None) and _lidar_control_suffix(path_str) != ".tar":
        raise ValueError(f"LiDAR control {path_str} records no source frame ids; a window start needs a rangemap .tar")
    if not remote and Path(path_str).is_dir():
        raw = load_lidar_rangeview_directory(path_str, max_frames=max_frames)
        video = prepare_lidar_video_3ch(
            raw,
            None,
            prepend_first_frame=False,
            range_projection=range_projection,
        )
        return video, None
    suffix = _lidar_control_suffix(path_str)
    if suffix in _LIDAR_TENSOR_SUFFIXES:
        if remote:
            raise ValueError(
                f"Remote LiDAR tensor controls are unsupported ({path_str}). "
                "Download the .pt locally or use a MADS rangemap .tar URI."
            )
        tensor = torch.load(path_str, map_location="cpu", weights_only=True)
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"LiDAR control {path_str} must contain a tensor, got {type(tensor).__name__}")
        return _coerce_lidar_clip(tensor, max_frames=max_frames), None
    if suffix == ".tar":
        sweep_ids = list_rangemap_sweep_ids(path_str)
        if not sweep_ids:
            raise ValueError(f"LiDAR control {path_str} contains no rangemap sweeps")
        sweep_ids = [
            sweep_id
            for sweep_id in sweep_ids
            if sweep_id >= min_source_frame_id and (max_source_frame_id is None or sweep_id <= max_source_frame_id)
        ]
        if not sweep_ids:
            raise ValueError(f"LiDAR control {path_str} has no sweep at or after source frame {min_source_frame_id}")
        if max_frames is not None:
            sweep_ids = sweep_ids[:max_frames]
        video, selected_ids = load_prepared_lidar_video_3ch(
            path_str,
            min_source_frame_id=sweep_ids[0],
            max_source_frame_id=sweep_ids[-1],
            prepend_first_frame=False,
            range_projection=range_projection,
            with_intensity=False,
        )
        frame_ids = torch.tensor(selected_ids, dtype=torch.int64)  # [T]
        if frame_ids.shape[0] != video.shape[1]:
            raise ValueError(
                f"LiDAR control {path_str} returned {video.shape[1]} frames but {frame_ids.shape[0]} source IDs"
            )
        return video, frame_ids
    raise ValueError(
        f"Unsupported LiDAR control {path_str}. Use a .pt clip, a MADS rangemap .tar, or a rangeview directory."
    )


def conform_lidar_control_width(
    clip: torch.Tensor,  # [C,T,H,W]
    *,
    range_projection: LidarRangeProjectionConfig,
    control_path: str,
) -> torch.Tensor:
    """Accept a clip already on model width, or the prepared semantic grid for resize/pad."""
    width = clip.shape[-1]
    if width == range_projection.model_width:
        return clip
    if width == range_projection.semantic_width:
        if range_projection.model_width_transform == "resize":
            return resize_range_video_width(clip, width=range_projection.model_width)
        return circular_pad_range_video_3ch(clip, model_width=range_projection.model_width)
    raise ValueError(
        f"LiDAR control {control_path} is {width} columns wide, but this tokenizer "
        f"reads {range_projection.model_width}. Export it at {range_projection.model_width}, "
        f"or at semantic width {range_projection.semantic_width} to apply "
        f"{range_projection.model_width_transform}."
    )


def lidar_range_projection(model_config: Any) -> LidarRangeProjectionConfig:
    """The range-view contract of the checkpoint's LiDAR tokenizer, from the published config.

    Legacy reads it off the constructed tokenizer (``transfer.py _lidar_range_projection``: ``tokenizer_lidar_gen.range_projection``,
    a ``LidarRangeProjectionConfig``); the route does not construct the LiDAR tokenizer (RF-032-MV D6) and reads the same object where
    the snapshot records it, ``model.config.lidar_tokenizer.range_projection`` (declared).
    """
    tokenizer = _read(model_config, "lidar_tokenizer")
    projection = _read(tokenizer, "range_projection")
    if projection is None:
        raise TypeError(
            "LiDAR inference requires a tokenizer with an explicit LidarRangeProjectionConfig; the published config records "
            "none under lidar_tokenizer.range_projection"
        )
    if isinstance(projection, LidarRangeProjectionConfig):
        return projection
    return projection_from_config(projection)


# --- inference_simulation.py:561-600, the loader-level checks of the causal entry, at admission -----------------------------


def requests_lidar_prefix(sample: Any) -> bool:
    """A measured LiDAR prefix is requested through a condition SOURCE: ``lidar.condition_path`` (``_load_joint_lidar_condition``) or
    the top-level ``lidar_condition_path`` (consumed with ``num_lidar_condition_frames=1``). ``lidar.num_conditional_sweeps`` alone is
    not one: the transfer defaults populate it after the option checks (``inference_simulation.py:139-141``), and legacy's build rules
    already refused the inconsistent combinations (SIM:142-154)."""
    lidar = getattr(sample, "lidar", None)
    return bool(
        getattr(sample, "lidar_condition_path", None) is not None
        or (lidar is not None and getattr(lidar, "condition_path", None) is not None)
    )


LIDAR_PROJECTION_DRIFT = (
    "The LiDAR range projection the admission reads from model.config.lidar_tokenizer.range_projection differs from the one the "
    "snapshot's bundled tokenizer declares (loading/lidar.py); the published documents disagree."
)


def lidar_ar_inputs(
    sample: Any, *, settings: Any, total_frames: int, camera_fps: float, snapshot: Any | None = None
) -> LidarARInputs:
    """Read the request's LiDAR control as the causal entry's ``prepare_joint_batch`` does, checking what it checks.

    ``total_frames`` is the per-view horizon the admission settled (``MultiviewARInputs``' entries), ``camera_fps`` the sample's.
    With the ``snapshot`` at hand (the executor's), the projection and the LiDAR clock are cross-checked once against what the
    route's tokenizer loading builds from the bundled ``lidar_vae`` document (``loading/lidar.py``), so the two never drift (QA,
    2026-10-30).
    """
    lidar = getattr(sample, "lidar", None)
    if lidar is None or getattr(lidar, "control_path", None) is None:
        raise ValueError("lidar transfer requires lidar.control_path")
    projection = lidar_range_projection(settings)
    lidar_fps = float(_read(settings, "lidar_fps", 10.0) or 10.0)
    published_temporal_compression: int | None = None
    if snapshot is not None:
        from cosmos_framework.inference.loading.lidar import published_lidar_tokenizer_settings

        published = published_lidar_tokenizer_settings(snapshot)
        if published.range_projection != projection or float(published.fps) != lidar_fps:
            raise ValueError(LIDAR_PROJECTION_DRIFT)
        declared = published.constructor.get("temporal_compression_factor")
        published_temporal_compression = None if declared is None else int(declared)
    sweeps = joint_lidar_num_sweeps(total_frames, camera_fps=float(camera_fps), lidar_fps=lidar_fps)
    control_path = _as_lidar_control_uri(lidar.control_path)
    clip, frame_ids = load_lidar_transfer_control(control_path, max_frames=sweeps, range_projection=projection)
    clip = conform_lidar_control_width(clip, range_projection=projection, control_path=control_path)
    if clip.shape[1] != sweeps:
        raise ValueError(f"Joint LiDAR control needs {sweeps} sweeps, got {clip.shape[1]}.")
    expected_ids = joint_lidar_sweep_ids(sweeps, camera_fps=float(camera_fps), lidar_fps=lidar_fps)  # [T_lidar]
    if frame_ids is not None and not torch.equal(frame_ids, expected_ids):
        raise ValueError("Joint LiDAR source IDs must align with the RGB source window and sensor clocks.")
    if not torch.isfinite(clip).all():
        raise ValueError("LiDAR control must be a finite clip.")
    condition: torch.Tensor | None = None
    if requests_lidar_prefix(sample):
        # inference_simulation.py:590-600: the measured prefix (lidar.condition_path) or the prepared-tensor arm, then the one-sweep
        # check against the control's grid; the module imports this one's readers, so it is bound here.
        from cosmos_framework.inference.preprocessing import lidar_prefix

        condition = lidar_prefix.joint_lidar_condition(
            lidar,
            num_lidar_sweeps=sweeps,
            control_frame_ids=frame_ids,
            range_projection=projection,
            published_temporal_compression=published_temporal_compression,
        )  # [3,T_prefix,H,W_model] | None
        if getattr(sample, "num_lidar_condition_frames", 0):
            condition = lidar_prefix.prepared_lidar_condition(
                sample.lidar_condition_path, range_projection=projection
            )  # [3,1,H,W_model]
        if condition is not None and (condition.shape != clip[:, :1].shape or not torch.isfinite(condition).all()):
            raise ValueError("LiDAR prefix must be a finite sweep with the same channels and spatial shape as control.")
    wsm = getattr(sample, "wsm", None)
    control_weight = 1.0 if wsm is None or getattr(wsm, "weight", None) is None else float(wsm.weight)
    return LidarARInputs(
        control_path=control_path,
        control=clip,
        frame_ids=None if frame_ids is None else tuple(int(i) for i in frame_ids.tolist()),
        num_lidar_sweeps=sweeps,
        sweep_ids=tuple(int(i) for i in expected_ids.tolist()),
        lidar_fps=lidar_fps,
        camera_fps=float(camera_fps),
        condition=condition,
        prefix_sweeps=0 if condition is None else int(condition.shape[1]),
        range_projection=projection,
        control_weight=control_weight,
    )
