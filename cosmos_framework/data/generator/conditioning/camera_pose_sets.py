# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Per-sample camera start poses from the batch, for rotary CaPE (``camera_pose.method="rotary_cape"``).

Framework multiview records carry the loader's selected first-frame poses in camera_geometry. Camera-derived actions
follow sampled view order; a typed action follows its explicit mount index. A CAM UVA batch gives each sample a caption pose ``caption_pose_se3`` [4,4], one start pose per camera
view ``camera_start_pose_se3`` [V,4,4] (vision-item / camera-major view order), one per action stream
``action_stream_camera_pose_se3`` [S,4,4] (action-block order) and optionally ``lidar_start_pose_se3`` /
``radar_start_pose_se3`` [1,4,4] (the CAM UVA loader writes them). :func:`sample_camera_poses_from_batch` turns them into one
:class:`SampleCameraPoses` per sample (``GenerationDataClean.camera_pose_sets``), or ``None`` for plain mRoPE: a sample its
loader marks ``camera_pose_available=False``, a one-view sample under ``single_view_mrope`` takes identity poses. A pose set
missing an entry without that marker raises; a batch carrying none of the keys (another loader's) is ``None`` throughout.
The network turns the sets into one pose per packed token and the attention's payload
(``model/mot/attention/pose_rotary_cape.py``).

Ported from cam_uva's legacy adapter (``cam_uva/model/camera_pose.py``: ``sample_camera_poses_from_batch``).
"""

from collections.abc import Sequence
from typing import Any

import attrs
import torch

from cosmos_framework.contracts.representation import SampleCameraPoses
from cosmos_framework.data.generator.conditioning.action_stream_views import stream_views_from_batch
from cosmos_framework.data.generator.conditioning.pose_availability import (
    CAMERA_POSE_AVAILABLE_KEY,
    warn_missing_camera_pose,
)
from cosmos_framework.data.generator.conditioning.rotary_cape import selected_sensor_poses

CAPTION_POSE_KEY = "caption_pose_se3"
VIEW_POSE_KEY = "camera_start_pose_se3"
STREAM_POSE_KEY = "action_stream_camera_pose_se3"
LIDAR_POSE_KEY = "lidar_start_pose_se3"
RADAR_POSE_KEY = "radar_start_pose_se3"
CAMERA_POSE_METHODS = ("none", "rotary_cape")


@attrs.define(slots=False)
class CameraPoseConfig:
    """Whether the attention applies rotary CaPE from the batch's per-sample start poses, and the single-view rule."""

    method: str = attrs.field(default="none", validator=attrs.validators.in_(CAMERA_POSE_METHODS))
    # A one-view sample (no LiDAR / radar) takes the identity everywhere (legacy v1p8's unified multiview recipe).
    single_view_mrope: bool = False


def _per_sample(value: Any, batch_size: int, key: str) -> list[torch.Tensor | None]:
    """One fp32 ``[K,4,4]`` per sample; absence is kept until the complete pose set is checked."""
    entries = (
        [None] * batch_size
        if value is None
        else list(value.unbind(0))
        if isinstance(value, torch.Tensor)
        else list(value)
    )
    if len(entries) != batch_size:
        raise ValueError(f"{key}: {len(entries)} entries for {batch_size} samples")
    poses: list[torch.Tensor | None] = []
    for entry in entries:
        if entry is None:
            poses.append(None)
            continue
        tensor = torch.as_tensor(entry, dtype=torch.float32)  # [K,4,4] or [4,4]
        if tensor.ndim == 4 and tensor.shape[0] == 1:
            # The joint loader hands a tensor column to each sample as its [1, ...] slice: a [V,4,4] arrives as [1,V,4,4].
            tensor = tensor[0]  # [K,4,4]
        if tensor.ndim not in (2, 3) or tensor.shape[-2:] != (4, 4) or not torch.isfinite(tensor).all():
            raise ValueError(f"{key}: expected finite poses shaped [K,4,4] or [4,4], got {tuple(tensor.shape)}")
        poses.append(tensor.reshape(-1, 4, 4))  # [K,4,4]
    return poses


def batch_carries_camera_poses(data_batch: dict[str, Any]) -> bool:
    """Whether this batch takes part in pose CaPE, including an explicit absence marker."""
    return any(
        key in data_batch
        for key in ("camera_geometry", CAPTION_POSE_KEY, VIEW_POSE_KEY, STREAM_POSE_KEY, CAMERA_POSE_AVAILABLE_KEY)
    )


def _poses_from_geometry(
    record: dict[str, Any], mount: tuple[int, ...] | None, lidar_count: int, radar_count: int
) -> SampleCameraPoses | None:
    """Map the loader's selected sensor order to vision, action and control blocks."""
    if not record.get("camera_pose_available", True):
        return None
    matrices = selected_sensor_poses(record, has_lidar=bool(lidar_count), has_radar=bool(radar_count))
    if matrices is None:
        return None
    poses = torch.as_tensor(matrices, dtype=torch.float32)
    view_count = len(record["camera_keys"])
    end_lidar = view_count + int(bool(lidar_count))
    expected = end_lidar + (len(record.get("radar_sensor_names") or [0]) if radar_count else 0)
    if poses.shape != (expected, 4, 4) or not torch.isfinite(poses).all() or view_count == 0:
        raise ValueError(f"Invalid camera_geometry poses for {expected} sensors")
    views = poses[:view_count]
    streams = views
    if mount:
        if any(index < 0 or index >= view_count for index in mount):
            raise ValueError("Invalid action stream camera indices")
        streams = views.index_select(0, torch.tensor(mount, device=views.device))
    radar = None
    if radar_count:
        radar = poses[end_lidar:]
        if radar_count % len(radar):
            raise ValueError(f"{radar_count} radar items do not form equal groups for {len(radar)} sensors")
        # The packer emits each selected radar's controls followed by its target.
        radar = radar.repeat_interleave(radar_count // len(radar), dim=0)
    return SampleCameraPoses(
        torch.eye(4, device=poses.device), views, streams, poses[view_count:end_lidar] if lidar_count else None, radar
    )


def sample_camera_poses_from_batch(
    data_batch: dict[str, Any],
    batch_size: int,
    *,
    single_view_mrope: bool = False,
    lidar_counts: Sequence[int] | None = None,
    radar_counts: Sequence[int] | None = None,
) -> list[SampleCameraPoses | None]:
    """Per sample, its complete pose set, or ``None`` for plain mRoPE (identity); shared by training and sampling."""
    if not batch_carries_camera_poses(data_batch):
        return [None] * batch_size
    captions = _per_sample(data_batch.get(CAPTION_POSE_KEY), batch_size, CAPTION_POSE_KEY)
    views = _per_sample(data_batch.get(VIEW_POSE_KEY), batch_size, VIEW_POSE_KEY)
    streams = _per_sample(data_batch.get(STREAM_POSE_KEY, [None] * batch_size), batch_size, STREAM_POSE_KEY)
    lidar_poses = _per_sample(data_batch.get(LIDAR_POSE_KEY), batch_size, LIDAR_POSE_KEY)
    radar_poses = _per_sample(data_batch.get(RADAR_POSE_KEY), batch_size, RADAR_POSE_KEY)
    availability = data_batch.get(CAMERA_POSE_AVAILABLE_KEY, [True] * batch_size)
    plans = data_batch.get("sequence_plan", [None] * batch_size)
    actions = data_batch.get("action", [None] * batch_size)
    records = data_batch.get("camera_geometry", [None] * batch_size)
    mounts = stream_views_from_batch(data_batch, batch_size) or [()] * batch_size
    lidar_counts = [0] * batch_size if lidar_counts is None else lidar_counts
    radar_counts = [0] * batch_size if radar_counts is None else radar_counts
    result: list[SampleCameraPoses | None] = []
    for sample, (caption, view, stream, available, plan, action, record, mount, lc, rc) in enumerate(
        zip(
            captions,
            views,
            streams,
            availability,
            plans,
            actions,
            records,
            mounts,
            lidar_counts,
            radar_counts,
            strict=True,
        )
    ):
        has_action = (
            bool(plan.has_action)
            if plan is not None
            else (any(item is not None for item in action) if isinstance(action, list) else action is not None)
        )
        # A finalized geometry decision wins, including a rejected sample that still has raw rig metadata.
        if record is not None and ("sample_cape_poses" in record or view is None):
            selected = _poses_from_geometry(record, mount if has_action else None, lc, rc)
            if selected is None:
                available = False
            else:
                caption = selected.caption[None]
                view, stream = selected.views, selected.streams
                lidar_poses[sample], radar_poses[sample] = selected.lidar, selected.radar
        elif record is None and "camera_geometry" in data_batch and view is None and caption is None:
            available = False
        if available is not None and not available:
            warn_missing_camera_pose()
            result.append(None)
            continue
        if (
            caption is None
            or not len(caption)
            or view is None
            or not len(view)
            or (has_action and (stream is None or not len(stream)))
        ):
            raise ValueError(
                f"Sample {sample}: incomplete camera pose inputs without camera_pose_available=False; "
                "the loader must explicitly mark missing poses before collation"
            )
        if len(caption) != 1:
            raise ValueError("One caption anchor pose is required per sample")
        if single_view_mrope and len(view) == 1 and lidar_poses[sample] is None and radar_poses[sample] is None:
            caption = torch.eye(4, dtype=view.dtype, device=view.device)[None]  # [1,4,4]
            view = caption.clone()  # [1,4,4]
            if stream is not None:
                stream = caption.expand(len(stream), -1, -1).clone()  # [S,4,4]
        result.append(
            SampleCameraPoses(
                caption[0],
                view,
                view.new_empty(0, 4, 4) if stream is None or not has_action else stream,
                lidar_poses[sample],
                radar_poses[sample],
            )
        )  # [4,4], [V,4,4], [S,4,4]
    return result
