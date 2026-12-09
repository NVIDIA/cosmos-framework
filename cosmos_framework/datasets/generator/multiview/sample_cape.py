# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# -----------------------------------------------------------------------------

"""Resolve complete CaPE geometry after view and modality selection.

Physical sensor-to-rig transforms keep their published reference frame. Without
a physical rig, preserve the guarded mean of sampled camera start poses. Only
participating sensors are checked; this operation never selects or drops media.
Only the first sampled pose is consumed; future target trajectories are not
conditioning information. Translations are metres and matrices map optical
camera coordinates to a common frame, as in the camera geometry contract.
"""

from collections.abc import Mapping
from typing import Any, NamedTuple

import torch

from cosmos_framework.datasets.generator.multiview.camera_pose_actions import (
    rebase_camera_start_poses_on_mean,
)


class SampleCapePoses(NamedTuple):
    poses: torch.Tensor | None  # [V+has_lidar+R,4,4]
    reason: str


def validate_sample_poses(poses: torch.Tensor) -> None:  # poses: [N,4,4]
    """Reject corrupt supplied geometry, without imposing a scene-origin distance limit."""
    if poses.ndim != 3 or poses.shape[-2:] != (4, 4) or not bool(torch.isfinite(poses).all()):
        raise ValueError("CaPE poses must be finite [N,4,4] camera-to-common-frame matrices")
    eye = torch.eye(3, dtype=poses.dtype, device=poses.device)  # [3,3]
    rotation = poses[:, :3, :3]  # [N,3,3]
    bottom = poses.new_tensor([0, 0, 0, 1]).expand(len(poses), -1)  # [N,4]
    if not (
        torch.allclose(poses[:, 3], bottom, atol=1e-4, rtol=0)
        and torch.allclose(rotation.transpose(-1, -2) @ rotation, eye.expand_as(rotation), atol=1e-3, rtol=0)
        and torch.allclose(torch.linalg.det(rotation), poses.new_ones(len(poses)), atol=1e-3, rtol=0)
    ):
        raise ValueError("CaPE poses must contain proper SE(3) transforms")


def resolve_sample_start_poses(
    record: Mapping[str, Any] | None,
    *,
    num_views: int,
    has_lidar: bool = False,
    has_radar: bool = False,
    radar_sensor_names: list[str] | None = None,
) -> SampleCapePoses:
    """Return a complete pose set or a typed reason for whole-sample mRoPE.

    Camera rows follow the sampled view order, then LiDAR, then radar. Intrinsics
    are not needed for CaPE. Bad geometry is reported separately from missing
    geometry. Layout mismatches still raise: they indicate a broken caller.
    Per-view captions and camera actions reuse camera rows; shared text uses
    the common-frame identity.
    """
    if not record:
        return SampleCapePoses(None, "missing_camera_pose")
    if record.get("camera_pose_available") is False:
        return SampleCapePoses(None, str(record.get("pose_fallback_reason") or "incomplete_pose_set"))
    keys = record.get("camera_keys", [])
    if len(keys) != num_views or len(set(keys)) != num_views:
        raise ValueError("CaPE camera keys must match sampled view order/count")
    rig = record.get("rig_geometry")
    if rig is None:
        cameras = record.get("provenance", {}).get("cameras", [])
        rig = cameras[0].get("rig_geometry") if cameras else None
    if rig is not None and not rig.get("per_frame_camera_to_rig", False):
        transforms = rig.get("camera_to_rig", {})
        selected = [("camera", transforms.get(key)) for key in keys]
        if has_lidar:
            selected.append(("lidar", rig.get("lidar_to_rig")))
        if has_radar:
            if radar_sensor_names is None:
                selected.append(("radar", rig.get("radar_to_rig")))
            else:
                selected.extend(
                    ("radar", rig.get("radar_to_rig_by_sensor", {}).get(name)) for name in radar_sensor_names
                )
        values: list[torch.Tensor] = []
        for role, value in selected:
            if value is None:
                return SampleCapePoses(None, f"missing_{role}_pose")
            try:
                pose = torch.as_tensor(value, dtype=torch.float32).unsqueeze(0)  # [1,4,4]
                validate_sample_poses(pose)
            except (ValueError, TypeError, RuntimeError):
                return SampleCapePoses(None, f"invalid_{role}_pose")
            values.append(pose[0])  # list[[4,4]]
        if not values:
            return SampleCapePoses(None, "incomplete_pose_set")
        poses = torch.stack(values)  # [V+has_lidar+R,4,4]
    else:
        # A source may explicitly publish its sampled start poses (including the
        # joint loader's [1,V,4,4] wrapper), or the existing [V,T,4,4] geometry.
        start = record.get("camera_start_pose_se3")
        if start is not None:
            poses = torch.as_tensor(start, dtype=torch.float32)  # [V,4,4] or [1,V,4,4]
            if poses.ndim == 4 and poses.shape[0] == 1:
                poses = poses[0]  # [V,4,4]
        else:
            trajectory, valid = record.get("camera_to_world"), record.get("pose_valid")
            if trajectory is None or valid is None:
                return SampleCapePoses(None, "missing_camera_pose")
            trajectory = torch.as_tensor(trajectory, dtype=torch.float32)  # [V,T,4,4]
            valid = torch.as_tensor(valid, dtype=torch.bool)  # [V,T]
            if trajectory.ndim != 4 or trajectory.shape[:2] != valid.shape or trajectory.shape[1] < 1:
                raise ValueError("CaPE camera trajectories must match nonempty [V,T] pose_valid")
            if not bool(valid[:, 0].all()):
                return SampleCapePoses(None, "missing_camera_pose")
            poses = trajectory[:, 0]  # [V,4,4]
        if len(poses) != num_views:
            raise ValueError("CaPE poses must match sampled view count")
        try:
            validate_sample_poses(poses)
        except ValueError:
            return SampleCapePoses(None, "invalid_camera_pose")
        if not keys:
            return SampleCapePoses(None, "missing_camera_pose")
        # Moving-rig records do not expose other sensors in this camera frame.
        # Do not invent identity extrinsics for a participating LiDAR or radar.
        if has_lidar or has_radar:
            return SampleCapePoses(None, "missing_sensor_reference")
        # This runs in the dataset worker. Reuse the existing camera mean and
        # guard exactly; native robot mount poses remain owned by CAM UVA.
        rebased = rebase_camera_start_poses_on_mean(poses.cpu().numpy())  # [V,4,4] or None
        if rebased is None:
            return SampleCapePoses(None, "unstable_mean_reference")
        poses = torch.from_numpy(rebased)  # [V,4,4]
    # A lone camera and its captions retain exactly the original mRoPE. A camera
    # plus another sensor has spatial relations and must keep the physical rig.
    if num_views == 1 and not (has_lidar or has_radar):
        poses = torch.eye(4, dtype=poses.dtype, device=poses.device).unsqueeze(0)  # [1,4,4]
    return SampleCapePoses(poses, "")
