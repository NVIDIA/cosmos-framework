# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Camera-pose sidecars to fully conditioned camera-major action streams."""

from typing import Any

import numpy as np

from cosmos_framework.datasets.generator.action.utils.domain_utils import get_domain_id
from cosmos_framework.datasets.generator.multiview.camera_pose_actions import (
    build_camera_pose_action,
    camera_to_world_from_pose_table,
    read_camera_pose_table_from_bytes,
)
from cosmos_framework.datasets.generator.multiview.sample_cape import resolve_sample_start_poses
from cosmos_framework.inference.preprocessing.omni_requests import OmniSampleArgs


def chunk_frame_indices(sample: OmniSampleArgs, chunk: Any, *, num_frames: int, feedback_frames: int) -> list[int]:
    """Include the preceding feedback frames on continuation chunks and repeat the last pose for padding."""
    assert sample.multiview is not None
    start = chunk.frame_start - (feedback_frames if chunk.index else 0)
    if start < 0:
        raise ValueError(f"Caption chunk {chunk.index} starts before its {feedback_frames}-frame feedback prefix.")
    source = sample.multiview.camera_pose_frame_indices
    indices = list(range(start, chunk.frame_end)) if source is None else list(source[start : chunk.frame_end])
    if not indices:
        raise ValueError(f"Caption chunk {chunk.index} selects no camera pose frame indices.")
    indices = indices[:num_frames]
    return indices + [indices[-1]] * (num_frames - len(indices))


def conditioning(
    sample: OmniSampleArgs, *, max_action_dim: int, use_cape: bool
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Use the same selected rows for camera actions and the chunk's first-frame CaPE poses."""
    assert sample.multiview is not None
    views = sample.multiview.views
    tables = []
    for view in views:
        assert view.camera_pose_path is not None
        tables.append(read_camera_pose_table_from_bytes(view.camera_pose_path.read_bytes()))
    indices = sample.multiview.camera_pose_frame_indices or list(range(sample.num_frames))
    streams = [view.camera_pose_stream_id or view.camera_key for view in views]
    trajectories = [
        camera_to_world_from_pose_table(table, indices, expected_stream_id=stream)  # [F,4,4]
        for table, stream in zip(tables, streams, strict=True)
    ]
    pose = build_camera_pose_action(
        tables,
        frame_indices=indices,
        stream_ids=streams,
        camera_to_world=trajectories,
        rotation_format="rot6d",
        pose_convention=sample.camera_pose_convention,
        max_action_dim=max_action_dim,
        camera_action_normalization=sample.camera_action_normalization,
        camera_translation_scale=sample.camera_translation_scale,
    )
    action = {
        "action": pose.action,  # [V*(F-1),D_model]
        "raw_action_dim": int(pose.raw_action_dim),
        "action_valid_mask": pose.action_valid_mask,  # [D_model]
        "domain_id": get_domain_id(sample.domain_name),
    }

    if not use_cape:
        return action, None

    rig = sample.multiview.sensor_rig
    geometry = {"camera_keys": sample.multiview.camera_keys, "rig_geometry": rig}
    if rig is not None and rig.get("per_frame_camera_to_rig", False):
        raise ValueError("Invalid FDM sensor_rig: camera_to_rig must be static.")
    poses = None
    if list(sample.condition_frame_indexes_vision) == [0]:
        record = geometry
        if rig is None:
            record = {**geometry, "camera_start_pose_se3": np.stack([trajectory[0] for trajectory in trajectories])}
        resolved = resolve_sample_start_poses(record, num_views=len(views))
        if rig is not None and resolved.poses is None:
            raise ValueError(f"Invalid FDM sensor_rig: {resolved.reason}")
        poses = resolved.poses
    return action, {**geometry, "sample_cape_poses": poses}
