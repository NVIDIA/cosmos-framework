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

"""Camera-pose sidecars to fully conditioned camera-major action streams."""

from typing import Any

from cosmos_framework.datasets.generator.action.utils.domain_utils import get_domain_id
from cosmos_framework.datasets.generator.multiview.camera_pose_actions import (
    build_camera_pose_action,
    read_camera_pose_table_from_bytes,
)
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


def action_metadata(sample: OmniSampleArgs, *, max_action_dim: int) -> dict[str, Any]:
    """Use the training pose reader and normalizer; actions are transitions in camera-major order."""
    assert sample.multiview is not None
    views = sample.multiview.views
    tables = []
    for view in views:
        assert view.camera_pose_path is not None
        tables.append(read_camera_pose_table_from_bytes(view.camera_pose_path.read_bytes()))
    pose = build_camera_pose_action(
        tables,
        frame_indices=sample.multiview.camera_pose_frame_indices or list(range(sample.num_frames)),
        stream_ids=[view.camera_pose_stream_id or view.camera_key for view in views],
        rotation_format="rot6d",
        pose_convention=sample.camera_pose_convention,
        max_action_dim=max_action_dim,
        camera_action_normalization=sample.camera_action_normalization,
        camera_translation_scale=sample.camera_translation_scale,
    )
    return {
        "action": pose.action,  # [V*(F-1),D_model]
        "raw_action_dim": int(pose.raw_action_dim),
        "action_valid_mask": pose.action_valid_mask,  # [D_model]
        "domain_id": get_domain_id(sample.domain_name),
    }
