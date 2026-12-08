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

"""Frustum KV retrieval geometry of a single-view autoregressive request (T ``cosmos3/action.py:182-244``).

``kv_cache_frustum_path`` names a camera-geometry JSON; its poses are explicit (``c2w``), recovered from the request's
normalized unified-v1 action sidecar (``pose_source=agibot_unified_v1_chunk16``) or taken from a camera batch
(``pose_source=camera_batch``). The loaded dictionary is what ``FrustumHistorySelector.from_rgb_geometry`` reads. The
``datasets/generator/action/utils`` units are imported function-locally, as in ``preprocessing/action.py``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from cosmos_framework.inference.preprocessing.action import _load_actions
from cosmos_framework.inference.preprocessing.omni_requests import ModelMode


def recover_agibot_camera_poses(action_path: Path) -> torch.Tensor:
    """Invert production unified-v1/global-asinh chunk16 camera actions.

    Ego channels [0:9] remain valid on both AgiBot robot and camera-only rows.
    The Lance profile uses [translation3, rot6d], translation_scale=1, and
    backward_chunk_anchored_16f. Reconstruct the entire sequence without
    restarting at domain transitions. The first camera pose is identity:
    this changes only the world coordinate gauge, not frustum intersections.
    No model action values are modified or normalized a second time.
    """
    from cosmos_framework.datasets.generator.action.utils.action_processing import (
        make_camera_global_asinh_normalizer,
    )
    from cosmos_framework.datasets.generator.action.utils.domain_utils import get_domain_id
    from cosmos_framework.datasets.generator.action.utils.pose_utils import pose_rel_to_abs
    from cosmos_framework.datasets.generator.action.utils.unified_action_schema import (
        EGO_POSE,
        UNIFIED_ACTION_DIM,
    )

    payload = json.loads(action_path.read_text())
    if not isinstance(payload, dict) or payload.get("action_space") != "normalized_unified_v1":
        raise ValueError("Camera recovery requires normalized_unified_v1 action JSON")
    rows = payload.get("action")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Camera recovery requires a nonempty action sequence")
    condition = _load_actions(
        action_path, ModelMode.FORWARD_DYNAMICS, len(rows), UNIFIED_ACTION_DIM, UNIFIED_ACTION_DIM, "agibotworld"
    )
    if not bool(
        (
            (condition.domain_id == get_domain_id("agibotworld"))
            | (condition.domain_id == get_domain_id("camera_pose"))
        ).all()
    ):
        raise ValueError("Camera recovery supports only AgiBot/camera domains with valid ego-pose slots")
    normalizer = make_camera_global_asinh_normalizer(pose_convention="backward_chunk_anchored_16f")
    raw_camera = normalizer.denormalize_action(condition.action[:, EGO_POSE])
    poses = pose_rel_to_abs(raw_camera.numpy(), rotation_format="rot6d", pose_convention="backward_chunk_anchored_16f")
    return torch.from_numpy(poses)


def load_frustum_geometry(
    path: Path,
    action_path: Path | None,
    camera_geometry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load retrieval geometry from explicit poses, an action sidecar, or the camera batch.

    Camera batches supply only the exact RGB poses used for action conditioning
    and FPS. Calibration (intrinsics/FOV and reference image size) stays explicit
    in the configuration file, independent of source-image metadata.
    """
    geometry = json.loads(path.read_text())
    if not isinstance(geometry, dict):
        raise ValueError("kv_cache_frustum_path must contain a camera-geometry JSON object")
    if "pose_source" in geometry:
        if "c2w" in geometry:
            raise ValueError("Specify explicit c2w or pose_source, not both")
        if geometry["pose_source"] == "agibot_unified_v1_chunk16":
            if action_path is None:
                raise ValueError("Action-derived frustum poses require action_path")
            geometry["c2w"] = recover_agibot_camera_poses(action_path)
        elif geometry["pose_source"] == "camera_batch":
            if camera_geometry is None:
                raise ValueError("pose_source=camera_batch requires camera-trajectory or camera-navigation inputs")
            conflicts = geometry.keys() & camera_geometry.keys()
            if conflicts:
                raise ValueError(f"Camera-batch geometry must not be overridden: {sorted(conflicts)}")
            geometry.update(camera_geometry)
        else:
            raise ValueError("Unsupported frustum pose_source; expected agibot_unified_v1_chunk16 or camera_batch")
    return geometry
