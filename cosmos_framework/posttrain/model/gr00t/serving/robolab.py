# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""DROID RoboLab observation and action conversion around GR00T serving.

Matches RoboLab's native GR00T client: separate 180x320 cameras, base-link EEF
rotation correction, absolute joint targets and a non-inverted binary gripper.
The checkpoint processor already converts relative predictions to absolute actions.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np


def eef_state(position: Any, quaternion: Any) -> np.ndarray:
    """RoboLab base-link position and wxyz quaternion to DROID's 9D EEF state."""
    position = np.asarray(position, dtype=np.float64)
    quat = np.asarray(quaternion, dtype=np.float64)
    if position.shape != (3,) or quat.shape != (4,) or not np.isfinite(np.r_[position, quat]).all():
        raise ValueError("GR00T requires finite EEF position (3,) and wxyz quaternion (4,)")
    norm = np.linalg.norm(quat)
    if norm == 0:
        raise ValueError("GR00T EEF quaternion must be nonzero")
    w, x, y, z = quat / norm
    rotation = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    correction = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]])
    return np.concatenate((position, (rotation @ correction)[:2].reshape(6))).astype(np.float32)


def encode_observation(obs: Mapping[str, Any]) -> dict[str, Any]:
    import cv2

    state = np.asarray(obs["state"], dtype=np.float32)
    if state.shape != (8,) or not np.isfinite(state).all():
        raise ValueError("GR00T RoboLab binding requires seven joint positions and one gripper state")
    request = {
        "prompt": obs["prompt"],
        "observation/eef_9d": eef_state(obs["ee_pos"], obs["ee_quat"]),
        "observation/joint_position": state[:7],
        "observation/gripper_position": state[7:],
    }
    for source, target in (
        ("over_shoulder_left_camera", "observation/exterior_image_1_left"),
        ("wrist_cam", "observation/wrist_image_left"),
    ):
        image = np.asarray(obs[source])
        if image.ndim != 3 or image.shape[-1] not in (3, 4) or image.dtype != np.uint8:
            raise ValueError(f"GR00T camera {source} must be HWC uint8 RGB/RGBA")
        # Native client stretches to 180x320 before the model's own image processor.
        request[target] = cv2.resize(image[..., :3], (320, 180), interpolation=cv2.INTER_AREA)
    return request


def decode_actions(chunk: Any, action_keys: Sequence[str]) -> np.ndarray:
    widths = {"eef_9d": 9, "gripper_position": 1, "joint_position": 7}
    if len(action_keys) != len(widths) or set(action_keys) != set(widths):
        raise ValueError(f"Unsupported GR00T DROID action modalities: {action_keys}")
    action = np.asarray(chunk)
    if action.ndim != 2 or action.shape[1] != 17 or not np.isfinite(action).all():
        raise ValueError("GR00T DROID must return a finite [H, 17] action chunk")
    parts = {}
    start = 0
    for key in action_keys:
        end = start + widths[key]
        parts[key] = action[:, start:end]
        start = end
    # Select the already-denormalized joint prediction; do not add the current state.
    return np.concatenate((parts["joint_position"], parts["gripper_position"] > 0.5), axis=1).astype(np.float32)


class Gr00tRoboLabPolicy:
    """Expose RoboLab's 8D controls through the existing infer_batch service.

    The supplied body owns model loading and inference. This wrapper only converts
    observations and actions; it has no simulator or Rollout registry dependency.
    """

    _body: Any
    _action_keys: tuple[str, ...]

    def __init__(self, body: Any) -> None:
        self._body = body
        self._action_keys = tuple(body.modality["action_keys"])
        # Verify processor layout before the first simulation request.
        try:
            decode_actions(np.empty((0, 17)), self._action_keys)
        except Exception:
            self.close()
            raise

    def infer_batch(self, observations: Sequence[Mapping[str, Any]], **kwargs: Any) -> list[dict[str, Any]]:
        rows = self._body.infer_batch([encode_observation(obs) for obs in observations], **kwargs)
        return [{**row, "action": decode_actions(row["action"], self._action_keys)} for row in rows]

    def close(self) -> None:
        self._body.close()
