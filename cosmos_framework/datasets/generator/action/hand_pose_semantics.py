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

"""Hand-pose training semantics shared across storage-specific datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

from cosmos_framework.datasets.generator.action.hand_pose_dataset_config import (
    CAM_POSITION_KEY,
    CAM_ROTATION_KEY,
    NUM_JOINTS,
    QUAT_DIM_PER_JOINT,
    ROTATION_FORMAT_DIM,
    WRIST_JOINT_IDX,
)
from cosmos_framework.datasets.generator.action.utils.action_processing import (
    ActionNormalizationMethod,
    ActionNormalizer,
    load_action_normalizer,
)
from cosmos_framework.datasets.generator.action.utils.pose_utils import (
    RotationConvention,
    absolute_pose_to_vector,
    build_abs_pose_from_components,
    pose_abs_to_rel,
)
from cosmos_framework.runtime.logging import log

_NORMALIZERS_DIR = Path(__file__).parent / "normalizers"
HAND_POSE_JOINT_MODES: tuple[str, ...] = ("forward_dynamics", "inverse_dynamics", "wam")
HAND_POSE_JOINT_MODE_WEIGHTS: tuple[float, ...] = (0.8, 0.1, 0.1)


def compute_raw_action_dim(
    rotation_format: RotationConvention,
    position_joint_indices: tuple[int, ...],
) -> int:
    """Compute the raw action dimensionality for the hand-pose action layout."""
    rot_dim_per_joint = ROTATION_FORMAT_DIM[rotation_format]
    num_pos_joints = len(position_joint_indices)
    num_finger_joints = num_pos_joints - 1
    per_hand_dim = 3 + rot_dim_per_joint + num_finger_joints * 3
    return (3 + rot_dim_per_joint) + 2 * per_hand_dim


def _extract_wrist_pose_components(
    pos_data: np.ndarray,
    rot_quat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract wrist translation and wrist quaternion from full-hand arrays."""
    wrist_pos = pos_data[:, :3]  # [T+1,3]
    wrist_quat = rot_quat.reshape(pos_data.shape[0], NUM_JOINTS, QUAT_DIM_PER_JOINT)[:, WRIST_JOINT_IDX]  # [T+1,4]
    return wrist_pos, wrist_quat


def express_fingers_in_wrist_frame(
    pos_rows: np.ndarray,
    wrist_poses_rows: np.ndarray,
    position_joint_indices: tuple[int, ...],
) -> np.ndarray:
    """Express selected non-wrist keypoints in the per-row wrist coordinate frame.

    Slice-agnostic core shared by the per-step finger blocks (rows ``1..T``) and the
    frame-0 initial-state row (row ``0``), and by the LeRobot and Lance builders.

    Args:
        pos_rows: ``[N, NUM_JOINTS*3]`` camera-frame joint positions.
        wrist_poses_rows: ``[N, 4, 4]`` wrist poses in the same frame, row-aligned with
            ``pos_rows``.
        position_joint_indices: Joint indices to keep (the wrist itself is skipped).

    Returns:
        ``[N, n_fingers*3]`` float32 positions in each row's own wrist frame.
    """
    pos_rows = np.asarray(pos_rows, dtype=np.float32)
    N = pos_rows.shape[0]
    selected_non_wrist = [j for j in position_joint_indices if j != WRIST_JOINT_IDX]
    if not selected_non_wrist:
        return np.empty((N, 0), dtype=np.float32)
    pos_3d = pos_rows.reshape(N, NUM_JOINTS, 3)  # [N,21,3]
    finger_pos = pos_3d[:, selected_non_wrist, :]  # [N,F,3]
    finger_pos_h = np.concatenate(
        [finger_pos, np.ones((*finger_pos.shape[:-1], 1), dtype=np.float32)],
        axis=-1,
    )  # [N,F,4]
    wrist_inv = np.linalg.inv(wrist_poses_rows)  # [N,4,4]
    finger_pos_wrist = np.einsum("tij,tnj->tni", wrist_inv, finger_pos_h)[..., :3]  # [N,F,3]
    return finger_pos_wrist.reshape(N, -1).astype(np.float32, copy=False)  # [N,F*3]


def _build_fingers_in_wrist_frame(
    pos_data: np.ndarray,
    wrist_poses_abs: np.ndarray,
    position_joint_indices: tuple[int, ...],
) -> np.ndarray:
    """Express selected non-wrist keypoints in the per-frame wrist coordinate frame (rows ``1..T``)."""
    return express_fingers_in_wrist_frame(pos_data[1:], wrist_poses_abs[1:], position_joint_indices)  # [T,F*3]


def build_hand_pose_initial_state_row(
    *,
    right_wrist_cam: np.ndarray,
    left_wrist_cam: np.ndarray,
    right_pos_all: np.ndarray,
    left_pos_all: np.ndarray,
    rotation_format: RotationConvention,
    position_joint_indices: tuple[int, ...],
) -> np.ndarray:
    """Build the frame-0 initial-state row ``a0`` for the hand-pose action layout (Image2Action).

    Layout mirrors the per-step rows, ``[camera, R_wrist, R_fingers, L_wrist, L_fingers]``:

      - camera: identity (``t = 0``, ``R = I``) -- a0 carries no ego-motion;
      - wrists: ``absolute_pose_to_vector(h0)`` with ``h0 = wrist_cam[0]`` -- the ABSOLUTE
        camera-frame wrist pose at frame 0 AFTER the wrist-frame alignment already applied to
        ``*_wrist_cam``. This is exactly the anchor ``pose_rel_to_abs(..., initial_pose=h0)``
        needs to turn the relative wrist chain back into camera-frame poses, for both
        ``wrist_reference="camera"`` and ``"world"`` (frame-0 camera is the world anchor);
      - fingers: fingertips at frame 0 expressed in the wrist-0 frame (the ordinary per-row
        definition evaluated at ``k = 0``).

    Only the 2 x (3 + rot_dim) wrist dims carry a new distribution; camera and finger dims
    follow the same statistics as rows ``1..T``.

    Args:
        right_wrist_cam / left_wrist_cam: ``[T+1, 4, 4]`` aligned camera-frame wrist poses.
        right_pos_all / left_pos_all: ``[T+1, NUM_JOINTS*3]`` camera-frame joint positions.
        rotation_format: Rotation convention shared with the per-step rows.
        position_joint_indices: Joint selection shared with the per-step rows.

    Returns:
        ``[1, D]`` float32 row with the same ``D`` as :func:`compute_raw_action_dim`.
    """
    cam0 = absolute_pose_to_vector(np.eye(4, dtype=np.float32), rotation_format)  # [3+rot]
    right_h0 = absolute_pose_to_vector(right_wrist_cam[0], rotation_format)  # [3+rot]
    left_h0 = absolute_pose_to_vector(left_wrist_cam[0], rotation_format)  # [3+rot]
    right_tips0 = express_fingers_in_wrist_frame(
        right_pos_all[:1], right_wrist_cam[:1], position_joint_indices
    )  # [1,F*3]
    left_tips0 = express_fingers_in_wrist_frame(left_pos_all[:1], left_wrist_cam[:1], position_joint_indices)  # [1,F*3]
    return np.concatenate([cam0[None], right_h0[None], right_tips0, left_h0[None], left_tips0], axis=-1).astype(
        np.float32
    )  # [1,D]


def build_hand_pose_action(
    sample: dict[str, Any],
    *,
    pose_convention: Literal["backward_anchored", "backward_framewise"],
    rotation_format: RotationConvention,
    position_keys: tuple[str, str],
    rotation_keys: tuple[str, str],
    position_joint_indices: tuple[int, ...],
    wrist_frame_alignment: np.ndarray | None,
    include_initial_state: bool = False,
) -> torch.Tensor:  # returns [T,D] or [T+1,D]
    """Build the hand-pose action tensor from a ``T+1`` frame sample.

    With ``include_initial_state=True`` the frame-0 initial-state row ``a0`` (see
    :func:`build_hand_pose_initial_state_row`) is prepended and the result is ``[T+1,D]``.

    Layout: ``[camera, R_wrist, R_fingers, L_wrist, L_fingers]``.
    Both supported pose conventions compute absolute camera/wrist poses first,
    then convert them to anchored or frame-wise relative deltas.
    """

    def _to_np(tensor: torch.Tensor) -> np.ndarray:
        return tensor.detach().cpu().numpy()

    cam_pos = _to_np(sample[CAM_POSITION_KEY])  # [T+1,3]
    cam_rot_q = _to_np(sample[CAM_ROTATION_KEY])  # [T+1,4]
    cam_c2w = build_abs_pose_from_components(cam_pos, cam_rot_q, "quat_xyzw")  # [T+1,4,4]

    right_pos_all = _to_np(sample[position_keys[1]])  # [T+1,63]
    right_rot_all = _to_np(sample[rotation_keys[1]])  # [T+1,84]
    left_pos_all = _to_np(sample[position_keys[0]])  # [T+1,63]
    left_rot_all = _to_np(sample[rotation_keys[0]])  # [T+1,84]

    right_wrist_pos, right_wrist_quat = _extract_wrist_pose_components(right_pos_all, right_rot_all)
    left_wrist_pos, left_wrist_quat = _extract_wrist_pose_components(left_pos_all, left_rot_all)

    right_wrist_cam = build_abs_pose_from_components(right_wrist_pos, right_wrist_quat, "quat_xyzw")  # [T+1,4,4]
    left_wrist_cam = build_abs_pose_from_components(left_wrist_pos, left_wrist_quat, "quat_xyzw")  # [T+1,4,4]

    if wrist_frame_alignment is not None:
        right_wrist_cam = right_wrist_cam @ wrist_frame_alignment  # [T+1,4,4]
        left_wrist_cam = left_wrist_cam @ wrist_frame_alignment  # [T+1,4,4]

    right_wrist_world = cam_c2w @ right_wrist_cam  # [T+1,4,4]
    left_wrist_world = cam_c2w @ left_wrist_cam  # [T+1,4,4]

    right_fingers = _build_fingers_in_wrist_frame(right_pos_all, right_wrist_cam, position_joint_indices)  # [T,F]
    left_fingers = _build_fingers_in_wrist_frame(left_pos_all, left_wrist_cam, position_joint_indices)  # [T,F]

    cam_rel = pose_abs_to_rel(cam_c2w, rotation_format=rotation_format, pose_convention=pose_convention)  # [T,Dc]
    right_wrist_rel = pose_abs_to_rel(
        right_wrist_world,
        rotation_format=rotation_format,
        pose_convention=pose_convention,
    )  # [T,Dw]
    left_wrist_rel = pose_abs_to_rel(
        left_wrist_world,
        rotation_format=rotation_format,
        pose_convention=pose_convention,
    )  # [T,Dw]

    action = np.concatenate([cam_rel, right_wrist_rel, right_fingers, left_wrist_rel, left_fingers], axis=-1)  # [T,D]
    if include_initial_state:
        a0 = build_hand_pose_initial_state_row(
            right_wrist_cam=right_wrist_cam,
            left_wrist_cam=left_wrist_cam,
            right_pos_all=right_pos_all,
            left_pos_all=left_pos_all,
            rotation_format=rotation_format,
            position_joint_indices=position_joint_indices,
        )  # [1,D]
        action = np.concatenate([a0, action], axis=0)  # [T+1,D]
    return torch.from_numpy(action).float()  # [T,D] or [T+1,D]


def _normalizer_filename(
    embodiment_type: str,
    pose_convention: str,
    rotation_format: str,
) -> str:
    """Return the bundled normalizer filename for a hand-pose representation."""
    return f"{embodiment_type}_{pose_convention}_{rotation_format}.json"


def _resolve_action_stats_path(
    action_stats_path: str | None,
    *,
    embodiment_type: str,
    pose_convention: str,
    rotation_format: str,
) -> Path:
    """Resolve explicit or bundled hand-pose action statistics."""
    if action_stats_path is None:
        stats_path = _NORMALIZERS_DIR / _normalizer_filename(embodiment_type, pose_convention, rotation_format)
        if stats_path.exists():
            return stats_path
        raise FileNotFoundError(
            f"Could not find bundled hand-pose action stats at {stats_path}. "
            "Pass action_stats_path explicitly or regenerate stats with compute_action_stats.py."
        )

    stats_path = Path(action_stats_path)
    if stats_path.is_absolute():
        if stats_path.exists():
            return stats_path
        raise FileNotFoundError(f"Could not find action_stats_path={action_stats_path!r}.")

    module_dir = Path(__file__).resolve().parent
    candidates = [parent / stats_path for parent in module_dir.parents]
    candidates.extend([_NORMALIZERS_DIR / stats_path.name, module_dir / stats_path.name])
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Could not resolve action_stats_path={action_stats_path!r}; tried: {[str(path) for path in candidates]}"
    )


def load_hand_pose_action_normalizer(
    action_normalization: ActionNormalizationMethod | None,
    *,
    embodiment_type: str,
    pose_convention: str,
    rotation_format: str,
    apply_forward_clamp: bool,
    action_stats_path: str | None,
) -> ActionNormalizer | None:
    """Load the configured hand-pose action normalizer, if requested."""
    if action_normalization is None:
        return None

    stats_path = _resolve_action_stats_path(
        action_stats_path,
        embodiment_type=embodiment_type,
        pose_convention=pose_convention,
        rotation_format=rotation_format,
    )
    normalizer = load_action_normalizer(
        action_normalization,
        stats_path=stats_path,
        apply_forward_clamp=apply_forward_clamp,
    )
    log.info(f"Loaded hand-pose action stats from {stats_path} with action_normalization={action_normalization}")
    return normalizer
