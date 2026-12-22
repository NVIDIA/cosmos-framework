# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Rigid poses at the simulator boundary: metres, scalar-first quaternions."""

from __future__ import annotations

import numpy as np


def pose_matrix(xyz_wxyz: np.ndarray) -> np.ndarray:
    """Convert (..., 7) poses to (..., 4, 4), rejecting invalid quaternions."""
    pose = np.asarray(xyz_wxyz, dtype=np.float64)
    if pose.shape[-1:] != (7,) or not np.isfinite(pose).all():
        raise ValueError("Expected finite xyz+wxyz poses")
    if not np.allclose(np.linalg.norm(pose[..., 3:], axis=-1), 1.0, atol=1e-3):
        raise ValueError("Pose quaternion must have unit norm")
    position, rotation = xyz_wxyz_to_pos_rotmat(pose)
    matrix = np.zeros((*pose.shape[:-1], 4, 4), dtype=np.float64)
    matrix[..., :3, :3], matrix[..., :3, 3], matrix[..., 3, 3] = rotation, position, 1.0
    return matrix


def require_rigid_pose(matrix: np.ndarray) -> np.ndarray:
    """Validate one physical camera/body calibration without repairing its frame."""
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("Expected a finite 4x4 rigid pose")
    rotation = matrix[:3, :3]
    if (
        not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-6)
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4)
        or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-4)
    ):
        raise ValueError("Camera/body pose is not an SE(3) transform")
    return matrix


def camera_trajectory_to_end_effector(
    trajectory: np.ndarray, *, camera_pose: np.ndarray, end_effector_pose: np.ndarray, control_frame: np.ndarray
) -> np.ndarray:
    """Relative camera trajectory -> absolute native-controller xyz+wxyz targets.

    All three anchors are measured in the same world frame at the policy query.
    Preserve the rigid camera-to-tool mount through the entire action chunk.
    ``control_frame`` is the articulation root used by RoboLab's native IK.
    """
    camera = require_rigid_pose(camera_pose)
    tool = require_rigid_pose(end_effector_pose)
    reference = require_rigid_pose(control_frame)
    relative = pose_matrix(trajectory)
    targets = se3_inverse(reference) @ camera @ relative @ se3_inverse(camera) @ tool
    return pos_rotmat_to_xyz_wxyz(targets[..., :3, 3], targets[..., :3, :3]).astype(np.float32)


def xyz_wxyz_to_pos_rotmat(
    xyz_wxyz: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Stored poses (..., 7) = xyz + wxyz quaternion -> position (..., 3) and rotation matrices (..., 3, 3)."""
    from scipy.spatial.transform import Rotation as R

    quat_wxyz = xyz_wxyz[..., 3:7]
    quat_xyzw = np.concatenate([quat_wxyz[..., 1:], quat_wxyz[..., :1]], axis=-1)  # scipy takes xyzw
    return xyz_wxyz[..., :3], R.from_quat(quat_xyzw.reshape(-1, 4)).as_matrix().reshape(*quat_xyzw.shape[:-1], 3, 3)


def pos_rotmat_to_xyz_wxyz(pos: np.ndarray, rotmat: np.ndarray) -> np.ndarray:
    """Inverse of ``xyz_wxyz_to_pos_rotmat``: the stored (..., 7) xyz + wxyz layout (scalar first)."""
    from scipy.spatial.transform import Rotation as R

    pos = np.asarray(pos, dtype=np.float64)
    flat = np.asarray(rotmat, dtype=np.float64).reshape(-1, 3, 3)
    quat_xyzw = R.from_matrix(flat).as_quat()  # (M, 4) xyzw
    quat_wxyz = np.concatenate([quat_xyzw[:, 3:4], quat_xyzw[:, :3]], axis=-1).reshape(*pos.shape[:-1], 4)
    return np.concatenate([pos, quat_wxyz], axis=-1)


def se3_inverse(pose_se3: np.ndarray) -> np.ndarray:
    """Closed-form inverse of SE3 poses (..., 4, 4): [[R^T, -R^T t], [0, 1]] -- exactly rigid, no general solve."""
    rot = pose_se3[..., :3, :3]
    trans = pose_se3[..., :3, 3]
    rot_t = np.swapaxes(rot, -1, -2)
    inv = np.zeros_like(pose_se3)
    inv[..., :3, :3] = rot_t
    inv[..., :3, 3] = -np.einsum("...ij,...j->...i", rot_t, trans)
    inv[..., 3, 3] = 1.0
    return inv
