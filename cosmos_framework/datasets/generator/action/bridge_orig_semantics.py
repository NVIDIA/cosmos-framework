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

"""Bridge action semantics shared across storage-specific datasets."""

from __future__ import annotations

import numpy as np
import torch

from cosmos_framework.datasets.generator.action.utils.pose_utils import (
    PoseConvention,
    build_abs_pose_from_components,
    convert_rotation,
    pose_abs_to_rel,
)

# Bridge rotation decomposition:
#   1) _BRIDGE_DEFAULT_ROTATION: raw bridge state → kinematics (MJCF/URDF) frame.
#      The WidowX controller records ``R_state = R_fk @ DEFAULT_ROTATION.T``,
#      so ``R_fk = R_state @ DEFAULT_ROTATION``.
#   2) _BRIDGE_TCP_TO_FLANGE: re-reference from ee_gripper_link to gripper_link
#      (pure translation in kinematics frame). See block below.
#   3) _BRIDGE_TO_OPENCV: kinematics → OpenCV convention (for training/vis).
#      The viewer undoes this before IK to recover the kinematic frame.
_BRIDGE_DEFAULT_ROTATION: np.ndarray = np.array(
    [[0, 0, 1], [0, 1, 0], [-1, 0, 0]],
    dtype=np.float32,
)
_BRIDGE_TO_OPENCV: np.ndarray = np.array(
    [[0, 0, 1], [-1, 0, 0], [0, -1, 0]],
    dtype=np.float32,
)

# ---------------------------------------------------------------------------
# TCP → flange (gripper body) offset
# ---------------------------------------------------------------------------
# The bridge dataset records EE poses at ``ee_gripper_link`` — the Interbotix
# SDK's end-effector reference, 93.6 mm past the wrist rotate body
# (``gripper_link``), roughly at the grasp center between the finger pads.
# For action learning we re-reference poses to the *wrist rotate body*
# (``gripper_link``) because:
#   1. It is the last actuated link — its pose is fully determined by joint
#      angles, with no dependence on finger opening.
#   2. The ~10 cm offset reduces the lever-arm effect of small rotation
#      errors on position accuracy.
#   3. Consistent with Google Robot, where we also target the gripper body.
#
# The constant below is the SE(3) transform from ``ee_gripper_link`` to
# ``gripper_link``, computed from the SimplerEnv URDF via pinocchio FK at the
# neutral configuration:
#   T = oMf[ee_gripper_link]⁻¹ · oMf[gripper_link]
# It is pure translation (identity rotation) — the two frames share the
# same orientation by construction (connected via fixed joints with no
# rotational offset).
#
# Source URDF: https://github.com/simpler-env/ManiSkill2_real2sim
#   → mani_skill2_real2sim/assets/descriptions/widowx_description/
#

# so the translation is expressed in the kinematic (MJCF) frame.
# fmt: off
_BRIDGE_TCP_TO_FLANGE: np.ndarray = np.array([
    [+1.0000000000, +0.0000000000, +0.0000000000, -0.0935750000],
    [+0.0000000000, +1.0000000000, +0.0000000000, +0.0000000000],
    [+0.0000000000, +0.0000000000, +1.0000000000, +0.0000000000],
    [+0.0000000000, +0.0000000000, +0.0000000000, +1.0000000000],
], dtype=np.float32)
# fmt: on


def _correct_bridge_poses(
    state: torch.Tensor,  # [N,S]
) -> np.ndarray:  # [N,4,4]
    """Build corrected Bridge flange poses from raw xyz/Euler states."""
    poses_abs = build_abs_pose_from_components(
        state[:, 0:3],
        state[:, 3:6],
        "euler_xyz",
    )  # [N,4,4]
    poses_abs[:, :3, :3] = poses_abs[:, :3, :3] @ _BRIDGE_DEFAULT_ROTATION.astype(poses_abs.dtype)  # [N,3,3]
    poses_abs = poses_abs @ _BRIDGE_TCP_TO_FLANGE.astype(poses_abs.dtype)  # [N,4,4]
    poses_abs[:, :3, :3] = poses_abs[:, :3, :3] @ _BRIDGE_TO_OPENCV.astype(poses_abs.dtype)  # [N,3,3]
    return poses_abs


def build_bridge_action(
    state: torch.Tensor,  # [T+1,S]
    gripper_action: torch.Tensor,  # [T,1]
    *,
    pose_convention: PoseConvention,
) -> tuple[torch.Tensor, torch.Tensor]:  # [T,10], [4,4]
    """Build Bridge's 10D ``[Pos, Rot6d, Gripper]`` training action."""
    if pose_convention == "absolute":
        poses_abs = _correct_bridge_poses(state[1:])  # [T,4,4]
        initial_pose = torch.from_numpy(poses_abs[0].copy()).float()  # [4,4]
        translation = torch.from_numpy(poses_abs[:, :3, 3]).float()  # [T,3]
        rotation_matrix = torch.from_numpy(poses_abs[:, :3, :3]).float()  # [T,3,3]
        rotation = convert_rotation(rotation_matrix, input_format="matrix", output_format="rot6d").float()  # [T,6]
        pose_action = torch.cat([translation, rotation], dim=-1)  # [T,9]
    elif pose_convention in {
        "backward_anchored",
        "backward_framewise",
        "backward_chunk_anchored_8f",
        "backward_chunk_anchored_16f",
    }:
        poses_abs = _correct_bridge_poses(state)  # [T+1,4,4]
        initial_pose = torch.from_numpy(poses_abs[0].copy()).float()  # [4,4]
        poses_rel = pose_abs_to_rel(
            poses_abs=poses_abs,
            rotation_format="rot6d",
            pose_convention=pose_convention,
        )  # [T,9]
        pose_action = torch.from_numpy(poses_rel).float()  # [T,9]
    else:
        raise ValueError(f"Unsupported Bridge pose_convention={pose_convention!r}; use a supported PoseConvention.")

    action = torch.cat([pose_action, gripper_action], dim=-1)  # [T,10]
    return action, initial_pose
