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

"""Hand-pose dataset constants: data roots, dataset keys, and skeleton topology."""

import numpy as np

# ---------------------------------------------------------------------------
# Embodiment_a LeRobot parquet keys
# ---------------------------------------------------------------------------
HAND_RIGHT_POSITION_KEY = "observation.state.hand_right_cam"
HAND_RIGHT_ROTATION_KEY = "observation.state.hand_right_cam_rotation"
HAND_LEFT_POSITION_KEY = "observation.state.hand_left_cam"
HAND_LEFT_ROTATION_KEY = "observation.state.hand_left_cam_rotation"
CAM_POSITION_KEY = "observation.state.camera_position"
CAM_ROTATION_KEY = "observation.state.camera_rotation"

# ---------------------------------------------------------------------------
# Skeleton topology
# ---------------------------------------------------------------------------
NUM_JOINTS = 21
QUAT_DIM_PER_JOINT = 4  # quaternion (qx, qy, qz, qw) as stored in parquet
MAT_DIM_PER_JOINT = 9  # flattened 3x3 rotation matrix (internal working format)
WRIST_JOINT_IDX = 0
FINGERTIP_JOINT_IDXS = (4, 8, 12, 16, 20)

ROTATION_FORMAT_DIM: dict[str, int] = {"rot9d": 9, "rot6d": 6, "euler_xyz": 3}

# ---------------------------------------------------------------------------
# Subtask-name filters for ``skip_no_action`` (exact / prefix / substring).
# Mirrors FilterConfig in
# pipelines/sila/action/video_cutting/planning.py.
# Matching is done against the normalized name (underscores → spaces,
# stripped, lowercased).
# ---------------------------------------------------------------------------
NO_ACTION_SKIP_LABELS: tuple[str, ...] = ("no action", "no actions")
NO_ACTION_SKIP_LABEL_PREFIXES: tuple[str, ...] = ("hold", "adjust")
NO_ACTION_SKIP_LABEL_SUBSTRINGS: tuple[str, ...] = ("idle",)

# ---------------------------------------------------------------------------
# Wrist-frame alignment (Embodiment_a)
# ---------------------------------------------------------------------------
# 90° CCW rotation about local Z so that the wrist-local frame becomes:
#   X = thumb→pinky,  Y = palm normal (outward),  Z = wrist→fingertips
WRIST_FRAME_ALIGN_EMBODIMENT_A = np.array(
    [[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
    dtype=np.float32,
)

WRIST_FRAME_ALIGN_EMBODIMENT_A_IDENTITY = np.eye(4, dtype=np.float32)

# ---------------------------------------------------------------------------
# Wrist-frame alignment (Action100M hands / body)
# ---------------------------------------------------------------------------
# Per-hand alignment applied to the Action100M wrist poses (RIGHT: Ry(-90) @ Rz(+90), LEFT: Ry(+90) @ Rz(+90)),
# giving the same hand axes as Embodiment_a after WRIST_FRAME_ALIGN_EMBODIMENT_A (Z = wrist -> fingertips, Y = palm normal).
# The Lance datasets hold private copies; these are the shared names for the evaluation tooling and tests.
WRIST_FRAME_ALIGN_ACTION100M_RIGHT = np.array(
    [[0, 0, -1, 0], [1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]],
    dtype=np.float32,
)
WRIST_FRAME_ALIGN_ACTION100M_LEFT = np.array(
    [[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]],
    dtype=np.float32,
)
# WRIST_FRAME_ALIGN_EMBODIMENT_A = np.array(
#     [[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
#     dtype=np.float32,
# )
# WRIST_FRAME_ALIGN_EMBODIMENT_A = WRIST_FRAME_ALIGN_EMBODIMENT_A_IDENTITY

# ---------------------------------------------------------------------------
# Embodiment_a sharded dataset roots
# ---------------------------------------------------------------------------
# Internal shard roots and the hand-pose dataset registry stay out of the public tree.
