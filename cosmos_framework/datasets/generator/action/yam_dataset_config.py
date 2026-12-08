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

"""Configuration for the i2rt YAM bimanual LeRobot v3.0 datasets.

One home for every YAM dataset's static facts -- the shared tcp-site -> OpenCV
rotation, plus per-dataset roots, camera-key maps, and (for XDOF) the validated
child-dataset lists. The dataset classes themselves live in ``yam_dataset.py``.

Intentionally Python, matching the pattern used by other action dataset configs
(for example ``droid_lerobot_dataset_config.py``). The XDOF child lists contain
datasets that passed validation with LeRobot v3.0 and tolerance_s=5e-4, after
excluding duplicate-only sources.
"""

from __future__ import annotations

import numpy as np

# -- shared grasp-site rotation -> OpenCV convention -------------------------
# Applied to every FK pose as ``R_opencv = R_native @ YAM_TO_OPENCV``. The i2rt
# The YAM end-effector site local axes are +x forward, +y left, +z up (same orientation
# as ``tcp_site`` -- they differ only by a 0.1347m translation); the 90 deg
# rotation about z carries native +y onto OpenCV +x. Shared by every YAM dataset
# (ABC / XDOF / MolmoAct2).
YAM_TO_OPENCV: np.ndarray = np.array(
    [
        [0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float32,
)  # [3,3]

# -- bimanual station geometry ------------------------------------------------
# The two YAM arms of one station are bolted to one table with parallel base frames,
# so the left arm's base is the common world of every camera pose of the station and
# the right arm's base is a pure translation along the left base's -y axis. These are
# camx station facts (ABC/XDOF: the i2rt station camx fits ABC on and XDOF's stored
# right-arm poses are offset by; MolmoAct2: camx molmoact2_yam.json), relayed for the
# multiview adapter on 2026-10-05 and not re-measured here. Metres, identity rotation.
YAM_RIGHT_ARM_BASE_IN_LEFT_BASE_XYZ_M: dict[str, tuple[float, float, float]] = {
    "i2rt_station": (0.0, -0.61, 0.0),  # ABC-130k, XDOF v5 and annotated
    "molmoact2_station": (0.0, -0.4863, 0.0),  # MolmoAct2-BimanualYAM
}

# ===========================================================================
# ABC-130k
# ===========================================================================
ABC_CAMERA_FEATURES: dict[str, str] = {
    "top": "observation.images.top",
    "left": "observation.images.left_wrist",
    "right": "observation.images.right_wrist",
}


# ===========================================================================
# MolmoAct2
# ===========================================================================
MOLMOACT2_CAMERA_FEATURES: dict[str, str] = {
    "left": "observation.images.left",
    "right": "observation.images.right",
    "top": "observation.images.top",
}

# ===========================================================================
# XDOF
# ===========================================================================
# XDOF stores both a 480p and a 320p stream per episode; we train on the 480p one.
XDOF_CAMERA_FEATURES_480: dict[str, str] = {
    "left": "observation.images.left_camera-images-rgb",
    "right": "observation.images.right_camera-images-rgb",
    "top": "observation.images.top_camera-images-rgb",
}

# Internal dataset root and child inventories; the public tree gets the camera tables only.
