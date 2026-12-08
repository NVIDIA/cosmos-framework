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

"""The LiDAR tokenizer invariants a measured LiDAR prefix relies on (legacy transfer.py ``_load_joint_lidar_condition`` :570-576).

The zero-filled future must not change the measured prefix latents, which needs causal temporal attention (including the 3D
bottleneck) and temporal compression 1. The admission side (``inference/preprocessing/lidar_prefix``) checks the published factor
when the snapshot is at hand; the preparation side (``trainer/pipelines/interactive/ar_lidar_inputs``) checks the constructed
tokenizer. Both read the texts and the check from here, the tokenizer's own owner, so neither layer imports the other for them.
"""

from __future__ import annotations

from typing import Any

CAUSAL_TOKENIZER_TEXT = "Joint LiDAR prefix conditioning requires a temporally causal LiDAR tokenizer"
"""transfer.py:574."""
TEMPORAL_COMPRESSION_TEXT = "Joint LiDAR prefix conditioning requires temporal compression factor 1"
"""transfer.py:576."""


def check_prefix_tokenizer(tokenizer: Any) -> None:
    """Legacy's two tokenizer facts for a measured prefix (transfer.py ``_load_joint_lidar_condition`` :570-576): the zero-filled future
    must not change the measured prefix latents, which needs causal temporal attention (including the 3D bottleneck) and temporal
    compression 1. Legacy checks the constructed tokenizer at load time; the route holds it in the prep arm."""
    if tokenizer is None or not getattr(tokenizer, "is_causal", False):
        raise ValueError(CAUSAL_TOKENIZER_TEXT)
    if int(tokenizer.temporal_compression_factor) != 1:
        raise ValueError(TEMPORAL_COMPRESSION_TEXT)
