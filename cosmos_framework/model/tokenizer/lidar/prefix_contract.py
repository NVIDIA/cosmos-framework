# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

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
