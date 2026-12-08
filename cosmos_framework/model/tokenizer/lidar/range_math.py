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

"""LiDAR codec range math, the sole owner of the shared range/intensity affines.

Data preprocessing re-exports these names; model normalization composes them.
"""

from __future__ import annotations

import numpy as np
import torch

from cosmos_framework.data.tokenizer.lidar.range_projection import LidarRangeProjectionConfig

# Native 3-channel tokenizer layout (range + intensity + mask @ 128x3600), i.e.
# no azimuth downsampling. Spatial compression there is asymmetric: H/8, W/16
# (patch 2x4 plus two 2x2 merges).
DEFAULT_RANGE_PROJECTION = LidarRangeProjectionConfig()
# Shared metric span for V0 and V1: Drive-Dreams [5, 100] m.
MIN_RANGE_METERS = DEFAULT_RANGE_PROJECTION.min_range_m
MAX_RANGE_METERS = DEFAULT_RANGE_PROJECTION.max_range_m
# Network-space fill for a dropped ray after the [-1, 1] affine.
INVALID_NORMALIZED_VALUE = -1.0


def normalize_range_map(
    range_map: np.ndarray | torch.Tensor,
    *,
    min_range: float = MIN_RANGE_METERS,
    max_range: float = MAX_RANGE_METERS,
) -> np.ndarray | torch.Tensor:
    """Normalize metric ranges to ``[-1, 1]`` with invalid rays at ``-1``."""
    if max_range <= min_range:
        raise ValueError(f"max_range must exceed min_range, got {min_range=} and {max_range=}")
    if isinstance(range_map, torch.Tensor):
        clipped = range_map.clamp(min_range, max_range)  # [T,H,W]
    else:
        clipped = np.clip(range_map, min_range, max_range)
    unit = (clipped - min_range) / (max_range - min_range)  # [T,H,W]
    return unit * 2.0 - 1.0  # [T,H,W]


def network_range_to_metric(
    range_map: np.ndarray | torch.Tensor,
    *,
    min_range: float = MIN_RANGE_METERS,
    max_range: float = MAX_RANGE_METERS,
    clamp: bool = True,
) -> np.ndarray | torch.Tensor:
    """Invert :func:`normalize_range_map`: ``[-1, 1]`` back to meters, without masking.

    This is the only affine that maps a normalized range to meters; the callers
    that also drop rays layer their own mask on top, because they disagree about
    what a dropped ray becomes.

    ``clamp`` bounds the input to ``[-1, 1]`` first, which matters for a raw
    network prediction: without it an overshoot leaves the sensor's range
    envelope and reads as a return that the tokenizer never could have encoded.
    """
    if clamp:
        if isinstance(range_map, torch.Tensor):
            range_map = range_map.clamp(-1.0, 1.0)
        else:
            range_map = np.clip(range_map, -1.0, 1.0)
    return (range_map + 1.0) * 0.5 * (max_range - min_range) + min_range


def unit_intensity_to_network(intensity: torch.Tensor) -> torch.Tensor:
    """Map unit intensity ``[0, 1]`` to the network's ``[-1, 1]``."""
    return intensity.clamp(0.0, 1.0) * 2.0 - 1.0


def network_intensity_to_unit(normalized: torch.Tensor) -> torch.Tensor:
    """Invert :func:`unit_intensity_to_network`: ``[-1, 1]`` back to ``[0, 1]``."""
    return (normalized.clamp(-1.0, 1.0) + 1.0) * 0.5
