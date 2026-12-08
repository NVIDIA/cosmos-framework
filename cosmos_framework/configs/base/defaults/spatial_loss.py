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

"""Opt-in spatial loss settings for aligned per-group presence masks."""

import math

import attrs


@attrs.define(slots=False)
class SpatialLossConfig:
    # Explicit channel order survives serialization of the weight mapping. The first group is the fallback.
    group_names: tuple[str, ...]
    group_weights: dict[str, float]
    # Higher priorities win, then higher weights, then earlier channels.
    group_priority: dict[str, int]
    temporal_compression: int = 4
    # Hybrid jobs may deliberately leave entire non-WSM task batches unweighted.
    allow_unweighted_batches: bool = False

    def __attrs_post_init__(self) -> None:
        if not self.group_weights or any(not math.isfinite(w) or w < 0 for w in self.group_weights.values()):
            raise ValueError("Spatial loss weights must be finite and nonnegative, with at least one group")
        if sorted(self.group_names) != sorted(self.group_weights):
            raise ValueError("Spatial loss group names must match the configured weights")
        if set(self.group_priority) != set(self.group_names[1:]):
            raise ValueError("Spatial loss priority must list each non-fallback group exactly once")
        if self.temporal_compression < 1:
            raise ValueError("VAE temporal compression must be positive")
