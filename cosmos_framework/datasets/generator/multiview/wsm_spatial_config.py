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

"""WSM palette and native mask extraction settings."""

import attrs

from cosmos_framework.configs.base.defaults.spatial_loss import SpatialLossConfig

WSM_GROUPS: tuple[str, ...] = (
    "background",
    "foreground",
    "specific_sign",
    "known_light",
    "unknown_light",
    "generic_sign",
)

BACKGROUND: int = WSM_GROUPS.index("background")
FOREGROUND: int = WSM_GROUPS.index("foreground")
SPECIFIC_SIGN: int = WSM_GROUPS.index("specific_sign")
KNOWN_LIGHT: int = WSM_GROUPS.index("known_light")
UNKNOWN_LIGHT: int = WSM_GROUPS.index("unknown_light")


@attrs.define(slots=False)
class WSMMaskConfig:
    color_tolerance: float = 12.0
    color_margin: float = 4.0
    background_max: int = 3
    achromatic_housing_radius: int = 16
    temporal_compression: int = 4
    spatial_compression: int = 16

    def __attrs_post_init__(self) -> None:
        if not 0 <= self.background_max < 20:
            raise ValueError("Separate background from known-off")
        if not 0 < self.color_tolerance <= 32 or not 0 <= self.color_margin <= 16:
            raise ValueError("Invalid palette tolerance/margin")
        if self.temporal_compression < 1 or self.spatial_compression < 1:
            raise ValueError("VAE compression factors must be positive")
        if not 1 <= self.achromatic_housing_radius <= 32:
            raise ValueError("Achromatic housing support must remain local")


def make_wsm_spatial_loss_config(temporal_compression: int = 4) -> SpatialLossConfig:
    return SpatialLossConfig(
        group_names=WSM_GROUPS,
        group_weights=dict(zip(WSM_GROUPS, (0.25, 1.0, 4.0, 4.0, 4.0, 4.0), strict=True)),
        group_priority={"foreground": 0, "unknown_light": 1, "generic_sign": 2, "known_light": 2, "specific_sign": 2},
        temporal_compression=temporal_compression,
    )
