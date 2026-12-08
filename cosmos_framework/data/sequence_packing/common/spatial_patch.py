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

"""Normalize square or rectangular spatial patches at config boundaries."""


def normalize_spatial_patch_hw(patch_hw: int | tuple[int, int]) -> tuple[int, int]:
    """Accept a square side or (height, width), including Hydra's sequence values."""
    height, width = (patch_hw, patch_hw) if isinstance(patch_hw, int) else patch_hw
    if any(not isinstance(side, int) or isinstance(side, bool) or side <= 0 for side in (height, width)):
        raise ValueError("Spatial patch height and width must be positive integers")
    return height, width
