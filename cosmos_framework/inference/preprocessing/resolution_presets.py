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

"""Resolved request sizes exported from the original dataset preset values."""

import json
from importlib.resources import files

_PRESETS = {
    name: {
        resolution: {aspect_ratio: tuple(size) for aspect_ratio, size in sizes.items()}
        for resolution, sizes in resolutions.items()
    }
    for name, resolutions in json.loads(
        files("cosmos_framework")
        .joinpath("inference/preprocessing/resolution_presets.json")
        .read_text(encoding="utf-8")
    ).items()
}
IMAGE_RES_SIZE_INFO = _PRESETS["IMAGE_RES_SIZE_INFO"]
VIDEO_RES_SIZE_INFO = _PRESETS["VIDEO_RES_SIZE_INFO"]
