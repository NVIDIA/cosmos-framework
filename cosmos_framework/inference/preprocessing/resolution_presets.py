# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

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
