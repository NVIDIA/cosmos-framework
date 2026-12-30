# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Small encoded CPU frame bundles shared by observation and experiment tests."""

import hashlib
from pathlib import Path
from typing import Any

from PIL import Image

from cosmos_framework.posttrain.data.packer.frame_video import FRAME_VIDEO_FORMAT


def frame_manifest(directory: Path) -> dict[str, Any]:
    directory.mkdir(parents=True, exist_ok=True)
    frames: list[dict[str, Any]] = []
    for index, color in ((10, "red"), (12, "blue")):
        path = directory / f"frame_{index}.png"
        Image.new("RGB", (8, 8), color).save(path)
        frames.append(
            {
                "path": str(path),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "index": index,
                "time": index / 2,
            }
        )
    return {
        "format": FRAME_VIDEO_FORMAT,
        "source_id": "episode-1",
        "selection_revision": "uniform-v1",
        "fps": 2.0,
        "total_frames": 20,
        "cutoff": 6.0,
        "frames": frames,
    }
