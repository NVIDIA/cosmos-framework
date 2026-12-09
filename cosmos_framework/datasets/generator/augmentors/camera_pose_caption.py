# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# -----------------------------------------------------------------------------

from typing import Any

from cosmos_framework.data.augmentors.augmentor import Augmentor
from cosmos_framework.datasets.generator.multiview.camera_geometry import (
    camera_pose_information_available,
)
from cosmos_framework.datasets.generator.multiview.caption_format import format_camera_pose_caption


class CameraPoseCaption(Augmentor):
    """Prefix captions in any multiview domain using actual pose availability after sensor dropout."""

    def __init__(self) -> None:
        super().__init__([], None, None)

    def __call__(self, data_dict: dict[str, Any]) -> dict[str, Any]:
        lidar = data_dict.get("lidar")
        has_lidar = bool(lidar) if isinstance(lidar, list) else lidar is not None
        available = camera_pose_information_available(data_dict.get("camera_geometry"), has_lidar=has_lidar)
        captions = data_dict["ai_caption"]
        data_dict["ai_caption"] = (
            [format_camera_pose_caption(caption, available=available) for caption in captions]
            if isinstance(captions, list)
            else format_camera_pose_caption(captions, available=available)
        )
        return data_dict
