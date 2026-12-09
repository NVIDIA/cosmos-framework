# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# -----------------------------------------------------------------------------

import pytest
import torch

from cosmos_framework.datasets.generator.augmentors.camera_pose_caption import CameraPoseCaption
from cosmos_framework.datasets.generator.multiview.caption_format import format_separate_view_captions

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.mark.parametrize("keep_lidar", [False, True])
def test_prefix_uses_final_sensors_and_preserves_sampled_rig_and_captions(keep_lidar: bool) -> None:
    names = ["front", "side"]
    captions = format_separate_view_captions(
        ["A road.", "A tree."],
        camera_names=names,
        add_camera_rig_prefix=True,
        camera_attributes={
            name: {"camera_role": name, "camera_type": "wide", "facing": name, "fov_degrees": 120} for name in names
        },
    )
    matrix = torch.eye(4).tolist()  # [4,4] as a serialized transform
    geometry = {"camera_keys": names, "rig_geometry": {"camera_to_rig": {name: matrix for name in names}}}
    data = {
        "ai_caption": captions,
        "camera_geometry": geometry,
        "lidar": [torch.zeros(1)] if keep_lidar else None,
    }  # LiDAR placeholder [1]
    actual = CameraPoseCaption()(data)["ai_caption"]
    status = "unavailable" if keep_lidar else "available"
    for text, original in zip(actual, captions, strict=True):
        assert text == f"Camera pose information: {status}.\n{original}"
        assert "2 vehicle-mounted cameras" in text
    # A missing camera disables geometry for the whole sample, not just that view.
    del geometry["rig_geometry"]["camera_to_rig"]["side"]
    data["ai_caption"] = captions
    assert all(
        text.startswith("Camera pose information: unavailable.\n") for text in CameraPoseCaption()(data)["ai_caption"]
    )


def test_moving_camera_domains_use_world_pose_validity_not_static_av_rig_requirements() -> None:
    poses = torch.eye(4).repeat(2, 3, 1, 1)  # [V,T,4,4]
    poses[:, 1:, 0, 3] = 1.0  # [V,T-1] moving cameras
    valid = torch.ones(2, 3, dtype=torch.bool)  # [V,T]
    geometry = {"camera_to_world": poses, "pose_valid": valid}
    data = {"camera_geometry": geometry, "ai_caption": ["Robot camera.", "External camera."]}
    assert all(
        text.startswith("Camera pose information: available.\n") for text in CameraPoseCaption()(data)["ai_caption"]
    )
    valid[1, 2] = False  # [] placeholder identity must not be mistaken for a supplied pose
    data["ai_caption"] = ["Robot camera.", "External camera."]
    assert all(
        text.startswith("Camera pose information: unavailable.\n") for text in CameraPoseCaption()(data)["ai_caption"]
    )
