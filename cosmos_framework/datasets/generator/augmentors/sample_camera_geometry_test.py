# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import copy
from typing import Any

import pytest
import torch

from cosmos_framework.data.sequence_packing import SequencePlan
from cosmos_framework.datasets.generator.augmentors.sample_camera_geometry import SampleCameraGeometry
from cosmos_framework.datasets.generator.joint_dataloader import custom_collate_fn
from cosmos_framework.datasets.generator.multiview.multiview_dataset import multiview_collate_fn

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _sample(*, missing_lidar: bool = False) -> dict[str, Any]:
    poses = torch.eye(4).repeat(3, 1, 1)  # [3,4,4]
    poses[:, 0, 3] = torch.tensor([2.0, -2.0, 1.0])  # [3]
    return {
        "camera_keys_selection": ["right", "left"],
        "camera_geometry": {
            "camera_keys": ["right", "left"],
            "rig_geometry": {
                "camera_to_rig": {"right": poses[0], "left": poses[1]},
                "lidar_to_rig": None if missing_lidar else poses[2],
            },
        },
        "lidar": [torch.zeros(1, 1, 2, 2)],  # list[[C,T,H,W]]
        "ai_caption": ["[0-1s] right view", "[0-1s] left view"],
    }


def test_pose_receiver_and_native_adapter_share_geometry_and_fallback() -> None:
    augmentor = SampleCameraGeometry({}, {}, emit_camera_start_poses=True, add_camera_pose_info_to_caption=True)
    posed = augmentor(_sample())
    assert posed["camera_pose_available"] is True
    assert torch.equal(posed["camera_start_pose_se3"], posed["camera_geometry"]["sample_cape_poses"][:2])
    assert torch.equal(posed["action_stream_camera_pose_se3"], posed["camera_start_pose_se3"])
    assert torch.equal(posed["lidar_start_pose_se3"], posed["camera_geometry"]["sample_cape_poses"][2:])
    assert posed["radar_start_pose_se3"] is None
    assert posed["ai_caption"][0] == (
        "Camera pose information: available.\nSynchronized camera views (2): right, left.\n"
        "Caption for camera right:\n[0-1s] right view"
    )
    missing = augmentor(_sample(missing_lidar=True))
    assert missing["camera_pose_available"] is False
    assert missing["camera_pose_metadata"]["reason"] == "missing_lidar_pose"
    assert missing["camera_start_pose_se3"] is None
    assert missing["caption_pose_se3"] is None
    assert missing["action_stream_camera_pose_se3"] is None
    assert missing["lidar_start_pose_se3"] is None
    assert missing["ai_caption"][0].startswith("Camera pose information: unavailable.")


def test_collation_keeps_optional_pose_rows_aligned() -> None:
    augmentor = SampleCameraGeometry({}, {}, emit_camera_start_poses=True)
    posed = augmentor(_sample())
    missing = augmentor(_sample(missing_lidar=True))
    # Exercise both orders: a missing first sample must not erase the later pose.
    for samples in ([posed, missing], [missing, posed]):
        for collate in (multiview_collate_fn, custom_collate_fn):
            batch = collate(samples)
            assert batch["camera_pose_available"] == [sample["camera_pose_available"] for sample in samples]
            for actual, sample in zip(batch["camera_start_pose_se3"], samples, strict=True):
                expected = sample["camera_start_pose_se3"]  # [V,4,4] or None
                assert actual is None if expected is None else torch.equal(actual, expected)


def test_existing_native_av_geometry_and_captions_are_unchanged_by_default() -> None:
    source = _sample()
    native = SampleCameraGeometry({}, {}, add_camera_pose_info_to_caption=True)(copy.deepcopy(source))
    pose = SampleCameraGeometry({}, {}, emit_camera_start_poses=True)(copy.deepcopy(source))
    assert "camera_pose_available" not in native
    assert native["ai_caption"][0] == "Camera pose information: available.\n[0-1s] right view"
    assert torch.equal(native["camera_geometry"]["sample_cape_poses"], pose["camera_geometry"]["sample_cape_poses"])


@pytest.mark.parametrize("items_per_sensor", [1, 2])
def test_surround_radar_carriers_follow_sensor_item_groups(items_per_sensor: int) -> None:
    source = _sample()
    names = ["front", "rear_right", "rear_left"]
    radar_poses = torch.eye(4).repeat(3, 1, 1)  # [R,4,4]
    radar_poses[:, 0, 3] = torch.tensor([10.0, 20.0, 30.0])
    source["camera_geometry"]["rig_geometry"]["radar_to_rig_by_sensor"] = dict(zip(names, radar_poses, strict=True))
    source["radar"] = [torch.zeros(1, 1, 2, 2) for _ in range(3 * items_per_sensor)]
    source["sequence_plan"] = SequencePlan(
        has_text=True, has_radar=True, radar_sensor_names=names, radar_items_per_sensor=items_per_sensor
    )
    sample = SampleCameraGeometry({}, {}, emit_camera_start_poses=True)(source)
    torch.testing.assert_close(sample["camera_geometry"]["sample_cape_poses"][3:], radar_poses)
    torch.testing.assert_close(sample["radar_start_pose_se3"], radar_poses.repeat_interleave(items_per_sensor, dim=0))
