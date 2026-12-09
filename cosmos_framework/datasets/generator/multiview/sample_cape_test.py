# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# -----------------------------------------------------------------------------

import math

import pytest
import torch

from cosmos_framework.datasets.generator.multiview.sample_cape import (
    resolve_sample_start_poses,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _surround_poses() -> torch.Tensor:  # returns [4,4,4]
    poses = torch.eye(4).repeat(4, 1, 1)  # [4,4,4]
    for index in range(4):
        angle = index * math.pi / 2
        poses[index, :3, :3] = torch.tensor(
            [[math.cos(angle), -math.sin(angle), 0], [math.sin(angle), math.cos(angle), 0], [0, 0, 1]]
        )  # [3,3]
        poses[index, 0, 3] = index  # []
    return poses


def _symmetric_poses() -> torch.Tensor:  # returns [2,4,4]
    """Two cameras with a known identity mean, neither individually at identity."""
    poses = torch.eye(4).repeat(2, 1, 1)  # [2,4,4]
    for index, sign in enumerate((-1, 1)):
        angle = sign * math.pi / 4
        poses[index, :3, :3] = torch.tensor(
            [[math.cos(angle), -math.sin(angle), 0], [math.sin(angle), math.cos(angle), 0], [0, 0, 1]]
        )  # [3,3]
        poses[index, 0, 3] = sign  # []
    return poses


def test_mean_reference_is_camera_name_order_and_world_frame_invariant() -> None:
    poses = _symmetric_poses()  # [2,4,4]; mean is identity
    world = _surround_poses()[2]  # [4,4]
    world[:3, 3] += 100  # [3]
    for keys in (["left", "right"], ["z", "a"]):
        for order in ([0, 1], [1, 0]):
            result = resolve_sample_start_poses(
                {"camera_keys": [keys[i] for i in order], "camera_start_pose_se3": world @ poses[order]},
                num_views=2,
            ).poses  # [2,4,4]
            torch.testing.assert_close(result, poses[order], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("angle_degrees,defined", [(170.0, True), (175.0, False), (180.0, False)])
def test_existing_mean_frame_condition_threshold(angle_degrees: float, defined: bool) -> None:
    poses = torch.eye(4).repeat(2, 1, 1)  # [2,4,4]
    angle = math.radians(angle_degrees)
    poses[1, :3, :3] = torch.tensor(
        [[math.cos(angle), -math.sin(angle), 0], [math.sin(angle), math.cos(angle), 0], [0, 0, 1]]
    )  # [3,3]
    result = resolve_sample_start_poses(
        {"camera_keys": ["a", "b"], "camera_start_pose_se3": poses}, num_views=2
    ).poses  # [2,4,4] or None
    assert (result is not None) is defined


def test_undefined_mean_falls_back_for_the_whole_sample_only() -> None:
    record = {
        "camera_keys": ["front", "left", "back", "right"],
        "camera_start_pose_se3": _surround_poses(),
    }
    assert resolve_sample_start_poses(record, num_views=4).poses is None
    torch.testing.assert_close(
        resolve_sample_start_poses(
            {"camera_keys": ["a", "b"], "camera_start_pose_se3": _symmetric_poses()}, num_views=2
        ).poses,
        _symmetric_poses(),
    )


def test_only_sampled_start_pose_conditions_cape() -> None:
    poses = _symmetric_poses()  # [2,4,4]
    trajectory = poses[:, None].repeat(1, 3, 1, 1)  # [2,3,4,4]
    trajectory[:, 1:] = float("nan")  # [2,2,4,4]; future targets must not be read
    valid = torch.tensor([[True, False, False]] * 2)  # [2,3]
    keys = ["left", "right"]
    result = resolve_sample_start_poses(
        {"camera_keys": keys, "camera_to_world": trajectory, "pose_valid": valid}, num_views=2
    ).poses  # [2,4,4]
    torch.testing.assert_close(result, poses)
    wrapped = resolve_sample_start_poses({"camera_keys": keys, "camera_start_pose_se3": poses[None]}, num_views=2).poses
    torch.testing.assert_close(wrapped, result)


def test_single_view_is_exact_identity_even_with_nonidentity_calibration() -> None:
    pose = _surround_poses()[1]  # [4,4]
    for record in (
        {"camera_keys": ["front"], "camera_start_pose_se3": pose[None]},
        {"camera_keys": ["front"], "rig_geometry": {"camera_to_rig": {"front": pose.tolist()}}},
    ):
        torch.testing.assert_close(
            resolve_sample_start_poses(record, num_views=1).poses, torch.eye(4)[None], rtol=0, atol=0
        )


def test_missing_sensor_falls_back_for_whole_sample_and_keeps_other_pack_entries() -> None:
    poses = _surround_poses()[:2]  # [2,4,4]
    record = {"camera_keys": ["a", "b"], "rig_geometry": {"camera_to_rig": dict(zip(["a", "b"], poses.tolist()))}}
    assert resolve_sample_start_poses(record, num_views=2, has_lidar=True).poses is None
    torch.testing.assert_close(resolve_sample_start_poses(record, num_views=2).poses, poses)
    assert resolve_sample_start_poses(None, num_views=1).poses is None


def test_corrupt_supplied_pose_is_not_reported_as_missing() -> None:
    pose = torch.eye(4)[None]  # [1,4,4]
    pose[0, 0, 0] = -1  # [] reflection, not a camera rotation
    result = resolve_sample_start_poses({"camera_keys": ["front"], "camera_start_pose_se3": pose}, num_views=1)
    assert result.poses is None
    assert result.reason == "invalid_camera_pose"


def test_physical_rig_subset_is_exact_slice_and_ignores_unused_missing_sensors() -> None:
    poses = _surround_poses()  # [4,4,4]; mean orientation would be unstable
    keys = ["front", "left", "back", "right"]
    rig = {"camera_to_rig": dict(zip(keys, poses.tolist()))}
    rig["camera_to_rig"]["unused"] = None
    full = resolve_sample_start_poses({"camera_keys": keys, "rig_geometry": rig}, num_views=4).poses  # [4,4,4]
    subset = resolve_sample_start_poses(
        {"camera_keys": ["right", "front", "back"], "rig_geometry": rig}, num_views=3
    ).poses  # [3,4,4]
    assert full is not None and subset is not None
    assert torch.equal(full, poses)
    assert torch.equal(subset, poses[[3, 0, 2]])


@pytest.mark.parametrize("sensor", ["camera", "lidar", "radar"])
@pytest.mark.parametrize("invalid", [False, True])
def test_every_participating_sensor_must_be_valid(sensor: str, invalid: bool) -> None:
    poses = _symmetric_poses()  # [2,4,4]
    bad = torch.eye(4)  # [4,4]
    bad[0, 0] = -1  # [] invalid reflection
    rig = {
        "camera_to_rig": dict(zip(["a", "b"], poses.tolist())),
        "lidar_to_rig": torch.eye(4).tolist(),
        "radar_to_rig": torch.eye(4).tolist(),
    }
    value = bad.tolist() if invalid else None
    if sensor == "camera":
        rig["camera_to_rig"]["b"] = value
    else:
        rig[f"{sensor}_to_rig"] = value
    decision = resolve_sample_start_poses(
        {"camera_keys": ["a", "b"], "rig_geometry": rig}, num_views=2, has_lidar=True, has_radar=True
    )
    assert decision.poses is None
    assert decision.reason == f"{'invalid' if invalid else 'missing'}_{sensor}_pose"
    if sensor != "camera":
        cameras = resolve_sample_start_poses(
            {"camera_keys": ["a", "b"], "rig_geometry": rig}, num_views=2
        ).poses  # [V,4,4] or None
        assert cameras is not None
        assert torch.equal(cameras, poses)


def test_one_camera_with_lidar_keeps_relative_geometry() -> None:
    pose = _surround_poses()[1]  # [4,4]
    rig = {"camera_to_rig": {"front": pose.tolist()}, "lidar_to_rig": torch.eye(4).tolist()}
    result = resolve_sample_start_poses(
        {"camera_keys": ["front"], "rig_geometry": rig}, num_views=1, has_lidar=True
    ).poses
    assert result is not None
    assert torch.equal(result[0], pose)
    assert torch.equal(result[1], torch.eye(4))
