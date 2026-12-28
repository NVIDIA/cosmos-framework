# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import types

import pytest
import torch

from cosmos_framework.data.generator.conditioning.camera_pose_sets import (
    CameraPoseConfig,
    sample_camera_poses_from_batch,
)
from cosmos_framework.model.mot.attention.pose_rotary_cape import camera_pose_per_token

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _pose(x: float) -> torch.Tensor:
    pose = torch.eye(4)  # [4,4]
    pose[0, 3] = x
    return pose


def _packed() -> types.SimpleNamespace:
    """One sample: caption tokens 0..1, two views of 2 tokens each (2..5), one stream of 3 rows (6..8), EOG token 9."""
    return types.SimpleNamespace(
        sequence_length=10,
        text_indexes=torch.tensor([0, 1, 9]),
        sample_lens=[10],
        text_caption_lens=[],
        text_caption_view_ids=[],
        vision=types.SimpleNamespace(token_shapes=[(2, 2, 1)], sequence_indexes=torch.tensor([2, 3, 4, 5])),
        num_views_per_vision_item=[2],
        lidar=None,
        radar=None,
        action=types.SimpleNamespace(token_shapes=[(3, 1, 1)], sequence_indexes=torch.tensor([6, 7, 8])),
        num_views_per_action_item=[1],
        modality_sample_ids={"vision": [0], "action": [0]},
    )


def _batch(**extra: object) -> dict:
    batch = {
        "caption_pose_se3": [_pose(1.0)],
        "camera_start_pose_se3": [torch.stack([_pose(2.0), _pose(3.0)])],
        "action_stream_camera_pose_se3": [_pose(4.0)[None]],
        "sequence_plan": [types.SimpleNamespace(has_action=True)],
    }
    batch.update(extra)
    return batch


def test_every_token_takes_its_cameras_pose() -> None:
    poses = camera_pose_per_token(_packed(), sample_camera_poses_from_batch(_batch(), 1))  # [10,4,4]
    assert poses[:, 0, 3].tolist() == [1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 4.0, 1.0]


def test_per_view_captions_take_their_views_pose() -> None:
    packed = _packed()
    packed.text_caption_lens, packed.text_caption_view_ids = [[1, 1]], [[1, -1]]
    poses = camera_pose_per_token(packed, sample_camera_poses_from_batch(_batch(), 1))
    assert poses[:2, 0, 3].tolist() == [3.0, 1.0]  # a per-view caption, then shared text


def test_missing_poses_fall_back_to_the_identity_only_when_marked() -> None:
    with pytest.warns(RuntimeWarning, match="pose information is missing"):
        sets = sample_camera_poses_from_batch(_batch(camera_pose_available=[False]), 1)
    assert sets == [None]
    assert torch.equal(camera_pose_per_token(_packed(), sets), torch.eye(4).repeat(10, 1, 1))
    with pytest.raises(ValueError, match="incomplete camera pose inputs"):
        sample_camera_poses_from_batch(_batch(action_stream_camera_pose_se3=[None]), 1)


def test_a_single_view_sample_takes_the_identity_under_single_view_mrope() -> None:
    batch = _batch(camera_start_pose_se3=[_pose(2.0)[None]])
    packed = _packed()
    packed.vision = types.SimpleNamespace(token_shapes=[(1, 4, 1)], sequence_indexes=torch.tensor([2, 3, 4, 5]))
    packed.num_views_per_vision_item = [1]
    sets = sample_camera_poses_from_batch(batch, 1, single_view_mrope=True)
    assert torch.equal(camera_pose_per_token(packed, sets), torch.eye(4).repeat(10, 1, 1))


def test_a_batch_without_pose_keys_is_identity_and_the_method_is_validated() -> None:
    assert sample_camera_poses_from_batch({"video": [None, None]}, 2) == [None, None]
    assert CameraPoseConfig().method == "none"
    with pytest.raises(ValueError):
        CameraPoseConfig(method="cape_last_half")


def test_canonical_rejection_disables_cape_even_with_older_pose_fields() -> None:
    record = {"camera_keys": ["left", "right"], "camera_pose_available": False, "sample_cape_poses": None}
    with pytest.warns(RuntimeWarning, match="pose information is missing"):
        assert sample_camera_poses_from_batch(_batch(camera_geometry=[record]), 1) == [None]


def test_canonical_radar_control_and_target_share_their_sensors_pose() -> None:
    record = {
        "camera_keys": ["front"],
        "radar_sensor_names": ["rear", "side"],
        "sample_cape_poses": torch.stack([_pose(1), _pose(2), _pose(3)]),
    }
    (poses,) = sample_camera_poses_from_batch({"camera_geometry": [record]}, 1, radar_counts=[4])
    assert poses is not None and poses.radar is not None
    assert poses.radar[:, 0, 3].tolist() == [2, 2, 3, 3]
