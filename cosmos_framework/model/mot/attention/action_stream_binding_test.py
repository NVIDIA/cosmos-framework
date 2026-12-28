# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import types

import pytest
import torch

from cosmos_framework.model.mot.attention.action_stream_binding import bind_stream_items
from cosmos_framework.model.mot.attention.multiview_mask import SensorMaskItem

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

STEPS = 4
TIMES = torch.arange(STEPS, dtype=torch.float32) / 15  # [T]


def _droid() -> tuple[types.SimpleNamespace, list[list[SensorMaskItem]]]:
    """DROID: two exterior cameras and a wrist (view 2), the trajectory and gripper streams both mounted on the wrist."""
    packed = types.SimpleNamespace(
        sample_lens=[1],
        lidar=None,
        radar=None,
        sound=None,
        action=types.SimpleNamespace(token_shapes=[(2 * STEPS, 1, 1)], frame_timestamps=[TIMES]),
        modality_sample_ids={"action": [0]},
        num_views_per_action_item=[2],
    )
    camera = SensorMaskItem(
        token_shape=(6, 1, 1),
        condition_mask=torch.zeros(6, dtype=torch.bool),
        num_views=3,
        view_offset=0,
        is_control=False,
        seconds_per_frame=4 / 15,
        caption_access="camera",
    )
    control = SensorMaskItem(
        token_shape=(2 * STEPS, 1, 1),
        condition_mask=torch.tensor([True, False, False, False] * 2),
        num_views=2,
        view_offset=0,
        is_control=True,
        seconds_per_frame=1 / 15,
        caption_access="camera",
        frame_timestamps=TIMES,
        token_role="action",
    )
    return packed, [[camera, control]]


def test_each_stream_becomes_an_action_item_on_its_mount_camera() -> None:
    packed, items = _droid()
    camera, trajectory, gripper = bind_stream_items(packed, items, [(2, 2)], action_pattern="cross_view")[0]

    assert camera is items[0][0]  # the camera-major vision item stays one item
    for stream in (trajectory, gripper):
        assert (stream.view_offset, stream.num_views, stream.token_shape) == (2, 1, (STEPS, 1, 1))
        assert stream.token_role == "action" and stream.is_control
        assert torch.equal(stream.frame_timestamps, TIMES)
        assert stream.condition_mask.tolist() == [True, False, False, False]


@pytest.mark.parametrize("pattern", ["legacy", "own_view", "cross_view"])
def test_a_pack_without_actions_is_left_as_described(pattern: str) -> None:
    packed, items = _droid()
    packed.action, packed.modality_sample_ids = None, {}
    assert bind_stream_items(packed, [items[0][:1]], [()], action_pattern=pattern) == [items[0][:1]]


@pytest.mark.parametrize(
    ("views", "pattern", "match"),
    [
        ([(2, 2)], "legacy", "cross_view' or 'own_view"),
        ([(2,)], "cross_view", "stream blocks"),
        ([(2, 3)], "cross_view", "outside the sample's 3 views"),
    ],
)
def test_what_cannot_be_bound_is_refused(views: list[tuple[int, ...]], pattern: str, match: str) -> None:
    packed, items = _droid()
    with pytest.raises(ValueError, match=match):
        bind_stream_items(packed, items, views, action_pattern=pattern)


def test_bound_streams_need_the_packed_action_timestamps() -> None:
    packed, items = _droid()
    packed.action.frame_timestamps = [None]
    with pytest.raises(ValueError, match="physical action timestamps"):
        bind_stream_items(packed, items, [(2, 2)], action_pattern="cross_view")


@pytest.mark.parametrize("pattern", ["cross_view", "own_view"])
def test_mixed_pack_keeps_unbound_camera_action_blocks(pattern: str) -> None:
    packed, items = _droid()
    packed.sample_lens *= 2
    packed.action.token_shapes *= 2
    packed.action.frame_timestamps *= 2
    packed.modality_sample_ids["action"].append(1)
    packed.num_views_per_action_item *= 2
    bound = bind_stream_items(packed, [items[0], items[0]], [(2, 2), ()], action_pattern=pattern)
    assert [item.view_offset for item in bound[0]] == [0, 2, 2]
    assert bound[1] == items[0]
