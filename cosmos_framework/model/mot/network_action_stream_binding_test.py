# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The network's mask items for a typed-stream pack straight from the packer: each stream bound to its mount camera with
its physical action clock under A / B; a pack without stream views keeps the default description."""

import pytest
import torch

from cosmos_framework.data.generator.conditioning.data_and_condition import GenerationDataClean
from cosmos_framework.data.sequence_packing import SequencePlan
from cosmos_framework.data.sequence_packing.generator.packers import pack_input_sequence
from cosmos_framework.model.mot.network import Cosmos3VFMNetwork

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

STEPS = 5  # action steps per stream
FPS = 15.0


def _pack(stream_views: list[tuple[int, ...]] | None, *, visual_control: bool = False):
    """Two samples of two camera-major views: DROID-like (two streams on view 1) and one stream on view 0, CAM UVA's
    actions from frame 0."""
    streams = [2, 1]
    data = GenerationDataClean(
        batch_size=2,
        is_image_batch=False,
        x0_tokens_vision=[torch.randn(1, 2, 2 * 2, 4, 4), torch.randn(1, 2, 2 * 2, 4, 4)],  # list[[1,C,V*T,H,W]]
        fps_vision=torch.tensor([FPS, FPS]),  # [B]
        num_views_per_vision_item=[2, 2],
        x0_tokens_action=[torch.randn(count * STEPS, 9) for count in streams],  # list[[S*T,9]]
        fps_action=torch.tensor([FPS, FPS]),  # [B_action]
        num_views_per_action_item=streams,
        action_stream_views=stream_views,
    )
    if visual_control:
        data.num_vision_items_per_sample = [2, 1]
        data.num_views_per_vision_item = [2, 2, 2]
        assert data.x0_tokens_vision is not None
        data.x0_tokens_vision.insert(0, torch.randn_like(data.x0_tokens_vision[0]))
    plans = [
        SequencePlan(
            has_text=True,
            has_vision=True,
            condition_frame_indexes_vision=[0],
            has_action=True,
            condition_frame_indexes_action=[0],
            action_start_frame_offset=0,
        )
        for _ in range(2)
    ]
    return pack_input_sequence(
        plans,
        [[10, 11], [12]],
        data,
        torch.zeros(2),
        special_tokens={"eos_token_id": 1, "start_of_generation": 2, "end_of_generation": 3},
        latent_patch_size=2,
        action_dim=9,
        sound_base_temporal_compression_factor=1,
        lidar_temporal_compression_factor=1,
        radar_temporal_compression_factor=1,
    )


@pytest.mark.parametrize("pattern", ["cross_view", "own_view"])
def test_each_stream_is_bound_to_its_mount_with_its_physical_clock(pattern: str) -> None:
    packed = _pack([(1, 1), (0,)])
    items = Cosmos3VFMNetwork._multiview_sensor_mask_items(None, packed, action_pattern=pattern)  # type: ignore[arg-type]

    times = torch.arange(STEPS, dtype=torch.float32) / FPS  # actions from frame 0
    for sample, mounts in enumerate([(1, 1), (0,)]):
        camera, *bound = items[sample]
        assert camera.num_views == 2 and camera.token_role == "sensor"
        assert [stream.view_offset for stream in bound] == list(mounts)
        for stream in bound:
            assert stream.token_role == "action" and stream.num_views == 1
            assert stream.token_shape == (STEPS, 1, 1)
            assert torch.allclose(stream.frame_timestamps, times)


def test_a_pack_without_stream_views_keeps_the_default_description() -> None:
    packed = _pack(None)
    items = Cosmos3VFMNetwork._multiview_sensor_mask_items(None, packed, action_pattern="cross_view")  # type: ignore[arg-type]
    assert [[item.num_views for item in sample] for sample in items] == [[2, 2], [2, 1]]
    assert items[0][1].token_role == "action"


def test_whole_item_rewrite_removes_only_the_absorbed_stream_mounts() -> None:
    from cosmos_framework.model.mot.network import _samples_without_layout_as_whole_items

    packed = _pack([(1, 1), (0,)])
    rewritten = _samples_without_layout_as_whole_items(packed, [True, False])
    assert rewritten.action_stream_views == [(1, 1), ()]
    assert rewritten.num_views_per_action_item == [2]


@pytest.mark.parametrize("pattern", ["cross_view", "own_view"])
def test_bound_streams_preserve_visual_control_and_target(pattern: str) -> None:
    packed = _pack([(1, 1), (0,)], visual_control=True)
    items = Cosmos3VFMNetwork._multiview_sensor_mask_items(None, packed, action_pattern=pattern)  # type: ignore[arg-type]

    hint, target, trajectory, gripper = items[0]
    assert hint.is_control and not target.is_control
    assert hint.num_views == target.num_views == 2
    assert hint.token_role == target.token_role == "sensor"
    assert trajectory.view_offset == gripper.view_offset == 1
    assert trajectory.token_role == gripper.token_role == "action"
    assert [item.view_offset for item in items[1]] == [0, 0]
