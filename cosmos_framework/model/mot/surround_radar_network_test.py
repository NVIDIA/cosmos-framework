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

"""Surround radar in the network: one attention view per radar sensor, the per-sensor embedding, pack validation."""

from __future__ import annotations

import dataclasses

import pytest
import torch
from torch import nn

from cosmos_framework.data.sequence_packing.common.modality import ModalityData
from cosmos_framework.data.sequence_packing.common.sequence import PackedSequence
from cosmos_framework.model.mot.attention.multiview_attention import (
    radar_item_groups,
    radar_sensor_group_counts,
    validate_multiview_pack,
)
from cosmos_framework.model.mot.attention.multiview_mask import (
    build_flex_cudnn_mask,
    build_multiview_flex_metadata,
)
from cosmos_framework.model.mot.attention.multiview_mask_test import _decode


def _stream(token_shapes: list[tuple[int, int, int]]) -> ModalityData:
    return ModalityData(
        tokens=[torch.zeros(1) for _ in token_shapes],
        token_shapes=token_shapes,
        condition_mask=[torch.ones(shape[0]) for shape in token_shapes],
        seconds_per_frame=[0.05 for _ in token_shapes],
    )


def _surround_pack(slots: list[int] | None = (0, 0, 1, 1, 2, 2)) -> PackedSequence:  # type: ignore[assignment]
    """One sample: 2 camera items (2 views), 2 LiDAR items, front + 2 corners as [map, radar] each."""
    return PackedSequence(
        sample_lens=[1],
        vision=_stream([(8, 1, 1), (8, 1, 1)]),
        num_vision_items_per_sample=[2],
        num_views_per_vision_item=[2, 2],
        lidar=_stream([(3, 1, 1), (3, 1, 1)]),
        num_lidar_items_per_sample=[2],
        radar=_stream([(5, 1, 2)] * 6),
        num_radar_items_per_sample=[6],
        radar_item_sensor_slots=None if slots is None else list(slots),
    )


@pytest.mark.L0
@pytest.mark.CPU
def test_groups_mark_controls_and_slots_per_sensor() -> None:
    pack = _surround_pack()
    assert radar_item_groups(pack, [6]) == ([True, False] * 3, [0, 0, 1, 1, 2, 2])
    assert radar_sensor_group_counts([0, 0, 1, 1, 2, 2], [6]) == [2]
    # Without slots: one radar, every item but the last a control.
    assert radar_item_groups(_surround_pack(None), [6]) == ([True] * 5 + [False], [0] * 6)


@pytest.mark.L0
@pytest.mark.CPU
def test_validation_bounds_items_per_sensor_not_per_stream() -> None:
    validate_multiview_pack(_surround_pack())
    with pytest.raises(ValueError, match="0, 1 or 2"):
        validate_multiview_pack(_surround_pack(None))  # six items of one radar is not a multiview layout
    with pytest.raises(ValueError, match="0, 1 or 2"):
        validate_multiview_pack(_surround_pack([0, 0, 0, 1, 1, 1]))


@pytest.mark.L0
@pytest.mark.CPU
def test_each_radar_sensor_is_its_own_view_after_the_lidar() -> None:
    pytest.importorskip("transformers", reason="cosmos3_vfm_network requires the Cosmos3 network dependencies.")
    from cosmos_framework.model.mot.network import _multiview_sensor_mask_items

    items = _multiview_sensor_mask_items(_surround_pack())[0]
    radar = [item for item in items if item.is_radar]
    # Cameras on views 0-1, LiDAR on 2, the front on 3 and the corners on 4 and 5.
    assert [item.view_offset for item in radar] == [3, 3, 4, 4, 5, 5]
    assert [item.is_control for item in radar] == [True, False] * 3
    lidar = [item for item in items if not item.is_radar and item.caption_access != "camera"]
    assert {item.view_offset for item in lidar} == {2}


@pytest.mark.L0
@pytest.mark.CPU
def test_sensor_embedding_marks_every_token_of_its_sensor_and_follows_the_cp_shard() -> None:
    pytest.importorskip("transformers", reason="cosmos3_vfm_network requires the Cosmos3 network dependencies.")
    from cosmos_framework.model.mot.network import radar_sensor_token_embeddings

    embedding = nn.Embedding(3, 4)
    with torch.no_grad():
        embedding.weight.copy_(torch.arange(3, dtype=torch.float32)[:, None].expand(3, 4))
    shapes = [(2, 1, 2), (2, 1, 2), (1, 1, 3)]  # 4 + 4 + 3 tokens
    rows = radar_sensor_token_embeddings(shapes, [0, 1, 2], embedding)  # [11,4]
    assert rows[:, 0].tolist() == [0.0] * 4 + [1.0] * 4 + [2.0] * 3
    local = radar_sensor_token_embeddings(shapes, [0, 1, 2], embedding, token_rows=torch.tensor([3, 4, 10]))
    assert local[:, 0].tolist() == [0.0, 1.0, 2.0]
    # A front-only pack: slot 0 everywhere; a zero-initialised table adds nothing.
    assert radar_sensor_token_embeddings(shapes, None, embedding)[:, 0].eq(0).all()
    with pytest.raises(ValueError, match="outside"):
        radar_sensor_token_embeddings(shapes, [0, 1, 3], embedding)
    with pytest.raises(ValueError, match="slots for"):
        radar_sensor_token_embeddings(shapes, [0, 1], embedding)


@pytest.mark.L0
@pytest.mark.CPU
def test_network_config_takes_the_slot_count() -> None:
    pytest.importorskip("transformers", reason="cosmos3_vfm_network requires the Cosmos3 network dependencies.")
    from cosmos_framework.configs.base.defaults.multiview_attention import (
        MultiviewAttentionConfig,
        MultiviewAttentionMaskConfig,
    )
    from cosmos_framework.model.mot.network import Cosmos3VFMNetworkConfig

    assert Cosmos3VFMNetworkConfig(radar_sensor_embedding_slots=5).radar_sensor_embedding_slots == 5
    assert Cosmos3VFMNetworkConfig().radar_sensor_embedding_slots == 0
    Cosmos3VFMNetworkConfig(
        radar_sensor_embedding_slots=5,
        multiview_attention_config=MultiviewAttentionConfig(
            mask=MultiviewAttentionMaskConfig(
                radar_visible_cameras={"front_radar_ars620": ["camera_front_wide_120fov"]}
            )
        ),
    )
    with pytest.raises(ValueError, match=">= 0"):
        Cosmos3VFMNetworkConfig(radar_sensor_embedding_slots=-1)


@pytest.mark.L0
@pytest.mark.CPU
def test_corner_scan_times_reach_the_mask_items_and_the_front_stays_on_its_grid() -> None:
    pytest.importorskip("transformers", reason="cosmos3_vfm_network requires the Cosmos3 network dependencies.")
    from cosmos_framework.model.mot.network import _multiview_sensor_mask_items

    pack = _surround_pack()
    seconds = torch.tensor([-0.02, 0.031, 0.079, 0.131, 0.18])
    assert pack.radar is not None
    # As the packer leaves them (main's per-item scan times): None for the front's pair, measured for each corner.
    pack.radar.frame_timestamps = [None, None] + [seconds.clone() for _ in range(4)]
    radar = [item for item in _multiview_sensor_mask_items(pack)[0] if item.is_radar]
    assert [item.frame_timestamps is None for item in radar] == [True, True, False, False, False, False]
    torch.testing.assert_close(radar[3].frame_timestamps, seconds)


@pytest.mark.L0
@pytest.mark.CPU
def test_the_front_camera_list_is_not_applied_to_a_corner() -> None:
    pytest.importorskip("transformers", reason="cosmos3_vfm_network requires the Cosmos3 network dependencies.")
    from cosmos_framework.model.mot.network import _multiview_sensor_mask_items

    # Reorder the physical slots. The first camera is hidden from slot 6 and the second from
    # slots 6 and 3. Slot 0 has no restriction in this pack.
    pack = _surround_pack([6, 6, 0, 0, 3, 3])
    pack.vision_view_ids = [torch.tensor([5, 0])] * 2  # list[[V]], selected in non-canonical order
    visible = torch.ones(7, 12, dtype=torch.bool)  # [R,V+1]
    visible[6, [5, 0]] = False
    visible[3, 0] = False
    items = _multiview_sensor_mask_items(pack, radar_camera_rule=True)[0]
    assert [item.radar_sensor_slot for item in items if item.is_radar] == [6, 6, 0, 0, 3, 3]
    assert [item.camera_ids.tolist() for item in items[:2] if item.camera_ids is not None] == [[5, 0]] * 2

    length = sum(item.num_tokens for item in items)
    metadata = build_multiview_flex_metadata(
        gen_seq_len=length,
        full_q_offsets=torch.tensor([0, length]),
        und_seq_len=0,
        causal_offsets=None,
        attention_scope="decomposed",
        decomposed_temporal_window_seconds=(-0.4, 0.0),
        radar_camera_visibility=visible,
        sensor_mask_items=[items],
        caption_mask_items=None,
        device=torch.device("cpu"),
        includes_first_frame=True,
    )
    unrestricted = dataclasses.replace(metadata, radar_id=None, camera_id=None, radar_camera_visibility=None)
    baseline = _decode(build_flex_cudnn_mask(unrestricted), length)
    actual = _decode(build_flex_cudnn_mask(metadata), length)
    views = metadata.view_id
    expected = baseline.clone()
    # Camera views 0 and 1, LiDAR view 2, radar views at 3 + physical slot.
    for radar_slot, camera in ((6, 0), (6, 1), (3, 1)):
        radar_rows = views == 3 + radar_slot
        camera_rows = views == camera
        radar_to_camera = radar_rows[:, None] & camera_rows[None, :]
        assert baseline[radar_to_camera].any() and baseline[radar_to_camera.T].any()
        expected[radar_to_camera | radar_to_camera.T] = False
    torch.testing.assert_close(actual, expected)

    # Front only (no sensor slots): the rule applies as before.
    front = _surround_pack(None)
    front.radar = _stream([(5, 1, 2)] * 2)
    front.num_radar_items_per_sample = [2]
    front.vision_view_ids = pack.vision_view_ids
    _multiview_sensor_mask_items(front, radar_camera_rule=True)


@pytest.mark.L0
@pytest.mark.CPU
def test_maskless_geometry_gives_each_radar_sensor_its_own_axis() -> None:
    from cosmos_framework.model.mot.network_test import _multiview_maskless_geometry_for_test

    # Builds without error: every radar view offset (front 3, corners 4 and 5) maps onto an axis.
    _multiview_maskless_geometry_for_test(_surround_pack())


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("geometry", [None, "rotary_cape"])
def test_surround_pack_without_sensor_embeddings_requires_cape(geometry: str | None) -> None:
    """Corner radar can use its physical pose in place of a learned sensor embedding."""
    pytest.importorskip("transformers", reason="cosmos3_vfm_network requires the Cosmos3 network dependencies.")
    from types import SimpleNamespace
    from unittest.mock import Mock

    from cosmos_framework.model.mot.network import Cosmos3VFMNetwork

    encode_grid = Mock()
    no_table = SimpleNamespace(
        config=SimpleNamespace(multiview_attention_config=SimpleNamespace(geometry_position_encoding=geometry)),
        radar2llm=nn.Identity(),
        radar_patch_spatial_hw=(1, 1),
        radar_latent_channel=4,
        _encode_grid_stream=encode_grid,
    )
    pack = _surround_pack([3, 3, 6, 6, 0, 0])
    if geometry is None:
        with pytest.raises(ValueError, match="radar_sensor_embedding_slots"):
            Cosmos3VFMNetwork._encode_radar(no_table, pack, None, torch.float32, None, None)  # type: ignore[arg-type]
    else:
        Cosmos3VFMNetwork._encode_radar(no_table, pack, None, torch.float32, None, None)  # type: ignore[arg-type]
        encode_grid.assert_called_once()
        assert encode_grid.call_args.kwargs["modality_embed"] is None
