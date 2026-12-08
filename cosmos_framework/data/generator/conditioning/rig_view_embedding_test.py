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

"""Physical view IDs survive controls, packing and unconditional text paths."""

import pytest
import torch

from cosmos_framework.configs.base.defaults.multiview_attention import (
    FRONT_RADAR,
    RADAR_VISIBLE_CAMERAS,
)
from cosmos_framework.data.generator.conditioning.rig_view_embedding import (
    build_radar_camera_visibility,
    canonical_camera_ids,
    vision_view_ids,
)
from cosmos_framework.datasets.generator.augmentors.merge_datadict import NonRigVideoMetadata
from cosmos_framework.model.mot.network import add_view_embeddings

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_ids_repeat_per_item_without_renumbering() -> None:
    ids = vision_view_ids(
        {"view_indices_selection": [[8], [2, 5]], "ai_caption": ["", ""]},
        batch_size=2,
        item_counts=[2, 3],
        views_per_item=[1, 1, 2, 2, 2],
        num_embeddings=12,
    )
    assert [item.tolist() for item in ids] == [[8], [8], [2, 5], [2, 5], [2, 5]]


@pytest.mark.parametrize("raw_ids", [None, [[11]], [[-2]], [[-1, 0]], [[-1, -1]], [[]]])
def test_invalid_camera_ids_fail_before_forward(raw_ids: list[list[int]] | None) -> None:
    with pytest.raises(ValueError):
        vision_view_ids(
            {"view_indices_selection": raw_ids}, batch_size=1, item_counts=[2], views_per_item=[1, 1], num_embeddings=12
        )


def test_non_rig_video_has_no_embedding_offset_or_gradient() -> None:
    marker = NonRigVideoMetadata(input_keys=[])
    sample = marker({"ai_caption": "A clear mountain lake."})
    assert sample["ai_caption"] == "A clear mountain lake."
    # Match default tensor collation used for this metadata, including B > 1.
    raw_ids = torch.stack([sample["view_indices_selection"], torch.tensor([8])])  # [B,1]
    ids = vision_view_ids(
        {"view_indices_selection": raw_ids},
        batch_size=2,
        item_counts=[1, 2],
        views_per_item=[1, 1, 1],
        num_embeddings=12,
    )
    assert [item.tolist() for item in ids] == [[-1], [8], [8]]
    embedding = torch.nn.Embedding(12, 3)
    torch.nn.init.constant_(embedding.weight, 7.0)  # [12,D]
    tokens = torch.randn(12, 3, requires_grad=True)  # [N,D]
    actual = add_view_embeddings(tokens.clone(), [(2, 1, 2)] * 3, ids, embedding)  # [N,D]
    torch.testing.assert_close(actual[:4], tokens[:4], rtol=0, atol=0)
    torch.testing.assert_close(actual[4:], tokens[4:] + 7.0)
    actual.sum().backward()
    assert embedding.weight.grad is not None
    assert embedding.weight.grad[:, 0].tolist() == [0, 0, 0, 0, 0, 0, 0, 0, 8, 0, 0, 0]
    torch.testing.assert_close(tokens.grad, torch.ones_like(tokens))


def test_non_rig_metadata_cannot_replace_camera_ids_or_hide_multiview_layout() -> None:
    with pytest.raises(ValueError, match="must not overwrite"):
        NonRigVideoMetadata(input_keys=[])(dict(view_indices_selection=[0]))
    with pytest.raises(ValueError, match="encoded camera count"):
        vision_view_ids(
            {"view_indices_selection": [[-1]]},
            batch_size=1,
            item_counts=[1],
            views_per_item=[2],
            num_embeddings=12,
        )


def test_visibility_table_uses_canonical_camera_ids() -> None:
    visible = canonical_camera_ids(RADAR_VISIBLE_CAMERAS[FRONT_RADAR])
    assert visible == frozenset({0, 1, 5, 6, 7, 8, 9})
    # The rear tele (3) lies outside the radar's view; a non-rig video (-1) names no listed camera.
    table = build_radar_camera_visibility(RADAR_VISIBLE_CAMERAS)
    assert table is not None and table.dtype == torch.bool
    assert table[0, [0, 3, 5, 8, -1]].tolist() == [True, False, True, True, False]
    assert table[1:].all()  # Unlisted radars can see every view, including non-rig RGB.
    with pytest.raises(ValueError, match="not canonical cameras"):
        canonical_camera_ids(["camera_front_wide_120fov", "front_radar"])


def test_radar_visible_cameras_resolve_per_radar_naming_the_config_key() -> None:
    visibility = build_radar_camera_visibility(
        {"radar_corner_rear_right": ["camera_front_wide_120fov"], "radar_corner_front_left": ["camera_rear_tele_30fov"]}
    )
    assert visibility is not None
    assert visibility[[6, 3]][:, [3, 0, 5]].tolist() == [[False, True, False], [True, False, False]]
    assert build_radar_camera_visibility(None) is None
    with pytest.raises(ValueError, match=r"radar_visible_cameras\['front_radar_ars620'\]: \['front_radar'\] are not"):
        build_radar_camera_visibility({FRONT_RADAR: ["camera_front_wide_120fov", "front_radar"]})
