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
"""A plain RGB sample on a rig network carries the non-rig view id (legacy T' f7c4262841e, inference.py:2314-2315;
mirrors legacy's test_single_view_rgb_inputs_explicitly_bypass_rig_embeddings). RF-032-4 T'' alignment (section 41.5 (11))."""

from __future__ import annotations

import pytest
import torch

from cosmos_framework.data.generator.conditioning.data_and_condition import GenerationDataClean
from cosmos_framework.data.generator.conditioning.rig_view_embedding import vision_view_ids
from cosmos_framework.trainer.pipelines.mot import multiview_generation

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _plain(batch_size: int, **fields: object) -> GenerationDataClean:
    return GenerationDataClean(
        batch_size=batch_size,
        is_image_batch=False,
        x0_tokens_vision=[torch.zeros(1, 2, 1, 2, 2) for _ in range(batch_size)],
        fps_vision=torch.full((batch_size,), 24.0),
        **fields,
    )


@pytest.mark.parametrize("batch_size", [1, 3])
def test_plain_rgb_samples_on_a_rig_network_get_the_non_rig_singleton(batch_size: int) -> None:
    data = multiview_generation.with_multiview_data(_plain(batch_size), None, num_view_embeddings=12)

    assert data.vision_view_ids is not None
    assert [ids.tolist() for ids in data.vision_view_ids] == [[-1]] * batch_size
    assert all(ids.dtype is torch.long for ids in data.vision_view_ids)
    # The same ids the original's vision_view_ids derives from its singleton -1 batch key (omni_mot_model.py:6186).
    legacy_like = vision_view_ids(
        {"view_indices_selection": torch.full((batch_size, 1), -1, dtype=torch.int64)},
        batch_size=batch_size,
        item_counts=None,
        views_per_item=[1] * batch_size,
        num_embeddings=12,
    )
    assert [ids.tolist() for ids in legacy_like] == [ids.tolist() for ids in data.vision_view_ids]


def test_without_view_embeddings_the_ids_stay_unset() -> None:
    data = multiview_generation.with_multiview_data(_plain(2), None, num_view_embeddings=0)

    assert data.vision_view_ids is None


def test_editing_transfer_and_action_batches_keep_the_original_refusal() -> None:
    editing = _plain(2, num_vision_items_per_sample=[2, 2])
    action = _plain(2, x0_tokens_action=[torch.zeros(1, 4) for _ in range(2)])

    for data in (editing, action):
        assert multiview_generation.with_multiview_data(data, None, num_view_embeddings=12).vision_view_ids is None


def test_the_non_rig_id_adds_no_view_offset() -> None:
    from cosmos_framework.model.mot.network import add_view_embeddings

    torch.manual_seed(0)
    embedding = torch.nn.Embedding(12, 8)
    tokens = torch.randn(6, 8)
    data = multiview_generation.with_multiview_data(_plain(2), None, num_view_embeddings=12)
    assert data.vision_view_ids is not None

    offset = add_view_embeddings(tokens.clone(), [(1, 1, 3), (1, 1, 3)], data.vision_view_ids, embedding)

    assert torch.equal(offset, tokens)
