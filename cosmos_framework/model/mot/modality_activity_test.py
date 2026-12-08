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

"""Tests for explicit modality parameter activity metadata."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from cosmos_framework.data.sequence_packing.common.modality import MODALITIES, ModalityData
from cosmos_framework.data.sequence_packing.common.sequence import PackedSequence
from cosmos_framework.model.mot.modality_activity import (
    ParameterActivityRequirement,
    collect_modality_parameter_activity,
    packed_modality_activity,
    register_modality_module_activity,
    register_modality_parameter_activity,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


class _ActivityOwner(nn.Module):
    vae2llm: nn.Linear
    image_modality_embed: nn.Parameter
    rig_view_embed: nn.Embedding

    def __init__(self) -> None:
        super().__init__()
        self.vae2llm = nn.Linear(2, 2, bias=False)
        register_modality_module_activity(
            self,
            "vae2llm",
            modality="vision",
            requirement=ParameterActivityRequirement.INPUT_PRESENT,
        )
        self.image_modality_embed = nn.Parameter(torch.ones(2))  # [2]
        register_modality_parameter_activity(
            self,
            "image_modality_embed",
            modality="image",
            requirement=ParameterActivityRequirement.INPUT_PRESENT,
        )
        self.rig_view_embed = nn.Embedding(2, 2)
        register_modality_module_activity(
            self,
            "rig_view_embed",
            modality=("vision", "lidar"),
            requirement=ParameterActivityRequirement.INPUT_PRESENT,
        )


def _modality_data(*, has_target: bool) -> ModalityData:
    mse_loss_indexes = torch.arange(1) if has_target else torch.empty(0, dtype=torch.long)  # [N_noisy]
    return ModalityData(
        tokens=[torch.zeros(1)],  # list of [N]
        mse_loss_indexes=mse_loss_indexes,
    )


def test_packed_modality_activity_covers_canonical_modalities() -> None:
    packed = PackedSequence(
        vision=_modality_data(has_target=True),
        action=_modality_data(has_target=False),
        sound=_modality_data(has_target=True),
    )

    input_presence, target_presence = packed_modality_activity(
        packed,
        vision_is_image=[True, False],
        is_image_batch=False,
    )

    assert tuple(input_presence) == MODALITIES
    assert tuple(target_presence) == MODALITIES
    assert input_presence == {
        "image": True,
        "video": True,
        "action": True,
        "sound": True,
        "lidar": False,
        "radar": False,
    }
    assert target_presence == {
        "image": True,
        "video": True,
        "action": False,
        "sound": True,
        "lidar": False,
        "radar": False,
    }


def test_packed_modality_activity_treats_missing_optional_fields_as_absent() -> None:
    packed = SimpleNamespace(vision=None)

    input_presence, target_presence = packed_modality_activity(
        packed,
        vision_is_image=None,
        is_image_batch=False,
    )

    assert input_presence == dict.fromkeys(MODALITIES, False)
    assert target_presence == dict.fromkeys(MODALITIES, False)


def test_metadata_follows_module_replacement() -> None:
    owner = _ActivityOwner()
    replaced_weight = owner.vae2llm.weight
    owner.vae2llm = nn.Linear(2, 3, bias=False)

    activity_by_id = collect_modality_parameter_activity(owner)

    assert id(replaced_weight) not in activity_by_id
    assert activity_by_id[id(owner.vae2llm.weight)].modalities == ("vision",)
    assert activity_by_id[id(owner.vae2llm.weight)].requirement is ParameterActivityRequirement.INPUT_PRESENT
    assert activity_by_id[id(owner.image_modality_embed)].modalities == ("image",)
    assert activity_by_id[id(owner.rig_view_embed.weight)].modalities == ("vision", "lidar")


def test_unregistered_modality_boundary_fails_loudly() -> None:
    owner = nn.Module()
    owner.llm2depth = nn.Linear(2, 2, bias=False)

    with pytest.raises(ValueError, match="missing explicit optimizer-activity metadata"):
        collect_modality_parameter_activity(owner)
