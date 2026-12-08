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

"""Tests for cross-layer representation contracts."""

from typing import Any, get_type_hints

import pytest
import torch

from cosmos_framework.contracts.representation import (
    ModalityDataPort,
    PackedSequencePort,
    SequencePackMetadataPort,
)


class _CompatibleMetadata:
    def matches_layout(
        self,
        sample_lens: list[int],
        split_lens: list[int],
        attn_modes: list[str],
        device: torch.device,
        text_caption_lens: list[list[int]] | None = None,
    ) -> bool:
        del text_caption_lens
        return (
            sample_lens == [5]
            and split_lens == [2, 3]
            and attn_modes == ["causal", "full"]
            and device == torch.device("cpu")
        )

    def as_sequence_pack_fields(self) -> dict[str, Any]:
        return {"max_sample_len": 5, "attn_modes": ["causal", "full"]}


def _consume_metadata(metadata: SequencePackMetadataPort) -> tuple[bool, dict[str, Any]]:
    matches = metadata.matches_layout([5], [2, 3], ["causal", "full"], torch.device("cpu"))
    return matches, metadata.as_sequence_pack_fields()


def test_packed_sequence_exposes_metadata_through_structural_port() -> None:
    """A data-owned value satisfies the port without inheriting a runtime adapter."""
    matches, fields = _consume_metadata(_CompatibleMetadata())

    assert matches
    assert fields == {"max_sample_len": 5, "attn_modes": ["causal", "full"]}
    return_type = get_type_hints(PackedSequencePort.get_sequence_pack_metadata)["return"]
    assert return_type == SequencePackMetadataPort | None


def test_packed_sequence_exposes_existing_model_consumed_metadata() -> None:
    """Removing an existing packed field would break model consumers of the port."""
    hints = get_type_hints(PackedSequencePort)

    assert hints["null_action_supertokens"] is bool
    assert hints["num_action_tokens_per_supertoken"] is int
    assert hints["num_vision_items_per_sample"] == list[int] | None
    assert hints["num_views_per_vision_item"] == list[int] | None
    assert hints["num_lidar_items_per_sample"] == list[int] | None
    assert hints["text_caption_lens"] == list[list[int]]
    assert hints["text_caption_view_ids"] == list[list[int]]


def test_modality_data_exposes_existing_action_domain_ids() -> None:
    """Action consumers receive the concrete representation's per-item domain IDs."""
    assert get_type_hints(ModalityDataPort)["domain_id"] == list[torch.Tensor]


def test_packed_sequence_modality_references_are_read_only_views() -> None:
    """Concrete modality fields satisfy the consumer port without mutable invariance."""
    for field_name in ("vision", "lidar", "action", "sound"):
        descriptor: object = vars(PackedSequencePort)[field_name]
        assert isinstance(descriptor, property)
        assert descriptor.fget is not None
        assert get_type_hints(descriptor.fget)["return"] == ModalityDataPort | None


@pytest.mark.L0
@pytest.mark.CPU
def test_packed_sequence_exposes_the_fields_the_network_reads_at_main_t() -> None:
    """The VFM network at main T also reads the radar stream and the per-item multiview geometry."""
    hints = get_type_hints(PackedSequencePort)

    assert hints["num_radar_items_per_sample"] == list[int] | None
    assert hints["radar_item_sensor_slots"] == list[int] | None  # surround radar: sensor slot per packed item
    assert hints["vision_is_image"] == list[bool] | None
    assert hints["vision_view_ids"] == list[torch.Tensor] | None
    assert hints["rotary_cape_poses_per_sample"] == list[torch.Tensor] | None
    radar: object = vars(PackedSequencePort)["radar"]
    assert isinstance(radar, property)
    assert radar.fset is None
    assert radar.fget is not None
    assert get_type_hints(radar.fget)["return"] == ModalityDataPort | None
