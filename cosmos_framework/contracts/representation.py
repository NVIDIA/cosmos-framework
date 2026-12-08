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

"""Packed-sequence and conditioning views used across component boundaries."""

from typing import Any, Protocol

import torch

RawBatch = dict[str, Any]
PreparedBatch = dict[str, Any]


class ModalityDataPort(Protocol):
    sequence_indexes: torch.Tensor
    timesteps: torch.Tensor
    mse_loss_indexes: torch.Tensor
    spans: list[Any]
    token_shapes: list[tuple[int, ...]]
    tokens: list[torch.Tensor]
    condition_mask: list[torch.Tensor]
    noisy_frame_indexes: list[torch.Tensor]
    seconds_per_frame: list[float]
    domain_id: list[torch.Tensor]


class SequencePackMetadataPort(Protocol):
    caption_seq_offsets: torch.Tensor | None
    max_caption_len: int
    caption_lens: tuple[tuple[int, ...], ...] | None

    def matches_layout(
        self,
        sample_lens: list[int],
        split_lens: list[int],
        attn_modes: list[str],
        device: torch.device,
        text_caption_lens: list[list[int]] | None = None,
    ) -> bool: ...

    def as_sequence_pack_fields(self) -> dict[str, Any]: ...


class PackedSequencePort(Protocol):
    sample_lens: list[int]
    split_lens: list[int]
    attn_modes: list[str]
    is_image_batch: bool
    uses_single_timestep: bool
    sequence_length: int
    text_ids: torch.Tensor
    text_indexes: torch.Tensor
    position_ids: torch.Tensor
    label_ids: torch.Tensor | None
    ce_loss_indexes: torch.Tensor | None
    ce_loss_weights: torch.Tensor | None
    text_caption_lens: list[list[int]]
    text_caption_view_ids: list[list[int]]
    null_action_supertokens: bool
    num_action_tokens_per_supertoken: int
    vision_item_split_lens: list[list[int]]
    control_weights: list[list[float]] | None
    num_vision_items_per_sample: list[int] | None
    num_views_per_vision_item: list[int] | None
    num_lidar_items_per_sample: list[int] | None
    # The VFM network at main T also reads the radar stream and the per-item multiview geometry.
    num_radar_items_per_sample: list[int] | None
    # Surround radar: the sensor slot of each packed radar item (packing order); None = every item is slot 0.
    radar_item_sensor_slots: list[int] | None
    vision_is_image: list[bool] | None
    vision_view_ids: list[torch.Tensor] | None
    sample_has_sensor_layout: list[bool] | None
    rotary_cape_poses_per_sample: list[torch.Tensor] | None  # each [V + has_lidar,4,4]

    @property
    def vision(self) -> ModalityDataPort | None: ...

    @property
    def lidar(self) -> ModalityDataPort | None: ...

    @property
    def radar(self) -> ModalityDataPort | None: ...

    @property
    def action(self) -> ModalityDataPort | None: ...

    @property
    def sound(self) -> ModalityDataPort | None: ...

    def to_cuda(self) -> None: ...

    def prepare_sequence_pack_metadata(self) -> None: ...

    def get_sequence_pack_metadata(self) -> SequencePackMetadataPort | None: ...


class SequencePlanPort(Protocol):
    has_text: bool
    text_view_ids: list[int] | None
    has_vision: bool
    condition_frame_indexes_vision: list[int]
    condition_view_indexes_vision: list[int]
    has_lidar: bool
    condition_frame_indexes_lidar: list[int]
    has_action: bool
    condition_frame_indexes_action: list[int]
    action_start_frame_offset: int
    has_sound: bool
    condition_frame_indexes_sound: list[int]

    def as_dict(self) -> dict[str, Any]: ...


class ConditioningDataPort(Protocol):
    batch_size: int
    is_image_batch: bool
    raw_state_vision: list[torch.Tensor] | None
    x0_tokens_vision: list[torch.Tensor] | None
    fps_vision: torch.Tensor | None
    temporal_positions_vision: list[torch.Tensor] | None
    num_vision_items_per_sample: list[int] | None
    num_views_per_vision_item: list[int] | None
    raw_state_lidar: list[torch.Tensor] | None
    x0_tokens_lidar: list[torch.Tensor] | None
    fps_lidar: torch.Tensor | None
    num_lidar_items_per_sample: list[int] | None
    raw_state_sound: torch.Tensor | None
    x0_tokens_sound: torch.Tensor | None
    fps_sound: torch.Tensor | None
    raw_state_action: list[torch.Tensor] | None
    x0_tokens_action: list[torch.Tensor] | None
    fps_action: torch.Tensor | None
    action_domain_id: list[torch.Tensor] | None
    action_family: list[str] | None
    raw_action_dim: list[torch.Tensor] | None
    action_valid_mask: list[torch.Tensor] | None
    control_weights: list[list[float]] | None
