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

"""Non-owning views of generator model capabilities."""

from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from cosmos_framework.contracts.model import LBLMetadataPort
    from cosmos_framework.contracts.state import ReasonerKVCachePort


class DenoiserAdapter:
    """Expose the native VFM forward without taking ownership of its module."""

    module: torch.nn.Module

    def __init__(self, module: torch.nn.Module) -> None:
        self.module = module

    def forward(
        self,
        packed_seq: Any,
        memory: Any | None = None,
        video_temporal_causal: bool | None = None,
    ) -> dict[str, Any]:
        return self.module(
            packed_seq,
            memory=memory,
            video_temporal_causal=video_temporal_causal,
        )


class MoTTeacherForcedReasonerAdapter:
    """Expose packed teacher-forced MoT forward without owning its wrapper."""

    module: torch.nn.Module

    def __init__(self, module: torch.nn.Module) -> None:
        self.module = module

    def teacher_forced_forward(
        self,
        pack: Any,
        attention_mask: Any,
        position_ids: torch.Tensor,
        natten_metadata_list: list[Any] | None = None,
        memory: Any | None = None,
    ) -> tuple[Any, dict[str, "LBLMetadataPort"]]:
        return self.module(
            pack,
            attention_mask=attention_mask,
            position_ids=position_ids,
            natten_metadata_list=natten_metadata_list,
            memory=memory,
        )


class MoTCachedReasonerAdapter:
    """Expose cached MoT hidden-state forward without owning model or cache."""

    module: torch.nn.Module

    def __init__(self, module: torch.nn.Module) -> None:
        self.module = module

    def cached_hidden_state_forward(
        self,
        input_ids: torch.Tensor | None,
        cache: "ReasonerKVCachePort | None",
        position_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        visual_pos_masks: torch.Tensor | None = None,
        deepstack_visual_embeds: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        return self.module.reasoner_forward(
            input_ids=input_ids,
            cache=cache,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_visual_embeds,
        )
