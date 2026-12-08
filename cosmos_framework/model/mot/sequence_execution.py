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

import torch

from cosmos_framework.model.mot.sequence_pack import SequencePack, get_all_seq_unpadded


class LocalSequenceExecution:
    """The existing no-CP sequence path exposed through the bound execution port."""

    @property
    def sequence_shard_size(self) -> int:
        return 1

    def prepare(
        self,
        input_pack: SequencePack,
        position_ids: torch.Tensor,  # [N] or [3,N]
    ) -> tuple[SequencePack, torch.Tensor]:
        return input_pack, position_ids  # positions: [N] or [3,N]

    def restore(
        self,
        packed_outputs: SequencePack,
        *,
        correct_cp_gradients: bool = False,
        bounded_memory: bool = False,
    ) -> torch.Tensor:
        return get_all_seq_unpadded(packed_outputs)  # [N,D]
