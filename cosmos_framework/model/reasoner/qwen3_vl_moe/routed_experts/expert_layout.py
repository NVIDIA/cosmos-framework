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

"""The stacked MoE expert weight layout, and recognizing weights saved in the legacy layout.

Expert weights are stored output-dimension first, ``gate_up_proj [E,2I,D]`` (gate rows, then up
rows) and ``down_proj [E,D,I]``, in memory, in optimizer state and in checkpoints. Hugging Face
Qwen3-VL-MoE checkpoints, and DCP checkpoints written before this layout, use the transposed
``[E,D,2I]`` / ``[E,I,D]`` layout; the loaders recognize it by shape and transpose on load (the DCP
planner that does so is ``checkpoint.expert_layout.ExpertLayoutLoadPlanner``).

A legacy tensor is one whose last two dims are the model's swapped. When those two dims are equal
the layouts are indistinguishable and the tensor loads as is.
"""

from collections.abc import Sequence

import torch

EXPERT_WEIGHT_NAMES = ("gate_up_proj", "down_proj")


def is_expert_weight(name: str, tensor: torch.Tensor) -> bool:
    """Whether ``name`` (a parameter, or one of its optimizer-state entries) is a stacked expert weight."""
    return tensor.ndim == 3 and any(part in EXPERT_WEIGHT_NAMES for part in name.split("."))


def is_transposed_expert_weight(name: str, shape: Sequence[int], target_shape: Sequence[int]) -> bool:
    """Whether ``name`` of ``shape`` is a stacked expert weight in the other layout of ``target_shape``."""
    saved, target = tuple(shape), tuple(target_shape)
    return (
        len(target) == 3
        and any(part in EXPERT_WEIGHT_NAMES for part in name.split("."))
        and saved != target
        and saved == (target[0], target[2], target[1])
    )


def match_expert_layout(name: str, tensor: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Return ``tensor`` (loaded for ``target``, of the same extent) in ``target``'s expert layout."""
    return tensor.mT if is_transposed_expert_weight(name, tensor.shape, target.shape) else tensor
