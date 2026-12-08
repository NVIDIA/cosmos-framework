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

"""Loading DCP checkpoints whose stacked MoE expert weights are saved in the legacy layout.

The model stores expert weights output-dimension first (see
``model.reasoner.qwen3_vl_moe.routed_experts.expert_layout``). DCP checkpoints written before that
layout hold the transposed ``[E,D,2I]`` / ``[E,I,D]`` weights and optimizer state; this planner reads
them into the model's layout. Expert parallelism postdates the legacy layout, so loading a legacy
checkpoint into expert-parallel weights is an error.
"""

from typing import Any

import torch
from torch.distributed.checkpoint import DefaultLoadPlanner, Metadata
from torch.distributed.checkpoint.metadata import TensorStorageMetadata
from torch.distributed.tensor import DTensor

from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.expert_layout import (
    is_transposed_expert_weight,
)


class ExpertLayoutLoadPlanner(DefaultLoadPlanner):
    """``DefaultLoadPlanner`` that also loads legacy-layout expert weights and optimizer state.

    Each legacy entry is read through a transposed view of the target tensor, so the data lands in
    the model's layout and the caller's state dict is unchanged.
    """

    def set_up_planner(
        self, state_dict: dict[str, Any], metadata: Metadata | None = None, is_coordinator: bool = False
    ) -> None:
        super().set_up_planner(state_dict, metadata, is_coordinator)
        if metadata is None:
            return
        views: dict[str, torch.Tensor] = {}
        for name, tensor in self.state_dict.items():
            saved = metadata.state_dict_metadata.get(name)
            if not isinstance(tensor, torch.Tensor) or not isinstance(saved, TensorStorageMetadata):
                continue
            if not is_transposed_expert_weight(name, saved.size, tensor.shape):
                continue
            if isinstance(tensor, DTensor) and "ep" in (tensor.device_mesh.mesh_dim_names or ()):
                raise ValueError(f"{name}: legacy-layout expert checkpoints do not support expert parallelism")
            views[name] = tensor.mT
        if views:
            # A new dict, so the transposed views never reach the caller's state dict.
            self.state_dict = {**self.state_dict, **views}
