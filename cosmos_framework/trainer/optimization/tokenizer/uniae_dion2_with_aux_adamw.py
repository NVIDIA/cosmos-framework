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

"""Tokenizer-local correctness adapter for the shared Dion2 optimizer."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torch.distributed.tensor import DTensor

from cosmos_framework.trainer.optimization.dion2_with_aux_adamw import (
    Dion2WithAuxAdamW as SharedDion2WithAuxAdamW,
)


class Dion2WithAuxAdamW(SharedDion2WithAuxAdamW):
    """Adapt shared Dion2 for tokenizer checkpointing and exact Muon parity."""

    def _process_dion2_batch(self, batch: list[nn.Parameter]) -> None:
        """Reject a mathematically invalid shard-local DTensor update."""
        is_sharded_dtensor = isinstance(batch[0], DTensor) and self._world_size > 1
        if is_sharded_dtensor and not self.use_distributed:
            raise RuntimeError(
                "Tokenizer Dion2 received sharded DTensor parameters with use_distributed=False. "
                "Shard-local Newton-Schulz is not equivalent to orthogonalizing the global matrix; "
                "enable distributed mode or use replicated/plain parameters."
            )
        super()._process_dion2_batch(batch)

    def _select_submatrix(
        self,
        tensor: torch.Tensor,
        state: dict[str, Any],
        shard_dim: int,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Keep full-matrix pre-NS input FP32 until the compiled Muon kernel."""
        if self.fraction == 1.0:
            # Muon passes its FP32 pre-NS value into the compiled kernel, which
            # performs the BF16 conversion internally. Casting here changes the
            # Inductor graph and produces different BF16 updates on GB200.
            return tensor, None  # [M,N], no selected indices
        return super()._select_submatrix(tensor, state, shard_dim)  # [K,N] or [M,K], [K]

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Load state and rebind Dion2's parameter-to-group cache."""
        super().load_state_dict(state_dict)

        # Optimizer.load_state_dict replaces every parameter-group dictionary.
        # Rebind Dion2's per-parameter LR/weight-decay cache so direct and legacy
        # tokenizer checkpoint loads use restored rather than construction-time
        # hyperparameters. The tokenizer DCP adapter also does this defensively.
        self._param_group_map = {id(parameter): group for group in self.param_groups for parameter in group["params"]}
