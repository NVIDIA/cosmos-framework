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

"""Concrete cache for Reasoner autoregressive inference."""

from dataclasses import dataclass

import torch


@dataclass
class ReasonerKVCache:
    """Per-layer KV cache for the reasoner-tower autoregressive loop.

    Tensors are stored in the heads-last BSHD layout that
    ``imaginaire.attention.attention`` expects::

        keys[layer_idx]:   [B, T, num_kv_heads, head_dim]
        values[layer_idx]: [B, T, num_kv_heads, head_dim]

    where ``T`` grows monotonically as new tokens are appended each
    decode step.  ``None`` entries indicate an empty cache for that layer
    (set by ``empty()``); the first ``update`` populates them.
    """

    keys: list[torch.Tensor | None]
    values: list[torch.Tensor | None]

    @classmethod
    def empty(cls, num_layers: int) -> "ReasonerKVCache":
        return cls(keys=[None] * num_layers, values=[None] * num_layers)

    @property
    def num_layers(self) -> int:
        return len(self.keys)

    @property
    def seq_len(self) -> int:
        if self.keys[0] is None:
            return 0
        return int(self.keys[0].shape[1])

    def update(
        self,
        layer_idx: int,
        k: torch.Tensor,  # [B,T_new,num_kv_heads,head_dim]
        v: torch.Tensor,  # [B,T_new,num_kv_heads,head_dim]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Append new K/V along the seq dim and return the full cached K/V."""
        cached_k = self.keys[layer_idx]
        cached_v = self.values[layer_idx]
        if cached_k is None or cached_v is None:
            self.keys[layer_idx] = k
            self.values[layer_idx] = v
        else:
            self.keys[layer_idx] = torch.cat([cached_k, k], dim=1)  # [B,T_total,num_kv_heads,head_dim]
            self.values[layer_idx] = torch.cat([cached_v, v], dim=1)  # [B,T_total,num_kv_heads,head_dim]
        return self.keys[layer_idx], self.values[layer_idx]  # type: ignore[return-value]

    def reset(self) -> None:
        for i in range(self.num_layers):
            self.keys[i] = None
            self.values[i] = None
