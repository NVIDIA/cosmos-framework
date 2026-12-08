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

"""Key and value projections with learned low-rank corrections for generation attention."""

import math

import torch
import torch.nn.functional as F
from torch import nn


class ComplementaryKVLinear(nn.Linear):
    """Apply a linear projection with effective weight ``weight + delta_lambda * (A @ B)``.

    For H heads of width d, per-head rank r and input width D, A has shape [H*d,H*r]
    and B has shape [H*r,D]. Each output head can use all rows of B. Checkpoints store
    the base projection as ``weight`` and the factors as ``delta_a.weight`` and ``delta_b.weight``.
    """

    head_dim: int
    delta_rank: int
    delta_lambda: float
    delta_a: nn.Linear
    delta_b: nn.Linear

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        head_dim: int,
        rank: int,
        delta_lambda: float,
        bias: bool = False,
    ) -> None:
        if not isinstance(rank, int) or isinstance(rank, bool) or not 0 < rank <= in_features:
            raise ValueError("delta rank must be a positive integer no larger than input width")
        if not math.isfinite(delta_lambda) or delta_lambda == 0:
            raise ValueError("delta lambda must be finite and nonzero")
        if out_features % head_dim:
            raise ValueError("output width must be divisible by head_dim")
        super().__init__(in_features, out_features, bias=bias)
        self.head_dim = head_dim
        self.delta_rank = rank
        self.delta_lambda = delta_lambda
        heads = out_features // head_dim
        self.delta_a = nn.Linear(
            heads * rank, out_features, bias=False, device=self.weight.device, dtype=self.weight.dtype
        )
        self.delta_b = nn.Linear(
            in_features, heads * rank, bias=False, device=self.weight.device, dtype=self.weight.dtype
        )
        nn.init.zeros_(self.delta_a.weight)
        nn.init.zeros_(self.delta_b.weight)

    @property
    def delta_a_weight(self) -> torch.Tensor:  # [H*d,H*r]
        return self.delta_a.weight

    @property
    def delta_b_weight(self) -> torch.Tensor:  # [H*r,D]
        return self.delta_b.weight

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # [...,D] -> [...,H*d]
        delta = self.delta_a_weight @ self.delta_b_weight  # [H*d,D]
        effective_weight = self.weight + self.delta_lambda * delta  # [H*d,D]
        return F.linear(input, effective_weight, self.bias)  # [...,H*d]
