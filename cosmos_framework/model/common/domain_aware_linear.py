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

"""Domain-aware linear layer for multi-embodiment robot learning.

This module provides a linear layer with domain-conditioned parameters,
where each domain (embodiment) has its own weight and bias vectors.

Based on the X-VLA implementation:
https://github.com/2toinf/X-VLA/blob/main/models/transformer.py
"""

import math

import torch
import torch.nn.functional as F
from packaging.version import Version
from torch import nn

_USE_PUBLIC_GROUPED_MM = Version(torch.__version__.split("+")[0]).release[:2] >= (2, 10)


class DomainAwareLinear(nn.Module):
    """Linear layer with domain-conditioned parameters (per-sample).

    Each domain has its own weight and bias vectors, stored in embeddings.
    During forward pass, weights are retrieved based on per-sample domain IDs.

    This enables learning domain-specific transformations for different robot
    embodiments while sharing the overall model architecture.
    """

    def __init__(self, input_size: int, output_size: int, num_domains: int = 50) -> None:
        """Initialize the domain-aware linear layer.

        Args:
            input_size: Dimension of input features.
            output_size: Dimension of output features.
            num_domains: Number of domains (embodiments) to support.
        """
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.num_domains = num_domains

        # Store per-domain weights as embeddings: [num_domains, output_size * input_size]
        self.fc = nn.Embedding(num_domains, output_size * input_size)
        # Store per-domain biases as embeddings: [num_domains, output_size]
        self.bias = nn.Embedding(num_domains, output_size)

        self.initialize_action_parameters(1.0 / math.sqrt(self.input_size))

    def initialize_action_parameters(self, std: float) -> None:
        """Apply the shared Cosmos3 action-boundary initialization policy."""
        nn.init.trunc_normal_(self.fc.weight, std=std, a=-3 * std, b=3 * std)  # [N,O*I]
        nn.init.zeros_(self.bias.weight)  # [N,O]

    def forward(self, x: torch.Tensor, domain_id: torch.LongTensor) -> torch.Tensor:
        """Forward pass with domain-specific weights.

        Args:
            x: Input tensor of shape [B, I] or [B, T, I] where B is batch size,
               T is sequence length, and I is input_size.
            domain_id: Domain indices of shape [B], one per sample in the batch.

        Returns:
            Output tensor of shape [B, O] or [B, T, O] where O is output_size.
        """
        if x.numel() == 0:
            # Preserve the input and parameter autograd edges for an empty batch.
            weight = self.fc.weight[0].view(self.input_size, self.output_size)
            return x @ weight + self.bias.weight[0]

        if _USE_PUBLIC_GROUPED_MM and x.is_cuda and x.dtype == torch.bfloat16:
            return self._grouped_linear(x, domain_id)

        batch_size = domain_id.shape[0]
        weight = self.fc(domain_id).view(batch_size, self.input_size, self.output_size)
        bias = self.bias(domain_id).view(batch_size, self.output_size)
        if x.dim() == 2:
            return torch.bmm(x.unsqueeze(1), weight).squeeze(1) + bias
        return torch.bmm(x, weight) + bias.unsqueeze(1)

    def _grouped_linear(self, x: torch.Tensor, domain_id: torch.LongTensor) -> torch.Tensor:
        """Apply each domain projection with one public grouped matrix multiplication."""
        flat_x = x.flatten(0, -2)
        tokens_per_sample = flat_x.shape[0] // domain_id.shape[0]
        flat_domain_id = domain_id.view(-1, 1).expand(-1, tokens_per_sample).reshape(-1)
        # Work around a PyTorch 2.13 Triton bmm_outer_product backward bug that can cause an
        # illegal CUDA memory access for the original per-token bmm. grouped_mm requires each
        # domain's rows to be contiguous, so gather them by domain and scatter the results back.
        permutation = torch.argsort(flat_domain_id)
        sorted_x = torch.gather(flat_x, 0, permutation[:, None].expand(-1, self.input_size))

        counts = torch.histc(flat_domain_id.to(torch.int32), bins=self.num_domains, min=0, max=self.num_domains - 1).to(
            torch.int32
        )
        offsets = torch.cumsum(counts, dim=0, dtype=torch.int32)
        weight = self.fc.weight.view(self.num_domains, self.input_size, self.output_size)
        sorted_output = F.grouped_mm(sorted_x, weight, offs=offsets)
        output = torch.scatter(
            torch.empty_like(sorted_output),
            0,
            permutation[:, None].expand(-1, self.output_size),
            sorted_output,
        )
        output = output + self.bias.weight.index_select(0, flat_domain_id)
        return output.view(*x.shape[:-1], self.output_size)
