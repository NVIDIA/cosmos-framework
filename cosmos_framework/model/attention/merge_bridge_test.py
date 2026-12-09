# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# -----------------------------------------------------------------------------

import pytest
import torch

from cosmos_framework.model.attention.merge_bridge import MergeAttentionsBridge


@pytest.mark.L0
@pytest.mark.CPU
def test_bridge_uses_inverse_for_output_and_transpose_for_gradient() -> None:
    # Mimic merge_attentions' storage-patching contract without a GPU kernel.
    # A non-orthogonal transform distinguishes the inverse from the transpose.
    inner = torch.randn(3, 2, 4, dtype=torch.float64, requires_grad=True)  # [N,H,D]
    matrix = torch.eye(4, dtype=torch.float64)  # [D,D]
    matrix[0, 3] = 1.5
    inverse_matrix = torch.linalg.inv(matrix)  # [D,D]
    lse = torch.zeros(3, 2, dtype=torch.float64)  # [N,H]

    def forward(out: torch.Tensor, norm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return out @ matrix.T, norm.clone()  # [N,H,D], [N,H]

    def inverse(out: torch.Tensor, norm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return out @ inverse_matrix.T, norm  # [N,H,D], [N,H]

    def gradient(out: torch.Tensor, norm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return out @ matrix, norm  # [N,H,D], [N,H]

    outer, _ = MergeAttentionsBridge.apply(inner, lse, forward, inverse, gradient)  # [N,H,D], [N,H]
    merged = torch.randn_like(outer)  # [N,H,D]
    outer.data.copy_(merged)
    upstream = torch.randn_like(outer)  # [N,H,D]
    outer.backward(upstream)
    torch.testing.assert_close(inner, inverse(merged, lse)[0])
    torch.testing.assert_close(inner.grad, gradient(upstream, lse)[0])
