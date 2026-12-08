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

"""CUDA BF16 regressions for the default-off learned-position fast adjoint."""

from __future__ import annotations

from copy import deepcopy

import pytest
import torch

import cosmos_framework.model.tokenizer.visual.uniae.models.modules.transformer.blocks as blocks
from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import SparseTensor
from cosmos_framework.model.tokenizer.visual.uniae.models.modules.transformer.blocks import (
    LearnedPositionEmbedder,
)

pytestmark = [
    pytest.mark.L1,
    pytest.mark.GPU,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for the BF16 fast adjoint"),
]


def _make_grid(height: int, width: int, hidden_size: int) -> SparseTensor:
    """Build one full CUDA BF16 spatial grid."""
    coords = torch.tensor(
        [[0, 0, x_coord, y_coord, 0] for x_coord in range(height) for y_coord in range(width)],
        dtype=torch.int32,
        device="cuda",
    )
    feats = torch.zeros((coords.shape[0], hidden_size), dtype=torch.bfloat16, device="cuda")
    return SparseTensor(feats=feats, coords=coords, has_special_tokens=False)


def _run_backward(
    embedder: LearnedPositionEmbedder,
    sparse: SparseTensor,
    gradient: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return selected position values and the learned-grid gradient."""
    embedder.zero_grad(set_to_none=True)
    output = embedder(sparse).feats
    output.backward(gradient)
    assert embedder.position_embedding.weight.grad is not None
    return output.detach(), embedder.position_embedding.weight.grad.detach().clone()


def test_large_grid_fast_adjoint_preserves_forward_and_bounds_weight_gradient() -> None:
    """The qualifying path keeps values exact and changes only the learned-grid adjoint numerically."""
    torch.manual_seed(47)
    reference = LearnedPositionEmbedder(64, fast_upsample_backward=False).cuda().to(torch.bfloat16)
    candidate = deepcopy(reference)
    candidate.fast_upsample_backward = True
    sparse = _make_grid(96, 96, hidden_size=64)
    gradient = torch.randn_like(sparse.feats)

    reference_output, reference_gradient = _run_backward(reference, sparse, gradient)
    candidate_output, candidate_gradient = _run_backward(candidate, sparse, gradient)

    assert torch.equal(candidate_output, reference_output)
    relative_l2 = torch.linalg.vector_norm(candidate_gradient.float() - reference_gradient.float()) / (
        torch.linalg.vector_norm(reference_gradient.float()).clamp_min(1e-30)
    )
    assert float(relative_l2.item()) < 0.03


def test_small_grid_flag_retains_native_backward(monkeypatch: pytest.MonkeyPatch) -> None:
    """Subthreshold grids must not invoke the numerical fast adjoint."""
    torch.manual_seed(53)
    candidate = LearnedPositionEmbedder(64, fast_upsample_backward=True).cuda().to(torch.bfloat16)
    sparse = _make_grid(32, 32, hidden_size=64)
    gradient = torch.randn_like(sparse.feats)

    def _unexpected_fast_adjoint(*_args: object, **_kwargs: object) -> torch.Tensor:
        raise AssertionError("Subthreshold grid invoked the fast adjoint")

    monkeypatch.setattr(blocks._AntialiasedBilinearResizeWithCustomBackward, "apply", _unexpected_fast_adjoint)
    candidate_output, candidate_gradient = _run_backward(candidate, sparse, gradient)

    assert candidate_output.shape == sparse.feats.shape
    assert torch.isfinite(candidate_gradient).all()
