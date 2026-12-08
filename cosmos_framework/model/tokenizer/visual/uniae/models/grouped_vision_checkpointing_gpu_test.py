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

"""CUDA RNG regression for sparse grouped vision activation checkpoints."""

from __future__ import annotations

from copy import deepcopy

import pytest
import torch

from cosmos_framework.model.tokenizer.visual.uniae.models.grouped_vision_checkpointing_test import (
    _assert_parameter_grads_exact,
    _build_stochastic_stack,
    _make_sample,
)
from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import SparseTensor

pytestmark = [
    pytest.mark.L1,
    pytest.mark.GPU,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for checkpoint RNG validation"),
]


def _run_cuda_backward(
    stack: torch.nn.Module,
    sample: SparseTensor,
    rng_state: torch.Tensor,  # [R]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run one stochastic sparse stack from an exact CUDA RNG state."""
    input_feats = sample.feats.detach().clone().requires_grad_()  # [T,C]
    stack_input = SparseTensor(feats=input_feats, coords=sample.coords.clone())  # [B,*S,C]
    torch.cuda.set_rng_state(rng_state.clone())  # [R]
    stack_output, _ = stack(stack_input)  # [B,*S,C]
    loss = stack_output.feats.square().sum()  # []
    loss.backward()
    assert input_feats.grad is not None
    return (
        stack_output.feats.detach(),  # [T,C]
        loss.detach(),  # []
        input_feats.grad.detach(),  # [T,C]
        torch.cuda.get_rng_state().clone(),  # [R]
    )


def test_sparse_grouped_checkpoint_preserves_cuda_dropout_rng() -> None:
    """Opaque sparse containers must not hide CUDA placement from checkpoint."""
    torch.manual_seed(41)
    reference = _build_stochastic_stack(
        stack_kind="encoder",
        dense_train_backend="disabled",
        checkpoint_group_size=1,
    ).cuda()
    candidate = _build_stochastic_stack(
        stack_kind="encoder",
        dense_train_backend="disabled",
        checkpoint_group_size=4,
    ).cuda()
    candidate.load_state_dict(deepcopy(reference.state_dict()), strict=True)
    sample = _make_sample().to(torch.device("cuda"))
    torch.cuda.manual_seed_all(43)
    initial_rng_state = torch.cuda.get_rng_state().clone()  # [R]

    reference_result = _run_cuda_backward(reference, sample, initial_rng_state)  # [T,C], [], [T,C], [R]
    candidate_result = _run_cuda_backward(candidate, sample, initial_rng_state)  # [T,C], [], [T,C], [R]

    for candidate_tensor, reference_tensor in zip(candidate_result, reference_result, strict=True):
        assert torch.equal(candidate_tensor, reference_tensor)
    _assert_parameter_grads_exact(candidate, reference)
