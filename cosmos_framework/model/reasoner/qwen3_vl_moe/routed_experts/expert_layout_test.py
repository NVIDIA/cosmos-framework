# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Output-first expert storage and recognizing the legacy expert layout.

Loading DCP checkpoints saved in the legacy layout is tested with its planner, in
``checkpoint/expert_layout_test.py``.
"""

import pytest
import torch
from torch import nn

from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.contracts import MoEBackendConfig
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.expert_layout import (
    is_transposed_expert_weight,
)
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.interface import MoEExperts

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

E, D, I, K = 4, 8, 6, 2  # experts, hidden, intermediate, top-k (D != 2I: transposes cannot hide)


class _LegacyExperts(nn.Module):
    """The legacy ``[E,D,2I]`` / ``[E,I,D]`` layout that older checkpoints hold."""

    def __init__(self) -> None:
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.randn(E, D, 2 * I))  # [E,D,2I]
        self.down_proj = nn.Parameter(torch.randn(E, I, D))  # [E,I,D]
        self.act_fn = nn.SiLU()


def test_legacy_layout_is_recognized_by_shape() -> None:
    assert is_transposed_expert_weight("layers.0.mlp.experts.gate_up_proj", (E, D, 2 * I), (E, 2 * I, D))
    assert is_transposed_expert_weight("state.layers.0.mlp.experts.down_proj.exp_avg", (E, I, D), (E, D, I))
    assert not is_transposed_expert_weight("layers.0.mlp.experts.gate_up_proj", (E, 2 * I, D), (E, 2 * I, D))
    assert not is_transposed_expert_weight("layers.0.mlp.down_proj.weight", (I, D), (D, I))  # dense, not stacked
    assert not is_transposed_expert_weight("layers.0.conv.weight", (E, D, I), (E, I, D))  # not an expert weight
    # Square expert matrices look the same in both layouts, so they load as saved.
    assert not is_transposed_expert_weight("experts.gate_up_proj", (E, D, D), (E, D, D))


def _legacy_reference(
    legacy: _LegacyExperts,
    x: torch.Tensor,  # [T,D]
    scores: torch.Tensor,  # [T,K]
    indices: torch.Tensor,  # [T,K]
) -> torch.Tensor:  # [T,D]
    """The routed-experts math on the legacy input-first weights, as older code computed it."""
    routing_weights = scores.new_zeros((x.shape[0], E)).scatter_add(1, indices, scores)  # [T,E]
    output = torch.zeros_like(x)  # [T,D]
    for expert in range(E):
        gate, up = (x @ legacy.gate_up_proj[expert]).chunk(2, dim=-1)  # 2x[T,I]
        expert_output = (legacy.act_fn(gate) * up) @ legacy.down_proj[expert]  # [T,D]
        output = output + expert_output * routing_weights[:, expert, None]  # [T,D]
    return output


def test_output_first_experts_compute_the_legacy_math() -> None:
    """Same forward and gradients as legacy storage (CPU runs the portable reference path).

    In float64 (with fp32 scores), so the two layouts' different reduction orders stay far inside the default
    tolerances while a transposed weight or gradient still fails them.
    """
    torch.manual_seed(0)
    legacy = _LegacyExperts().double()
    experts = MoEExperts(D, I, E, K, backend_config=MoEBackendConfig(backend="native")).double()
    assert experts.gate_up_proj.shape == (E, 2 * I, D) and experts.down_proj.shape == (E, D, I)
    with torch.no_grad():
        experts.gate_up_proj.copy_(legacy.gate_up_proj.mT)
        experts.down_proj.copy_(legacy.down_proj.mT)
    torch.manual_seed(1)
    x = torch.randn(10, D, dtype=torch.float64)
    # fp32 scores, as the routers produce them; the experts weight float64 activations with them.
    scores, indices = torch.topk(torch.softmax(torch.randn(10, E), -1), K, dim=-1)
    counts = torch.bincount(indices.flatten(), minlength=E)
    out = experts(x, scores, indices, counts)
    expected = _legacy_reference(legacy, x, scores, indices)  # [T,D]
    torch.testing.assert_close(out, expected)
    out.square().sum().backward()
    expected.square().sum().backward()
    grads = (experts.gate_up_proj.grad, experts.down_proj.grad, legacy.gate_up_proj.grad, legacy.down_proj.grad)
    gate_up_grad, down_grad, legacy_gate_up_grad, legacy_down_grad = grads
    assert gate_up_grad is not None and down_grad is not None
    assert legacy_gate_up_grad is not None and legacy_down_grad is not None
    torch.testing.assert_close(gate_up_grad, legacy_gate_up_grad.mT)
    torch.testing.assert_close(down_grad, legacy_down_grad.mT)
    # The weight gradient lands in the parameter's own (output-first) layout.
    assert gate_up_grad.stride() == experts.gate_up_proj.stride()
