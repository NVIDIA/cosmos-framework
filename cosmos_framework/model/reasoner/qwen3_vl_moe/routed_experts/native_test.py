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

"""The opt-in ``fp32_weighting`` path of the native experts (fp32 weighting and top-k sums)."""

import pytest
import torch
import torch.nn.functional as F

from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts import native
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.interface import MoEExperts
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.native import _WeightedSwiGLU

pytestmark = pytest.mark.L0


@pytest.mark.CPU
def test_weighted_swiglu_rounds_once_and_follows_megatron_backward() -> None:
    torch.manual_seed(0)
    gate_up = (torch.randn(32, 2 * 8) * 3).to(torch.bfloat16).requires_grad_(True)
    weights = torch.rand(32, requires_grad=True)  # fp32 routing weights
    grad = torch.randn(32, 8).to(torch.bfloat16)
    output = _WeightedSwiGLU.apply(gate_up, weights)
    gate, up = gate_up.detach().float().chunk(2, dim=-1)
    assert output.dtype == torch.bfloat16
    assert torch.equal(output, (F.silu(gate) * up * weights.detach()[:, None]).to(torch.bfloat16))

    output.backward(grad)
    # Megatron weighted_swiglu_back: swiglu_back(g * w, y) and sum(swiglu(y) * g) per row, in fp64 here.
    g, w = grad.double(), weights.detach().double()[:, None]
    gate64, up64 = gate.double(), up.double()
    sigmoid = torch.sigmoid(gate64)
    expected_input = torch.cat(((g * w) * sigmoid * (1 + gate64 * (1 - sigmoid)) * up64, (g * w) * F.silu(gate64)), -1)
    expected_weights = (F.silu(gate64) * up64 * g).sum(-1)
    torch.testing.assert_close(gate_up.grad.double(), expected_input, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(weights.grad.double(), expected_weights, rtol=1e-5, atol=1e-5)
    assert weights.grad.dtype == torch.float32


@pytest.mark.GPU
@pytest.mark.skipif(not torch.cuda.is_available(), reason="grouped_mm builds its permutation on CUDA")
def test_fp32_weighting_sums_each_tokens_top_k_rows_in_fp32(monkeypatch: pytest.MonkeyPatch) -> None:
    """Combine and dispatch-backward add a token's top-k rows in fp32 and round once.

    The experts are replaced by ``row * score`` (bf16), so each token's rows are known exactly;
    the fp32 atomic adds may run in any order, hence one bf16 step of tolerance.
    """
    torch.manual_seed(1)
    tokens, dim, experts, top_k = 64, 32, 8, 4
    monkeypatch.setattr(
        native,
        "_run_experts_grouped_mm",
        lambda gate_up, down, act, rows, counts, scores, fp32_weighting: rows * scores.unsqueeze(-1).to(rows.dtype),
    )
    hidden = (torch.randn(tokens, dim, device="cuda") * 4).to(torch.bfloat16).requires_grad_(True)
    indices = torch.stack([torch.randperm(experts, device="cuda")[:top_k] for _ in range(tokens)])  # [T,K]
    scores = torch.rand(tokens, top_k, device="cuda")  # [T,K]
    mask = torch.ones(tokens, dtype=torch.bool, device="cuda")
    mask[-5:] = False  # padding tokens route nowhere
    counts = torch.bincount(indices[mask].flatten(), minlength=experts).to(torch.int32)
    weights = torch.empty(experts, 1, 1, device="cuda", dtype=torch.bfloat16)
    output = native.grouped_mm(weights, weights, F.silu, hidden, scores, indices, counts, mask, fp32_weighting=True)
    grad = torch.randn(tokens, dim, device="cuda").to(torch.bfloat16)
    output.backward(grad)

    bf16_scores = scores.to(torch.bfloat16).unsqueeze(-1)  # [T,K,1]
    rows = hidden.detach().unsqueeze(1) * bf16_scores  # [T,K,D] bf16, as the stub computes them
    expected = torch.where(mask[:, None], rows.float().sum(dim=1), 0.0).to(torch.bfloat16)  # [T,D]
    row_grads = grad.unsqueeze(1) * bf16_scores  # [T,K,D] bf16
    expected_grad = torch.where(mask[:, None], row_grads.float().sum(dim=1), 0.0).to(torch.bfloat16)  # [T,D]
    torch.testing.assert_close(output, expected, rtol=2**-7, atol=0)
    torch.testing.assert_close(hidden.grad, expected_grad, rtol=2**-7, atol=0)


@pytest.mark.CPU
def test_fp32_weighting_requires_silu() -> None:
    with pytest.raises(ValueError, match="silu"):
        MoEExperts(hidden_size=8, intermediate_size=4, num_experts=4, top_k=2, activation="gelu", fp32_weighting=True)
    assert MoEExperts(hidden_size=8, intermediate_size=4, num_experts=4, top_k=2).fp32_weighting is False


@pytest.mark.GPU
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA for the grouped-GEMM experts")
def test_fp32_weighting_tracks_an_fp32_reference_more_closely() -> None:
    torch.manual_seed(2)
    experts = {
        flag: MoEExperts(hidden_size=128, intermediate_size=64, num_experts=8, top_k=4, fp32_weighting=flag)
        for flag in (False, True)
    }
    experts[False].init_weights(torch.device("cuda"))
    experts[True].load_state_dict(experts[False].state_dict())
    hidden = torch.randn(512, 128, device="cuda", dtype=torch.bfloat16)
    indices = torch.stack([torch.randperm(8, device="cuda")[:4] for _ in range(512)])  # distinct per token
    scores = torch.rand(512, 4, device="cuda")
    counts = torch.bincount(indices.flatten(), minlength=8).to(torch.int32)
    outputs = {}
    for flag, module in experts.items():
        module = module.to("cuda", torch.bfloat16).train()
        outputs[flag] = module(hidden, scores, indices, counts).float()

    gate_up, down = experts[True].gate_up_proj.float(), experts[True].down_proj.float()  # [E,2I,D], [E,D,I]
    reference = torch.zeros(512, 128, device="cuda")
    for slot in range(4):
        expert = indices[:, slot]
        gate, up = torch.einsum("nd,nid->ni", hidden.float(), gate_up[expert]).chunk(2, dim=-1)
        reference += scores[:, slot, None] * torch.einsum("ni,ndi->nd", F.silu(gate) * up, down[expert])
    error = {flag: (output - reference).abs().mean().item() for flag, output in outputs.items()}
    assert error[True] < error[False]
