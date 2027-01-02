# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The native experts: fp32 score weighting and fp32 top-k sums."""

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from transformers.activations import ACT2FN

from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts import MoEExperts, native
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.contracts import MoEBackendConfig
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.interface import (
    configure_moe_grouped_gemm,
)

pytestmark = pytest.mark.L0


def _weighted_swiglu() -> type[torch.autograd.Function]:
    """The weighted SwiGLU, imported per test: native_kernels imports triton at module scope, and the other CPU tests
    in this file must load without it."""
    pytest.importorskip("triton")
    from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.native_kernels import (
        _WeightedSwiGLU,
    )

    return _WeightedSwiGLU


@pytest.mark.GPU
@pytest.mark.skipif(not torch.cuda.is_available(), reason="the weighted SwiGLU backward runs on CUDA")
def test_weighted_swiglu_rounds_once_and_follows_megatron_backward() -> None:
    torch.manual_seed(0)
    gate_up = (torch.randn(32, 2 * 8, device="cuda") * 3).to(torch.bfloat16).requires_grad_(True)
    weights = torch.rand(32, device="cuda", requires_grad=True)  # fp32 routing weights
    grad = torch.randn(32, 8, device="cuda").to(torch.bfloat16)
    output = _weighted_swiglu().apply(gate_up, weights)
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


@pytest.mark.CPU
def test_weighted_swiglu_rejects_cpu_tensors_and_low_precision_weights() -> None:
    gate_up = torch.randn(4, 16).to(torch.bfloat16)
    with pytest.raises(ValueError, match="CUDA with fp32"):
        _weighted_swiglu().apply(gate_up, torch.rand(4))
    if torch.cuda.is_available():
        with pytest.raises(ValueError, match="CUDA with fp32"):
            _weighted_swiglu().apply(gate_up.cuda(), torch.rand(4, device="cuda").to(torch.bfloat16))


@pytest.mark.GPU
@pytest.mark.skipif(not torch.cuda.is_available(), reason="grouped_mm builds its permutation on CUDA")
def test_combine_and_dispatch_backward_sum_each_tokens_top_k_rows_in_fp32(monkeypatch: pytest.MonkeyPatch) -> None:
    """Combine and dispatch-backward add a token's top-k rows in fp32 and round once.

    The experts are replaced by ``row * score`` (fp32, rounded to bf16), so each token's rows are known exactly;
    the reference sums them in its own order, hence one bf16 step of tolerance.
    """
    torch.manual_seed(1)
    tokens, dim, experts, top_k = 64, 32, 8, 4
    monkeypatch.setattr(
        native,
        "_run_experts_grouped_mm",
        lambda gate_up, down, rows, counts, scores, act_fn=None, grouped_gemm="torch", lora=None: (
            (rows * scores.unsqueeze(-1)).to(rows.dtype)
        ),
    )
    hidden = (torch.randn(tokens, dim, device="cuda") * 4).to(torch.bfloat16).requires_grad_(True)
    indices = torch.stack([torch.randperm(experts, device="cuda")[:top_k] for _ in range(tokens)])  # [T,K]
    scores = torch.rand(tokens, top_k, device="cuda")  # [T,K]
    mask = torch.ones(tokens, dtype=torch.bool, device="cuda")
    mask[-5:] = False  # padding tokens route nowhere
    counts = torch.bincount(indices[mask].flatten(), minlength=experts).to(torch.int32)
    weights = torch.empty(experts, 1, 1, device="cuda", dtype=torch.bfloat16)
    output = native.grouped_mm(weights, weights, hidden, scores, indices, counts, mask)
    grad = torch.randn(tokens, dim, device="cuda").to(torch.bfloat16)
    output.backward(grad)

    rows = (hidden.detach().unsqueeze(1) * scores.unsqueeze(-1)).to(torch.bfloat16)  # [T,K,D], as the stub computes
    expected = torch.where(mask[:, None], rows.float().sum(dim=1), 0.0).to(torch.bfloat16)  # [T,D]
    row_grads = (grad.unsqueeze(1) * scores.unsqueeze(-1)).to(torch.bfloat16)  # [T,K,D]
    expected_grad = torch.where(mask[:, None], row_grads.float().sum(dim=1), 0.0).to(torch.bfloat16)  # [T,D]
    torch.testing.assert_close(output, expected, rtol=2**-7, atol=0)
    torch.testing.assert_close(hidden.grad, expected_grad, rtol=2**-7, atol=0)


@pytest.mark.GPU
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA for expert reduction")
def test_gather_sum_crosses_signed_int32_offset() -> None:
    from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.native_kernels import gather_sum

    width = 1024
    boundary = (1 << 31) // width
    values = torch.empty((boundary + 1, width), device="cuda", dtype=torch.bfloat16)  # [M,D]
    values[boundary - 1].fill_(1)
    values[boundary].fill_(2)
    rows = torch.tensor([[boundary - 1], [boundary]], device="cuda", dtype=torch.int32)  # [2,1]
    result = gather_sum(values, rows)  # [2,D]
    assert torch.equal(result, values[-2:].float())


@pytest.mark.CPU
def test_only_silu_takes_the_fused_weighted_swiglu() -> None:
    assert native._is_silu(ACT2FN["silu"]) and native._is_silu(nn.SiLU()) and native._is_silu(F.silu)
    assert not native._is_silu(ACT2FN["gelu"]) and not native._is_silu(F.gelu)


@pytest.mark.GPU
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA for the grouped-GEMM experts")
def test_non_silu_experts_take_the_generic_grouped_path() -> None:
    """A non-SiLU activation runs grouped_mm's generic fp32 path, forward and backward, instead of being refused."""
    torch.manual_seed(3)
    tokens, dim, width, experts, top_k = 384, 128, 64, 8, 4
    module = MoEExperts(hidden_size=dim, intermediate_size=width, num_experts=experts, top_k=top_k, activation="gelu")
    module.init_weights(torch.device("cuda"))
    module = module.to("cuda", torch.bfloat16).train()
    hidden = torch.randn(tokens, dim, device="cuda", dtype=torch.bfloat16)
    indices = torch.stack([torch.randperm(experts, device="cuda")[:top_k] for _ in range(tokens)])  # [T,K]
    scores = torch.rand(tokens, top_k, device="cuda")  # [T,K] fp32
    mask = torch.rand(tokens, device="cuda") > 0.1  # [T]
    counts = torch.bincount(indices[mask].flatten(), minlength=experts).to(torch.int32)  # valid tokens only
    grad = torch.randn(tokens, dim, device="cuda", dtype=torch.bfloat16)

    x = hidden.clone().requires_grad_(True)
    module(x, scores, indices, counts, mask).backward(grad)

    gate_up = module.gate_up_proj.detach().float().requires_grad_(True)  # [E,2I,D]
    down = module.down_proj.detach().float().requires_grad_(True)  # [E,D,I]
    x_ref = hidden.float().requires_grad_(True)
    reference = native.naive(gate_up, down, F.gelu, x_ref, scores, indices, mask)  # fp32 GELU experts
    reference.backward(grad.float())

    def rel(actual: torch.Tensor, expected: torch.Tensor) -> float:
        return ((actual.float() - expected).norm() / expected.norm()).item()

    output = module(hidden, scores, indices, counts, mask)
    assert rel(output, reference.detach()) < 1e-2
    assert rel(x.grad, x_ref.grad) < 1e-2
    assert rel(module.gate_up_proj.grad, gate_up.grad) < 1e-2
    assert rel(module.down_proj.grad, down.grad) < 1e-2
    assert (output[~mask] == 0).all() and (x.grad[~mask] == 0).all()


@pytest.mark.GPU
@pytest.mark.skipif(not torch.cuda.is_available(), reason="the Triton kernels run on CUDA")
def test_row_gather_and_fixed_order_row_sum() -> None:
    """Out-of-range rows gather as zeros; -1 positions add nothing; the fp32 sum follows slot order."""
    from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.native_kernels import (
        gather_rows,
        gather_sum,
    )

    torch.manual_seed(5)
    src = torch.randn(7, 1500, device="cuda").to(torch.bfloat16)  # [R,D], D not a power of two
    index = torch.tensor([3, 7, 0, -1, 6, 3], device="cuda")  # [P]; 7 and -1 are out of range
    gathered = gather_rows(src, index)  # [P,D]
    expected = torch.cat([src, src.new_zeros(1, 1500)])[torch.where((index >= 0) & (index < 7), index, 7)]
    assert torch.equal(gathered, expected)

    rows = torch.randn(9, 1500, device="cuda").to(torch.bfloat16)  # [P,D]
    positions = torch.tensor([[4, 0, -1], [8, 2, 5], [-1, -1, -1]], device="cuda", dtype=torch.int32)  # [T,K]
    total = gather_sum(rows, positions)  # [T,D]
    assert total.dtype == torch.float32
    zero = rows.new_zeros(1500).float()
    for token in range(3):
        running = zero
        for slot in positions[token].tolist():
            running = running + (rows[slot].float() if slot >= 0 else zero)
        assert torch.equal(total[token], running)


@pytest.mark.GPU
@pytest.mark.skipif(not torch.cuda.is_available(), reason="the fused backward runs on CUDA")
def test_fused_weighted_swiglu_backward_matches_the_compiled_formula() -> None:
    """One pass gives the compiled formula's input gradient bitwise and the weight gradient to fp32 accuracy."""
    from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.native_kernels import (
        weighted_swiglu_backward,
    )

    def formula(gate_up: torch.Tensor, weights: torch.Tensor, grad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gate, up = gate_up.to(torch.float32).chunk(2, dim=-1)
        weighted_grad = grad * weights.unsqueeze(-1)
        sigmoid = torch.sigmoid(gate)
        # Pin eager SiLU's evaluation order. Inductor 2.10 lowers F.silu to x * sigmoid(x),
        # which can round differently from the division used by eager, Inductor 2.11+ and the fused kernel.
        silu = gate / (1 + torch.exp(-gate))
        gate_up_grad = torch.cat(
            (weighted_grad * sigmoid * (1 + gate * (1 - sigmoid)) * up, weighted_grad * silu), dim=-1
        )
        return gate_up_grad.to(gate_up.dtype), (silu * up * grad.to(weights.dtype)).sum(dim=-1)

    torch.manual_seed(6)
    gate_up = (torch.randn(1003, 2 * 768, device="cuda") * 3).to(torch.bfloat16)  # [M,2I]
    weights = torch.rand(1003, device="cuda")  # [M] fp32
    grad = torch.randn(1003, 768, device="cuda").to(torch.bfloat16)  # [M,I]
    gate_up_grad, weights_grad = weighted_swiglu_backward(gate_up, weights, grad)
    expected_input, _ = torch.compile(formula, fullgraph=True)(gate_up, weights, grad)
    assert torch.equal(gate_up_grad, expected_input)
    gate64, up64 = gate_up.double().chunk(2, dim=-1)
    expected_weights = (F.silu(gate64) * up64 * grad.double()).sum(dim=-1)  # [M]
    torch.testing.assert_close(weights_grad.double(), expected_weights, rtol=1e-4, atol=1e-4)


@pytest.mark.GPU
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA for the grouped-GEMM experts")
@pytest.mark.parametrize("grouped_gemm", ["torch", "quack_dynamic"])
def test_native_experts_are_bitwise_reproducible(grouped_gemm: str) -> None:
    """Gathers and fixed-order row sums replace the atomic scatter-adds: two runs agree bitwise. quack's
    settings never split K, so each output tile is summed by one CTA in a fixed order, whichever CTA the
    dynamic scheduler hands it to."""
    if grouped_gemm == "quack_dynamic":
        if torch.cuda.get_device_capability()[0] != 10:
            pytest.skip("quack_dynamic runs only on SM100")
        pytest.importorskip("quack.gemm_interface")
    torch.manual_seed(7)
    module = MoEExperts(hidden_size=256, intermediate_size=128, num_experts=16, top_k=4)
    module.init_weights(torch.device("cuda"))
    module = module.to("cuda", torch.bfloat16).train()
    configure_moe_grouped_gemm(module, grouped_gemm)
    hidden = torch.randn(700, 256, device="cuda", dtype=torch.bfloat16)
    indices = torch.stack([torch.randperm(16, device="cuda")[:4] for _ in range(700)])  # [T,K] distinct per token
    scores = torch.rand(700, 4, device="cuda")
    mask = torch.rand(700, device="cuda") > 0.1
    counts = torch.bincount(indices[mask].flatten(), minlength=16).to(torch.int32)
    grad = torch.randn(700, 256, device="cuda", dtype=torch.bfloat16)
    results = []
    for _ in range(2):
        module.zero_grad(set_to_none=True)
        inputs = hidden.clone().requires_grad_(True)
        weights = scores.clone().requires_grad_(True)
        output = module(inputs, weights, indices, counts, token_mask=mask)
        output.backward(grad)
        results.append((output, inputs.grad, weights.grad, module.gate_up_proj.grad, module.down_proj.grad))
    for first, second in zip(*results, strict=True):
        assert first is not None and second is not None and torch.equal(first, second)


@pytest.mark.GPU
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA for the grouped-GEMM experts")
def test_models_in_one_process_run_their_own_grouped_gemm(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each module runs the grouped GEMM of its own ``backend_config``: quack for one model leaves a model built
    afterwards on ``torch._grouped_mm``."""
    calls = []

    def recording_grouped_mm(a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor, grouped_gemm: str) -> torch.Tensor:
        calls.append(grouped_gemm)
        return torch._grouped_mm(a, b, offs=offs)

    monkeypatch.setattr(native, "_grouped_mm", recording_grouped_mm)
    torch.manual_seed(3)
    hidden = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16)
    indices = torch.stack([torch.randperm(8, device="cuda")[:2] for _ in range(64)])  # [T,K]
    scores = torch.rand(64, 2, device="cuda")
    counts = torch.bincount(indices.flatten(), minlength=8).to(torch.int32)
    for grouped_gemm in ("quack_dynamic", "torch"):
        experts = MoEExperts(hidden_size=128, intermediate_size=64, num_experts=8, top_k=2)
        experts.init_weights(torch.device("cuda"))
        experts = experts.to("cuda", torch.bfloat16).train()
        experts.backend_config = MoEBackendConfig(grouped_gemm=grouped_gemm)
        calls.clear()
        experts(hidden, scores, indices, counts)
        assert calls == [grouped_gemm, grouped_gemm]  # gate/up and down projections
