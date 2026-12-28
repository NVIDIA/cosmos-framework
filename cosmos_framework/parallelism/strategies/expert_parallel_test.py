# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Native experts with optional EP: routing, gradients, and GPU parity.

CPU distributed coverage:
    torchrun --standalone --nproc_per_node=4 -m pytest -p no:randomly --L1 --CPU \
        cosmos_framework/parallelism/strategies/expert_parallel_test.py
GPU distributed coverage:
    torchrun --standalone --nproc_per_node=4 -m pytest -p no:randomly --L1 --GPU \
        cosmos_framework/parallelism/strategies/expert_parallel_test.py
"""

import copy
import os
import sys
import types
from collections.abc import Iterator
from datetime import timedelta
from typing import cast
from unittest.mock import MagicMock

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, init_device_mesh
from torch.distributed.tensor.parallel import parallelize_module
from torch.nn import functional as F

from cosmos_framework.model.reasoner.qwen3_vl_moe.configuration_qwen3_vl_moe import (
    Qwen3VLMoeTextConfig,
)
from cosmos_framework.model.reasoner.qwen3_vl_moe.qwen3_vl_moe import Qwen3VLMoeTextSparseMoeBlock
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts import native, native_kernels
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.contracts import GROUPED_GEMMS
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.interface import (
    BackendUnavailable,
    MoEBackendConfig,
    MoEExperts,
)
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.native_test_utils import (
    cpu_native_kernels as cpu_native_kernels,
)
from cosmos_framework.parallelism.mesh import ParallelDims
from cosmos_framework.parallelism.strategies.ep_backends import (
    ExpertParallelBackendConfig,
    _SplitTransport,
    mark_routed_rows_unbacked,
)
from cosmos_framework.parallelism.strategies.expert_parallel import (
    DispatchContext,
    DispatchPlan,
    ExpertParallel,
    ExpertParallelTransport,
    install_transport,
    local_experts,
)
from cosmos_framework.parallelism.strategies.mot import apply_ep

pytestmark = pytest.mark.L1


@pytest.mark.CPU
def test_ep_conversion_preserves_parameters_and_activation() -> None:
    config = Qwen3VLMoeTextConfig(
        hidden_size=8, moe_intermediate_size=16, num_experts=4, num_experts_per_tok=2, hidden_act="gelu"
    )
    # An upstream experts module (not a ``NativeMoEExperts``): output-first stacked weights and an activation.
    legacy = nn.Module()
    legacy.gate_up_proj = nn.Parameter(
        torch.randn(config.num_experts, 2 * config.moe_intermediate_size, config.hidden_size)
    )  # [E,2I,D]
    legacy.down_proj = nn.Parameter(
        torch.randn(config.num_experts, config.hidden_size, config.moe_intermediate_size)
    )  # [E,D,I]
    legacy.act_fn = nn.GELU()
    legacy = legacy.eval().requires_grad_(False)
    converted = native.NativeMoEExperts.from_experts(legacy, top_k=2)
    assert converted.gate_up_proj is legacy.gate_up_proj
    assert converted.down_proj is legacy.down_proj
    assert converted.act_fn is legacy.act_fn
    assert converted.top_k == 2
    assert not converted.training
    assert not converted.gate_up_proj.requires_grad
    assert set(converted.state_dict()) == {"gate_up_proj", "down_proj"}
    assert native.NativeMoEExperts.from_experts(converted, top_k=2) is converted


@pytest.mark.CPU
def test_ep_local_experts_run_the_modules_grouped_gemm() -> None:
    """Adapting experts to native ones keeps their grouped GEMM, and the expert-parallel local step runs it."""
    legacy = nn.Module()
    legacy.gate_up_proj = nn.Parameter(torch.randn(4, 12, 8))  # [E,2I,D], output-first
    legacy.down_proj = nn.Parameter(torch.randn(4, 8, 6))  # [E,D,I], output-first
    legacy.act_fn = nn.SiLU()
    legacy.backend_config = MoEBackendConfig(grouped_gemm="quack_dynamic")
    experts = native.NativeMoEExperts.from_experts(legacy, top_k=2)
    assert experts.backend_config.grouped_gemm == "quack_dynamic"

    calls = []

    def recording_run_experts(*args: object, **kwargs: object) -> torch.Tensor:
        calls.append(kwargs)
        return args[2]  # routed rows, [P,D]

    experts._run_experts = recording_run_experts
    local_experts(experts, torch.randn(5, 8), torch.tensor([2, 1, 1, 1], dtype=torch.int32))
    assert [call["grouped_gemm"] for call in calls] == ["quack_dynamic"]


@pytest.mark.CPU
@pytest.mark.usefixtures("cpu_native_kernels")
@pytest.mark.parametrize("grouped_gemm", GROUPED_GEMMS)
@pytest.mark.parametrize("sync_free", [True, False], ids=["sync_free", "host_synced"])
def test_hybrid_ep_expert_step_runs_the_modules_grouped_gemm(
    monkeypatch: pytest.MonkeyPatch, sync_free: bool, grouped_gemm: str
) -> None:
    """Both HybridEP expert steps run both projections on the experts' grouped GEMM, weighted by the scores.

    Sync-free HybridEP (the default) runs a static-capacity buffer, whose first ``sum(counts)`` rows are routed,
    through ``static_capacity_experts``; host-synced HybridEP runs the routed rows through ``local_experts``.
    The GEMMs are recorded, then computed by the CPU substitute for ``torch._grouped_mm``. Both weighted SwiGLU
    kernels (the bounded one and the native one) are CUDA only, so both get an equivalent tensor implementation.
    """
    experts = native.NativeMoEExperts(8, 6, 4, 2)
    experts.init_weights()
    experts.backend_config = MoEBackendConfig(grouped_gemm=grouped_gemm)
    gemms: list[str] = []

    def recording_grouped_mm(
        a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor, grouped_gemm: str = "torch"
    ) -> torch.Tensor:  # [P,K],[E,K,N],[E] -> [P,N]
        gemms.append(grouped_gemm)
        return torch._grouped_mm(a, b, offs=offs)  # the CPU substitute from cpu_native_kernels

    def swiglu_valid_rows(
        h: torch.Tensor, num_valid: torch.Tensor, scores: torch.Tensor | None = None
    ) -> torch.Tensor:  # [P,2I], [], [P] -> [P,I]
        gate, up = h.float().chunk(2, dim=-1)  # [P,I] each, fp32
        out = F.silu(gate) * up  # [P,I]
        return (out if scores is None else out * scores.unsqueeze(-1)).to(h.dtype)

    monkeypatch.setattr(native, "_grouped_mm", recording_grouped_mm)
    monkeypatch.setattr(
        native_kernels,
        "_WeightedSwiGLU",
        types.SimpleNamespace(apply=lambda h, scores: swiglu_valid_rows(h, torch.tensor(h.shape[0]), scores)),
    )
    monkeypatch.setitem(
        sys.modules,
        "cosmos_framework.parallelism.strategies.ep_backends_kernels",
        types.SimpleNamespace(swiglu_valid_rows=swiglu_valid_rows),
    )
    transport = _SplitTransport(
        cast(DeviceMesh, None),  # run_experts never uses the mesh
        ExpertParallelBackendConfig(backend="hybrid_ep", max_tokens_per_rank=64, sync_free=sync_free),
    )
    assert transport.config.fixed_capacity == sync_free
    counts = torch.tensor([2, 0, 3, 1], dtype=torch.int32)  # [E_local], 6 routed rows
    num_routed = int(counts.sum())
    rows = num_routed + (4 if sync_free else 0)  # a static buffer has unrouted rows past the routed ones
    routed_input = torch.randn(rows, 8)  # [P,D]
    scores = torch.rand(rows)  # [P] fp32

    out = transport.run_experts(experts, routed_input, counts, scores)  # [P,D]

    assert gemms == [grouped_gemm, grouped_gemm]
    reference, start = [], 0
    for expert, count in enumerate(counts.tolist()):
        x = routed_input[start : start + count]  # [n,D]
        gate, up = (x @ experts.gate_up_proj[expert].T).chunk(2, dim=-1)  # [n,I] each; weights output-first
        h = F.silu(gate) * up * scores[start : start + count].unsqueeze(-1)  # [n,I]
        reference.append(h @ experts.down_proj[expert].T)  # [n,D]
        start += count
    torch.testing.assert_close(out[:num_routed], torch.cat(reference), rtol=1e-4, atol=1e-5)


@pytest.mark.CPU
@pytest.mark.usefixtures("cpu_native_kernels")
def test_unweighted_experts_round_the_gated_activation_once() -> None:
    """EP's unweighted experts (no scores) round the gated activation once, exactly as native unit scores do."""
    dtype = torch.bfloat16
    # One token, one expert, gate = 0.5 and up = 1.5: rounding SiLU to bf16 before the product gives 0.46484375;
    # the fp32 product rounded once gives 0.466796875.
    inputs = torch.ones(1, 1, dtype=dtype)  # [T,D]
    gate_up = torch.tensor([[[0.5], [1.5]]], dtype=dtype)  # [E,2I,D]
    down = torch.ones(1, 1, 1, dtype=dtype)  # [E,D,I]
    counts = torch.tensor([1], dtype=torch.int32)  # [E]
    assert native._run_experts_grouped_mm(gate_up, down, inputs, counts, None).item() == 0.466796875

    torch.manual_seed(0)
    inputs = torch.randn(5, 8, dtype=dtype)  # [T,D]
    gate_up = torch.randn(3, 12, 8, dtype=dtype)  # [E,2I,D]
    down = torch.randn(3, 8, 6, dtype=dtype)  # [E,D,I]
    counts = torch.tensor([2, 0, 3], dtype=torch.int32)  # [E], includes an unused expert
    unweighted = native._run_experts_grouped_mm(gate_up, down, inputs, counts, None)  # [T,D]
    unit = native._run_experts_grouped_mm(gate_up, down, inputs, counts, torch.ones(5), act_fn=F.silu)  # [T,D]
    torch.testing.assert_close(unweighted, unit, rtol=0, atol=0)


@pytest.mark.CPU
@pytest.mark.parametrize("use_ep", [False, True])
@pytest.mark.usefixtures("cpu_native_kernels")
def test_grouped_experts_preserve_score_placement(use_ep: bool) -> None:
    """Shared native/EP expert math, with only the hardware GEMM primitive replaced."""
    torch.manual_seed(0)
    dtype = torch.bfloat16
    inputs = torch.randn(5, 8, device="cpu", dtype=dtype, requires_grad=True)  # [T,D]
    gate_up = torch.randn(3, 16, 8, device="cpu", dtype=dtype, requires_grad=True)  # [E,2I,D]
    down = torch.randn(3, 8, 8, device="cpu", dtype=dtype, requires_grad=True)  # [E,D,I]
    scores = torch.rand(5, device="cpu", requires_grad=True)  # [T] fp32, as the routers produce them
    counts = torch.tensor([2, 0, 3], device="cpu", dtype=torch.int32)  # [E], includes an unused expert
    if use_ep:
        actual = native._run_experts_grouped_mm(gate_up, down, inputs, counts, None, act_fn=F.silu)  # [T,D]
        actual = actual * scores.unsqueeze(-1)  # [T,D], EP combines after expert computation
    else:
        actual = native._run_experts_grouped_mm(gate_up, down, inputs, counts, scores, act_fn=F.silu)  # [T,D]

    expected_parts: list[torch.Tensor] = []
    opposite_parts: list[torch.Tensor] = []
    start = 0
    for expert, count in enumerate([2, 0, 3]):
        end = start + count
        gate, up = F.linear(inputs[start:end], gate_up[expert]).chunk(2, dim=-1)  # 2x[T_expert,I]
        activated = (F.silu(gate.float()) * up.float()).to(dtype)  # [T_expert,I], fp32 rounded once
        expert_scores = scores[start:end, None]  # [T_expert,1]
        # Both paths compute the gated activation in fp32 and round it once. Native weights it in fp32 before
        # down_proj; EP weights the bf16 expert output in fp32, so only the score placement differs.
        weighted = (F.silu(gate.float()) * up.float() * expert_scores).to(dtype)  # [T_expert,I]
        before_down = F.linear(weighted, down[expert])  # [T_expert,D]
        after_down = F.linear(activated, down[expert]) * expert_scores  # [T_expert,D]
        expected_parts.append(after_down if use_ep else before_down)  # [T_expert,D]
        opposite_parts.append(before_down if use_ep else after_down)  # [T_expert,D]
        start = end
    expected = torch.cat(expected_parts)  # [T,D]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    # Ensure this case detects moving the scores across the down projection.
    opposite = torch.cat(opposite_parts)  # [T,D]
    assert not torch.equal(expected, opposite)

    # Check input, expert-weight, and router-score gradients independently.
    parameters = (inputs, gate_up, down, scores)  # [T,D], [E,2I,D], [E,D,I], [T]
    actual_grads = torch.autograd.grad(actual.square().sum(), parameters)  # same shapes as parameters
    expected_grads = torch.autograd.grad(expected.square().sum(), parameters)  # same shapes as parameters
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad)


@pytest.fixture
def local_transport() -> MagicMock:
    """Use real EP padding with local transport; distributed cases exercise the collectives."""
    transport = MagicMock(spec=ExpertParallelTransport)

    def plan_dispatch(counts: torch.Tensor, requires_grad: bool) -> DispatchPlan:  # counts: [E]
        num_routes = int(counts.sum())  # one EP rank: it sends and receives every real route
        return DispatchPlan([num_routes], [num_routes], counts)

    def dispatch(
        inputs: torch.Tensor,  # [R,D]
        counts: torch.Tensor,  # [E]
        plan: DispatchPlan | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, DispatchContext]:  # [P,D], [E], context
        shape, padded, indices, padded_counts = native_kernels._permute(
            inputs, counts, counts.numel(), alignment=native_kernels.EP_TOKEN_GROUP_ALIGN_SIZE_M
        )  # shape, [P,D], [P], [E]
        return padded, padded_counts, DispatchContext([inputs.shape[0]], [inputs.shape[0]], shape, indices)

    def combine(outputs: torch.Tensor, context: DispatchContext) -> torch.Tensor:  # [P,D] -> [R,D]
        return native_kernels._unpermute(outputs, context.input_shape, context.permuted_indices)  # [R,D]

    transport.plan_dispatch.side_effect = plan_dispatch
    transport.dispatch.side_effect = dispatch
    transport.combine.side_effect = combine
    transport.local_experts_fn = local_experts
    transport.forward = ExpertParallelTransport.forward.__get__(transport)
    return transport


def _block(top_k: int, shared: bool, num_experts: int = 4) -> Qwen3VLMoeTextSparseMoeBlock:
    config = Qwen3VLMoeTextConfig(
        hidden_size=8, moe_intermediate_size=8, num_experts=num_experts, num_experts_per_tok=2
    )
    with torch.device("cpu"):
        block = Qwen3VLMoeTextSparseMoeBlock(config, top_k=top_k, enable_shared_expert=shared)
    block.init_weights()
    if block.shared_expert is not None:
        nn.init.normal_(block.shared_expert.down_proj.weight, std=0.02)  # [D,I], exercise a nonzero shared path
    return block


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.usefixtures("cpu_native_kernels")
def test_ep_runs_where_mark_unbacked_has_no_shape_id(
    local_transport: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """EP runs on a PyTorch whose ``mark_unbacked`` has no ``shape_id``, such as 2.10.

    Eager EP (here without FSDP) marks no rows, and compile setup installs the compiled experts unwrapped,
    with a backed row count, instead of failing on the first routed batch.
    """
    marked: list[int] = []

    def mark_unbacked(t: torch.Tensor, index: int, strict: bool = False, specialize_on: object = None) -> None:
        marked.append(index)  # a signature without shape_id, as in PyTorch 2.10

    monkeypatch.setattr(torch._dynamo.decorators, "mark_unbacked", mark_unbacked)
    torch.manual_seed(0)
    block = _block(top_k=2, shared=False)
    reference = copy.deepcopy(block)
    install_transport(block.experts, local_transport)
    inputs = torch.randn(5, 8, requires_grad=True)  # [T,D]
    output, _ = block(inputs)  # [T,D], LBLMetadata
    output.square().sum().backward()
    expected, _ = reference(inputs.detach())  # [T,D], LBLMetadata
    torch.testing.assert_close(output, expected)
    assert inputs.grad is not None
    assert marked == []
    compiled = MagicMock()
    assert mark_routed_rows_unbacked(compiled) is compiled


@pytest.mark.CPU
@pytest.mark.usefixtures("cpu_native_kernels")
def test_ep_public_forward_accepts_fp32_scores(local_transport: MagicMock) -> None:
    """The public interface accepts FP32 routing scores with BF16 experts and preserves their gradients."""
    torch.manual_seed(0)
    experts = MoEExperts(8, 8, 4, 2).to(dtype=torch.bfloat16)
    experts.init_weights(torch.device("cpu"))
    install_transport(experts, local_transport)
    inputs = torch.randn(3, 8, dtype=torch.bfloat16, requires_grad=True)  # [T,D]
    scores = torch.rand(3, 2, dtype=torch.float32, requires_grad=True)  # [T,K]
    indices = torch.tensor([[3, 0], [1, 3], [2, 0]])  # [T,K]
    counts = torch.bincount(indices.flatten(), minlength=4).int()  # [E]
    actual = experts(inputs, scores, indices, counts)  # [T,D]
    expected = native.naive(experts.gate_up_proj, experts.down_proj, experts.act_fn, inputs, scores, indices)  # [T,D]
    torch.testing.assert_close(actual, expected)
    parameters = (inputs, scores, experts.gate_up_proj, experts.down_proj)
    actual_grads = torch.autograd.grad(actual.float().square().sum(), parameters)  # same shapes as parameters
    expected_grads = torch.autograd.grad(expected.float().square().sum(), parameters)  # same shapes as parameters
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad)


@pytest.mark.CPU
@pytest.mark.usefixtures("cpu_native_kernels")
@pytest.mark.parametrize(
    ("mask_mode", "top_k", "shared"),
    [
        pytest.param("none", 1, False, id="unmasked-top1"),
        pytest.param("partial", 3, True, id="masked-shared-top3"),
        pytest.param("all", 3, True, id="all-masked"),
        pytest.param("empty", 3, True, id="empty-input"),
    ],
)
def test_ep_experts_match_shared_backend(mask_mode: str, top_k: int, shared: bool, local_transport: MagicMock) -> None:
    torch.manual_seed(0)
    block = _block(top_k, shared)
    reference = copy.deepcopy(block)
    install_transport(block.experts, local_transport)

    num_tokens = 0 if mask_mode == "empty" else 5
    mask = None
    if mask_mode in {"partial", "all"}:
        mask = torch.arange(num_tokens, device="cpu") % 2 == 0  # [T]
        if mask_mode == "all":
            mask.zero_()  # [T]
    inputs = torch.randn(num_tokens, 8, device="cpu")  # [T,D]
    if mask is not None:
        inputs[~mask] = float("nan")  # [T_masked,D]
    inputs.requires_grad_()  # [T,D]
    ref_inputs = inputs.detach().clone().requires_grad_()  # [T,D]
    actual, _ = block(inputs, token_mask=mask)  # [T,D], LBLMetadata
    expected, _ = reference(ref_inputs, token_mask=mask)  # [T,D], LBLMetadata
    torch.testing.assert_close(actual, expected)
    actual.square().sum().backward()
    expected.square().sum().backward()
    torch.testing.assert_close(inputs.grad, ref_inputs.grad)
    for name, parameter in block.named_parameters():
        torch.testing.assert_close(parameter.grad, reference.get_parameter(name).grad, msg=lambda msg: f"{name}: {msg}")
    local_transport.dispatch.assert_called_once()
    local_transport.combine.assert_called_once()

    # Auto inference and cache invalidation must retain EP even on empty ranks.
    block.eval()
    reference.eval()
    block.experts.backend_config = MoEBackendConfig(backend="auto")
    assert block.experts.prepare(num_tokens) == "native"
    with torch.no_grad():
        actual, _ = block(inputs, token_mask=mask)  # [T,D], LBLMetadata
        expected, _ = reference(ref_inputs, token_mask=mask)  # [T,D], LBLMetadata
    torch.testing.assert_close(actual, expected)
    assert local_transport.dispatch.call_count == 2
    assert local_transport.combine.call_count == 2

    block.experts.backend_config = MoEBackendConfig(backend="deep_gemm")
    with pytest.raises(BackendUnavailable, match="native MoE backend"):
        block.experts.prepare(num_tokens)
    with pytest.raises(BackendUnavailable, match="native MoE backend"):
        block(inputs, token_mask=mask)


@pytest.fixture(scope="module")
def ep_backend(request: pytest.FixtureRequest) -> Iterator[None]:
    """Group distributed cases by backend and release it before switching devices."""
    if int(os.environ.get("WORLD_SIZE", "1")) < 2:
        pytest.skip("Requires torchrun with multiple processes")
    device_type = request.param
    if device_type == "cuda":
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    # Other distributed test modules may already own the default process group.
    owns_group = not dist.is_initialized()
    if owns_group:
        if device_type == "cuda":
            dist.init_process_group("nccl")
        else:
            dist.init_process_group("gloo", timeout=timedelta(seconds=60))
    try:
        yield
    finally:
        if owns_group:
            dist.destroy_process_group()


@pytest.fixture(scope="module")
def ep_dims(ep_backend: None) -> ParallelDims:
    if dist.get_world_size() not in (2, 4):
        pytest.skip("Requires torchrun with two or four processes")
    dims = ParallelDims(world_size=dist.get_world_size(), ep=2)
    dims.build_meshes(device_type="cpu")
    return dims


@pytest.mark.CPU
@pytest.mark.usefixtures("cpu_native_kernels")
@pytest.mark.parametrize("ep_backend", ["cpu"], indirect=True)
@pytest.mark.parametrize("empty_rank", [False, True])
@pytest.mark.parametrize("num_experts", [4, 2])
def test_distributed_ep_preserves_masked_routing(ep_dims: ParallelDims, empty_rank: bool, num_experts: int) -> None:
    """EP blocks match their unsharded copies in forward and gradients, with masked and empty ranks.

    ``num_experts=2`` leaves each of the two EP ranks one local expert, so each received count row is one
    count followed by the call tag; the second block's nonzero module index makes a misread tag visible.
    """
    torch.manual_seed(0)
    decoder = nn.Module()
    decoder.mlp = _block(top_k=1, shared=False, num_experts=num_experts)
    decoder.mlp_moe_gen = _block(top_k=min(3, num_experts), shared=True, num_experts=num_experts)
    reference = copy.deepcopy(decoder)
    model = nn.Module()
    model.model = nn.Module()
    model.model.layers = nn.ModuleList([decoder])
    expert_modules = [decoder.mlp.experts, decoder.mlp_moe_gen.experts]
    state_keys = set(model.state_dict())
    apply_ep(model, ep_dims)
    assert decoder.mlp.experts is expert_modules[0]
    assert decoder.mlp_moe_gen.experts is expert_modules[1]
    assert set(model.state_dict()) == state_keys
    ep_mesh = ep_dims.moe_mesh["ep"]

    for block_name in ("mlp", "mlp_moe_gen"):
        block = getattr(decoder, block_name)
        ref_block = getattr(reference, block_name)
        torch.manual_seed(100 + dist.get_rank())
        num_tokens = 0 if empty_rank and dist.get_rank() == 0 else 3 + dist.get_rank()
        inputs = torch.randn(num_tokens, 8, device="cpu")  # [T,D]
        mask = torch.arange(num_tokens, device="cpu") % 2 == 0  # [T]
        if empty_rank and dist.get_rank() % 2 == 0:
            mask.zero_()  # [T]
        inputs[~mask] = float("nan")  # [T_masked,D]
        inputs.requires_grad_()  # [T,D]
        ref_inputs = inputs.detach().clone().requires_grad_()  # [T,D]
        actual, _ = block(inputs, token_mask=mask)  # [T,D], LBLMetadata
        expected, _ = ref_block(ref_inputs, token_mask=mask)  # [T,D], LBLMetadata
        torch.testing.assert_close(actual, expected)
        actual.square().sum().backward()
        expected.square().sum().backward()
        torch.testing.assert_close(inputs.grad, ref_inputs.grad)
        for name, parameter in block.named_parameters():
            expected_grad = ref_block.get_parameter(name).grad  # [*parameter_shape] or None
            if name.startswith("experts."):
                dist.all_reduce(expected_grad, group=ep_mesh.get_group())  # [E,D,...]
                expected_grad = expected_grad.chunk(ep_mesh.size(), dim=0)[ep_mesh.get_local_rank()]  # [E_local,D,...]
                actual_grad = parameter.grad.to_local()  # [E_local,D,...]
            else:
                actual_grad = parameter.grad  # [*parameter_shape] or None
            torch.testing.assert_close(actual_grad, expected_grad, msg=lambda msg: f"{name}: {msg}")


@pytest.mark.CPU
@pytest.mark.usefixtures("cpu_native_kernels")
@pytest.mark.parametrize("ep_backend", ["cpu"], indirect=True)
@pytest.mark.parametrize("divergence", ["other_module", "grad_mode"])
def test_distributed_ep_rejects_diverging_moe_calls(ep_dims: ParallelDims, divergence: str) -> None:
    """Ranks of an EP group that dispatch different MoE calls raise together instead of hanging.

    ``other_module``: one rank runs the generation tower's MoE block while its peer runs the
    understanding tower's. ``grad_mode``: the routed input requires grad on one rank only, whose
    backward all-to-all would wait for a peer that never joins it.
    """
    torch.manual_seed(0)
    decoder = nn.Module()
    decoder.mlp = _block(top_k=1, shared=False)
    decoder.mlp_moe_gen = _block(top_k=1, shared=False)
    model = nn.Module()
    model.model = nn.Module()
    model.model.layers = nn.ModuleList([decoder])
    apply_ep(model, ep_dims)
    first_in_group = ep_dims.moe_mesh["ep"].get_local_rank() == 0

    block = decoder.mlp_moe_gen if divergence == "other_module" and not first_in_group else decoder.mlp
    inputs = torch.randn(4, 8, device="cpu")  # [T,D]
    if divergence != "grad_mode" or first_in_group:
        inputs.requires_grad_()  # [T,D]
    with pytest.raises(RuntimeError, match="Expert-parallel ranks diverged"):
        block(inputs)


@pytest.mark.CPU
@pytest.mark.usefixtures("cpu_native_kernels")
@pytest.mark.parametrize("ep_backend", ["cpu"], indirect=True)
def test_distributed_ep_no_grad_calls_agree_on_grad_mode(ep_dims: ParallelDims) -> None:
    """Under ``no_grad`` no rank's routed input requires grad, whichever ranks' hidden states do.

    The call tag is set before the routed input is gathered, so it follows grad mode as that
    gather would: a rank whose hidden states require grad agrees with a peer whose do not.
    """
    torch.manual_seed(0)
    decoder = nn.Module()
    decoder.mlp = _block(top_k=1, shared=False)
    decoder.mlp_moe_gen = _block(top_k=1, shared=False)
    model = nn.Module()
    model.model = nn.Module()
    model.model.layers = nn.ModuleList([decoder])
    apply_ep(model, ep_dims)
    inputs = torch.randn(4, 8, device="cpu")  # [T,D]
    if ep_dims.moe_mesh["ep"].get_local_rank() == 0:
        inputs.requires_grad_()  # [T,D]
    with torch.no_grad():
        output, _ = decoder.mlp(inputs)  # [T,D], LBLMetadata
    assert not output.requires_grad


def _relative_diff(actual: torch.Tensor, reference: torch.Tensor) -> float:  # both: [*shape]
    """Relative L2 difference ``||actual - reference|| / ||reference||`` as a float."""
    actual = actual.detach().float()  # [*shape]
    reference = reference.detach().float()  # [*shape]
    denom = reference.norm().clamp_min(1e-12)  # scalar
    return (actual - reference).norm().div(denom).item()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="grouped-mm MoE experts require CUDA")
def test_grouped_block_matches_naive() -> None:
    """End-to-end parity between the grouped-mm block and the loop-based reference.

    Both blocks share routing and parameters; only the expert implementation
    differs. Their forward outputs and gradients must agree up to bf16 tolerance.
    """
    torch.manual_seed(0)
    num_tokens = 512
    config = Qwen3VLMoeTextConfig(
        hidden_size=256,
        moe_intermediate_size=128,
        num_experts=8,
        num_experts_per_tok=2,
        hidden_act="silu",
    )

    exp = Qwen3VLMoeTextSparseMoeBlock(config)
    exp.init_weights()
    # The same block and parameters, its experts computed by the portable per-expert reference
    # (``native.naive``) instead of grouped MM.
    control = copy.deepcopy(exp)
    control_experts = control.experts

    def naive_experts(
        hidden_states: torch.Tensor,  # [N,D]
        topk_scores: torch.Tensor,  # [N,K]
        expert_indices: torch.Tensor,  # [N,K]
        num_tokens_per_expert: torch.Tensor,  # [E]
        token_mask: torch.Tensor | None = None,  # [N]
    ) -> torch.Tensor:  # [N,D]
        del num_tokens_per_expert
        return native.naive(
            control_experts.gate_up_proj,  # [E,2I,D]
            control_experts.down_proj,  # [E,D,I]
            control_experts.act_fn,
            hidden_states,
            topk_scores,
            expert_indices,
            token_mask,
        )

    control_experts.forward = naive_experts

    control = control.to(device="cuda", dtype=torch.bfloat16).train()
    exp = exp.to(device="cuda", dtype=torch.bfloat16).train()

    base_input = torch.randn(num_tokens, config.hidden_size, dtype=torch.bfloat16, device="cuda")  # [T,D]
    # Fixed random cotangent so the backward pass exercises non-trivial gradients.
    grad_seed = torch.randn(num_tokens, config.hidden_size, dtype=torch.bfloat16, device="cuda")  # [T,D]

    control_input = base_input.clone().requires_grad_(True)  # [T,D]
    exp_input = base_input.clone().requires_grad_(True)  # [T,D]

    control_output, _ = control(control_input)  # [T,D], LBLMetadata
    exp_output, _ = exp(exp_input)  # [T,D], LBLMetadata

    # ---- Forward parity ----
    assert exp_output.shape == control_output.shape
    forward_rel_diff = _relative_diff(exp_output, control_output)
    assert forward_rel_diff < 2e-2, f"forward relative diff too large: {forward_rel_diff}"

    # ---- Backward parity ----
    (control_output.float() * grad_seed.float()).sum().backward()
    (exp_output.float() * grad_seed.float()).sum().backward()

    input_grad_rel_diff = _relative_diff(exp_input.grad, control_input.grad)
    assert input_grad_rel_diff < 5e-2, f"input-grad relative diff too large: {input_grad_rel_diff}"

    for name, control_param in control.named_parameters():
        exp_param = exp.get_parameter(name)
        assert control_param.grad is not None, f"missing control grad for {name}"
        assert exp_param.grad is not None, f"missing grouped-mm grad for {name}"
        grad_rel_diff = _relative_diff(exp_param.grad, control_param.grad)
        assert grad_rel_diff < 5e-2, f"grad relative diff too large for {name}: {grad_rel_diff}"


# ---------------------------------------------------------------------------
# Distributed Expert-Parallel (EP) accuracy test.
#
# This is a distributed test and must be launched under torchrun, e.g.:
#   torchrun --standalone --nproc_per_node=4 -m pytest -p no:randomly --L1 cosmos_framework/parallelism/strategies/expert_parallel_test.py::test_ep_block_matches_single_gpu -s -v
#
# It validates that sharding the experts across the EP group (all-to-all
# dispatch + grouped-mm + all-to-all combine) reproduces, up to bf16 tolerance,
# the exact output and gradients of the same block run single-GPU with the full
# expert set. It is skipped during ordinary (single-process, possibly CPU-only)
# pytest collection so the other tests above still run normally.
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    "RANK" not in os.environ or not torch.cuda.is_available(),
    reason=(
        "Requires a torchrun multi-GPU launch, e.g. "
        "torchrun --standalone --nproc_per_node=4 -m pytest -p no:randomly --L1 "
        "cosmos_framework/parallelism/strategies/expert_parallel_test.py::test_ep_block_matches_single_gpu -s -v"
    ),
)
@pytest.mark.parametrize("ep_backend", ["cuda"], indirect=True)
def test_ep_block_matches_single_gpu(ep_backend: None) -> None:
    """Expert-Parallel block must match the single-GPU (full-expert) block exactly.

    Each rank owns a *distinct* micro-batch of tokens (the real EP scenario:
    tokens are exchanged across the EP group via all-to-all). We compare the
    EP-sharded block against a per-rank reference block that holds the full set
    of experts and processes the same local tokens without EP. Because both
    blocks share identical parameters, the EP dispatch/grouped-mm/combine must
    reconstruct the reference's forward output and gradients up to bf16 noise.
    """
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    ep_mesh = init_device_mesh("cuda", [world_size], mesh_dim_names=["ep"])

    num_experts = 8
    if num_experts % world_size != 0:
        pytest.skip(f"num_experts={num_experts} must divide evenly across world_size={world_size}")
    experts_per_rank = num_experts // world_size

    config = Qwen3VLMoeTextConfig(
        hidden_size=256,
        moe_intermediate_size=128,
        num_experts=num_experts,
        num_experts_per_tok=2,
        hidden_act="silu",
    )

    # Build the block identically on every rank, then broadcast to make the
    # parameters bit-identical (defensive against any per-rank init drift).
    torch.manual_seed(0)
    block = Qwen3VLMoeTextSparseMoeBlock(config)
    block.init_weights()
    block = block.to(device="cuda", dtype=torch.bfloat16)
    for tensor in list(block.parameters()) + list(block.buffers()):
        dist.broadcast(tensor.data, src=0)

    # Single-GPU reference: same params, full expert set, no EP sharding.
    reference = copy.deepcopy(block)

    # Shard the experts across the EP mesh and enable explicit all-to-all
    # dispatch/combine inside the existing ``block.experts`` module.
    parallelize_module(module=block.experts, device_mesh=ep_mesh, parallelize_plan=ExpertParallel())
    assert isinstance(block.experts.gate_up_proj, DTensor), "EP should shard expert weights into DTensors"

    block.train()
    reference.train()

    # Distinct per-rank tokens + cotangent so the all-to-all actually moves data.
    torch.manual_seed(1000 + rank)
    num_tokens = 512
    base_input = torch.randn(num_tokens, config.hidden_size, dtype=torch.bfloat16, device="cuda")  # [T,D]
    grad_seed = torch.randn(num_tokens, config.hidden_size, dtype=torch.bfloat16, device="cuda")  # [T,D]

    ep_input = base_input.clone().requires_grad_(True)  # [T,D]
    ref_input = base_input.clone().requires_grad_(True)  # [T,D]

    ep_output, _ = block(ep_input)  # [T,D], LBLMetadata
    ref_output, _ = reference(ref_input)  # [T,D], LBLMetadata

    # ---- Forward parity: EP reconstructs the full single-GPU result ----
    assert ep_output.shape == ref_output.shape
    forward_rel_diff = _relative_diff(ep_output, ref_output)
    assert forward_rel_diff < 2e-2, f"[rank {rank}] forward relative diff too large: {forward_rel_diff}"

    # ---- Backward parity on the input (grads flow back through combine/dispatch) ----
    (ep_output.float() * grad_seed.float()).sum().backward()
    (ref_output.float() * grad_seed.float()).sum().backward()

    input_grad_rel_diff = _relative_diff(ep_input.grad, ref_input.grad)
    assert input_grad_rel_diff < 5e-2, f"[rank {rank}] input-grad relative diff too large: {input_grad_rel_diff}"

    # ---- Gate grad parity: the router gate is replicated (not EP-sharded), so on
    # identical params + identical local input its grad must match the reference. ----
    gate_grad_rel_diff = _relative_diff(block.gate.weight.grad, reference.gate.weight.grad)
    assert gate_grad_rel_diff < 5e-2, f"[rank {rank}] gate-grad relative diff too large: {gate_grad_rel_diff}"

    # ---- Expert weight-grad parity ----
    # An EP-local expert accumulates gradient from tokens routed to it from EVERY
    # rank, so the per-rank reference grads (local to each rank's own tokens) must
    # be summed across the EP group before comparing this rank's owned expert slice.
    for param_name in ("gate_up_proj", "down_proj"):
        ref_grad_full = getattr(reference.experts, param_name).grad.float().clone()  # [E,...]
        dist.all_reduce(ref_grad_full, op=dist.ReduceOp.SUM)  # [E,...]
        owned_ref_grad = ref_grad_full[rank * experts_per_rank : (rank + 1) * experts_per_rank]  # [E_local,...]
        ep_grad_local = getattr(block.experts, param_name).grad.to_local()  # [E_local,...]
        expert_grad_rel_diff = _relative_diff(ep_grad_local, owned_ref_grad)
        assert expert_grad_rel_diff < 5e-2, (
            f"[rank {rank}] expert '{param_name}' grad relative diff too large: {expert_grad_rel_diff}"
        )

    dist.barrier()
