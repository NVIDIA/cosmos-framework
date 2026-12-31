# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""GPU parity of every expert-parallel communication backend against the full-expert block.

Run one backend per process (a device-side trap in the library must not take down the other):

    for b in all_to_all hybrid_ep; do
        torchrun --standalone --nproc_per_node=4 -m pytest --L1 --GPU -k $b \\
            cosmos_framework/parallelism/strategies/ep_backends_test.py
    done

HybridEP runs sync-free (static capacity, the default once ``max_tokens_per_rank`` is set) and
host-synced; ``all_to_all`` is always host-synced. HybridEP tests skip when ``deep_ep`` with
``HybridEPBuffer`` (DeepEP's hybrid-ep branch) is not installed.
"""

import copy
import importlib
import os
import sys
import types
from collections.abc import Iterator
from typing import Any, cast

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, init_device_mesh
from torch.distributed.tensor.parallel import parallelize_module
from torch.utils.checkpoint import checkpoint

from cosmos_framework.model.reasoner.qwen3_vl_moe.configuration_qwen3_vl_moe import (
    Qwen3VLMoeTextConfig,
)
from cosmos_framework.model.reasoner.qwen3_vl_moe.qwen3_vl_moe import (
    Qwen3VLMoeTextSparseMoeBlock,
    route_tokens,
)
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts import interface
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.contracts import (
    GROUPED_GEMMS,
    MoEBackendConfig,
)
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.native import NativeMoEExperts
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.native_kernels import (
    EP_TOKEN_GROUP_ALIGN_SIZE_M,
)
from cosmos_framework.parallelism.strategies import ep_backends
from cosmos_framework.parallelism.strategies.ep_backends import (
    ExpertParallelBackendConfig,
    _SplitTransport,
    close_ep_backends,
    local_experts,
    mark_routed_rows_unbacked,
)
from cosmos_framework.parallelism.strategies.expert_parallel import ExpertParallel

pytestmark = [pytest.mark.L1, pytest.mark.GPU]

_REQUIRED_MODULE = {
    "all_to_all": None,
    "hybrid_ep": "deep_ep",
    "cudnn_mok": "cudnn.moe_ep.cutemok",
}
MAX_TOKENS_PER_RANK = 1024
# Rows a test adds to a rank's uneven token count (a second, longer forward); kept inside the budget.
UNEVEN_TOKENS_HEADROOM = 64


def _uneven_tokens(base: int) -> int:
    """This rank's token count when ranks hold different counts: ``base`` on rank 0, rising evenly to
    ``MAX_TOKENS_PER_RANK - UNEVEN_TOKENS_HEADROOM`` on the last rank.

    Every admitted world size gets distinct counts, and the largest count plus the headroom stays within
    the token budget: a rank over the budget rejects its input while its peers enter the collective.
    """
    rank, world_size = dist.get_rank(), dist.get_world_size()
    step = (MAX_TOKENS_PER_RANK - UNEVEN_TOKENS_HEADROOM - base) // max(world_size - 1, 1)
    return base + step * rank


HIDDEN, INTERMEDIATE, NUM_EXPERTS, TOP_K = 1024, 512, 8, 4


def _poison_allocator() -> None:
    """Leave NaN in the caching allocator's free blocks, so an uninitialized buffer that reaches a
    GEMM (for example a padding row in a receive buffer) shows up as a non-finite gradient."""
    poison = torch.full((256 * 2**20,), float("nan"), dtype=torch.bfloat16, device="cuda")  # 512 MiB
    del poison


def _require(backend: str) -> None:
    if backend == "cudnn_mok" and torch.cuda.get_device_capability() not in {(10, 0), (10, 3)}:
        pytest.skip("CuTe MoK requires Blackwell SM100/SM103")
    module_name = _REQUIRED_MODULE[backend]
    if module_name is not None:
        pytest.importorskip(module_name)
    if backend == "hybrid_ep" and not hasattr(importlib.import_module("deep_ep"), "HybridEPBuffer"):
        pytest.skip("deep_ep without HybridEPBuffer (build DeepEP's hybrid-ep branch)")


def _relative_diff(actual: torch.Tensor, reference: torch.Tensor) -> float:  # both: [*shape]
    actual, reference = actual.float(), reference.float()
    return ((actual - reference).norm() / reference.norm().clamp_min(1e-12)).item()


@pytest.fixture(scope="module")
def ep_mesh() -> Iterator[object]:
    # torchrun sets TORCHELASTIC_RUN_ID; a cluster launcher may set RANK (and a shared MASTER_PORT) on its own.
    if "TORCHELASTIC_RUN_ID" not in os.environ or int(os.environ.get("WORLD_SIZE", "1")) < 2:
        pytest.skip("Requires a torchrun multi-GPU launch")
    if not torch.cuda.is_available():
        pytest.skip("Requires CUDA")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    if not dist.is_initialized():
        dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    world_size = dist.get_world_size()
    if NUM_EXPERTS % world_size:
        pytest.skip(f"num_experts={NUM_EXPERTS} must divide across world_size={world_size}")
    yield init_device_mesh("cuda", [world_size], mesh_dim_names=["ep"])
    # Library state must go before the process group (see close_ep_backends).
    close_ep_backends()
    dist.destroy_process_group()


@pytest.mark.parametrize(
    ("sync_free", "case", "backend"),
    [
        pytest.param(sync_free, case, backend, id=f"{'sync_free' if sync_free else 'host_synced'}-{case}-{backend}")
        for sync_free in (True, False)
        for case in ("uniform", "uneven_masked", "hot_rank", "cold_rank")
        for backend in ("all_to_all", "hybrid_ep", "cudnn_mok")
    ]
    + [pytest.param(True, "odd_topk", "cudnn_mok", id="sync_free-odd_topk-cudnn_mok")],
)
def test_ep_backend_matches_full_expert_block(ep_mesh: object, backend: str, case: str, sync_free: bool) -> None:
    """EP over ``backend`` reproduces the single-GPU block's output and every gradient.

    ``uneven_masked`` gives each rank a different token count and marks a quarter of the rows as
    padding filled with NaN: padding must neither reach the experts nor affect any real output or
    gradient, and ranks with fewer tokens must still take part in every collective.

    ``hot_rank`` is the dropless worst case: every token on every rank, at the full
    ``max_tokens_per_rank``, picks all of rank 0's experts, so rank 0 receives the most rows any
    routing can send it (see ``worst_case_imbalance``). No row may be dropped.

    ``cold_rank`` is the opposite end: no token on any rank picks the last rank's experts, so a
    host-synced dispatch hands that rank no rows at all. Its expert weight gradients must still come
    out defined (exactly zero), as every other rank's do. The block runs compiled, as in training:
    the compiled backward hands ``torch._grouped_mm`` an empty operand with strides it rejects,
    which eager autograd does not.

    ``odd_topk`` exercises MoK with a 768-token budget and top-k 7: the route buffer is not
    divisible by the library's default 2048-byte gather chunk.
    """
    _require(backend)
    if backend in {"all_to_all", "cudnn_mok"} and not sync_free:
        pytest.skip("No alternate sync mode for this backend")
    rank, world_size = dist.get_rank(), dist.get_world_size()
    experts_per_rank = NUM_EXPERTS // world_size
    _poison_allocator()
    top_k = 7 if case == "odd_topk" else TOP_K
    token_budget = 768 if case == "odd_topk" else MAX_TOKENS_PER_RANK

    config = Qwen3VLMoeTextConfig(
        hidden_size=HIDDEN,
        moe_intermediate_size=INTERMEDIATE,
        num_experts=NUM_EXPERTS,
        num_experts_per_tok=top_k,
        hidden_act="silu",
    )
    torch.manual_seed(0)
    block = Qwen3VLMoeTextSparseMoeBlock(config)
    block.init_weights()
    block = block.to(device="cuda", dtype=torch.bfloat16)
    for tensor in list(block.parameters()) + list(block.buffers()):
        dist.broadcast(tensor.data, src=0)

    # A shared input direction that rank 0's experts' router rows align with (hot_rank), or that the
    # last rank's experts' router rows point away from (cold_rank).
    direction = torch.ones(HIDDEN, device="cuda") / HIDDEN**0.5  # [D]
    cold_experts = slice(NUM_EXPERTS - experts_per_rank, NUM_EXPERTS)
    with torch.no_grad():
        if case == "hot_rank":
            block.gate.weight[:experts_per_rank] = (16.0 * direction).to(block.gate.weight.dtype)
        elif case == "cold_rank":
            block.gate.weight[cold_experts] = (-16.0 * direction).to(block.gate.weight.dtype)
    backend_config = ExpertParallelBackendConfig(
        backend=backend,
        max_tokens_per_rank=token_budget,
        sync_free=sync_free,
        num_sms=32 if backend == "cudnn_mok" and case == "uniform" else None,
    )
    reference = copy.deepcopy(block)
    parallelize_module(
        module=block.experts,
        device_mesh=cast(DeviceMesh, ep_mesh),
        parallelize_plan=ExpertParallel(ep_backend_config=backend_config),
    )
    assert isinstance(block.experts.gate_up_proj, DTensor)
    block.train()
    reference.train()

    torch.manual_seed(1000 + rank)
    num_tokens = {
        "uniform": 512,
        "uneven_masked": _uneven_tokens(256),
        "hot_rank": MAX_TOKENS_PER_RANK,
        "cold_rank": 512,
        "odd_topk": 512,
    }[case]
    base_input = torch.randn(num_tokens, HIDDEN, dtype=torch.bfloat16, device="cuda")  # [T,D]
    if case in ("hot_rank", "cold_rank"):
        base_input = base_input + (16.0 * direction).to(base_input.dtype)  # [T,D]
    grad_seed = torch.randn(num_tokens, HIDDEN, dtype=torch.bfloat16, device="cuda")  # [T,D]
    token_mask = None
    if case == "uneven_masked":
        token_mask = torch.rand(num_tokens, device="cuda") > 0.25  # [T]
        base_input = base_input.masked_fill(~token_mask.unsqueeze(1), float("nan"))  # padding carries NaN
        grad_seed = grad_seed.masked_fill(~token_mask.unsqueeze(1), 0.0)

    ep_input = base_input.clone().requires_grad_(True)
    ref_input = base_input.clone().requires_grad_(True)
    routed: list[torch.Tensor] = []
    hook = block.experts.register_forward_pre_hook(
        lambda _, args, kwargs: routed.append(kwargs["expert_indices"]), with_kwargs=True
    )  # expert_indices: [T,K]
    ep_forward = torch.compile(block) if case == "cold_rank" else block
    ep_output, _ = ep_forward(ep_input, token_mask=token_mask)
    hook.remove()
    if case == "hot_rank":
        # Every token selected every one of rank 0's experts: rank 0's receive load is the worst case.
        hot = (routed[0] < experts_per_rank).sum(dim=-1)  # [T]
        assert bool((hot == min(TOP_K, experts_per_rank)).all()), f"[rank {rank}] routing is not worst-case"
    if case == "cold_rank":
        # No token on any rank picked the last rank's experts: that rank receives no routed rows.
        cold_picks = ((routed[0] >= cold_experts.start).sum()).reshape(1)  # [1]
        dist.all_reduce(cold_picks)
        assert int(cold_picks.item()) == 0, f"[rank {rank}] the last rank's experts were routed to"
    ref_output, _ = reference(ref_input, token_mask=token_mask)

    real = slice(None) if token_mask is None else token_mask
    assert torch.isfinite(ep_output[real]).all(), f"[{backend} rank {rank}] non-finite output on real tokens"
    forward_diff = _relative_diff(ep_output[real], ref_output[real])
    assert forward_diff < 2e-2, f"[{backend} rank {rank}] forward relative diff {forward_diff}"

    (ep_output[real].float() * grad_seed[real].float()).sum().backward()
    (ref_output[real].float() * grad_seed[real].float()).sum().backward()

    input_diff = _relative_diff(ep_input.grad[real], ref_input.grad[real])
    assert input_diff < 5e-2, f"[{backend} rank {rank}] input-grad relative diff {input_diff}"
    gate_diff = _relative_diff(block.gate.weight.grad, reference.gate.weight.grad)
    assert gate_diff < 5e-2, f"[{backend} rank {rank}] gate-grad relative diff {gate_diff}"
    for param_name in ("gate_up_proj", "down_proj"):
        ref_grad = getattr(reference.experts, param_name).grad.float().clone()  # [E,...]
        dist.all_reduce(ref_grad)
        owned = ref_grad[rank * experts_per_rank : (rank + 1) * experts_per_rank]  # [E_local,...]
        ep_grad = getattr(block.experts, param_name).grad.to_local()  # [E_local,...]
        assert torch.isfinite(ep_grad).all(), f"[{backend} rank {rank}] non-finite {param_name} grad"
        if case == "cold_rank" and rank == world_size - 1:
            assert bool((ep_grad == 0).all()), (
                f"[{backend} rank {rank}] unrouted experts got a nonzero {param_name} grad"
            )
            continue
        expert_diff = _relative_diff(ep_grad, owned)
        assert expert_diff < 5e-2, f"[{backend} rank {rank}] {param_name} grad relative diff {expert_diff}"
    if rank == 0:
        print(
            f"\n[{backend}/{case}/{'sync_free' if sync_free else 'host_synced'}] rel diff: out {forward_diff:.1e} dx {input_diff:.1e} dgate {gate_diff:.1e}",
            flush=True,
        )
    dist.barrier()
    close_ep_backends()  # release the library state per case


def _routed_experts(
    ep_mesh: object, config: ExpertParallelBackendConfig, num_tokens: int, skew: float = 0.0, top_k: int = TOP_K
) -> tuple[NativeMoEExperts, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """EP-sharded experts plus routed inputs; ``skew`` > 0 makes low-numbered experts hotter."""
    torch.manual_seed(0)
    experts = NativeMoEExperts(HIDDEN, INTERMEDIATE, NUM_EXPERTS, top_k)
    experts.init_weights()
    experts = experts.to(device="cuda", dtype=torch.bfloat16)
    parallelize_module(
        module=experts, device_mesh=cast(DeviceMesh, ep_mesh), parallelize_plan=ExpertParallel(ep_backend_config=config)
    )
    generator = torch.Generator(device="cuda").manual_seed(100 + dist.get_rank())
    logits = torch.randn(num_tokens, NUM_EXPERTS, device="cuda", generator=generator)
    logits = logits - skew * torch.arange(NUM_EXPERTS, device="cuda")
    scores, indices = torch.topk(torch.softmax(logits, dim=-1), top_k, dim=-1)  # [T,K]
    # Per-expert counts built on the device (bincount would read its maximum back to the host).
    counts = torch.zeros(NUM_EXPERTS, dtype=torch.int64, device="cuda")
    counts = counts.scatter_add(0, indices.reshape(-1), torch.ones_like(indices.reshape(-1)))  # [E]
    hidden = torch.randn(num_tokens, HIDDEN, device="cuda", dtype=torch.bfloat16, generator=generator)
    return experts, hidden, scores, indices, counts  # scores fp32, as the router produces them


@pytest.mark.parametrize("backend", ["hybrid_ep"])
def test_ep_backend_dispatch_is_sync_free(ep_mesh: object, backend: str) -> None:
    """With a static capacity, a warm forward + backward never synchronizes the host with the GPU.

    ``torch.cuda.set_sync_debug_mode("error")`` raises on any PyTorch operation that waits for the
    device (``.item()``, ``.tolist()``, ``nonzero``, a blocking device-to-host copy, ...).
    """
    _require(backend)
    config = ExpertParallelBackendConfig(backend=backend, max_tokens_per_rank=MAX_TOKENS_PER_RANK)
    assert config.fixed_capacity
    # Ranks hold different token counts; the static slot count absorbs the difference.
    experts, hidden, scores, indices, counts = _routed_experts(ep_mesh, config, num_tokens=_uneven_tokens(512))

    def step() -> None:
        x = hidden.detach().requires_grad_(True)
        experts(x, scores, indices, counts).float().sum().backward()

    step()  # first call allocates library buffers and contexts, which may synchronize
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        step()
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()
    dist.barrier()
    close_ep_backends()  # release the library state per case


def test_hybrid_ep_handles_survive_a_wider_top_k_forward(ep_mesh: object) -> None:
    """Two outstanding forwards with different top-k, then one backward.

    DeepEP sizes each token's routing storage as max(num_experts, 2 * top_k) bytes: with 8 experts a
    top-2 forward needs 8 and a top-8 forward 16. Sharing one buffer, the second forward would regrow
    it and invalidate the handle the first keeps for its backward.
    """
    _require("hybrid_ep")
    config = ExpertParallelBackendConfig(backend="hybrid_ep", max_tokens_per_rank=MAX_TOKENS_PER_RANK)
    inputs: list[torch.Tensor] = []
    losses: list[torch.Tensor] = []
    for top_k in (2, NUM_EXPERTS):
        experts, hidden, scores, indices, counts = _routed_experts(ep_mesh, config, num_tokens=512, top_k=top_k)
        x = hidden.detach().requires_grad_(True)
        inputs.append(x)
        losses.append(experts(x, scores, indices, counts).float().sum())
    torch.stack(losses).sum().backward()
    for x in inputs:
        assert x.grad is not None and bool(x.grad.isfinite().all())
    torch.cuda.synchronize()
    dist.barrier()
    close_ep_backends()  # release the library state per case


@pytest.mark.parametrize("grouped_gemm", GROUPED_GEMMS)
@pytest.mark.parametrize("scored", [False, True], ids=["unscored", "scored"])
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
def test_static_capacity_expert_step_matches_reference_and_ignores_the_tail(
    ep_mesh: object, compiled: bool, scored: bool, grouped_gemm: str
) -> None:
    """Sync-free expert compute (grouped GEMMs + count-aware SwiGLU) touches only the routed rows.

    Rows past the routed count hold NaN, as an unwritten worst-case buffer may: the routed rows'
    outputs, the expert weight gradients and the routed rows' input gradients must match the
    reference on the routed prefix alone. Scored, the SwiGLU weights each row by its score as the
    native weighted SwiGLU does; the scores' gradient matches on the routed rows and is zero on the
    tail, which goes back through the dispatch's backward. Compiled with ``fullgraph=True``, so the
    SwiGLU custom op must not break the graph. Both grouped GEMMs run the experts' selection
    (``quack_dynamic`` on SM100 only); the reference always runs ``torch._grouped_mm``.
    """
    if grouped_gemm == "quack_dynamic" and (reason := interface._quack_unavailable()) is not None:
        pytest.skip(reason)
    torch.manual_seed(0)
    experts = NativeMoEExperts(HIDDEN, INTERMEDIATE, 4, TOP_K)
    experts.init_weights()
    experts = experts.to(device="cuda", dtype=torch.bfloat16)
    experts.backend_config = MoEBackendConfig(grouped_gemm=grouped_gemm)
    transport = _SplitTransport(
        cast(DeviceMesh, ep_mesh),
        ExpertParallelBackendConfig(backend="hybrid_ep", max_tokens_per_rank=MAX_TOKENS_PER_RANK),
    )
    assert transport.config.fixed_capacity
    counts = torch.tensor([8, 0, 24, 600], device="cuda")  # 632 routed (alignment-padded) rows
    num_valid, capacity = int(counts.sum()), 4000
    routed = torch.randn(capacity, HIDDEN, device="cuda", dtype=torch.bfloat16)  # [C,D]
    routed[num_valid:] = float("nan")  # the unwritten tail of a worst-case buffer
    routed.requires_grad_(True)
    reference_input = routed.detach()[:num_valid].clone().requires_grad_(True)  # [P,D]
    scores = torch.rand(capacity, device="cuda") if scored else None  # [C] fp32
    if scores is not None:
        scores[num_valid:] = float("nan")
        scores.requires_grad_(True)
    reference_scores = None if scores is None else scores.detach()[:num_valid].clone().requires_grad_(True)  # [P]

    def step(x: torch.Tensor, c: torch.Tensor, s: torch.Tensor | None) -> torch.Tensor:
        return transport.run_experts(experts, x, c, s)

    out = (torch.compile(step, fullgraph=True) if compiled else step)(routed, counts, scores)  # [C,D]
    # SiLU as act_fn None: the native fused weighted SwiGLU when scored. torch._grouped_mm, whatever the experts select.
    reference = experts._run_experts(
        experts.gate_up_proj, experts.down_proj, reference_input, counts, reference_scores, act_fn=None
    )  # [P,D], weights [E,2I,D], [E,D,I]
    assert torch.isfinite(out[:num_valid]).all()
    assert _relative_diff(out[:num_valid], reference) < 1e-2

    grad = torch.randn(num_valid, HIDDEN, device="cuda", dtype=torch.bfloat16)  # [P,D]
    weights = (experts.gate_up_proj, experts.down_proj)
    inputs = (routed, *weights) + (() if scores is None else (scores,))
    reference_inputs = (reference_input, *weights) + (() if reference_scores is None else (reference_scores,))
    grads = torch.autograd.grad(out[:num_valid], inputs, grad)
    reference_grads = torch.autograd.grad(reference, reference_inputs, grad)
    assert torch.isfinite(grads[0][:num_valid]).all()
    assert _relative_diff(grads[0][:num_valid], reference_grads[0]) < 2e-2
    for actual, expected in zip(grads[1:3], reference_grads[1:3], strict=True):
        assert torch.isfinite(actual).all()
        assert _relative_diff(actual, expected) < 2e-2
    if scored:
        assert _relative_diff(grads[3][:num_valid], reference_grads[3]) < 2e-2
        assert bool((grads[3][num_valid:] == 0).all())


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
@pytest.mark.parametrize("sync_free", [True, False], ids=["sync_free", "host_synced"])
def test_expert_step_on_a_rank_with_no_routed_rows(ep_mesh: object, compiled: bool, sync_free: bool) -> None:
    """A host-synced receive with no rows still runs the experts' forward and backward.

    ``torch._grouped_mm``'s backward rejects an empty operand. The rank must return an empty output
    and its input gradient, and its expert weight gradients must be defined and exactly zero, so the
    rank takes part in the expert gradient reduction like every other rank.
    """
    torch.manual_seed(0)
    experts = NativeMoEExperts(HIDDEN, INTERMEDIATE, 4, TOP_K)
    experts.init_weights()
    experts = experts.to(device="cuda", dtype=torch.bfloat16)
    transport = _SplitTransport(
        cast(DeviceMesh, ep_mesh),
        ExpertParallelBackendConfig(backend="hybrid_ep", max_tokens_per_rank=MAX_TOKENS_PER_RANK, sync_free=sync_free),
    )
    assert transport.config.fixed_capacity == sync_free
    routed = torch.empty(0, HIDDEN, device="cuda", dtype=torch.bfloat16, requires_grad=True)  # [0,D]
    counts = torch.zeros(4, dtype=torch.int64, device="cuda")  # [E_local]

    def step(x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return transport.run_experts(experts, x, c)

    out = (torch.compile(step, fullgraph=True) if compiled else step)(routed, counts)  # [0,D]
    assert out.shape == (0, HIDDEN)
    weights = (experts.gate_up_proj, experts.down_proj)
    grad_input, *grad_weights = torch.autograd.grad(out.float().sum(), (routed, *weights))
    assert grad_input.shape == (0, HIDDEN)
    for weight, grad in zip(weights, grad_weights, strict=True):
        assert grad.shape == weight.shape
        assert bool((grad == 0).all())


@pytest.mark.parametrize("sync_free", [True, False], ids=["sync_free", "host_synced"])
@pytest.mark.parametrize(
    "schedule",
    # One forward; or two (as teacher forcing's clean and noisy passes) through the same experts before backward,
    # with the same or a different token count, backpropagated together or the earlier one first while the later
    # graph is live; or one forward backpropagated twice through its retained graph.
    [
        "one_forward",
        "two_forwards_same_tokens",
        "two_forwards_different_tokens",
        "earlier_forward_first",
        "retained_graph",
    ],
)
def test_hybrid_ep_recompute_dispatches_again(
    ep_mesh: object, sync_free: bool, schedule: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under activation checkpointing, each recompute dispatches again from its own recomputed routing.

    The block runs checkpointed (non-reentrant, as in training) with a different token count on
    each rank, once or twice before backward (as teacher forcing's clean and noisy passes), or
    backpropagated twice through a retained graph. Outputs and every gradient must match the
    single-GPU block. Every forward and every recompute derives its layout afresh (no handle) with
    ``max_tokens_per_rank`` token slots, blocking only when host-synced; the other backward
    dispatches (combine's backward) reuse their combine's handle.
    """
    _require("hybrid_ep")
    from deep_ep import HybridEPBuffer

    rank, world_size = dist.get_rank(), dist.get_world_size()
    experts_per_rank = NUM_EXPERTS // world_size
    calls: list[dict[str, bool]] = []
    original_dispatch = HybridEPBuffer.dispatch_with_permute

    def spy_dispatch(self: Any, **kwargs: Any) -> Any:
        calls.append(
            dict(
                in_backward=torch._C._current_graph_task_id() != -1,
                fresh=kwargs.get("handle") is None,
                with_probs=kwargs.get("probs") is not None,
                non_blocking=bool(kwargs.get("non_blocking")),
            )
        )
        return original_dispatch(self, **kwargs)

    monkeypatch.setattr(HybridEPBuffer, "dispatch_with_permute", spy_dispatch)

    config = Qwen3VLMoeTextConfig(
        hidden_size=HIDDEN,
        moe_intermediate_size=INTERMEDIATE,
        num_experts=NUM_EXPERTS,
        num_experts_per_tok=TOP_K,
        hidden_act="silu",
    )
    torch.manual_seed(0)
    block = Qwen3VLMoeTextSparseMoeBlock(config)
    block.init_weights()
    block = block.to(device="cuda", dtype=torch.bfloat16)
    for tensor in list(block.parameters()) + list(block.buffers()):
        dist.broadcast(tensor.data, src=0)
    reference = copy.deepcopy(block)
    backend_config = ExpertParallelBackendConfig(
        backend="hybrid_ep", max_tokens_per_rank=MAX_TOKENS_PER_RANK, sync_free=sync_free
    )
    parallelize_module(
        module=block.experts,
        device_mesh=cast(DeviceMesh, ep_mesh),
        parallelize_plan=ExpertParallel(ep_backend_config=backend_config),
    )
    block.train()
    reference.train()

    torch.manual_seed(1000 + rank)
    num_tokens = _uneven_tokens(256)
    token_counts = {
        "one_forward": [num_tokens],
        "two_forwards_same_tokens": [num_tokens, num_tokens],
        "two_forwards_different_tokens": [num_tokens, num_tokens + UNEVEN_TOKENS_HEADROOM],
        "earlier_forward_first": [num_tokens, num_tokens],
        "retained_graph": [num_tokens],
    }[schedule]
    ep_losses, ref_losses, ep_inputs, ref_inputs = [], [], [], []
    for forward_tokens in token_counts:
        base_input = torch.randn(forward_tokens, HIDDEN, dtype=torch.bfloat16, device="cuda")  # [T,D]
        grad_seed = torch.randn(forward_tokens, HIDDEN, dtype=torch.bfloat16, device="cuda")  # [T,D]
        ep_input = base_input.clone().requires_grad_(True)
        ref_input = base_input.clone().requires_grad_(True)
        ep_output = checkpoint(lambda x: block(x)[0], ep_input, use_reentrant=False)  # [T,D]
        ref_output, _ = reference(ref_input)
        assert _relative_diff(ep_output, ref_output) < 2e-2
        ep_losses.append((ep_output.float() * grad_seed.float()).sum())
        ref_losses.append((ref_output.float() * grad_seed.float()).sum())
        ep_inputs.append(ep_input)
        ref_inputs.append(ref_input)
    for losses in (ep_losses, ref_losses):
        if schedule == "earlier_forward_first":
            for loss in losses:
                loss.backward()
        elif schedule == "retained_graph":
            losses[0].backward(retain_graph=True)
            losses[0].backward()
        else:
            torch.stack(losses).sum().backward()
    assert block.gate.weight.grad is not None and reference.gate.weight.grad is not None
    for ep_input, ref_input in zip(ep_inputs, ref_inputs, strict=True):
        assert ep_input.grad is not None and ref_input.grad is not None
        assert _relative_diff(ep_input.grad, ref_input.grad) < 5e-2, f"[rank {rank}] input grad"
    assert _relative_diff(block.gate.weight.grad, reference.gate.weight.grad) < 5e-2
    for param_name in ("gate_up_proj", "down_proj"):
        ref_grad = getattr(reference.experts, param_name).grad.float().clone()  # [E,...]
        dist.all_reduce(ref_grad)
        owned = ref_grad[rank * experts_per_rank : (rank + 1) * experts_per_rank]  # [E_local,...]
        ep_grad = getattr(block.experts, param_name).grad.to_local()  # [E_local,...]
        assert _relative_diff(ep_grad, owned) < 5e-2, f"[rank {rank}] {param_name} grad"

    forward_calls = [c for c in calls if not c["in_backward"]]
    backward_calls = [c for c in calls if c["in_backward"]]
    recompute_calls = [c for c in backward_calls if c["with_probs"]]  # combine's backward sends no probs
    assert len(forward_calls) == len(token_counts) and all(c["fresh"] for c in forward_calls), calls
    num_recomputes = len(token_counts) * (2 if schedule == "retained_graph" else 1)
    assert len(recompute_calls) == num_recomputes and all(c["fresh"] for c in recompute_calls), calls
    assert all(c["non_blocking"] == sync_free for c in forward_calls + recompute_calls), calls
    assert all(not c["fresh"] for c in backward_calls if not c["with_probs"]), calls
    dist.barrier()
    close_ep_backends()


def test_local_experts_compile_once_for_any_row_count() -> None:
    """One compiled local-experts graph serves every received row count, with the scores fused.

    With a backed row count, Inductor indexes 32 bit and guards on ``hidden * rows < 2**31``, so a hot
    rank past about 0.5M rows (hidden 4096) recompiled while every other rank waited. Marked unbacked,
    the rows get 64-bit indexing from the first compile and no size guard. 600K rows crosses that bound.
    """
    if not torch.cuda.is_available():
        pytest.skip("Requires CUDA")
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    torch.manual_seed(0)
    experts = NativeMoEExperts(4096, 64, 2, 1).to(device="cuda", dtype=torch.bfloat16)
    experts.init_weights()
    compiled = mark_routed_rows_unbacked(torch.compile(local_experts, fullgraph=True, dynamic=True))
    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()
    for rows in (64, 4096, 600_000):
        routed_input = torch.randn(rows, 4096, device="cuda", dtype=torch.bfloat16, requires_grad=True)  # [P,D]
        counts = torch.tensor([rows // 2, rows // 2], device="cuda", dtype=torch.int32)  # [E_local]
        row_scores = torch.rand(rows, device="cuda", requires_grad=True)  # [P]
        out = compiled(experts, routed_input, counts, row_scores)  # [P,D]
        out.float().square().mean().backward()
        assert routed_input.grad is not None and row_scores.grad is not None
        if rows == 64:
            # The scores scale each row's expert output, as applying them before down_proj does.
            expected = local_experts(experts, routed_input.detach(), counts, None) * row_scores.detach().unsqueeze(
                -1
            )  # [P,D] fp32
            assert _relative_diff(out, expected) < 2e-2
    unique_graphs = torch._dynamo.utils.counters["stats"]["unique_graphs"]
    torch._dynamo.reset()
    assert unique_graphs == 1, f"{unique_graphs} compiled graphs for row counts 64, 4096 and 600K"


def test_rank_with_no_routed_rows_reuses_the_compiled_expert_graph() -> None:
    """A zero-row receive runs the compiled experts with the graph of a routed call.

    The padding the experts run on is appended to the empty input and scores, so it keeps their
    autograd state; padding scores allocated on their own would not require grad and would compile
    a second graph the first time each rank received no rows. The weight gradients stay exactly zero.
    """
    if not torch.cuda.is_available():
        pytest.skip("Requires CUDA")
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    torch.manual_seed(0)
    experts = NativeMoEExperts(HIDDEN, INTERMEDIATE, 2, 1).to(device="cuda", dtype=torch.bfloat16)
    experts.init_weights()
    # Host-synced HybridEP: the transport hands the scores to the experts. run_experts never uses the mesh.
    transport = _SplitTransport(
        cast(DeviceMesh, None),
        ExpertParallelBackendConfig(backend="hybrid_ep", max_tokens_per_rank=MAX_TOKENS_PER_RANK, sync_free=False),
    )
    transport.local_experts_fn = mark_routed_rows_unbacked(torch.compile(local_experts, fullgraph=True, dynamic=True))
    weights = (experts.gate_up_proj, experts.down_proj)
    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()
    try:
        for rows in (64, 0):
            routed = torch.randn(rows, HIDDEN, device="cuda", dtype=torch.bfloat16, requires_grad=True)  # [P,D]
            counts = torch.tensor([rows // 2, rows - rows // 2], device="cuda", dtype=torch.int32)  # [E_local]
            scores = torch.rand(rows, device="cuda", requires_grad=True)  # [P] fp32, as dispatch returns them
            out = transport.run_experts(experts, routed, counts, scores)  # [P,D]
            assert out.shape == (rows, HIDDEN)
            grad_input, grad_scores, *grad_weights = torch.autograd.grad(
                out.float().square().sum(), (routed, scores, *weights)
            )
            assert grad_input.shape == (rows, HIDDEN) and grad_scores.shape == (rows,)
            if rows == 0:
                for weight, grad in zip(weights, grad_weights, strict=True):
                    assert grad.shape == weight.shape
                    assert bool((grad == 0).all())
        unique_graphs = torch._dynamo.utils.counters["stats"]["unique_graphs"]
    finally:
        torch._dynamo.reset()
    assert unique_graphs == 1, f"{unique_graphs} compiled expert graphs for a routed and a zero-row call"


def test_hybrid_ep_buffers_are_not_shared_across_configurations(monkeypatch: pytest.MonkeyPatch) -> None:
    """Transports with different token budgets, SM counts or routing widths get their own HybridEP buffer.

    A shared buffer would regrow for the larger budget and invalidate the handles the other's
    forwards keep for their backward.
    """
    created: list[dict[str, Any]] = []

    class FakeHybridEPBuffer:
        def __init__(self, **kwargs: Any) -> None:
            created.append(kwargs)

    monkeypatch.setitem(sys.modules, "deep_ep", types.SimpleNamespace(HybridEPBuffer=FakeHybridEPBuffer))
    monkeypatch.setattr(ep_backends, "_register_teardown", lambda: None)
    monkeypatch.setattr(ep_backends, "_HYBRID_EP_BUFFERS", {})
    group = cast(dist.ProcessGroup, types.SimpleNamespace(group_name="ep"))

    first = ep_backends._hybrid_ep_buffer(group, HIDDEN, 1024, 2, None, 8)
    assert ep_backends._hybrid_ep_buffer(group, HIDDEN, 1024, 2, None, 8) is first  # the same configuration shares
    assert ep_backends._hybrid_ep_buffer(group, HIDDEN, 2048, 2, None, 8) is not first
    assert ep_backends._hybrid_ep_buffer(group, HIDDEN, 1024, 2, 16, 8) is not first
    assert ep_backends._hybrid_ep_buffer(group, HIDDEN, 1024, 2, None, 16) is not first
    assert [kwargs["max_num_of_tokens_per_rank"] for kwargs in created] == [1024, 2048, 1024, 1024]


def test_hybrid_ep_dropped_route_adds_zero_even_with_a_non_finite_score() -> None:
    """A dropped route (expert ``-1``) adds exactly zero to the dense probabilities, whatever its score.

    Token 0 routes to expert 0 (0.8) and drops its second slot, whose score is NaN: expert 0 keeps
    0.8. Token 1 has no dropped route and checks that real routes still land where they point.
    """
    scores = torch.tensor([[0.8, float("nan")], [0.3, 0.7]], requires_grad=True)  # [T,K] fp32
    indices = torch.tensor([[0, -1], [2, 0]])  # [T,K]
    probs = ep_backends._dense_route_probs(scores, indices, num_experts=4)  # [T,E]
    torch.testing.assert_close(probs, torch.tensor([[0.8, 0.0, 0.0, 0.0], [0.7, 0.0, 0.3, 0.0]]))
    probs.sum().backward()
    assert scores.grad is not None
    torch.testing.assert_close(scores.grad, torch.tensor([[1.0, 0.0], [1.0, 1.0]]))  # the dropped slot gets none


def test_sync_free_dispatch_requires_silu_experts() -> None:
    """Only the SiLU kernel bounds a static buffer's expert step to its routed rows, so sync-free HybridEP
    rejects other activations; host-synced dispatch, sized to the routed rows, takes them."""
    mesh = cast(DeviceMesh, types.SimpleNamespace(size=lambda: 1))
    sync_free = ExpertParallelBackendConfig(backend="hybrid_ep", max_tokens_per_rank=MAX_TOKENS_PER_RANK)
    gelu = NativeMoEExperts(HIDDEN, INTERMEDIATE, NUM_EXPERTS, TOP_K, activation="gelu")
    # As NativeMoEExperts.from_experts leaves an upstream module without ``activation``: the function decides.
    relabelled = NativeMoEExperts(HIDDEN, INTERMEDIATE, NUM_EXPERTS, TOP_K)
    relabelled.act_fn = torch.nn.GELU()
    for experts in (gelu, relabelled):
        with pytest.raises(ValueError, match="requires SiLU experts"):
            ExpertParallel(ep_backend_config=sync_free)._apply(experts, mesh)


def test_capacity_factor_validation_and_sizing() -> None:
    """A capacity factor applies to sync-free HybridEP only, is positive, and scales the balanced rows up to
    the worst case."""
    for kwargs in (
        dict(backend="all_to_all", capacity_factor=0.5),
        dict(backend="hybrid_ep", max_tokens_per_rank=MAX_TOKENS_PER_RANK, sync_free=False, capacity_factor=0.5),
        dict(backend="nccl_ep", max_tokens_per_rank=MAX_TOKENS_PER_RANK),  # not a backend of this framework
        dict(backend="hybrid_ep", max_tokens_per_rank=0),  # hybrid_ep sizes its buffer from the token count
        dict(backend="hybrid_ep", max_tokens_per_rank=MAX_TOKENS_PER_RANK, capacity_factor=0.0),
        dict(backend="hybrid_ep", max_tokens_per_rank=MAX_TOKENS_PER_RANK, capacity_factor=-1.0),
    ):
        with pytest.raises(ValueError):
            ExpertParallelBackendConfig(**kwargs)  # type: ignore[arg-type]
    align = EP_TOKEN_GROUP_ALIGN_SIZE_M
    dropless = ExpertParallelBackendConfig(backend="hybrid_ep", max_tokens_per_rank=17_408)
    capped = ExpertParallelBackendConfig(backend="hybrid_ep", max_tokens_per_rank=17_408, capacity_factor=4.0)
    past_worst = ExpertParallelBackendConfig(backend="hybrid_ep", max_tokens_per_rank=17_408, capacity_factor=32.0)
    # EP16, 8 local experts, top-8: 16 * 17,408 * 8 worst-case rows (16x the balanced 17,408 * 8), plus 8
    # alignment groups. A factor of 4 holds 4x the balanced rows; one past the worst case keeps the worst case.
    worst = 16 * 17_408 * 8 + 8 * align
    assert ep_backends._recv_capacity(dropless, top_k=8, num_local_experts=8, ep_size=16) == worst
    assert ep_backends._recv_capacity(capped, top_k=8, num_local_experts=8, ep_size=16) == 4 * 17_408 * 8 + 8 * align
    assert ep_backends._recv_capacity(past_worst, top_k=8, num_local_experts=8, ep_size=16) == worst
    assert ep_backends._capping_capacity_factor(capped, top_k=8, num_local_experts=8, ep_size=16) == 4.0
    assert ep_backends._capping_capacity_factor(past_worst, top_k=8, num_local_experts=8, ep_size=16) is None


def _hybrid_ep_capped_step(
    ep_mesh: object, capacity_factor: float, case: str
) -> tuple[torch.Tensor, torch.Tensor, Any, tuple[torch.Tensor | None, torch.Tensor | None], torch.Tensor, int]:
    """One forward + backward of a HybridEP sync-free MoE block with a capacity factor, under activation
    checkpointing (so the recompute dispatches again), and the same step of the full-expert reference.

    Returns the EP and reference outputs, the EP block and reference, the input grad pair, and the
    number of this rank's forward dispatches that dropped rows.
    """
    rank, world_size = dist.get_rank(), dist.get_world_size()
    experts_per_rank = NUM_EXPERTS // world_size
    config = Qwen3VLMoeTextConfig(
        hidden_size=HIDDEN,
        moe_intermediate_size=INTERMEDIATE,
        num_experts=NUM_EXPERTS,
        num_experts_per_tok=TOP_K,
        hidden_act="silu",
    )
    torch.manual_seed(0)
    block = Qwen3VLMoeTextSparseMoeBlock(config)
    block.init_weights()
    block = block.to(device="cuda", dtype=torch.bfloat16)
    for tensor in list(block.parameters()) + list(block.buffers()):
        dist.broadcast(tensor.data, src=0)
    direction = torch.ones(HIDDEN, device="cuda") / HIDDEN**0.5  # [D]
    if case == "hot_rank":
        with torch.no_grad():
            block.gate.weight[:experts_per_rank] = (16.0 * direction).to(block.gate.weight.dtype)
    backend_config = ExpertParallelBackendConfig(
        backend="hybrid_ep", max_tokens_per_rank=MAX_TOKENS_PER_RANK, sync_free=True, capacity_factor=capacity_factor
    )
    reference = copy.deepcopy(block)
    parallelize_module(
        module=block.experts,
        device_mesh=cast(DeviceMesh, ep_mesh),
        parallelize_plan=ExpertParallel(ep_backend_config=backend_config),
    )
    block.train()
    reference.train()

    torch.manual_seed(1000 + rank)
    num_tokens = MAX_TOKENS_PER_RANK if case == "hot_rank" else 512
    base_input = torch.randn(num_tokens, HIDDEN, dtype=torch.bfloat16, device="cuda")  # [T,D]
    if case == "hot_rank":
        base_input = base_input + (16.0 * direction).to(base_input.dtype)  # [T,D]
    ep_input = base_input.clone().requires_grad_(True)
    ref_input = base_input.clone().requires_grad_(True)
    ep_backends.reset_hybrid_ep_token_drop_counts()
    ep_output = cast(
        torch.Tensor,
        checkpoint(lambda x: block(x)[0], ep_input, use_reentrant=False),
    )  # [T,D]
    counts_after_forward = ep_backends.hybrid_ep_token_drop_counts()
    assert counts_after_forward is not None
    forward_dispatches, forward_drops = counts_after_forward.tolist()
    assert forward_dispatches == 1, f"{forward_dispatches} dispatches counted for one forward"
    ref_output, _ = reference(ref_input)
    ep_output.float().square().sum().backward()
    ref_output.float().square().sum().backward()
    total = ep_backends.hybrid_ep_token_drop_counts()
    # The recompute re-derives the forward's layout; only forward dispatches count, so it adds neither the
    # dispatch nor the drop again.
    assert total is not None and total.tolist() == [forward_dispatches, forward_drops]
    # Validation and in-training sampling forwards run without grad: they count in no training window.
    with torch.no_grad():
        block(base_input)
    after_observation = ep_backends.hybrid_ep_token_drop_counts()
    assert after_observation is not None and after_observation.tolist() == [forward_dispatches, forward_drops]
    return ep_output, ref_output, (block, reference), (ep_input.grad, ref_input.grad), base_input, forward_drops


def test_hybrid_ep_capacity_factor_without_overflow_matches_dropless(ep_mesh: object) -> None:
    """A capacity at least the routed rows drops nothing: the capped block matches the full-expert one."""
    _require("hybrid_ep")
    rank = dist.get_rank()
    # Random routing over 2 local experts of top-4: about T * K rows per rank, the balanced load. A factor of
    # 1 sizes the capacity to the balanced load of MAX_TOKENS_PER_RANK tokens, twice the 512 routed here.
    ep_output, ref_output, (block, reference), (ep_grad, ref_grad), _, drops = _hybrid_ep_capped_step(
        ep_mesh, capacity_factor=1.0, case="uniform"
    )
    assert drops == 0, f"[rank {rank}] {drops} dispatches dropped rows"
    assert _relative_diff(ep_output, ref_output) < 2e-2
    assert ep_grad is not None and ref_grad is not None and _relative_diff(ep_grad, ref_grad) < 5e-2
    assert block.experts.gate_up_proj.grad is not None
    dist.barrier()
    close_ep_backends()


def test_hybrid_ep_capacity_factor_drops_overflow_rows(ep_mesh: object) -> None:
    """Rows routed past the capacity are dropped, and the dropping dispatch is counted once.

    Every token on every rank picks all of rank 0's experts (the worst case, 2x balanced here); a factor of
    0.5 holds half the balanced rows, so rank 0's dispatch drops rows. The other ranks share each token's
    remaining picks, which may exceed their capacity too, so each rank's drop count is checked against the
    rows the router actually sends it. The step still runs forward and backward, including the
    activation-checkpoint recompute, with finite outputs and gradients.
    """
    _require("hybrid_ep")
    rank, world_size = dist.get_rank(), dist.get_world_size()
    capacity_factor = 0.5
    ep_output, _, (block, reference), (ep_grad, _), base_input, drops = _hybrid_ep_capped_step(
        ep_mesh, capacity_factor=capacity_factor, case="hot_rank"
    )
    assert torch.isfinite(ep_output).all() and ep_grad is not None and torch.isfinite(ep_grad).all()
    for param in (block.experts.gate_up_proj, block.experts.down_proj):
        assert param.grad is not None and torch.isfinite(param.grad.to_local()).all()

    # The rows each rank receives, padded per local expert as the dispatch lays them out.
    experts_per_rank = NUM_EXPERTS // world_size
    with torch.no_grad():
        counts = route_tokens(reference, base_input, None).num_tokens_per_expert.to(torch.int64)  # [E]
    dist.all_reduce(counts)
    local_counts = counts[rank * experts_per_rank : (rank + 1) * experts_per_rank].tolist()
    align = EP_TOKEN_GROUP_ALIGN_SIZE_M
    received_rows = sum(-(-count // align) * align for count in local_counts)
    capacity = ep_backends._recv_capacity(
        ExpertParallelBackendConfig(
            backend="hybrid_ep",
            max_tokens_per_rank=MAX_TOKENS_PER_RANK,
            sync_free=True,
            capacity_factor=capacity_factor,
        ),
        top_k=TOP_K,
        num_local_experts=experts_per_rank,
        ep_size=world_size,
    )
    if rank == 0:
        assert received_rows > capacity, f"rank 0 receives {received_rows} rows, within its capacity {capacity}"
    expected_drops = int(received_rows > capacity)
    assert drops == expected_drops, f"[rank {rank}] {drops} dropping dispatches, {received_rows} rows vs {capacity}"
    dist.barrier()
    close_ep_backends()


def test_hybrid_ep_rejects_non_bf16_activations() -> None:
    """HybridEP's kernels take bfloat16 rows only, so dispatch and combine reject other activation dtypes
    before they reach the EP group (the mesh here has no group to reach)."""

    def no_group() -> dist.ProcessGroup:
        raise AssertionError("the dtype check must run before any collective")

    mesh = cast(DeviceMesh, types.SimpleNamespace(size=lambda: 1, get_group=no_group))
    transport = ep_backends.HybridEpTransport(
        mesh, ExpertParallelBackendConfig(backend="hybrid_ep", max_tokens_per_rank=MAX_TOKENS_PER_RANK)
    )
    experts = NativeMoEExperts(HIDDEN, INTERMEDIATE, NUM_EXPERTS, TOP_K)
    scores = torch.ones(4, TOP_K)  # [T,K] fp32
    indices = torch.zeros(4, TOP_K, dtype=torch.int64)  # [T,K]
    for dtype in (torch.float16, torch.float32):
        rows = torch.zeros(4, HIDDEN, dtype=dtype)  # [T,D]
        with pytest.raises(ValueError, match="supports only bfloat16"):
            transport.dispatch(experts, rows, scores, indices)
        with pytest.raises(ValueError, match="supports only bfloat16"):
            transport.combine(experts, rows, cast(Any, None), scored=True)


@pytest.mark.parametrize(
    ("detected", "override", "peer", "accepted"),
    [
        (4, None, None, True),  # one domain
        (2, None, None, False),  # two domains of two ranks
        (4, "4", None, True),  # an override that matches
        (4, "2", None, False),  # an override that splits the group
        (4, "8", None, False),  # an override that does not divide the group (HybridEP's own check would fail)
        (4, "abc", None, False),  # malformed
        (4, "0", None, False),  # malformed
        (4, str(2**63), None, False),  # out of range, and beyond int64: must still reach the agreement
        (4, None, 2, False),  # ranks that disagree: a peer reports two
    ],
    ids=[
        "one_domain",
        "two_domains",
        "override_4",
        "override_2",
        "override_8",
        "override_abc",
        "override_0",
        "override_beyond_int64",
        "disagree",
    ],
)
def test_hybrid_ep_setup_requires_one_nvlink_domain(
    monkeypatch: pytest.MonkeyPatch, detected: int, override: str | None, peer: int | None, accepted: bool
) -> None:
    """Every rank runs DeepEP's detection, even with the override set, and the ranks agree on the domain size
    before any returns or raises: a four-rank group passes only if every rank's size, detected or overridden,
    is four. A passing group is checked once."""
    group = cast(dist.ProcessGroup, types.SimpleNamespace(group_name="ep", size=lambda: 4))
    mesh = cast(DeviceMesh, types.SimpleNamespace(size=lambda: 4, get_group=lambda: group))
    config = ExpertParallelBackendConfig(backend="hybrid_ep", max_tokens_per_rank=MAX_TOKENS_PER_RANK)
    if override is None:
        monkeypatch.delenv("NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN", raising=False)
    else:
        monkeypatch.setenv("NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN", override)
    calls: list[str] = []

    def detect(checked: dist.ProcessGroup) -> int:
        calls.append("detect")
        return detected

    def agree(checked: dist.ProcessGroup, ranks: int) -> tuple[int, int]:
        calls.append("agree")
        torch.tensor([ranks, -ranks], dtype=torch.int64)  # the real agreement's input: this rank's size must fit
        reported = [ranks] if peer is None else [ranks, peer]  # this rank's size and a peer's
        return min(reported), max(reported)

    monkeypatch.setattr(ep_backends, "_detect_nvlink_domain_ranks", detect)
    monkeypatch.setattr(ep_backends, "_agree_on_domain_ranks", agree)
    close_ep_backends()
    try:
        if accepted:
            assert isinstance(ep_backends.create_transport(mesh, config), ep_backends.HybridEpTransport)
            ep_backends.create_transport(mesh, config)  # cached: no second collective
        else:
            with pytest.raises(ValueError, match="within one NVLink domain"):
                ep_backends.create_transport(mesh, config)
        assert calls == ["detect", "agree"]
    finally:
        close_ep_backends()


def test_hybrid_ep_rejects_tokens_over_the_budget() -> None:
    """A rank given more than ``max_tokens_per_rank`` tokens rejects them before dispatch reaches the EP group,
    whose buffers are sized for that budget."""
    group = object()  # dispatch looks the group up, but must not communicate before the budget check
    mesh = cast(DeviceMesh, types.SimpleNamespace(size=lambda: 1, get_group=lambda: group))
    transport = ep_backends.HybridEpTransport(
        mesh, ExpertParallelBackendConfig(backend="hybrid_ep", max_tokens_per_rank=MAX_TOKENS_PER_RANK)
    )
    experts = NativeMoEExperts(HIDDEN, INTERMEDIATE, NUM_EXPERTS, TOP_K)
    num_tokens = MAX_TOKENS_PER_RANK + 1
    rows = torch.zeros(num_tokens, HIDDEN, dtype=torch.bfloat16)  # [T,D]
    scores = torch.ones(num_tokens, TOP_K)  # [T,K] fp32
    indices = torch.zeros(num_tokens, TOP_K, dtype=torch.int64)  # [T,K]
    with pytest.raises(ValueError, match=f"got {num_tokens} tokens, above max_tokens_per_rank={MAX_TOKENS_PER_RANK}"):
        transport.dispatch(experts, rows, scores, indices)
