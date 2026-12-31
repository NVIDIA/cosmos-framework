# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Alternative expert-parallel communication backend for native experts.

``ExpertParallelTransport`` (``backend="all_to_all"``) moves routed tokens with two
``all_to_all_single`` calls and a host sync for their split sizes. The backend here keeps the
same public routed interface -- ``forward(experts, hidden_states, topk_scores, expert_indices,
num_tokens_per_expert, token_mask) -> [T, D]`` -- and replaces only how tokens reach the rank that
owns their expert:

* ``hybrid_ep``: NVIDIA's HybridEP (``deep_ep.HybridEPBuffer`` from DeepEP's ``hybrid-ep``
  branch), which dispatches with TMA over NVLink/MNNVL and permutes into the grouped-GEMM layout.
* ``cudnn_mok``: CuTe MoK (``cudnn_mok.py``), which fuses communication and expert compute
  in both directions rather than calling the local grouped GEMMs.

It keeps the existing numerics contract: the router's top-k score scales each expert's output
after ``down_proj`` (or, equivalently, its SwiGLU output before ``down_proj``), and padding tokens
(``token_mask`` false) are routed nowhere, so they cost no communication or expert compute and
contribute nothing to outputs or gradients.

The backend is dropless unless a capacity factor caps its sync-free receive capacity
(``ExpertParallelBackendConfig.capacity_factor``): each routed (token, expert) pair then reaches its
expert, whatever the routing imbalance.

Sync-free dispatch (the default whenever ``max_tokens_per_rank`` is set): every buffer has a static
size derived from ``max_tokens_per_rank``, token counts never leave the GPU, and ranks with fewer
tokens are padded to the static slot count with routes to nowhere (as torchtitan pads before
routing). No MoE call then blocks the CPU on the GPU, so the host can queue work ahead. To stay
dropless, the static receive capacity covers the worst case (:func:`worst_case_imbalance`): every
EP rank sending all its tokens to one rank's experts. That costs memory in proportion to
``min(ep_size, num_experts / top_k)`` times the balanced load, which fits small EP groups; large ones
should run host-synced (``sync_free=False``), whose buffers are sized from each step's actual counts,
or cap the capacity with a capacity factor. ``all_to_all`` always sizes each call from host-read
split sizes: a padded, fixed-chunk variant was measured slower on one node (it moves more bytes plus
extra gathers) and HybridEP already provides sync-free dispatch.

The library is imported lazily, so selecting the default ``all_to_all`` backend needs none of it
installed.
"""

import inspect
import math
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor
from torch.utils._python_dispatch import _disable_current_modes

from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts import native
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.native import NativeMoEExperts
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.native_kernels import (
    EP_TOKEN_GROUP_ALIGN_SIZE_M,
)
from cosmos_framework.parallelism import context as distributed
from cosmos_framework.parallelism.strategies import cudnn_mok
from cosmos_framework.parallelism.strategies.training_forward import is_training_forward
from cosmos_framework.runtime.logging import log

EP_BACKENDS = ("all_to_all", "hybrid_ep", "cudnn_mok")


@dataclass(frozen=True)
class ExpertParallelBackendConfig:
    """Selects the EP communication backend and sizes its preallocated buffers.

    Attributes:
        backend: One of ``EP_BACKENDS``.
        max_tokens_per_rank: Largest local token count any EP rank passes to one MoE call (in MoT
            training, the longest per-rank shard of the und or gen token stream, padding included).
            Required for ``cudnn_mok`` (>=512, multiple of 256) and ``hybrid_ep`` (>0), which sizes its buffer once (HybridEP could
            regrow its buffer, but that invalidates the handles earlier layers keep for their
            backward). A call with more tokens raises. Unused by ``all_to_all``.
        num_sms: Optional communication SM budget. ``None`` keeps the HybridEP library default
            or uses 24 for MoK's forward, backward and recomputation kernels.
        sync_free: Must be True for ``cudnn_mok``. Use static, worst-case receive capacities so dispatch never reads token counts
            back to the host (``hybrid_ep``). ``all_to_all`` is always host-synced.
        capacity_factor: Sync-free ``hybrid_ep`` only: size the static receive capacity to this multiple
            (> 0) of the balanced load, ``max_tokens_per_rank * top_k`` rows per rank, instead of the
            worst case. This is the GShard per-expert capacity ``T * top_k / num_experts * factor``
            summed over a rank's local experts, and Megatron's HybridEP
            ``moe_expert_rank_capacity_factor``. A factor at or above :func:`worst_case_imbalance`
            cannot drop and keeps the worst case (as does ``None``); the alignment headroom is added
            either way. A call routed past the capacity drops the excess rows: HybridEP fills this
            rank's local experts in order and caps each one's count, so the last local experts lose
            rows first, and a dropped route contributes nothing to its token's output. Each dropping
            dispatch is counted on the device (:func:`hybrid_ep_token_drop_counts`).
    """

    backend: str = "all_to_all"
    max_tokens_per_rank: int = 0
    num_sms: int | None = None
    sync_free: bool = True
    capacity_factor: float | None = None

    @property
    def fixed_capacity(self) -> bool:
        """Whether dispatch runs sync-free with static token slots and receive capacity."""
        return self.backend != "all_to_all" and self.sync_free

    def __post_init__(self) -> None:
        if self.backend not in EP_BACKENDS:
            raise ValueError(f"Unknown expert-parallel backend {self.backend!r}; choose one of {EP_BACKENDS}")
        if self.backend != "all_to_all" and self.max_tokens_per_rank <= 0:
            raise ValueError(f"EP backend {self.backend!r} requires max_tokens_per_rank > 0")
        if self.backend == "cudnn_mok":
            if not self.sync_free:
                raise ValueError("cudnn_mok requires sync_free=True (fixed padded token slots)")
            if self.max_tokens_per_rank < 512 or self.max_tokens_per_rank % 256:
                raise ValueError("cudnn_mok max_tokens_per_rank must be >=512 and divisible by 256")
        if self.capacity_factor is not None:
            if self.backend != "hybrid_ep" or not self.sync_free:
                raise ValueError("capacity_factor applies to sync-free hybrid_ep only")
            if not self.capacity_factor > 0.0:
                raise ValueError(f"capacity_factor must be positive, got {self.capacity_factor}")


def expert_parallel_backend_config(parallelism: Any) -> ExpertParallelBackendConfig:
    """The EP backend settings of a parallelism config; configs saved before a field existed read its default."""
    return ExpertParallelBackendConfig(
        backend=getattr(parallelism, "expert_parallel_backend", "all_to_all"),
        max_tokens_per_rank=getattr(parallelism, "expert_parallel_max_tokens_per_rank", 0),
        num_sms=getattr(parallelism, "expert_parallel_num_sms", None),
        sync_free=getattr(parallelism, "expert_parallel_sync_free", True),
        capacity_factor=getattr(parallelism, "expert_parallel_capacity_factor", None),
    )


def _local(param: torch.Tensor) -> torch.Tensor:
    """EP-sharded parameters are DTensors; the transports work on this rank's expert slice."""
    return param.to_local() if isinstance(param, DTensor) else param


def _routes(
    hidden_states: torch.Tensor,  # [T,D]
    topk_scores: torch.Tensor,  # [T,K]
    expert_indices: torch.Tensor,  # [T,K]
    token_mask: torch.Tensor | None,  # [T]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # [T,D], [T,K] fp32, [T,K] int64
    """Route padding tokens nowhere (expert ``-1``, score 0) and zero their activations.

    The backend treats ``-1`` as a dropped route. Zeroing the padding rows as well keeps any
    NaN they carry out of kernels that read whole rows.
    """
    expert_indices = expert_indices.to(torch.int64)
    if token_mask is not None:
        keep = token_mask.unsqueeze(1)  # [T,1]
        expert_indices = expert_indices.masked_fill(~keep, -1)  # [T,K]
        topk_scores = topk_scores.masked_fill(~keep, 0.0)  # [T,K]
        hidden_states = hidden_states.masked_fill(~keep, 0.0)  # [T,D]
    return hidden_states, topk_scores, expert_indices


def _round_up(value: int, multiple: int) -> int:
    return (value + multiple - 1) // multiple * multiple


def worst_case_imbalance(ep_size: int, top_k: int, num_local_experts: int) -> float:
    """Most (token, expert) rows one rank can receive, relative to balanced routing.

    A token's top-k experts are distinct, so it sends at most ``min(top_k, num_local_experts)``
    rows to one rank. With every one of the ``ep_size`` ranks routing all ``T`` tokens to the
    same rank's experts, that rank receives ``ep_size * T * min(top_k, num_local_experts)`` rows
    against the balanced ``T * top_k``: ``min(ep_size, num_experts / top_k)``.
    """
    return ep_size * min(top_k, num_local_experts) / top_k


def _capping_capacity_factor(
    config: ExpertParallelBackendConfig, top_k: int, num_local_experts: int, ep_size: int
) -> float | None:
    """``config.capacity_factor`` when it caps the receive rows below the worst case, else ``None``."""
    factor = config.capacity_factor
    if factor is None or factor >= worst_case_imbalance(ep_size, top_k, num_local_experts):
        return None
    return factor


def _recv_capacity(config: ExpertParallelBackendConfig, top_k: int, num_local_experts: int, ep_size: int) -> int:
    """Static per-rank receive rows for sync-free dispatch: the worst-case routed rows
    (:func:`worst_case_imbalance`), or ``config.capacity_factor`` times the balanced rows
    (``max_tokens_per_rank * top_k``) when that is fewer, plus each local expert's alignment
    padding, rounded to the alignment (HybridEP's token drop needs a multiple)."""
    factor = _capping_capacity_factor(config, top_k, num_local_experts, ep_size)
    if factor is None:
        routed_rows = ep_size * config.max_tokens_per_rank * min(top_k, num_local_experts)
    else:
        routed_rows = math.ceil(config.max_tokens_per_rank * top_k * factor)
    return _round_up(routed_rows + num_local_experts * EP_TOKEN_GROUP_ALIGN_SIZE_M, EP_TOKEN_GROUP_ALIGN_SIZE_M)


def _register_teardown() -> None:
    """Release library state before the trainer destroys the process groups (see close_ep_backends)."""
    distributed.register_pre_destroy_hook(close_ep_backends)


def _log_static_capacity(
    backend: str, recv_capacity: int | None, hidden_size: int, capacity_factor: float | None = None
) -> None:
    """Report a static receive buffer once, since it sets sync-free memory.

    ``capacity_factor`` is the factor that caps the capacity (:func:`_capping_capacity_factor`), if any.
    """
    if recv_capacity is None:
        return
    gib = recv_capacity * hidden_size * 2 / 2**30  # bf16 rows
    sizing = (
        "worst-case dropless"
        if capacity_factor is None
        else f"capacity factor {capacity_factor} of the balanced load; rows routed past it are dropped"
    )
    log.info(
        f"EP backend {backend}: sync-free receive capacity {recv_capacity} rows per rank, {sizing} "
        f"(about {gib:.2f} GiB per bf16 [rows,hidden] activation per MoE call)",
        rank0_only=True,
    )


# Training-forward HybridEP dispatches with a capacity factor, and those that dropped rows past its receive
# capacity, counted on the device (no host sync per call); read with hybrid_ep_token_drop_counts after a step.
_HYBRID_EP_TOKEN_DROPS: torch.Tensor | None = None


def _record_token_drop(overflow_flag: torch.Tensor) -> None:
    """Count one dispatch and add its overflow flag (HybridEP's ``handle[-1]``, int32 [1], 1 when it
    dropped rows)."""
    global _HYBRID_EP_TOKEN_DROPS
    # Hidden from dispatch modes, so selective activation checkpointing neither records nor replays it.
    with torch.no_grad(), _disable_current_modes():
        if _HYBRID_EP_TOKEN_DROPS is None or _HYBRID_EP_TOKEN_DROPS.device != overflow_flag.device:
            _HYBRID_EP_TOKEN_DROPS = torch.zeros(2, dtype=torch.int64, device=overflow_flag.device)
        _HYBRID_EP_TOKEN_DROPS[0].add_(1)
        _HYBRID_EP_TOKEN_DROPS[1:].add_(overflow_flag.to(torch.int64))


def hybrid_ep_token_drop_counts() -> torch.Tensor | None:
    """This rank's training-forward HybridEP dispatches (``training_forward.is_training_forward``) with a capacity
    factor since the last reset, and how many of them dropped rows, as an int64 [2] device tensor (dispatches,
    dropping dispatches).

    ``None`` until a dispatch with a capacity factor ran. Reading the value synchronizes the host, so
    read it after a step (e.g. at a logging iteration), not per call.
    """
    return _HYBRID_EP_TOKEN_DROPS


def reset_hybrid_ep_token_drop_counts() -> None:
    """Zero the dispatch and dropped-dispatch counts."""
    if _HYBRID_EP_TOKEN_DROPS is not None:
        _HYBRID_EP_TOKEN_DROPS.zero_()


def _check_static_tokens(backend: str, num_tokens: int, config: ExpertParallelBackendConfig) -> None:
    if num_tokens > config.max_tokens_per_rank:
        raise ValueError(
            f"EP backend {backend!r} got {num_tokens} tokens, above max_tokens_per_rank={config.max_tokens_per_rank}"
        )


def _check_hybrid_ep_dtype(name: str, rows: torch.Tensor) -> None:
    """HybridEP's permute and unpermute kernels take bfloat16 rows only. The pinned DeepEP checks the
    dtype only with assertions enabled; otherwise it reads other dtypes' bits as bfloat16 and returns
    wrong sums, so other dtypes are rejected before any collective starts."""
    if rows.dtype != torch.bfloat16:
        raise ValueError(
            f"EP backend 'hybrid_ep' supports only bfloat16 activations, but {name} is {rows.dtype}; "
            "run the model in bfloat16 or use the 'all_to_all' backend"
        )


def local_experts(
    experts: NativeMoEExperts,
    routed_input: torch.Tensor,  # [P,D]
    counts: torch.Tensor,  # [E_local]
    row_scores: torch.Tensor | None = None,  # [P] fp32, or None for unweighted outputs
) -> torch.Tensor:  # [P,D]
    """This rank's experts on the dispatched rows: grouped GEMMs and SwiGLU, each row times its score.

    The local expert slices are taken here too, so ``torch.compile`` captures everything between
    dispatch and combine as one region (see ``parallelism.strategies.mot.apply_compile``). The
    parameters are converted from DTensors to plain tensors, to work with the dynamic-shape inputs of
    EP, which cannot easily be expressed as DTensors. Every EP transport runs its experts through here.

    The scores scale the SwiGLU output before ``down_proj`` in fp32, as the native (non-EP) path does, so the
    multiply fuses into the weighted SwiGLU instead of reading and writing the ``[P,D]`` output again.
    ``None`` leaves them to the transport's combine. Compiled, it runs through
    :func:`mark_routed_rows_unbacked`, which marks the row count as unbacked.
    """
    gate_up_proj, down_proj = _local(experts.gate_up_proj), _local(experts.down_proj)  # [E_local,2I,D], [E_local,D,I]
    # fp32 scores weight the gated activation in fp32, rounded once, as in the native path (native.experts_forward):
    # SiLU through the fused weighted SwiGLU, any other activation through the generic fp32 path. Without scores,
    # the gated activation is unweighted; SiLU (act_fn None) runs as F.silu. The module's grouped GEMM
    # (``backend_config.grouped_gemm``: torch._grouped_mm or quack) applies here as on the local path.
    return experts._run_experts(
        gate_up_proj,
        down_proj,
        routed_input,
        counts,
        row_scores,
        act_fn=None if native._is_silu(experts.act_fn) else experts.act_fn,
        grouped_gemm=experts.backend_config.grouped_gemm,
    )  # [P,D]


def static_capacity_experts(
    experts: NativeMoEExperts,
    routed_input: torch.Tensor,  # [P,D], P the static receive capacity
    counts: torch.Tensor,  # [E_local]
    row_scores: torch.Tensor | None = None,  # [P] fp32, or None for unweighted outputs
) -> torch.Tensor:  # [P,D]
    """This rank's SiLU experts on a static-capacity receive buffer, whose first ``sum(counts)`` rows are routed.

    The grouped GEMMs already stop at the last group; SwiGLU, which would otherwise run over every
    row of the buffer, stops there too (``swiglu_valid_rows``), so the cost follows the routed rows,
    not the capacity. As in :func:`local_experts`, the scores weight the SwiGLU output before
    ``down_proj`` in fp32, fused into the same kernel. Rows past the routed ones are left unwritten;
    ``combine`` reads only routed rows. Like :func:`local_experts`, the local weight slices are taken
    here so ``torch.compile`` captures the whole expert step as one region
    (``parallelism.strategies.mot.apply_compile``); ``swiglu_valid_rows`` is a custom op with a fake
    implementation, so it traces. Both projections run the module's grouped GEMM
    (``backend_config.grouped_gemm``: torch._grouped_mm or quack), as in :func:`local_experts`; neither
    reads or writes rows past the last group.
    """
    # Lazy: the kernels import Triton at module scope, which the default all_to_all backend never needs.
    from cosmos_framework.parallelism.strategies.ep_backends_kernels import swiglu_valid_rows

    gate_up_proj, down_proj = (
        _local(experts.gate_up_proj),
        _local(experts.down_proj),
    )  # [E_local,2I,D], [E_local,D,I]
    offsets = torch.cumsum(counts, dim=0, dtype=torch.int32)  # [E_local]
    grouped_gemm = experts.backend_config.grouped_gemm
    # torch._grouped_mm and quack_grouped_mm multiply [M,K] rows by [E,K,N] weights: the input-first views of the
    # storage.
    h = native._grouped_mm(
        routed_input, gate_up_proj.mT, offsets, grouped_gemm
    )  # [P,2I], rows past offsets[-1] unwritten
    h = swiglu_valid_rows(h, offsets[-1].to(torch.int64), row_scores)  # [P,I]
    return native._grouped_mm(h, down_proj.mT, offsets, grouped_gemm)  # [P,D]


# Every dimension marked with this id shares one unbacked size symbol: the received rows of an EP MoE call.
_ROUTED_ROWS_SHAPE_ID = "ep_routed_rows"


def mark_routed_rows_unbacked(
    compiled_local_experts_fn: Callable[..., torch.Tensor],
) -> Callable[..., torch.Tensor]:
    """Wrap a compiled ``local_experts`` so each call marks its received row count unbacked.

    The rows a rank receives change every call and, on a hot rank, can exceed what 32-bit indices
    address in a ``[P,3072]`` or ``[P,4096]`` tensor (about 0.5M to 0.7M rows). With a dynamic but
    backed row count, Inductor indexes 32-bit and guards on it, so the first call past that size
    recompiles, and every other rank waits at the next collective while it does. An unbacked row
    count gives Inductor no size to prove the bound with, so it generates 64-bit indexing once and
    installs no guard on the row count. Rows are never 0 or 1 here (a rank with no routed rows runs
    on padding), which is what an unbacked size assumes.

    Only compiled calls are marked (``apply_compile`` installs this wrapper); eager experts run
    unmarked. Where ``mark_unbacked`` has no ``shape_id`` (PyTorch 2.10), the
    received rows and their scores cannot share one unbacked symbol, so the experts compile unmarked, with
    a backed row count: correct, but a hot rank past the 32-bit index bound recompiles once.
    """
    if "shape_id" not in inspect.signature(torch._dynamo.decorators.mark_unbacked).parameters:
        log.warning(
            "torch._dynamo.mark_unbacked has no shape_id in this PyTorch: the compiled EP experts keep a backed "
            "row count, and recompile once if a rank receives more rows than 32-bit indexing addresses",
            rank0_only=True,
        )
        return compiled_local_experts_fn

    def call(
        experts: NativeMoEExperts,
        routed_input: torch.Tensor,  # [P,D]
        counts: torch.Tensor,  # [E_local]
        row_scores: torch.Tensor | None = None,  # [P] fp32
    ) -> torch.Tensor:  # [P,D]
        if not torch.compiler.is_compiling():  # marks apply to the inputs of a compiled call, not inside a trace
            torch._dynamo.decorators.mark_unbacked(routed_input, 0, shape_id=_ROUTED_ROWS_SHAPE_ID)
            if row_scores is not None:
                torch._dynamo.decorators.mark_unbacked(row_scores, 0, shape_id=_ROUTED_ROWS_SHAPE_ID)
        return compiled_local_experts_fn(experts, routed_input, counts, row_scores)  # [P,D]

    return call


class _SplitTransport:
    """Transport whose forward is ``dispatch -> grouped_mm -> combine``.

    ``dispatch`` returns the tokens each local expert receives (expert-major, padded per expert to
    ``EP_TOKEN_GROUP_ALIGN_SIZE_M`` rows), their per-expert row counts and whatever ``combine``
    needs; the local experts then run the same ``torch._grouped_mm`` path as the default backend;
    ``combine`` applies the router scores after ``down_proj`` (unless the experts already did) and
    returns each token's summed output to its source rank. Benchmarks call the three steps
    separately to time them.
    """

    def __init__(self, device_mesh: DeviceMesh, config: ExpertParallelBackendConfig) -> None:
        self.device_mesh = device_mesh
        self.config = config
        # ``local_experts``, or its compiled form (``parallelism.strategies.mot.apply_compile``).
        self.local_experts_fn: Callable[..., torch.Tensor] = local_experts
        # ``static_capacity_experts``, or its compiled form (``parallelism.strategies.mot.apply_compile``).
        self.static_capacity_experts_fn: Callable[..., torch.Tensor] = static_capacity_experts

    def dispatch(
        self,
        experts: NativeMoEExperts,
        hidden_states: torch.Tensor,  # [T,D]
        topk_scores: torch.Tensor,  # [T,K] fp32
        expert_indices: torch.Tensor,  # [T,K] int64, -1 = dropped
    ) -> tuple[torch.Tensor, torch.Tensor, Any]:  # [P,D], [E_local], state
        raise NotImplementedError

    def row_scores(self, state: Any) -> torch.Tensor | None:  # [P] fp32
        """The dispatched rows' scores, for the experts to apply; ``None`` (the default) leaves them to ``combine``."""
        return None

    def combine(
        self, experts: NativeMoEExperts, routed_output: torch.Tensor, state: Any, scored: bool = False
    ) -> torch.Tensor:  # [T,D]
        """Return each token's rows to its source rank; ``scored``: the experts already applied ``row_scores``."""
        raise NotImplementedError

    def run_experts(
        self,
        experts: NativeMoEExperts,
        routed_input: torch.Tensor,  # [P,D]
        counts: torch.Tensor,  # [E_local]
        row_scores: torch.Tensor | None = None,  # [P] fp32
    ) -> torch.Tensor:  # [P,D]
        """Local expert compute on the dispatched rows (grouped GEMMs, SwiGLU), times ``row_scores`` if given.

        With a static (worst-case) capacity, only the first ``sum(counts)`` rows are routed. The
        grouped GEMMs already stop at the last group; SwiGLU, which would otherwise run over every
        row of the buffer, stops there too, so the cost follows the routed rows, not the capacity
        (:func:`static_capacity_experts`, compiled like ``local_experts``). That kernel is SiLU only, so
        sync-free dispatch requires SiLU experts (``ExpertParallel`` rejects any other activation).

        Host-synced dispatch sizes the receive to the routed rows, so a rank none of whose local
        experts was picked receives no rows at all. ``torch._grouped_mm``'s backward rejects an
        empty operand, and skipping the experts would leave their weight gradients undefined on this
        rank alone, so the experts run on one alignment group of zero rows each instead and none of
        those rows is returned: the weight gradients come out exactly zero. The padding is appended to
        the empty input and scores rather than allocated on its own, so it carries their autograd
        state and the compiled experts reuse the graph of a routed call instead of compiling another.
        """
        if routed_input.shape[0] == 0:
            padding = routed_input.new_zeros(
                counts.shape[0] * EP_TOKEN_GROUP_ALIGN_SIZE_M, routed_input.shape[1]
            )  # [E_local*align,D]
            # A zero-row receive has all-zero counts. Adding the alignment rather than filling a constant keeps the
            # counts data-dependent: Inductor in torch 2.13 folds a cumsum over constant counts into int64 offsets,
            # which torch._grouped_mm rejects.
            padded_counts = counts + EP_TOKEN_GROUP_ALIGN_SIZE_M  # [E_local]
            padded_scores = (
                None if row_scores is None else torch.cat([row_scores, row_scores.new_zeros(padding.shape[0])])
            )  # [E_local*align]
            return self.run_experts(experts, torch.cat([routed_input, padding]), padded_counts, padded_scores)[:0]
        if not self.config.fixed_capacity:
            return self.local_experts_fn(experts, routed_input, counts, row_scores)  # [P,D]
        return self.static_capacity_experts_fn(experts, routed_input, counts, row_scores)  # [P,D]

    def forward(
        self,
        experts: NativeMoEExperts,
        hidden_states: torch.Tensor,  # [T,D]
        topk_scores: torch.Tensor,  # [T,K]
        expert_indices: torch.Tensor,  # [T,K]
        num_tokens_per_expert: torch.Tensor,  # [E]
        token_mask: torch.Tensor | None,  # [T]
    ) -> torch.Tensor:  # [T,D]
        """Route, dispatch, run the local experts, combine.

        Traceable by ``torch.compile``: library transports mark only their ``dispatch`` and
        ``combine`` with ``torch.compiler.disable``, so the grouped GEMMs, SwiGLU and routing glue
        compile with the surrounding block.
        """
        hidden_states, topk_scores, expert_indices = _routes(hidden_states, topk_scores, expert_indices, token_mask)
        routed_input, counts, state = self.dispatch(experts, hidden_states, topk_scores, expert_indices)
        row_scores = self.row_scores(state)  # [P] fp32, or None
        routed_output = self.run_experts(experts, routed_input, counts, row_scores)  # [P,D]
        return self.combine(experts, routed_output, state, scored=row_scores is not None)  # [T,D]


@dataclass
class _HybridEpState:
    buffer: Any  # deep_ep.HybridEPBuffer
    handle: tuple[Any, ...]
    routed_probs: torch.Tensor  # [P] fp32
    non_blocking: bool


# ---------------------------------------------------------------------------
# HybridEP (DeepEP hybrid-ep branch)
# ---------------------------------------------------------------------------

# Megatron keeps one HybridEPBuffer per process; it reallocates (and invalidates older handles)
# when a call needs a larger token capacity. Key it by group and the full buffer configuration, so
# transports with different token budgets (or SM counts) never share a buffer: one regrowing it
# would invalidate the handles the other's forwards keep for their backward. The same holds for the
# per-token routing storage, which DeepEP (4e890fd) grows to max(num_experts, 2 * top_k) bytes (a bool
# map, or int16 top-k indices): experts whose top-k needs a wider one get their own buffer.
_HYBRID_EP_BUFFERS: dict[tuple[Any, ...], Any] = {}


# EP groups already checked to lie within one NVLink domain, by group name: the check is a collective.
_SINGLE_DOMAIN_GROUPS: set[str] = set()


_NVLINK_DOMAIN_OVERRIDE = "NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN"


def _detect_nvlink_domain_ranks(group: dist.ProcessGroup) -> int:
    """How many ranks of ``group`` this rank reaches over NVLink, detected as ``HybridEPBuffer`` detects them.

    A collective over ``group``: DeepEP all-gathers a fabric memory handle and counts the peers that can map it.
    """
    import hybrid_ep_cpp  # DeepEP's hybrid-ep extension, installed with deep_ep

    return int(hybrid_ep_cpp.ExtendedMemoryAllocator().detect_accessible_ranks(group))


def _nvlink_domain_ranks(group: dist.ProcessGroup) -> int:
    """The NVLink-domain size ``HybridEPBuffer`` will use on this rank, or -1 for a malformed or out-of-range
    override.

    Like ``HybridEPBuffer``, every rank runs the detection collective first and only then applies
    ``NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN``, so an override set on some ranks only cannot leave its
    peers waiting in the all-gather. A malformed override, or one outside 1..group size (which the check
    rejects anyway, and which may not fit the agreement's int64 tensor), is reported, not raised, so this
    rank still joins the agreement that follows.
    """
    detected = _detect_nvlink_domain_ranks(group)
    override = os.environ.get(_NVLINK_DOMAIN_OVERRIDE)
    if override is None:
        return detected
    try:
        ranks = int(override)
    except ValueError:
        return -1
    return ranks if 0 < ranks <= group.size() else -1


def _agree_on_domain_ranks(group: dist.ProcessGroup, ranks: int) -> tuple[int, int]:
    """The smallest and largest NVLink-domain size over every rank of ``group``: one all-reduce."""
    values = torch.tensor([ranks, -ranks], dtype=torch.int64, device="cuda")  # [2], the EP group is NCCL
    dist.all_reduce(values, op=dist.ReduceOp.MIN, group=group)
    smallest, negated_largest = values.tolist()
    return smallest, -negated_largest


def _check_single_nvlink_domain(group: dist.ProcessGroup) -> None:
    """Reject an EP group that spans more than one NVLink domain, when the transport is set up.

    Across domains HybridEP also dispatches over InfiniBand, which caps ``max_tokens_per_rank`` (about 21.8K
    tokens on DeepEP 4e890fd1) and is otherwise untested here; DeepEP would only reject an over-budget
    buffer at the first forward. Within one domain any budget the buffer fits is allowed.

    The ranks agree on the result before any of them returns or raises: the group passes only if every rank's
    domain size, detected or overridden, equals the group size. That also rejects an override HybridEP would
    reject later (one that does not divide the group) or that the ranks do not share.
    """
    if group.group_name in _SINGLE_DOMAIN_GROUPS:
        return
    smallest, largest = _agree_on_domain_ranks(group, _nvlink_domain_ranks(group))
    size = group.size()
    if smallest != size or largest != size:
        sizes = str(smallest) if smallest == largest else f"{smallest} to {largest}"
        raise ValueError(
            f"EP backend 'hybrid_ep' supports only EP groups within one NVLink domain, but the EP group's ranks "
            f"report NVLink domains of {sizes} ranks for a group of {size} (-1 marks a malformed or out-of-range "
            f"{_NVLINK_DOMAIN_OVERRIDE}; it is {os.environ.get(_NVLINK_DOMAIN_OVERRIDE)!r} on this rank). Use "
            f"backend='all_to_all', an EP size that fits in one domain, or unset or fix {_NVLINK_DOMAIN_OVERRIDE}"
        )
    _SINGLE_DOMAIN_GROUPS.add(group.group_name)


def _hybrid_ep_buffer(
    group: dist.ProcessGroup,
    hidden_dim: int,
    max_tokens: int,
    num_local_experts: int,
    num_sms: int | None,
    routing_bytes: int,
) -> Any:
    from deep_ep import HybridEPBuffer

    key = (group.group_name, hidden_dim, max_tokens, num_local_experts, num_sms, routing_bytes)
    if key not in _HYBRID_EP_BUFFERS:
        _register_teardown()
        _HYBRID_EP_BUFFERS[key] = HybridEPBuffer(
            group=group,
            hidden_dim=hidden_dim,
            max_num_of_tokens_per_rank=max_tokens,
            num_local_experts=num_local_experts,
            num_sms_dispatch_api=num_sms,
            num_sms_combine_api=num_sms,
        )
    return _HYBRID_EP_BUFFERS[key]


def _dense_route_probs(
    topk_scores: torch.Tensor,  # [T,K] fp32
    expert_indices: torch.Tensor,  # [T,K]
    num_experts: int,
) -> torch.Tensor:  # [T,E] fp32
    """Each token's routing scores as the dense [T,E] probabilities HybridEP dispatches."""
    # Dense [T,E] probabilities; scatter_add keeps the scores differentiable, and dropped
    # routes (expert -1) add zero to expert 0 without overwriting a real route there. Their
    # scores are replaced by zero rather than multiplied by it: a NaN or inf score on a dropped
    # route would otherwise turn expert 0's probability into NaN (NaN * 0 is NaN).
    valid = expert_indices >= 0  # [T,K]
    probs = torch.zeros(expert_indices.shape[0], num_experts, dtype=torch.float32, device=topk_scores.device)
    return probs.scatter_add(1, expert_indices.clamp_min(0), topk_scores.masked_fill(~valid, 0.0))  # [T,E]


class _HybridEpDispatch(torch.autograd.Function):
    """Dispatch + permute; backward is the matching unpermute + combine (as in Megatron's fused_a2a)."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        hidden: torch.Tensor,  # [T,D]
        probs: torch.Tensor,  # [T,E] fp32
        buffer: Any,
        topk_idx: torch.Tensor,  # [T,K]
        num_experts: int,
        num_local_experts: int,
        num_token_slots: int,
        num_permuted_tokens: int | None,
        handle_out: list[tuple[Any, ...]],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # [P,D], [P], [E_local]
        """``handle_out`` receives the dispatch handle, which combine needs; it is not a tensor.

        With ``num_permuted_tokens`` set, dispatch is non-blocking: the receive layout has that
        static row count and the per-expert counts stay on the GPU.

        An activation-checkpoint recompute dispatches again, re-deriving the same layout from the
        recomputed routing. The dispatch runs with the active dispatch modes popped: selective
        activation checkpointing is such a mode and would otherwise record the dispatch's internal
        ops. The dispatch is communication that the recompute always repeats, so SAC has nothing to
        save in it and need not see it.
        """
        non_blocking = num_permuted_tokens is not None
        with _disable_current_modes():
            recv_hidden, recv_probs, _, padded_counts, handle = buffer.dispatch_with_permute(
                hidden=hidden,
                topk_idx=topk_idx,
                probs=probs,
                num_of_experts=num_experts,
                num_of_experts_per_rank=num_local_experts,
                pad_multiple=EP_TOKEN_GROUP_ALIGN_SIZE_M,
                num_of_tokens_per_rank=num_token_slots,
                num_permuted_tokens=num_permuted_tokens,
                non_blocking=non_blocking,
            )
        ctx.buffer = buffer
        ctx.handle = handle
        ctx.non_blocking = non_blocking
        handle_out.append(handle)
        ctx.mark_non_differentiable(padded_counts)
        return recv_hidden, recv_probs, padded_counts

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, grad_hidden: torch.Tensor, grad_probs: torch.Tensor, _grad_counts: torch.Tensor | None
    ) -> tuple[torch.Tensor | None, ...]:
        combined_hidden, combined_probs = ctx.buffer.combine_with_unpermute(
            hidden=grad_hidden.contiguous(),
            probs=grad_probs.contiguous(),
            handle=ctx.handle,
            pad_multiple=EP_TOKEN_GROUP_ALIGN_SIZE_M,
            non_blocking=ctx.non_blocking,
        )
        return combined_hidden, combined_probs, None, None, None, None, None, None, None


class _HybridEpCombine(torch.autograd.Function):
    """Unpermute + combine; backward re-dispatches the gradient through the same handle."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any, routed: torch.Tensor, buffer: Any, handle: tuple[Any, ...], non_blocking: bool
    ) -> torch.Tensor:
        # Like the dispatch, the combine is communication an activation-checkpoint recompute always repeats: it
        # runs with the dispatch modes popped, so selective activation checkpointing neither records nor replays
        # its internal ops.
        with _disable_current_modes():
            combined, _ = buffer.combine_with_unpermute(
                hidden=routed.contiguous(),
                handle=handle,
                pad_multiple=EP_TOKEN_GROUP_ALIGN_SIZE_M,
                non_blocking=non_blocking,
            )  # [T,D]
        ctx.buffer = buffer
        ctx.handle = handle
        ctx.non_blocking = non_blocking
        # Re-dispatching the gradient through a cached handle needs the permuted row count.
        ctx.num_permuted_tokens = routed.shape[0]
        return combined

    @staticmethod
    def backward(ctx: Any, grad_combined: torch.Tensor) -> tuple[torch.Tensor | None, ...]:  # type: ignore[override]
        grad_routed, _, _, _, _ = ctx.buffer.dispatch_with_permute(
            hidden=grad_combined.contiguous(),
            handle=ctx.handle,
            pad_multiple=EP_TOKEN_GROUP_ALIGN_SIZE_M,
            num_permuted_tokens=ctx.num_permuted_tokens,
            non_blocking=ctx.non_blocking,
        )
        return grad_routed, None, None, None


class HybridEpTransport(_SplitTransport):
    """EP execution over HybridEP (TMA-based dispatch/combine with fused permute).

    Every rank passes ``max_tokens_per_rank`` as the token-slot count, which HybridEP needs to be
    the same on every rank of the EP group and at least each rank's token count; it pads routing
    with routed-nowhere rows, which move no tokens and run no expert compute. Only the routing
    all-gather and layout preprocessing scale with the slots, and their cost is dominated by fixed
    latency, so agreeing a smaller group-wide count (an all-reduce and a host read) does not pay.

    Sync-free (``config.fixed_capacity``): a static permuted capacity (the worst case, or
    ``config.capacity_factor`` times the balanced load), so dispatch runs non-blocking. Otherwise
    dispatch runs blocking, reading the permuted row count back to size the receive exactly.

    An activation-checkpoint recompute in backward dispatches again, from its recomputed routing,
    like the forward: it costs the routing all-gather and layout preprocessing once more (about
    0.1-0.25 ms per call, measured at EP4 with 17K tokens and hidden 4096 on GB200), and host-synced
    dispatch blocks the host again.

    Either way the buffer is sized once, for ``max_tokens_per_rank`` slots: growing it would
    invalidate the dispatch handles that earlier layers keep for their backward.
    """

    _capacity_logged = False

    @torch.compiler.disable
    def dispatch(
        self,
        experts: NativeMoEExperts,
        hidden_states: torch.Tensor,  # [T,D]
        topk_scores: torch.Tensor,  # [T,K] fp32
        expert_indices: torch.Tensor,  # [T,K] int64, -1 = dropped
    ) -> tuple[torch.Tensor, torch.Tensor, _HybridEpState]:  # [P,D], [E_local], state
        """Send tokens to their experts' ranks and permute them into the grouped-GEMM layout."""
        _check_hybrid_ep_dtype("hidden_states", hidden_states)
        group = self.device_mesh.get_group()
        num_local_experts = experts.num_experts // self.device_mesh.size()
        num_tokens = hidden_states.shape[0]
        _check_static_tokens("hybrid_ep", num_tokens, self.config)
        num_token_slots = self.config.max_tokens_per_rank
        if self.config.fixed_capacity:
            ep_size = self.device_mesh.size()
            num_permuted_tokens: int | None = _recv_capacity(self.config, experts.top_k, num_local_experts, ep_size)
            if not HybridEpTransport._capacity_logged:
                _log_static_capacity(
                    "hybrid_ep",
                    num_permuted_tokens,
                    experts.hidden_size,
                    _capping_capacity_factor(self.config, experts.top_k, num_local_experts, ep_size),
                )
                HybridEpTransport._capacity_logged = True
        else:
            num_permuted_tokens = None
        buffer = _hybrid_ep_buffer(
            group,
            experts.hidden_size,
            self.config.max_tokens_per_rank,
            num_local_experts,
            self.config.num_sms,
            routing_bytes=max(experts.num_experts, 2 * experts.top_k),
        )
        probs = _dense_route_probs(topk_scores, expert_indices, experts.num_experts)  # [T,E]
        handle_out: list[tuple[Any, ...]] = []
        routed_input, routed_probs, counts = _HybridEpDispatch.apply(
            hidden_states.contiguous(),
            probs,
            buffer,
            expert_indices.contiguous(),
            experts.num_experts,
            num_local_experts,
            num_token_slots,
            num_permuted_tokens,
            handle_out,
        )  # [P,D], [P], [E_local]
        (handle,) = handle_out
        if self.config.capacity_factor is not None and is_training_forward():
            # Only training forward dispatches count. An activation-checkpoint recompute runs inside the
            # backward graph task and re-derives the forward's layout, so it would count the same drops
            # again; validation and in-training sampling run without grad and belong to no training step.
            _record_token_drop(handle[-1])
        # Blocking dispatch returns the padded per-expert counts in pinned host memory;
        # torch._grouped_mm needs its offsets on the GPU (a no-op when they already are).
        counts = counts.to(hidden_states.device, non_blocking=True)  # [E_local]
        return (
            routed_input,
            counts,
            _HybridEpState(buffer, handle, routed_probs, num_permuted_tokens is not None),
        )

    def row_scores(self, state: _HybridEpState) -> torch.Tensor:  # [P] fp32
        """The experts score the rows, fused into the SwiGLU before ``down_proj`` as in the native path.

        With static capacity, the count-aware SwiGLU scores only the routed rows, bounded on the device.
        """
        return state.routed_probs

    @torch.compiler.disable
    def combine(
        self,
        experts: NativeMoEExperts,
        routed_output: torch.Tensor,  # [P,D]
        state: _HybridEpState,
        scored: bool = False,
    ) -> torch.Tensor:  # [T,D]
        """Unpermute and sum each token's rows, which the experts scored (``row_scores``), on its source rank."""
        if not scored:
            raise ValueError("HybridEP combines rows the experts already scored with row_scores")
        _check_hybrid_ep_dtype("the expert output", routed_output)
        return _HybridEpCombine.apply(routed_output, state.buffer, state.handle, state.non_blocking)  # [T,D]


def close_ep_backends() -> None:
    """Release every library backend's process-level state.

    Call this before ``dist.destroy_process_group()`` (the trainer does, through the pre-destroy
    hooks of ``parallelism.context``): the HybridEP buffers hold the EP group's communicators.
    """
    # MoK owns symmetric buffers that peers can still write into; release collectively.
    cudnn_mok.close_cudnn_mok()
    _HYBRID_EP_BUFFERS.clear()
    _SINGLE_DOMAIN_GROUPS.clear()
    global _HYBRID_EP_TOKEN_DROPS
    _HYBRID_EP_TOKEN_DROPS = None


def create_transport(
    device_mesh: DeviceMesh, config: ExpertParallelBackendConfig
) -> "HybridEpTransport | cudnn_mok.CuDNNMoKTransport":
    """Build the library transport named by ``config.backend`` (``all_to_all`` is ExpertParallelTransport)."""
    if config.backend == "cudnn_mok":
        return cudnn_mok.CuDNNMoKTransport(device_mesh, config)
    if config.backend == "hybrid_ep":
        _check_single_nvlink_domain(device_mesh.get_group())
        return HybridEpTransport(device_mesh, config)
    raise ValueError(f"create_transport handles only the library backends, got {config.backend!r}")
