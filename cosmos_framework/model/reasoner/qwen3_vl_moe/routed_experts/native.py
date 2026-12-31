# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import math
from collections.abc import Callable
from typing import ClassVar

import torch
import torch.nn.functional as F
from torch import nn
from transformers.activations import ACT2FN, SiLUActivation

from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.contracts import MoEBackendConfig

# Set to True on each HF Qwen3-VL-MoE experts module that ``patch_qwen3_vl_moe_grouped_mm_experts`` binds
# to these methods. Those modules keep their HF class, so this is how ``interface.configure_moe_grouped_gemm``
# finds them without also switching an unrelated module that happens to store a ``backend_config`` value.
ROUTED_EXPERTS_MARK = "_cosmos_routed_experts"

# Per-expert LoRA factors of the routed experts, stored input dimension first:
# (lora_A_gate_up [E,D,r], lora_B_gate_up [E,r,2I], lora_A_down [E,I,r], lora_B_down [E,r,D], scale).
# For every expert e the adapted weights are
# gate_up_proj[e] + scale * (lora_A_gate_up[e] @ lora_B_gate_up[e]).mT and
# down_proj[e] + scale * (lora_A_down[e] @ lora_B_down[e]).mT.
ExpertLora = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]


def _grouped_mm(
    a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor, grouped_gemm: str = "torch"
) -> torch.Tensor:  # [P,K],[E,K,N],[E] -> [P,N]
    if grouped_gemm == "quack_dynamic":
        from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.quack_grouped_mm import (
            quack_grouped_mm,
        )

        return quack_grouped_mm(a, b, offs)
    return torch._grouped_mm(a, b, offs=offs)


def _run_experts_grouped_mm(
    gate_up_proj: torch.Tensor,  # [num_experts,2*moe_intermediate_size,hidden_size]
    down_proj: torch.Tensor,  # [num_experts,hidden_size,moe_intermediate_size]
    x: torch.Tensor,  # [num_tokens,hidden_size]  (tokens sorted by expert)
    num_tokens_per_expert: torch.Tensor,  # [num_experts]
    scores: torch.Tensor | None,  # [padded_len] fp32
    act_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    grouped_gemm: str = "torch",
    lora: ExpertLora | None = None,
) -> torch.Tensor:  # [num_tokens,hidden_size]
    """
    This function runs the gate/up/down projection in a grouped matrix multiplication fashion.

    Native routing applies scores before the down projection. So does EP when its
    transport hands the scores to the experts (HybridEP); the other EP
    transports omit them here and weight the outputs after dispatch or in combine.

    The weights are the experts' output-first storage; the grouped GEMMs read them as
    transposed (input-first) views.

    Args:
        gate_up_proj (torch.Tensor): (num_experts, 2 * moe_intermediate_size, hidden_size)
        down_proj (torch.Tensor): (num_experts, hidden_size, moe_intermediate_size)
        x (torch.Tensor): (batch_size * seq_len, hidden_size)
        num_tokens_per_expert (torch.Tensor): (num_experts,)
        scores (torch.Tensor | None): (num_tokens,) fp32, applied in fp32 to the gated activation, which is rounded
            once; or None for unweighted expert outputs, whose gated activation is also computed in fp32 and
            rounded once.
        act_fn: The gate activation; ``None`` is SiLU through the fused :class:`_WeightedSwiGLU` (one-pass Triton
            backward). Any other activation takes the same fp32 weighting as tensor operations, with autograd's
            (slower) backward.
        grouped_gemm (str): Grouped GEMM for both projections, one of ``contracts.GROUPED_GEMMS``.
        lora (ExpertLora | None): Per-expert LoRA factors (see ``ExpertLora``). They multiply the activations
            with the same group offsets as the base GEMMs, which equals running the base GEMMs on the adapted
            weights without building them. Their GEMMs are ``torch._grouped_mm`` whatever ``grouped_gemm`` is.

    Returns:
        torch.Tensor: (batch_size * seq_len, hidden_size)
    """
    offsets = torch.cumsum(num_tokens_per_expert, dim=0, dtype=torch.int32)  # [num_experts]
    # torch._grouped_mm and quack_grouped_mm multiply [M,K] rows by [E,K,N] weights: the input-first views of the
    # storage.
    h = _grouped_mm(x, gate_up_proj.mT, offsets, grouped_gemm)  # [num_tokens,2*moe_intermediate_size]
    if lora is not None:
        # x @ (W_e + s * A_e @ B_e) = x @ W_e + s * (x @ A_e) @ B_e, with W_e the input-first view of expert e.
        # The factors are stored input-first already, and their GEMMs stay on torch._grouped_mm: the pinned
        # settings of the other grouped GEMM are those of the expert weights' shapes.
        low = torch._grouped_mm(x, lora[0], offs=offsets)  # [num_tokens,r]
        h = h + lora[4] * torch._grouped_mm(low, lora[1], offs=offsets)  # [num_tokens,2*moe_intermediate_size]
    if scores is None:
        # EP weights the outputs after combine. The gated activation is still computed in fp32 and rounded once,
        # as in the weighted branches below, so EP and native routing differ only in where the scores apply.
        gate, up = h.float().chunk(2, dim=-1)  # [num_tokens,moe_intermediate_size] each, fp32
        h = ((F.silu if act_fn is None else act_fn)(gate) * up).to(h.dtype)  # [num_tokens,moe_intermediate_size]
    elif act_fn is None:
        # Local import: native_kernels imports triton at module scope, and importing the MoE model (e.g. while
        # composing configs in a CPU-only environment) must not require triton.
        from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.native_kernels import (
            _WeightedSwiGLU,
        )

        h = _WeightedSwiGLU.apply(h, scores)  # [num_tokens,moe_intermediate_size]
    else:
        gate, up = h.float().chunk(2, dim=-1)  # [num_tokens,moe_intermediate_size] each, fp32
        h = (act_fn(gate) * up * scores.unsqueeze(-1)).to(h.dtype)  # [num_tokens,moe_intermediate_size]
    output = _grouped_mm(h, down_proj.mT, offsets, grouped_gemm)  # [num_tokens,hidden_size]
    if lora is not None:
        low = torch._grouped_mm(h, lora[2], offs=offsets)  # [num_tokens,r]
        output = output + lora[4] * torch._grouped_mm(low, lora[3], offs=offsets)  # [num_tokens,hidden_size]
    return output  # [num_tokens,hidden_size]


def _expert_grouped_layout(
    expert_indices: torch.Tensor,  # [T,K]
    num_tokens_per_expert: torch.Tensor,  # [E]
    num_experts: int,
    token_mask: torch.Tensor | None,  # [T]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:  # [P], [T,K], [P], [E]
    """The expert-grouped, alignment-padded row layout of the routing slots, and the maps between it and the tokens.

    Each routing slot (a token's k-th expert) gets a row of its expert's group; groups are padded to
    ``TOKEN_GROUP_ALIGN_SIZE_M`` rows. Padding tokens (``token_mask`` false) get no row.

    Returns:
        sources: [P] the routing slot (token * K + k) each row holds; ``T * K`` on padding rows.
        positions: [T,K] the row of each routing slot; -1 for a padding token's slots.
        token_rows: [P] the token each row holds; ``T`` (out of range) on padding rows.
        group_sizes: [E] rows per expert group, padding included.
    """
    # Local import: native_kernels imports triton at module scope, and importing the MoE model (e.g. while
    # composing configs in a CPU-only environment) must not require triton.
    from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.native_kernels import (
        TOKEN_GROUP_ALIGN_SIZE_M,
        _generate_permute_indices,
        _padded_token_count,
    )

    num_tokens, top_k = expert_indices.shape
    if token_mask is not None:
        # A group index past the last expert, rather than -1: the sort has to leave the real
        # groups starting where ``num_tokens_per_expert`` says they do, and a negative key
        # would push the padding in front of expert 0 instead of behind expert E-1.
        expert_indices = expert_indices.masked_fill(~token_mask.unsqueeze(1), num_experts)  # [T,K]
    num_slots = num_tokens * top_k
    sort_keys = expert_indices.reshape(-1)  # [T*K]
    if num_experts < torch.iinfo(torch.int16).max:  # the ids and the padding group fit in int16: 2 radix passes, not 8
        sort_keys = sort_keys.to(torch.int16)
    sorted_slots = torch.argsort(sort_keys, stable=True)  # [T*K] routing slots in expert-grouped order

    # Build padded permutation indices
    alignment = TOKEN_GROUP_ALIGN_SIZE_M
    padded_size = _padded_token_count(num_slots, num_experts, alignment)
    sorted_rows, group_sizes = _generate_permute_indices(
        num_tokens_per_expert, num_experts, padded_size, alignment
    )  # [P] position in sorted_slots (-1 on padding rows), [E]

    # Compose: sorted_rows indexes into sorted order, sorted_slots maps sorted -> routing slot.
    # Padding rows (index -1) read the appended T*K: the zero appended after the scores, and an
    # out-of-range token row that the gather reads as zeros.
    #
    # new_full, not torch.tensor([num_slots], device=...): the latter stages the value in
    # pageable host memory, and a pageable H2D copy is cudaMemcpyAsync plus a blocking
    # cudaStreamSynchronize. That synchronize drains everything this layer has queued, once
    # per MoE layer (94 of them per forward on the 235B), which costs the CPU the run-ahead
    # FSDP2 needs: with no explicit forward prefetch, a block's all-gather is only issued when
    # the CPU reaches its pre-forward hook, so a CPU pinned to the GPU serializes comm behind
    # compute. new_full() fills on device with the scalar as a kernel argument; nothing waits.
    sources = torch.cat([sorted_slots, sorted_slots.new_full((1,), num_slots)])[sorted_rows.long()]  # [P]
    # Each slot occurs on at most one row, so the scatter is deterministic; every padding row writes the extra entry.
    rows = torch.arange(padded_size, dtype=torch.int32, device=sources.device)  # [P]
    positions = torch.full((num_slots + 1,), -1, dtype=torch.int32, device=sources.device).scatter_(0, sources, rows)
    positions = positions[:num_slots].view(num_tokens, top_k)  # [T,K] row of each slot, -1 for a padding token's
    token_rows = sources // top_k  # [P]
    return sources, positions, token_rows, group_sizes


def grouped_mm(
    gate_up_proj: torch.Tensor,  # [E,2I,D]
    down_proj: torch.Tensor,  # [E,D,I]
    hidden_states: torch.Tensor,  # [num_tokens,hidden_size]
    topk_scores: torch.Tensor,  # [num_tokens,top_k] fp32
    expert_indices: torch.Tensor,  # [num_tokens,top_k]
    num_tokens_per_expert: torch.Tensor,  # [num_experts]
    token_mask: torch.Tensor | None,  # [num_tokens]
    act_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    grouped_gemm: str = "torch",
    lora: ExpertLora | None = None,
) -> torch.Tensor:  # [num_tokens,hidden_size]
    """
    This module obtains the output of the experts by routing the tokens
    to the experts and then performing a weighted sum of the output of the experts.

    The dispatch and the combine are row gathers and fixed-order row sums: each token's top-k
    outputs (and, in backward, its top-k input gradients) are summed in fp32 in slot order and
    rounded once, with no atomic adds, so the result is bitwise reproducible run to run.
    The fp32 ``topk_scores`` weight the gated activation in fp32, rounded once: through the fused
    :class:`_WeightedSwiGLU` for SiLU (``act_fn`` None), as tensor operations for any other ``act_fn``.

    Args:
        hidden_states (torch.Tensor): (batch_size * seq_len, hidden_size)
        topk_scores (torch.Tensor): (batch_size * seq_len, top_k)
        expert_indices (torch.Tensor): (batch_size * seq_len, top_k)
        num_tokens_per_expert (torch.Tensor): (num_experts,) number of tokens each
            expert is to process. It counts exactly the number of real tokens that reach
            the GEMM.
        token_mask (torch.Tensor | None): (batch_size * seq_len,) boolean, false on the tokens
            that are padding rather than real tokens. Those tokens are sent to a sentinel group
            past the last expert, which the stable sort places after every real group and the
            permutation therefore never reaches, so neither their compute nor their values reach
            the GEMM. ``None`` treats every token as a real token.
        grouped_gemm (str): Grouped GEMM for the expert projections, one of ``contracts.GROUPED_GEMMS``.
        lora (ExpertLora | None): Per-expert LoRA factors, passed to the expert GEMMs (see ``ExpertLora``).

    Returns:
        torch.Tensor: (batch_size * seq_len, hidden_size)
    """
    assert hidden_states.is_cuda, "grouped_mm runs on CUDA (Triton permutation kernels); use naive() elsewhere."
    # Local import: native_kernels imports triton at module scope, and importing the MoE model (e.g. while
    # composing configs in a CPU-only environment) must not require triton.
    from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.native_kernels import (
        _CombineRows,
        _DispatchRows,
    )

    num_experts = gate_up_proj.shape[0]
    assert topk_scores.shape == expert_indices.shape, (
        f"topk_scores and expert_indices must have matching shapes, got "
        f"{tuple(topk_scores.shape)} and {tuple(expert_indices.shape)}."
    )
    sources, positions, token_rows, group_sizes = _expert_grouped_layout(
        expert_indices, num_tokens_per_expert, num_experts, token_mask
    )  # [P], [T,K], [P], [E]

    # Pad scores with a zero sentinel so padding slots contribute nothing
    combined_scores = torch.cat([topk_scores.reshape(-1), topk_scores.new_zeros(1)])[sources]  # [P]

    # Single gather; its backward adds each token's top-k row gradients in fp32 and rounds once.
    routed_input = _DispatchRows.apply(hidden_states, token_rows, positions)  # [P,D]

    # Run experts
    routed_output = _run_experts_grouped_mm(
        gate_up_proj,
        down_proj,
        routed_input,
        group_sizes,
        combined_scores,
        act_fn=act_fn,
        grouped_gemm=grouped_gemm,
        lora=lora,
    )  # [P,D]

    # Sum the top-k outputs in fp32 and round once (scatter_add_ in the input dtype rounds after every add).
    return _CombineRows.apply(routed_output, positions, token_rows).to(hidden_states.dtype)  # [T,D]


def naive(
    gate_up_proj: torch.Tensor,  # [E,2I,D]
    down_proj: torch.Tensor,  # [E,D,I]
    act_fn: Callable[[torch.Tensor], torch.Tensor],
    hidden_states: torch.Tensor,  # [T,D]
    scores: torch.Tensor,  # [T,K]
    indices: torch.Tensor,  # [T,K]
    token_mask: torch.Tensor | None = None,  # [T]
    lora: ExpertLora | None = None,
) -> torch.Tensor:  # [T,D]
    """Portable PyTorch reference, also used for CPU and empty inputs.

    Like Qwen's naive experts, evaluate each expert and combine its weighted
    outputs. A loop bounds intermediate memory; scatter_add handles repeated IDs.

    Padding tokens (``token_mask`` false) are inert, as in ``grouped_mm``: zero outputs and zero gradients, whatever
    their inputs, scores and expert IDs hold.

    ``lora`` holds per-expert LoRA factors (see ``ExpertLora``), applied to both projections of every expert.
    """
    if token_mask is not None:
        # Every token still passes through each expert here, so zero the padding (a zero weight does not cancel a
        # non-finite input) and give it real expert IDs at zero weight (callers may leave -1).
        hidden_states = torch.where(token_mask[:, None], hidden_states, 0)  # [T,D]
        scores = torch.where(token_mask[:, None], scores, 0)  # [T,K]
        padding_ids = torch.arange(indices.shape[1], device=indices.device, dtype=indices.dtype)  # [K]
        indices = torch.where(token_mask[:, None], indices, padding_ids)  # [T,K]
    routing_weights = scores.new_zeros((hidden_states.shape[0], gate_up_proj.shape[0]))  # [T,E]
    routing_weights = routing_weights.scatter_add(1, indices.long(), scores)  # [T,E], the scores' dtype (fp32)
    # The scores weight each expert's output in their own precision; the sum is rounded once.
    output = torch.zeros_like(hidden_states, dtype=torch.promote_types(hidden_states.dtype, scores.dtype))  # [T,D]
    for expert in range(gate_up_proj.shape[0]):
        gate_up = hidden_states @ gate_up_proj[expert].mT  # [T,2I]
        if lora is not None:
            gate_up = gate_up + lora[4] * ((hidden_states @ lora[0][expert]) @ lora[1][expert])  # [T,2I]
        gate, up = gate_up.chunk(2, dim=-1)  # 2x[T,I]
        gated = act_fn(gate) * up  # [T,I]
        expert_output = gated @ down_proj[expert].mT  # [T,D]
        if lora is not None:
            expert_output = expert_output + lora[4] * ((gated @ lora[2][expert]) @ lora[3][expert])  # [T,D]
        output = output + expert_output * routing_weights[:, expert, None]  # [T,D]
    return output.to(hidden_states.dtype)  # [T,D]


def _is_silu(act_fn: Callable[[torch.Tensor], torch.Tensor]) -> bool:
    """Whether ``act_fn`` is SiLU, which ``grouped_mm`` runs through its fused weighted SwiGLU."""
    return act_fn is F.silu or isinstance(act_fn, (nn.SiLU, SiLUActivation))


def experts_forward(
    gate_up_proj: torch.Tensor,  # [E,2I,D]
    down_proj: torch.Tensor,  # [E,D,I]
    act_fn: Callable[[torch.Tensor], torch.Tensor],
    hidden_states: torch.Tensor,  # [T,D]
    topk_scores: torch.Tensor,  # [T,K]
    expert_indices: torch.Tensor,  # [T,K]
    num_tokens_per_expert: torch.Tensor,  # [E]
    token_mask: torch.Tensor | None,  # [T]
    grouped_gemm: str = "torch",
    lora: ExpertLora | None = None,
) -> torch.Tensor:  # [T,D]
    """The native routed-expert computation: ``grouped_mm`` where it runs, ``naive`` elsewhere.

    ``grouped_mm`` needs bf16/fp16 tokens on CUDA (its permutation and row kernels are Triton); CPU
    inputs, other dtypes and empty inputs take the portable ``naive`` reference. Both keep padding tokens
    (``token_mask`` false) inert. ``grouped_mm`` applies the scores in fp32 to the gated activation, so they are
    not rounded to the activation dtype first: SiLU through the fused weighted SwiGLU, any other activation through
    the slower generic path. ``grouped_gemm`` (one of ``contracts.GROUPED_GEMMS``) picks ``grouped_mm``'s GEMMs.
    ``lora`` holds per-expert LoRA factors (see ``ExpertLora``); both computations add their update.
    """
    if hidden_states.is_cuda and hidden_states.dtype in (torch.bfloat16, torch.float16) and hidden_states.shape[0]:
        return grouped_mm(
            gate_up_proj,
            down_proj,
            hidden_states,
            topk_scores,  # the router's fp32 scores
            expert_indices,
            num_tokens_per_expert,
            token_mask,
            act_fn=None if _is_silu(act_fn) else act_fn,
            grouped_gemm=grouped_gemm,
            lora=lora,
        )  # [T,D]
    return naive(gate_up_proj, down_proj, act_fn, hidden_states, topk_scores, expert_indices, token_mask, lora)  # [T,D]


def expert_lora_factors(experts: nn.Module) -> ExpertLora | None:
    """The per-expert LoRA factors attached to ``experts`` (see ``ExpertLora``), or ``None`` without adapters."""
    # Instances bound from HF experts may predate the attribute.
    if not getattr(experts, "lora_rank", 0):
        return None
    return (
        experts.lora_A_gate_up,  # [E,D,r]
        experts.lora_B_gate_up,  # [E,r,2I]
        experts.lora_A_down,  # [E,I,r]
        experts.lora_B_down,  # [E,r,D]
        float(experts.lora_scale),
    )


class NativeMoEExperts(nn.Module):
    """Native expert parameters, initialization, and grouped-MM execution with optional EP.

    The Qwen wrapper retains its config-based constructor and parameter names.
    The forward and reorder methods also support binding to HF expert instances.

    Parameters are stored output-dimension first, ``gate_up_proj [E,2I,D]`` and
    ``down_proj [E,D,I]``, and every helper here takes them that way; only the GEMMs read
    them as transposed views. Checkpoint loaders
    transpose the legacy ``[E,D,2I]``/``[E,I,D]`` layout (see ``expert_layout``).

    ``add_expert_lora`` attaches trainable per-expert LoRA factors beside the weights; the native forward then
    adds their update to both projections. The accelerated inference backends do not carry the factors and are
    bypassed for a module that has them.
    """

    gate_up_proj: nn.Parameter
    down_proj: nn.Parameter
    act_fn: Callable[[torch.Tensor], torch.Tensor]
    num_experts: int
    hidden_size: int
    intermediate_size: int
    activation: str
    top_k: int
    # Kernel policy; the native forward reads its ``grouped_gemm``. A class default, so plain native
    # experts use ``torch._grouped_mm``; ``MoEExperts`` sets its own, and the HF experts that
    # ``patch_qwen3_vl_moe_grouped_mm_experts`` binds to these methods get one from the patch.
    backend_config: MoEBackendConfig = MoEBackendConfig()
    # Set by the expert-parallel form of the class (``expert_parallel.ExpertParallelExperts``).
    is_expert_parallel: ClassVar[bool] = False
    _run_experts: Callable[..., torch.Tensor]
    # Per-expert LoRA, attached by ``add_expert_lora``; rank 0 means the module has none.
    lora_rank: int = 0
    lora_alpha: float = 0.0
    lora_scale: float = 0.0
    lora_A_gate_up: nn.Parameter
    lora_B_gate_up: nn.Parameter
    lora_A_down: nn.Parameter
    lora_B_down: nn.Parameter

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
        top_k: int,
        activation: str = "silu",
    ) -> None:
        super().__init__()
        if min(hidden_size, intermediate_size, num_experts, top_k) <= 0 or top_k > num_experts:
            raise ValueError("Expert dimensions must be positive and top_k must not exceed num_experts")
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_experts = num_experts
        self.top_k = top_k
        self.activation = activation
        self.act_fn = ACT2FN[activation]
        # SiLU takes grouped_mm's fused weighted SwiGLU; any other activation its slower generic fp32 path.
        self.gate_up_proj = nn.Parameter(torch.empty(num_experts, 2 * intermediate_size, hidden_size))  # [E,2I,D]
        self.down_proj = nn.Parameter(torch.empty(num_experts, hidden_size, intermediate_size))  # [E,D,I]
        self._run_experts = _run_experts_grouped_mm

    def init_weights(self, buffer_device: torch.device | None = None) -> None:
        nn.init.normal_(self.gate_up_proj, mean=0.0, std=0.02)  # [E,2I,D]
        nn.init.normal_(self.down_proj, mean=0.0, std=0.02)  # [E,D,I]

    @classmethod
    def from_experts(cls, experts: nn.Module, *, top_k: int) -> "NativeMoEExperts":
        """Keep native modules in place, adapting legacy experts without changing parameter paths."""
        backend_config = getattr(experts, "backend_config", None)
        if backend_config is not None and backend_config.backend not in {"native", "auto"}:
            raise ValueError("Expert parallelism requires the native MoE backend")
        if isinstance(experts, cls):
            return experts
        # Allocate only metadata; the parameter objects below retain their device,
        # dtype, loaded values and frozen state from the upstream expert module.
        with torch.device("meta"):
            replacement = cls(
                hidden_size=experts.gate_up_proj.shape[2],
                intermediate_size=experts.down_proj.shape[2],
                num_experts=experts.gate_up_proj.shape[0],
                top_k=top_k,
                activation=getattr(experts, "activation", "silu"),
            )
        replacement.gate_up_proj = experts.gate_up_proj  # [E,2I,D]
        replacement.down_proj = experts.down_proj  # [E,D,I]
        replacement.act_fn = experts.act_fn
        if backend_config is not None:
            # Keeps the grouped GEMM chosen for these experts (``configure_moe_grouped_gemm`` runs before EP).
            replacement.backend_config = backend_config
        replacement.train(experts.training)
        return replacement

    def add_expert_lora(self, rank: int, alpha: float) -> None:
        """Attach per-expert LoRA factors beside the stacked expert weights (on meta, before FSDP).

        The factors are stored input dimension first, ``lora_A_* [E,in,r]`` and ``lora_B_* [E,r,out]``, while
        the expert weights are stored output dimension first. For every expert ``e`` the adapted weights are
        ``gate_up_proj[e] + scale * (lora_A_gate_up[e] @ lora_B_gate_up[e]).mT`` and
        ``down_proj[e] + scale * (lora_A_down[e] @ lora_B_down[e]).mT`` with ``scale = alpha / rank``.
        Dim 0 of every factor is the expert axis, the one FSDP2 shards. The names contain ``lora_`` (trainable
        scope, ``keys_to_select``, ``keys_to_skip_loading``, adapter-only saves) and neither ``gate_up_proj`` nor
        ``down_proj`` (the optimizer and the checkpoint loaders recognize the expert weights by those names).
        """
        if self.lora_rank:
            raise ValueError("Per-expert LoRA adapters are already attached to this module")
        # torch._grouped_mm needs 16-byte row strides: a multiple of 8 gives that in bf16 and in fp32.
        if rank <= 0 or rank % 8:
            raise ValueError(f"Per-expert LoRA rank must be a positive multiple of 8, got {rank}")
        if alpha <= 0:
            raise ValueError(f"Per-expert LoRA alpha must be positive, got {alpha}")
        device, dtype = self.gate_up_proj.device, self.gate_up_proj.dtype
        experts, hidden, intermediate = self.num_experts, self.hidden_size, self.intermediate_size
        self.lora_A_gate_up = nn.Parameter(torch.empty(experts, hidden, rank, device=device, dtype=dtype))  # [E,D,r]
        self.lora_B_gate_up = nn.Parameter(
            torch.empty(experts, rank, 2 * intermediate, device=device, dtype=dtype)
        )  # [E,r,2I]
        self.lora_A_down = nn.Parameter(torch.empty(experts, intermediate, rank, device=device, dtype=dtype))  # [E,I,r]
        self.lora_B_down = nn.Parameter(torch.empty(experts, rank, hidden, device=device, dtype=dtype))  # [E,r,D]
        self.lora_rank = rank
        self.lora_alpha = float(alpha)
        self.lora_scale = alpha / rank

    def init_expert_lora_weights(self) -> None:
        """``lora_B`` zero, so the adapters start as an exact no-op; ``lora_A`` as ``nn.Linear`` initializes."""
        if not self.lora_rank:
            raise ValueError("No per-expert LoRA adapters are attached to this module")
        for factor_a, factor_b in (
            (self.lora_A_gate_up, self.lora_B_gate_up),
            (self.lora_A_down, self.lora_B_down),
        ):
            bound = 1.0 / math.sqrt(factor_a.shape[1])
            nn.init.uniform_(factor_a, -bound, bound)  # [E,in,r]
            nn.init.zeros_(factor_b)  # [E,r,out]

    @torch.no_grad()
    def merge_expert_lora_(self, *, strip: bool = False) -> None:
        """Add the adapters' update to ``gate_up_proj`` and ``down_proj`` in place; ``strip`` then removes them.

        Without ``strip`` the factors stay attached, as for ``LoraInjectedLinear.merge_adapter_``: callers that
        export the folded weights copy the base parameters only.
        """
        if not self.lora_rank:
            raise ValueError("No per-expert LoRA adapters are attached to this module")
        for weight, factor_a, factor_b in (
            (self.gate_up_proj, self.lora_A_gate_up, self.lora_B_gate_up),
            (self.down_proj, self.lora_A_down, self.lora_B_down),
        ):
            # [E,in,r] @ [E,r,out] -> [E,in,out], transposed to the weights' output-first layout.
            delta = torch.bmm(factor_a.float(), factor_b.float()).mT  # [E,out,in]
            weight.add_(delta.to(dtype=weight.dtype), alpha=self.lora_scale)
        if strip:
            for name in ("lora_A_gate_up", "lora_B_gate_up", "lora_A_down", "lora_B_down"):
                delattr(self, name)
            self.lora_rank = 0
            self.lora_alpha = 0.0
            self.lora_scale = 0.0

    def forward(
        self,
        hidden_states: torch.Tensor,  # [num_tokens,hidden_size]
        topk_scores: torch.Tensor,  # [num_tokens,top_k]
        expert_indices: torch.Tensor,  # [num_tokens,top_k]
        num_tokens_per_expert: torch.Tensor,  # [num_experts]
        token_mask: torch.Tensor | None = None,  # [num_tokens]
    ) -> torch.Tensor:  # [num_tokens,hidden_size]
        """
        This module obtains the output of the experts by routing the tokens
        to the experts and then performing a weighted sum of the output of the experts.

        Args:
            hidden_states (torch.Tensor): (batch_size * seq_len, hidden_size)
            topk_scores (torch.Tensor): (batch_size * seq_len, top_k)
            expert_indices (torch.Tensor): (batch_size * seq_len, top_k)
            num_tokens_per_expert (torch.Tensor): (num_experts,) number of tokens each
                expert is to process. It counts exactly the number of real tokens that reach
                the GEMM.
            token_mask (torch.Tensor | None): (batch_size * seq_len,) boolean, false on the tokens
                that are padding rather than real tokens. Those tokens are sent to a sentinel group
                past the last expert, which the stable sort places after every real group and the
                permutation therefore never reaches, so neither their compute nor their values reach
                the GEMM. ``None`` treats every token as a real token.

        Returns:
            torch.Tensor: (batch_size * seq_len, hidden_size)
        """
        assert expert_indices.shape[-1] == self.top_k, (
            f"Grouped-MM top_k={self.top_k} does not match runtime routing top_k={expert_indices.shape[-1]}."
        )
        if getattr(self, "is_expert_parallel", False) and getattr(self, "lora_rank", 0):
            # The EP transports run the experts on the weights alone and would drop the adapters' update.
            raise RuntimeError("Per-expert LoRA adapters are not supported with expert parallelism")
        if topk_scores.dtype != torch.float32:
            # The routers produce fp32 scores; the local experts and both EP transports weight with them unrounded.
            raise ValueError(f"Routing scores must be fp32, as the routers produce them, got {topk_scores.dtype}")
        return self._compute_routes(
            hidden_states, topk_scores, expert_indices, num_tokens_per_expert, token_mask
        )  # [num_tokens,hidden_size]

    def _compute_routes(
        self,
        hidden_states: torch.Tensor,  # [num_tokens,hidden_size]
        topk_scores: torch.Tensor,  # [num_tokens,top_k]
        expert_indices: torch.Tensor,  # [num_tokens,top_k]
        num_tokens_per_expert: torch.Tensor,  # [num_experts]
        token_mask: torch.Tensor | None,  # [num_tokens]
    ) -> torch.Tensor:  # [num_tokens,hidden_size]
        """Run every selected route on this module's experts and combine the weighted outputs per token.

        Expert parallelism (``expert_parallel.ExpertParallelExperts``) overrides it with the
        dispatch, local-experts and combine steps, so every ``forward`` on the way here is unchanged.
        """
        return experts_forward(
            self.gate_up_proj,  # [E,2I,D]
            self.down_proj,  # [E,D,I]
            self.act_fn,
            hidden_states,
            topk_scores,
            expert_indices,
            num_tokens_per_expert,
            token_mask,
            grouped_gemm=self.backend_config.grouped_gemm,
            lora=expert_lora_factors(self),
        )  # [num_tokens,hidden_size]
