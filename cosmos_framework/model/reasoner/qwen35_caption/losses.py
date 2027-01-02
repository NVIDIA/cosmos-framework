# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor
from torch.utils.checkpoint import checkpoint

from cosmos_framework.contracts.training import IGNORE_INDEX, LossStatistics
from cosmos_framework.model.reasoner.qwen35_caption.chunked_weighted_ce import chunked_conversation_ce


def _fused_linear_ce_sum(
    hidden: torch.Tensor, weight: torch.Tensor, labels: torch.Tensor, ignore_index: int
) -> torch.Tensor:
    """Use Liger's scalar reduction; reduction='none' has incompatible backward semantics."""
    from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy

    return liger_fused_linear_cross_entropy(
        hidden, weight, labels, ignore_index=ignore_index, reduction="sum", accum_dtype=torch.float32
    )


class _FP32GradientAnchor(torch.autograd.Function):
    """Carry a matrix-shaped FP32 gradient without copying the forward weight.

    Only shape, dtype and the autograd edge are used by the compute-weight
    aliases below. The expanded scalar's values never enter the loss kernel.
    """

    @staticmethod
    def forward(ctx: Any, weight: torch.Tensor) -> torch.Tensor:
        ctx.weight_dtype = weight.dtype
        return weight.new_zeros((), dtype=torch.float32).expand_as(weight)

    @staticmethod
    def backward(ctx: Any, gradient: torch.Tensor) -> torch.Tensor:
        return gradient.to(ctx.weight_dtype)


class _ComputeWeightWithFP32Gradient(torch.autograd.Function):
    """Alias compute storage while returning each head contribution to one FP32 node.

    All conversations share the original compute weight. A distinct autograd edge
    per conversation promotes its gradient before the shared FP32 fan-in; a
    single cast then returns the sum to the original gathered weight's dtype.
    """

    @staticmethod
    def forward(ctx: Any, accumulation_weight: torch.Tensor, compute_weight: torch.Tensor) -> torch.Tensor:
        del ctx, accumulation_weight
        return compute_weight

    @staticmethod
    def backward(ctx: Any, gradient: torch.Tensor) -> tuple[torch.Tensor, None]:
        del ctx
        return gradient.float(), None


def production_pack_mean(
    numerator: torch.Tensor, local_count: torch.Tensor, context_parallel_group: dist.ProcessGroup | None
) -> torch.Tensor:
    """Give each logical pack equal weight after FSDP averages its shards' gradients."""
    if context_parallel_group is None:
        return numerator / local_count.clamp_min(1)
    pack_count = local_count.detach().clone()  # [] supervised tokens in this CP group
    dist.all_reduce(pack_count, group=context_parallel_group)
    return numerator * dist.get_world_size(context_parallel_group) / pack_count.clamp_min(1)


def fused_weighted_cross_entropy_loss(
    hidden_states: torch.Tensor,
    labels: torch.Tensor,
    lm_head_weight: torch.Tensor,
    *,
    exponent: float,
    labels_are_next_token_targets: bool = False,
    ignore_index: int = IGNORE_INDEX,
    local_microbatch_mean: bool = False,
    context_parallel_group: dist.ProcessGroup | None = None,
    cu_seq_lens: torch.Tensor | None = None,
    recompute: bool = False,
    accumulate_head_grad_fp32: bool = False,
    backend: str = "segmented",
    chunk_size: int = 4096,
) -> tuple[torch.Tensor, LossStatistics]:
    """Compute the unified weighted objective without allocating [B,T,vocabulary] logits.

    Called inside the FSDP model forward, while the lm_head weight is gathered.
    Direct callers retain the segmented backend. The Qwen3-VL/Signemo shared
    adapter explicitly selects chunked with one local FP32 head-gradient accumulator;
    segmented retains one scalar fused CE call per sample. The denominator spans
    the trainer's whole DP world, including HSDP replicas. With CP, labels are
    aligned before slicing. Explicit next-token targets contribute the exact
    number owned by each shard. For ordinary labels, sample weights use CP-global
    valid counts and each shard contributes 1/CP of the sample's denominator.
    Optional recomputation avoids keeping Liger's dense weight-gradient buffer
    for every conversation alive until backward; the objective is unchanged.
    Optional FP32 accumulation adds the native per-conversation head gradients
    before casting once to the gathered weight dtype. CE compute and hidden
    gradients keep their original precision, and compute-weight storage is shared.
    With local_microbatch_mean, backward uses the supervised-token count of the full microbatch across its CP shards.
    Statistics retain their usual sums and counts for token-weighted reporting.
    The chunked backend projects supervised tokens in tiles, computes only
    losses in forward, and recomputes logits in backward with one FP32 head-gradient
    accumulator. Recompute and accumulate_head_grad_fp32 control only the segmented
    backend; chunked always recomputes logits and accumulates its head gradient in FP32.
    """
    if backend not in {"segmented", "chunked"}:
        raise ValueError(f"Unknown fused weighted CE backend: {backend}")
    if chunk_size < 1:
        raise ValueError("fused_weighted_ce_chunk_size must be positive")
    if hidden_states.ndim != 3 or labels.shape != hidden_states.shape[:2]:
        raise ValueError("Fused CE requires aligned hidden states [B,T,H] and labels [B,T]")
    cp_size = 1 if context_parallel_group is None else dist.get_world_size(context_parallel_group)
    min_length = 1 if labels_are_next_token_targets and cu_seq_lens is not None and cp_size > 1 else 2
    if hidden_states.shape[0] < 1 or hidden_states.shape[1] < min_length:
        raise ValueError(f"Fused CE requires a nonempty batch and local sequence length >= {min_length}")
    if not 0.0 <= exponent <= 1.0:
        raise ValueError("Weighted CE exponent must be in [0,1]")
    if isinstance(lm_head_weight, DTensor):
        raise ValueError("Fused CE must execute inside the FSDP root with its gathered lm_head weight")
    # Chunked CE preserves the master head's gradient dtype across its compute-only cast.
    weight = lm_head_weight if backend == "chunked" else lm_head_weight.to(hidden_states.dtype)
    if labels_are_next_token_targets and exponent != 0:
        raise ValueError("Explicit next-token targets require per-token CE (exponent=0)")
    shift = context_parallel_group is None and not labels_are_next_token_targets
    targets = labels[:, 1:].contiguous() if shift else labels.contiguous()  # [B,L]
    hidden = hidden_states[:, :-1] if shift else hidden_states  # [B,L,H]
    if cu_seq_lens is None:
        segments = [(hidden[index], targets[index]) for index in range(labels.shape[0])]
    else:
        if labels.shape[0] != 1 or cu_seq_lens.ndim != 1 or cu_seq_lens.numel() < 2:
            raise ValueError("Packed fused CE requires one row and cumulative conversation boundaries")
        boundaries = cu_seq_lens.tolist()
        full_length = labels.shape[1] * cp_size
        if (
            boundaries[0] != 0
            or boundaries[-1] != full_length
            or any(left >= right for left, right in zip(boundaries[:-1], boundaries[1:], strict=True))
        ):
            raise ValueError("Packed boundaries must cover the complete physical sequence")
        # Ownership follows the globally shifted target. Conversation-start
        # labels are ignored by the pack collator, so no cross-conversation
        # prediction contributes to either CE or the per-conversation counts.
        # An explicit target belongs to the hidden position which predicts it, including a row's final one.
        target_start = 0 if labels_are_next_token_targets else 1
        if context_parallel_group is not None:
            target_start += dist.get_rank(context_parallel_group) * labels.shape[1]
        segments = []
        for left, right in zip(boundaries[:-1], boundaries[1:], strict=True):
            start = min(max(left - target_start, 0), targets.shape[1])
            end = min(max(right - target_start, 0), targets.shape[1])
            segments.append((hidden[0, start:end], targets[0, start:end]))
    counts = torch.stack([(target != ignore_index).sum() for _, target in segments])
    sample_counts = counts.detach().to(torch.float32)
    if context_parallel_group is not None and not labels_are_next_token_targets:
        dist.all_reduce(sample_counts, group=context_parallel_group)
    if backend == "chunked":
        loss_sums = chunked_conversation_ce(segments, weight, ignore_index=ignore_index, chunk_size=chunk_size)
    else:
        losses = []
        accumulation_weight: torch.Tensor | None = None
        promote_head_grad = (
            accumulate_head_grad_fp32
            and torch.is_grad_enabled()
            and lm_head_weight.requires_grad
            and hidden_states.dtype in (torch.bfloat16, torch.float16)
            and len(segments) > 1
        )
        for index, (sample_hidden, sample_targets) in enumerate(segments):
            if bool(counts[index] > 0):
                sample_weight = weight
                if promote_head_grad:
                    if accumulation_weight is None:
                        accumulation_weight = _FP32GradientAnchor.apply(lm_head_weight)
                    sample_weight = _ComputeWeightWithFP32Gradient.apply(accumulation_weight, weight.detach())
                args = (sample_hidden.contiguous(), sample_weight, sample_targets.contiguous(), ignore_index)
                if recompute and torch.is_grad_enabled():
                    losses.append(checkpoint(_fused_linear_ce_sum, *args, use_reentrant=False))
                else:
                    losses.append(_fused_linear_ce_sum(*args))
            else:
                # Empty slices keep both branches in autograd without reducing the large weight matrix.
                losses.append(sample_hidden[:0].sum() + weight[:0].sum())
        loss_sums = torch.stack(losses).float()
    if labels_are_next_token_targets:
        sample_numerators = loss_sums
        # Each CP shard owns distinct targets. Sum the local counts over WORLD exactly once.
        # A 1,024 x 32K update has more valid tokens than FP32 can count exactly.
        sample_denominators = counts  # [K], keep int64 through WORLD and microbatch accumulation
    else:
        has_valid = sample_counts > 0
        sample_numerators = loss_sums / sample_counts.clamp(min=1).pow(exponent)
        sample_denominators = torch.where(has_valid, sample_counts.clamp(min=1).pow(1 - exponent), 0.0) / cp_size
    numerator = sample_numerators.sum()
    denominator = sample_denominators.sum()
    global_denominator = denominator.detach().clone()
    world_size = 1
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(global_denominator, op=dist.ReduceOp.SUM)
        world_size = dist.get_world_size()
    # The production recipe gives each complete pack equal weight across data ranks and accumulation steps.
    # Keep the independent global counts for logging and validation.
    loss = (
        production_pack_mean(numerator, denominator, context_parallel_group)
        if local_microbatch_mean
        else numerator / global_denominator.clamp(min=1) * world_size
    )  # []
    return loss, LossStatistics(
        objective_numerator=numerator.detach(),
        objective_denominator=denominator.detach(),
        global_objective_denominator=global_denominator.detach(),
        token_ce_sum=loss_sums.sum().detach(),
        valid_token_count=counts.sum().detach(),
        per_sample_objective_numerator=sample_numerators.detach(),
        per_sample_objective_denominator=sample_denominators.detach(),
        per_sample_token_ce_sum=loss_sums.detach(),
        per_sample_valid_token_count=counts.detach().to(torch.long),
    )
