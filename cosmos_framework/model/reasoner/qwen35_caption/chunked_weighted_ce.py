# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bounded-memory linear CE with a differentiable loss for each conversation.

Forward computes losses only. Backward recomputes one logits tile at a time
and accumulates one head gradient for the complete local pack. Conversation
weights scale the token projection gradients. Head gradients preserve FP32
weighting and accumulation; FP16/BF16 hidden gradients retain native post-projection scaling. Ignored targets never need a
vocabulary projection. No parameters or checkpoint keys are introduced.
"""

from typing import Any

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable


def _logits_ce(logits: torch.Tensor, targets: torch.Tensor, *, gradients: bool) -> torch.Tensor:
    """Return FP32 token losses, optionally replacing logits with d(sum CE)/dz."""
    if logits.device.type != "cuda":
        loss = F.cross_entropy(logits.float(), targets, reduction="none")
        if gradients:
            derivative = torch.softmax(logits.float(), dim=-1)
            derivative.scatter_add_(1, targets[:, None], -torch.ones_like(targets[:, None], dtype=derivative.dtype))
            logits.copy_(derivative)
        return loss

    import triton
    from liger_kernel.ops.cross_entropy import liger_cross_entropy_kernel
    from liger_kernel.ops.fused_linear_cross_entropy import MAX_FUSED_SIZE

    rows, vocabulary = logits.shape
    loss = torch.empty(rows, dtype=torch.float32, device=logits.device)
    # Liger 0.8 added predicted-token outputs to this kernel; disable them there (0.7 lacks the arguments).
    predicted_tokens = (
        {"predicted_tokens_ptr": None, "predicted_tokens_stride": 0, "RETURN_PREDICTED_TOKENS": False}
        if "predicted_tokens_ptr" in liger_cross_entropy_kernel.arg_names
        else {}
    )
    # All rows are supervised, so sum reduction needs no host count query.
    # Liger optionally writes the unweighted derivative into the logits tile.
    liger_cross_entropy_kernel[(rows,)](
        X_ptr=logits,
        X_stride=logits.stride(0),
        Y_ptr=targets,
        Y_stride=targets.stride(0),
        weight_ptr=None,
        loss_ptr=loss,
        z_loss_ptr=None,
        loss_stride=1,
        token_accuracy_ptr=None,
        token_accuracy_stride=0,
        n_cols=vocabulary,
        n_non_ignore=rows,
        sum_non_ignore_weight=rows,
        weight_sum=0.0,
        ignore_index=-100,
        lse_square_scale=0.0,
        label_smoothing=0.0,
        reduction="sum",
        softcap=None,
        RETURN_Z_LOSS=False,
        RETURN_TOKEN_ACCURACY=False,
        HAS_WEIGHT=False,
        HAS_SOFTCAPPING=False,
        HAS_GRADIENTS=gradients,
        BLOCK_SIZE=min(MAX_FUSED_SIZE, triton.next_power_of_2(vocabulary)),
        num_warps=32,
        **predicted_tokens,
    )
    return loss


class _ChunkedConversationCE(torch.autograd.Function):
    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(
        ctx: Any,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        lengths: torch.Tensor,
        ignore_index: int,
        chunk_size: int,
    ) -> torch.Tensor:
        ctx.weight_dtype = weight.dtype
        compute_weight = weight.to(hidden.dtype)
        indices = (targets != ignore_index).nonzero(as_tuple=True)[0]
        owners = torch.repeat_interleave(
            torch.arange(lengths.numel(), device=hidden.device), lengths, output_size=targets.numel()
        )
        valid_owners = owners.index_select(0, indices)
        valid_targets = targets.index_select(0, indices)
        counts = torch.bincount(valid_owners, minlength=lengths.numel())
        token_losses = torch.empty(indices.numel(), dtype=torch.float32, device=hidden.device)
        for start in range(0, indices.numel(), chunk_size):
            stop = min(start + chunk_size, indices.numel())
            inputs = hidden.index_select(0, indices[start:stop])
            logits = (inputs @ compute_weight.t()).contiguous()
            token_losses[start:stop] = _logits_ce(logits, valid_targets[start:stop], gradients=False)
        ctx.save_for_backward(hidden, compute_weight, indices, valid_targets, valid_owners)
        ctx.chunk_size = chunk_size
        # Supervised rows retain conversation order after ignored rows are
        # removed. Segment reduction avoids contended per-token atomic adds.
        return torch.segment_reduce(token_losses, "sum", lengths=counts)

    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    @once_differentiable
    def backward(ctx: Any, grad_losses: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        hidden, weight, indices, targets, owners = ctx.saved_tensors
        grad_hidden = torch.zeros_like(hidden) if ctx.needs_input_grad[0] else None
        grad_weight = torch.zeros_like(weight, dtype=torch.float32) if ctx.needs_input_grad[1] else None
        for start in range(0, indices.numel(), ctx.chunk_size):
            stop = min(start + ctx.chunk_size, indices.numel())
            positions = indices[start:stop]
            inputs = hidden.index_select(0, positions)
            logits = (inputs @ weight.t()).contiguous()
            _logits_ce(logits, targets[start:stop], gradients=True)
            # The K upstream gradients contain exact CP-global conversation
            # weights and WORLD/accumulation normalization factors.
            coefficients = grad_losses.index_select(0, owners[start:stop])[:, None]
            weighted_logits: torch.Tensor | None = None
            if grad_weight is not None:
                # Scale in FP32 before the head GEMM, rather than quantizing
                # each token's conversation weight into a low-precision derivative.
                weighted_logits = (
                    logits * coefficients if logits.dtype == torch.float32 else logits.float().mul_(coefficients)
                )
            # Preserve native FP16/BF16 hidden-gradient rounding before applying weights.
            # FP32 keeps pre-projection scaling to avoid cancellation at full vocabulary size.
            if grad_hidden is not None and logits.dtype in (torch.float16, torch.bfloat16):
                projected = (logits @ weight).to(hidden.dtype)
                projected.mul_(coefficients)
                grad_hidden.index_copy_(0, positions, projected)
            if grad_hidden is not None and logits.dtype not in (torch.float16, torch.bfloat16):
                logits.mul_(coefficients)
                grad_hidden.index_copy_(0, positions, (logits @ weight).to(hidden.dtype))
            if grad_weight is not None:
                assert weighted_logits is not None
                # Keep one FP32 accumulator without a dense per-tile head
                # gradient temporary. Autocast must not downcast this GEMM.
                with torch.autocast(device_type=hidden.device.type, enabled=False):
                    # Match the actual forward operands when autocast rounded FP32 activations.
                    grad_weight.addmm_(weighted_logits.t(), inputs.to(logits.dtype).float())
        return grad_hidden, None if grad_weight is None else grad_weight.to(ctx.weight_dtype), None, None, None, None


def chunked_conversation_ce(
    segments: list[tuple[torch.Tensor, torch.Tensor]],
    weight: torch.Tensor,
    *,
    ignore_index: int,
    chunk_size: int,
) -> torch.Tensor:
    """Return unnormalized CE sums [K], supporting arbitrary upstream weights."""
    if chunk_size < 1:
        raise ValueError("fused_weighted_ce_chunk_size must be positive")
    hidden = torch.cat([part.reshape(-1, weight.shape[1]) for part, _ in segments], dim=0)
    targets = torch.cat([part.reshape(-1) for _, part in segments], dim=0)
    lengths = torch.tensor([part.numel() for _, part in segments], device=hidden.device, dtype=torch.long)
    return _ChunkedConversationCE.apply(hidden, weight, targets, lengths, ignore_index, chunk_size)
