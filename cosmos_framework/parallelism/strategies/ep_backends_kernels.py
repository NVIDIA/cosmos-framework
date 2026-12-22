# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Triton kernels for the expert-parallel library transports (``ep_backends``).

Sync-free dispatch (static capacity) returns receive buffers with ``capacity`` rows, of which only
the first ``num_valid`` -- the sum of the alignment-padded per-expert counts, a device scalar --
hold routed tokens. The capacity covers the worst-case routing, so under typical routing most of
the buffer is an unused tail, and an elementwise op over every row would spend its time there.
These kernels read ``num_valid`` on the device and stop at it, so their cost follows the routed
rows and no host sync is needed. They run a fixed grid of persistent programs (rows are strided
across them) rather than one program per buffer row, and address rows with 64-bit offsets, since
a worst-case buffer can exceed 2**31 elements.

Rows past ``num_valid`` are left unwritten in the outputs and in the input gradients: the combine
reads only routed rows, and ``torch._grouped_mm`` reads and writes only rows inside its groups. The
row scores' gradient goes back through the dispatch's backward, so its tail is written as zero.
"""

import functools
from typing import Any

import torch
import triton
import triton.language as tl

# Persistent programs per SM: enough resident programs to hide memory latency for these
# bandwidth-bound kernels.
_PROGRAMS_PER_SM = 8


@functools.cache
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _grid(rows: int, device: torch.device) -> tuple[int]:
    """Persistent programs for a ``rows``-row buffer (never more programs than rows)."""
    return (max(1, min(rows, _num_sms(device.index or 0) * _PROGRAMS_PER_SM)),)


def _block(width: int) -> int:
    return min(1024, triton.next_power_of_2(width))


@triton.jit
def _swiglu_fwd_kernel(
    h_ptr,  # [P,2I]: gate columns, then up columns
    scores_ptr,  # [P] fp32 (unread without HAS_SCORES)
    out_ptr,  # [P,I]
    num_valid_ptr,  # [] int64
    inter: tl.constexpr,
    HAS_SCORES: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    num_valid = tl.load(num_valid_ptr)
    for row in range(tl.program_id(0), num_valid, tl.num_programs(0)):
        h_base = row.to(tl.int64) * (2 * inter)
        out_base = row.to(tl.int64) * inter
        if HAS_SCORES:
            score = tl.load(scores_ptr + row)  # fp32: swiglu_valid_rows takes fp32 scores
        for start in tl.static_range(0, inter, BLOCK_I):
            cols = start + tl.arange(0, BLOCK_I)
            mask = cols < inter
            gate = tl.load(h_ptr + h_base + cols, mask=mask, other=0.0)
            up = tl.load(h_ptr + h_base + inter + cols, mask=mask, other=0.0).to(tl.float32)
            g = gate.to(tl.float32)
            out = g * tl.sigmoid(g) * up
            if HAS_SCORES:
                out = out * score  # in fp32, rounded once, as the native weighted SwiGLU
            tl.store(out_ptr + out_base + cols, out.to(gate.dtype), mask=mask)


@triton.jit
def _swiglu_bwd_kernel(
    grad_ptr,  # [P,I]
    h_ptr,  # [P,2I]
    scores_ptr,  # [P] fp32 (unread without HAS_SCORES)
    grad_h_ptr,  # [P,2I]
    grad_scores_ptr,  # [P] fp32 (unwritten without HAS_SCORES)
    num_valid_ptr,  # [] int64
    rows,
    inter: tl.constexpr,
    HAS_SCORES: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    num_valid = tl.load(num_valid_ptr)
    for row in range(tl.program_id(0), num_valid, tl.num_programs(0)):
        h_base = row.to(tl.int64) * (2 * inter)
        grad_base = row.to(tl.int64) * inter
        if HAS_SCORES:
            score = tl.load(scores_ptr + row)  # fp32: swiglu_valid_rows takes fp32 scores
            score_grad = tl.zeros([BLOCK_I], dtype=tl.float32)
        for start in tl.static_range(0, inter, BLOCK_I):
            cols = start + tl.arange(0, BLOCK_I)
            mask = cols < inter
            gate = tl.load(h_ptr + h_base + cols, mask=mask, other=0.0)
            g = gate.to(tl.float32)
            up = tl.load(h_ptr + h_base + inter + cols, mask=mask, other=0.0).to(tl.float32)
            grad = tl.load(grad_ptr + grad_base + cols, mask=mask, other=0.0).to(tl.float32)
            sig = tl.sigmoid(g)
            if HAS_SCORES:
                # The operation order of the native weighted SwiGLU's backward
                # (routed_experts.native_kernels._weighted_swiglu_backward_kernel).
                weighted_grad = grad * score
                grad_gate = ((weighted_grad * sig) * ((g * (1.0 - sig)) + 1.0)) * up
                silu = g / (tl.exp(-g) + 1.0)
                grad_up = weighted_grad * silu
                score_grad += (silu * up) * grad
            else:
                silu = g * sig
                grad_gate = grad * up * sig * (1.0 + g * (1.0 - sig))  # d silu(g) / dg = sig * (1 + g * (1 - sig))
                grad_up = grad * silu
            tl.store(grad_h_ptr + h_base + cols, grad_gate.to(gate.dtype), mask=mask)
            tl.store(grad_h_ptr + h_base + inter + cols, grad_up.to(gate.dtype), mask=mask)
        if HAS_SCORES:
            tl.store(grad_scores_ptr + row, tl.sum(score_grad, axis=0))
    if HAS_SCORES:
        # The score gradient goes back through the dispatch's backward: keep its tail defined (zero),
        # one scalar per row.
        for row in range(num_valid + tl.program_id(0), rows, tl.num_programs(0)):
            tl.store(grad_scores_ptr + row, 0.0)


# Registered under this framework's own op namespace, so a process that also loads another copy of
# these kernels does not register the same op twice.
@torch.library.custom_op("cosmos_framework_ep::swiglu_valid_rows", mutates_args=())
def _swiglu_valid_rows(
    h: torch.Tensor, num_valid: torch.Tensor, scores: torch.Tensor | None
) -> torch.Tensor:  # [P,2I], [], [P] fp32 -> [P,I]
    h = h.contiguous()
    rows, width = h.shape
    out = h.new_empty(rows, width // 2)
    _swiglu_fwd_kernel[_grid(rows, h.device)](
        h,
        h if scores is None else scores.contiguous(),
        out,
        num_valid,
        inter=width // 2,
        HAS_SCORES=scores is not None,
        BLOCK_I=_block(width // 2),
    )
    return out


@_swiglu_valid_rows.register_fake
def _(h: torch.Tensor, num_valid: torch.Tensor, scores: torch.Tensor | None) -> torch.Tensor:
    return h.new_empty(h.shape[0], h.shape[1] // 2)


@torch.library.custom_op("cosmos_framework_ep::swiglu_valid_rows_backward", mutates_args=())
def _swiglu_valid_rows_backward(
    grad: torch.Tensor, h: torch.Tensor, num_valid: torch.Tensor, scores: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:  # [P,2I], [P] fp32 ([0] without scores)
    grad, h = grad.contiguous(), h.contiguous()  # [P,I], [P,2I]
    rows, width = h.shape
    grad_h = torch.empty_like(h)  # [P,2I]
    grad_scores = h.new_empty(0 if scores is None else rows, dtype=torch.float32)  # [P]
    _swiglu_bwd_kernel[_grid(rows, h.device)](
        grad,
        h,
        h if scores is None else scores.contiguous(),
        grad_h,
        grad_scores,
        num_valid,
        rows,
        inter=width // 2,
        HAS_SCORES=scores is not None,
        BLOCK_I=_block(width // 2),
    )
    return grad_h, grad_scores


@_swiglu_valid_rows_backward.register_fake
def _(
    grad: torch.Tensor, h: torch.Tensor, num_valid: torch.Tensor, scores: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(h), h.new_empty(0 if scores is None else h.shape[0], dtype=torch.float32)


def _swiglu_setup_context(
    ctx: Any, inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None], output: torch.Tensor
) -> None:
    h, num_valid, scores = inputs
    ctx.save_for_backward(h, num_valid, scores)


def _swiglu_backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, None, torch.Tensor | None]:
    h, num_valid, scores = ctx.saved_tensors
    grad_h, grad_scores = _swiglu_valid_rows_backward(grad, h, num_valid, scores)
    return grad_h, None, None if scores is None else grad_scores


_swiglu_valid_rows.register_autograd(_swiglu_backward, setup_context=_swiglu_setup_context)


def swiglu_valid_rows(
    h: torch.Tensor,  # [P,2I]
    num_valid: torch.Tensor,  # [] int64
    scores: torch.Tensor | None = None,  # [P] fp32
) -> torch.Tensor:  # [P,I]
    """``silu(gate) * up``, times each row's score if given, on the first ``num_valid`` rows of ``h = [gate | up]``.

    With ``scores`` it is the native weighted SwiGLU (``silu(gate) * up * score`` in fp32, rounded
    once) bounded on the device, and differentiates the scores too. A registered custom op, so
    ``torch.compile`` keeps it in the graph (no graph break) and CUDA graphs can capture it. Rows
    past ``num_valid`` of the output and of the input gradient are left unwritten; the score
    gradient's are zero.
    """
    if scores is not None and scores.dtype != torch.float32:
        raise ValueError(f"swiglu_valid_rows takes fp32 row scores, got {scores.dtype}")
    return _swiglu_valid_rows(h, num_valid, scores)
