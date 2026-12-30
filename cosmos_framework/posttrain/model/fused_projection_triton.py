# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""SM100/SM103 policy projection with in-kernel statistics and derivative epilogues."""

import torch
import triton
import triton.language as tl


@triton.jit
def _project_block(
    hidden: tl.tensor,
    weight: tl.tensor,
    row: tl.tensor,
    col: tl.tensor,
    rows,
    vocab: tl.constexpr,
    hidden_size: tl.constexpr,
    hidden_strides: tl.constexpr,
    weight_strides: tl.constexpr,
    bm: tl.constexpr,
    bn: tl.constexpr,
    bk: tl.constexpr,
) -> tl.tensor:
    dim = tl.arange(0, bk)
    accum = tl.full((bm, bn), 0.0, tl.float32)
    for start in range(tl.cdiv(hidden_size, bk)):
        k = start * bk + dim
        h = tl.load(
            hidden + row[:, None] * hidden_strides[0] + k[None, :] * hidden_strides[1],
            (row[:, None] < rows) & (k[None, :] < hidden_size),
            other=0,
        )
        w = tl.load(
            weight + k[:, None] * weight_strides[1] + col[None, :] * weight_strides[0],
            (k[:, None] < hidden_size) & (col[None, :] < vocab),
            other=0,
        )
        accum = tl.dot(h, w, accum, input_precision="ieee")
    return accum.to(hidden.dtype.element_ty).to(tl.float32)


@triton.jit
def _temper(raw, inv_temperature: tl.constexpr, native_temperature: tl.constexpr, dtype: tl.constexpr):
    value = raw * inv_temperature
    return value.to(dtype).to(tl.float32) if native_temperature else value


@triton.jit
def _relative(values: tl.tensor, maximum: tl.tensor) -> tl.tensor:
    return values - tl.where(maximum == -float("inf"), 0.0, maximum)[:, None]


@triton.jit
def _bitwise_or(a: tl.tensor, b: tl.tensor) -> tl.tensor:
    return a | b


@triton.jit(
    do_not_specialize=["vocab_start", "rows", "width", "id_row_stride", "id_col_stride"],
    do_not_specialize_on_alignment=["rows", "width", "id_row_stride", "id_col_stride"],
)
def _projection_statistics(
    hidden: tl.tensor,
    weight: tl.tensor,
    ids: tl.tensor,
    selected: tl.tensor,
    unit_selected: tl.tensor,
    stats: tl.tensor,
    rows,
    vocab: tl.constexpr,
    hidden_size: tl.constexpr,
    hidden_strides: tl.constexpr,
    weight_strides: tl.constexpr,
    id_row_stride,
    id_col_stride,
    width,
    vocab_start: tl.int32,
    inv_temperature: tl.constexpr,
    native_temperature: tl.constexpr,
    entropy: tl.constexpr,
    other_start: tl.constexpr,
    bm: tl.constexpr,
    bn: tl.constexpr,
    bk: tl.constexpr,
    id_block: tl.constexpr,
    unit: tl.constexpr = False,
) -> None:
    block = tl.program_id(1)
    row = tl.program_id(0) * bm + tl.arange(0, bm)
    col = block * bn + tl.arange(0, bn)
    raw = _project_block(
        hidden,
        weight,
        row,
        col,
        rows,
        vocab,
        hidden_size,
        hidden_strides,
        weight_strides,
        bm,
        bn,
        bk,
    )
    x = _temper(raw, inv_temperature, native_temperature, hidden.dtype.element_ty)
    x = tl.where(col[None, :] < vocab, x, -float("inf"))
    low = tl.full((bm,), 0, tl.uint32)
    high = tl.full((bm,), 0, tl.uint32)
    for first in range(tl.cdiv(width, id_block)):
        candidate = first * id_block + tl.arange(0, id_block)
        valid = (row[:, None] < rows) & (candidate[None, :] < width)
        token = tl.load(
            ids + row[:, None] * id_row_stride + candidate[None, :] * id_col_stride,
            valid,
            other=-1,
        )
        local = token - vocab_start - block * bn
        in_block = (local >= 0) & (local < bn) & (token - vocab_start < vocab)
        value = tl.gather(x, tl.where(in_block, local, 0).to(tl.int32), 1)
        # Every request column belongs to exactly one vocabulary program.
        tl.store(selected + row[:, None] * width + candidate[None, :], value, valid & in_block)
        if other_start >= 0:
            support = valid & in_block & (candidate[None, :] >= other_start)
            bits = tl.full((bm, id_block), 1, tl.uint32) << (local & 31).to(tl.uint32)
            low |= tl.reduce(tl.where(support & (local < 32), bits, 0), 1, _bitwise_or)
            high |= tl.reduce(tl.where(support & (local >= 32), bits, 0), 1, _bitwise_or)
    maximum = tl.max(x, 1)
    delta = _relative(x, maximum)
    prob = tl.exp(delta)
    moment = tl.sum(prob * tl.where(delta == -float("inf"), 0.0, delta), 1) if entropy else 0.0
    if other_start >= 0:
        # The 64 vocabulary lanes are represented by two 32-bit support masks.
        offset_in_block = tl.arange(0, bn)
        bits = tl.full((bn,), 1, tl.uint32) << (offset_in_block & 31).to(tl.uint32)
        membership = tl.where(offset_in_block[None, :] < 32, low[:, None], high[:, None])
        complement = tl.where((membership & bits[None, :]) == 0, x, -float("inf"))
        other_max = tl.max(complement, 1)
        other_mass = tl.sum(tl.exp(_relative(complement, other_max)), 1)
    else:
        other_max = -float("inf")
        other_mass = 0.0
    if unit:
        action = tl.load(ids + row * id_row_stride, row < rows, other=-1)
        local_action = action - vocab_start - block * bn
        owns = (local_action >= 0) & (local_action < bn) & (action - vocab_start < vocab)
        action_value = tl.sum(tl.where(tl.arange(0, bn)[None, :] == local_action[:, None], raw, 0.0), 1)
        tl.store(unit_selected + row, action_value, (row < rows) & owns)
        raw = tl.where(col[None, :] < vocab, raw, -float("inf"))
        unit_max = tl.max(raw, 1)
        unit_mass = tl.sum(tl.exp(_relative(raw, unit_max)), 1)
    offset = stats + (row * tl.cdiv(vocab, bn) + block) * (7 if unit else 5)
    tl.store(offset, maximum, row < rows)
    tl.store(offset + 1, tl.sum(prob, 1), row < rows)
    tl.store(offset + 2, moment, row < rows)
    tl.store(offset + 3, other_max, row < rows)
    tl.store(offset + 4, other_mass, row < rows)
    if unit:
        tl.store(offset + 5, unit_max, row < rows)
        tl.store(offset + 6, unit_mass, row < rows)


@triton.jit(
    do_not_specialize=["vocab_start", "rows", "width", "id_row_stride", "id_col_stride"],
    do_not_specialize_on_alignment=["rows", "width", "id_row_stride", "id_col_stride"],
)
def _projection_derivative(
    hidden: tl.tensor,
    weight: tl.tensor,
    ids: tl.tensor,
    selected_grad: tl.tensor,
    maximum: tl.tensor,
    log_mass: tl.tensor,
    entropy_value: tl.tensor,
    other_maximum: tl.tensor,
    other_log_mass: tl.tensor,
    mass_grad: tl.tensor,
    entropy_grad: tl.tensor,
    other_grad: tl.tensor,
    output: tl.tensor,
    rows,
    vocab: tl.constexpr,
    hidden_size: tl.constexpr,
    hidden_strides: tl.constexpr,
    weight_strides: tl.constexpr,
    id_row_stride,
    id_col_stride,
    width,
    vocab_start: tl.int32,
    inv_temperature: tl.constexpr,
    native_temperature: tl.constexpr,
    entropy: tl.constexpr,
    other_start: tl.constexpr,
    bm: tl.constexpr,
    bn: tl.constexpr,
    bk: tl.constexpr,
    native_output: tl.constexpr = False,
) -> None:
    row = tl.program_id(0) * bm + tl.arange(0, bm)
    col = tl.program_id(1) * bn + tl.arange(0, bn)
    valid_row = row < rows
    raw = _project_block(
        hidden,
        weight,
        row,
        col,
        rows,
        vocab,
        hidden_size,
        hidden_strides,
        weight_strides,
        bm,
        bn,
        bk,
    )
    # Ignore the last program's padding before either exponentiation.
    x = _temper(raw, inv_temperature, native_temperature, hidden.dtype.element_ty)
    x = tl.where(col[None, :] < vocab, x, -float("inf"))
    lp = (
        _relative(x, tl.load(maximum + row, valid_row, other=0.0))
        - tl.load(log_mass + row, valid_row, other=0.0)[:, None]
    )
    dtype = hidden.dtype.element_ty
    prob = tl.exp(lp)
    selected_prob = tl.exp(lp.to(dtype).to(tl.float32)) if native_output else prob
    grad = -selected_prob * tl.load(mass_grad + row, valid_row, other=0.0)[:, None]
    if entropy:
        ent = tl.load(entropy_value + row, valid_row, other=0.0)
        ent_grad = tl.load(entropy_grad + row, valid_row, other=0.0)
        grad -= ent_grad[:, None] * prob * (tl.where(lp == -float("inf"), 0.0, lp) + ent[:, None])
    keep = tl.full((bm, bn), True, tl.int1)
    sparse_grad = tl.full((bm, bn), 0.0, tl.float32)
    for candidate in range(width):
        token = tl.load(ids + row * id_row_stride + candidate * id_col_stride, valid_row, other=-1)
        match = token[:, None] == vocab_start + col[None, :]
        value = tl.load(selected_grad + row * width + candidate, valid_row, other=0.0)
        sparse_grad += tl.where(match, value[:, None], 0.0)
        if other_start >= 0:
            keep &= ~(match & (candidate >= other_start))
    if other_start >= 0:
        other_max = tl.load(other_maximum + row, valid_row, other=-float("inf"))
        other_exists = other_max != -float("inf")
        normalizer = tl.load(other_log_mass + row, valid_row & other_exists, other=0.0)
        other_lp = _relative(x, other_max) - normalizer[:, None]
        other_lp = tl.where(keep & other_exists[:, None], other_lp, -float("inf"))
        other_prob = tl.exp(other_lp)
        if native_output:
            other_prob = other_prob - prob
        grad += tl.load(other_grad + row, valid_row, other=0.0)[:, None] * other_prob
    grad += sparse_grad
    if native_temperature:
        grad = grad.to(dtype).to(tl.float32)
    grad = (grad * inv_temperature).to(dtype)
    tl.store(output + row[:, None] * vocab + col[None, :], grad, valid_row[:, None] & (col[None, :] < vocab))


_BLOCK = (16, 64, 32)


def project_statistics(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    ids: torch.Tensor,
    selected: torch.Tensor,
    vocab_start: int,
    temperature: float,
    native_temperature: bool,
    entropy: bool,
    other_start: int | None,
    *,
    unit_selected: torch.Tensor | None = None,
) -> torch.Tensor:
    """Write selected entries and return [rows, vocab_blocks, 5 or 7] FP32 statistics."""
    rows, hidden_size = hidden.shape
    vocab = weight.shape[0]
    bm, bn, bk = _BLOCK
    stats = hidden.new_empty((rows, triton.cdiv(vocab, bn), 7 if unit_selected is not None else 5), dtype=torch.float32)
    _projection_statistics[(triton.cdiv(rows, bm), stats.shape[1])](
        hidden,
        weight,
        ids,
        selected,
        unit_selected,
        stats,
        rows,
        vocab,
        hidden_size,
        hidden.stride(),
        weight.stride(),
        *ids.stride(),
        ids.shape[1],
        vocab_start,
        1.0 / temperature,
        native_temperature,
        entropy,
        -1 if other_start is None else other_start,
        bm,
        bn,
        bk,
        min(32, triton.next_power_of_2(max(1, ids.shape[1]))),
        unit_selected is not None,
        enable_fp_fusion=False,
    )
    return stats


def project_derivative(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    ids: torch.Tensor,
    selected_grad: torch.Tensor,
    maximum: torch.Tensor,
    log_mass: torch.Tensor,
    entropy_value: torch.Tensor,
    other_maximum: torch.Tensor,
    other_log_mass: torch.Tensor,
    mass_grad: torch.Tensor,
    entropy_grad: torch.Tensor | None,
    other_grad: torch.Tensor,
    vocab_start: int,
    temperature: float,
    native_temperature: bool,
    other_start: int | None,
    *,
    native_output: bool = False,
) -> torch.Tensor:
    """Recompute a projection and write only its rounded adjoint tile."""
    rows, hidden_size = hidden.shape
    vocab = weight.shape[0]
    bm, bn, bk = _BLOCK
    output = hidden.new_empty((rows, vocab), dtype=torch.float32)
    _projection_derivative[(triton.cdiv(rows, bm), triton.cdiv(vocab, bn))](
        hidden,
        weight,
        ids,
        selected_grad.contiguous(),
        maximum,
        log_mass,
        entropy_value,
        other_maximum,
        other_log_mass,
        mass_grad,
        maximum if entropy_grad is None else entropy_grad.contiguous(),
        other_grad,
        output,
        rows,
        vocab,
        hidden_size,
        hidden.stride(),
        weight.stride(),
        *ids.stride(),
        ids.shape[1],
        vocab_start,
        1.0 / temperature,
        native_temperature,
        entropy_grad is not None,
        -1 if other_start is None else other_start,
        bm,
        bn,
        bk,
        native_output and hidden.dtype != torch.float32,
        enable_fp_fusion=False,
    )
    return output
