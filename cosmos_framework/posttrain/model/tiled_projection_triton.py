# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Fused FP32 tile statistics for policy projection."""

import torch
import triton
import triton.language as tl


@triton.jit
def _statistics(
    logits: tl.tensor,
    outside: tl.tensor,
    stats: tl.tensor,
    columns: tl.constexpr,
    outside_stride: tl.constexpr,
    block: tl.constexpr,
    has_other: tl.constexpr,
    entropy: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    column = tl.arange(0, block)
    valid = column < columns
    x = tl.load(logits + row * columns + column, valid, other=-float("inf"))
    maximum = tl.max(x, 0)
    delta = x - tl.where(maximum == -float("inf"), 0.0, maximum)
    p = tl.exp(delta)
    offset = stats + row * 5
    tl.store(offset, maximum)
    tl.store(offset + 1, tl.sum(p, 0))
    moment = tl.sum(p * tl.where(delta == -float("inf"), 0.0, delta), 0) if entropy else 0.0
    tl.store(offset + 2, moment)
    if has_other:
        keep = tl.load(outside + row * outside_stride + column, valid, other=False)
        y = tl.where(keep, x, -float("inf"))
        other_maximum = tl.max(y, 0)
        other_mass = tl.sum(tl.exp(y - tl.where(other_maximum == -float("inf"), 0.0, other_maximum)), 0)
    else:
        other_maximum = -float("inf")
        other_mass = 0.0
    tl.store(offset + 3, other_maximum)
    tl.store(offset + 4, other_mass)


def tile_statistics(
    logits: torch.Tensor, outside: torch.Tensor | None, entropy: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    rows, columns = logits.shape
    stats = logits.new_empty((rows, 5))
    _statistics[(rows,)](
        logits.contiguous(),
        outside if outside is not None else logits,
        stats,
        columns,
        outside.stride(0) if outside is not None else 0,
        triton.next_power_of_2(columns),
        outside is not None,
        entropy,
    )
    maximum, mass, moment, other_maximum, other_mass = stats.unbind(-1)
    return maximum, mass, moment, other_maximum, other_mass


@triton.jit
def _gradient(
    logits: tl.tensor,
    outside: tl.tensor,
    maximum: tl.tensor,
    log_mass: tl.tensor,
    entropy: tl.tensor,
    other_maximum: tl.tensor,
    other_log_mass: tl.tensor,
    mass_gradient: tl.tensor,
    entropy_gradient: tl.tensor,
    other_gradient: tl.tensor,
    output: tl.tensor,
    columns: tl.constexpr,
    outside_stride: tl.constexpr,
    block: tl.constexpr,
    has_entropy: tl.constexpr,
    has_other: tl.constexpr,
    native_output_dtype: tl.constexpr = None,
) -> None:
    row = tl.program_id(0)
    column = tl.arange(0, block)
    offset = row * columns + column
    valid = column < columns
    x = tl.load(logits + offset, valid, other=-float("inf"))
    lp = (x - tl.load(maximum + row)) - tl.load(log_mass + row)
    p = tl.exp(lp)
    selected_prob = p if native_output_dtype is None else tl.exp(lp.to(native_output_dtype).to(tl.float32))
    grad = -selected_prob * tl.load(mass_gradient + row)
    if has_entropy:
        finite_lp = tl.where(lp == -float("inf"), 0.0, lp)
        grad -= tl.load(entropy_gradient + row) * p * (finite_lp + tl.load(entropy + row))
    if has_other:
        keep = tl.load(outside + row * outside_stride + column, valid, other=False)
        other_max = tl.load(other_maximum + row)
        active = keep & (other_max != -float("inf"))
        residual_lp = (x - other_max) - tl.load(other_log_mass + row)
        residual_prob = tl.exp(tl.where(active, residual_lp, -float("inf")))
        if native_output_dtype is not None:
            residual_prob = residual_prob - p
        grad += tl.load(other_gradient + row) * residual_prob
    tl.store(output + offset, grad, valid)


def tile_gradient(
    logits: torch.Tensor,
    outside: torch.Tensor | None,
    maximum: torch.Tensor,
    log_mass: torch.Tensor,
    entropy: torch.Tensor,
    other_maximum: torch.Tensor,
    other_log_mass: torch.Tensor,
    mass_gradient: torch.Tensor,
    entropy_gradient: torch.Tensor | None,
    other_gradient: torch.Tensor,
    native_output_dtype: torch.dtype | None,
) -> torch.Tensor:
    rows, columns = logits.shape
    output = torch.empty_like(logits, memory_format=torch.contiguous_format)
    _gradient[(rows,)](
        logits.contiguous(),
        outside if outside is not None else logits,
        maximum,
        log_mass,
        entropy,
        other_maximum,
        other_log_mass,
        mass_gradient,
        entropy_gradient.contiguous() if entropy_gradient is not None else maximum,
        other_gradient,
        output,
        columns,
        outside.stride(0) if outside is not None else 0,
        triton.next_power_of_2(columns),
        entropy_gradient is not None,
        outside is not None,
        {torch.bfloat16: tl.bfloat16, torch.float16: tl.float16}.get(native_output_dtype),
    )
    return output
