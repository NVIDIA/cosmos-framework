# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Bounded-memory policy projection with a recomputed, first-order backward."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable
from torch.distributed.tensor import DTensor

ProjectionBackend = Literal["tiled", "fused"]


@dataclass(frozen=True)
class ProjectionRequest:
    """Predicting positions and selected IDs in objective order.

    IDs of -1 pad a ragged support. If other_start is set, the other bucket
    excludes the non-padding IDs in columns other_start onward. This lets an
    action ID share a projection with a teacher support without joining it.
    """

    positions: torch.Tensor  # [N,2], batch row and causal predicting position
    ids: torch.Tensor  # [N,K]
    temperature: float = 1.0
    entropy: bool = False
    other_start: int | None = None
    native_temperature: bool = True
    native_output: bool = False
    diagnostic: bool = False
    unit_temperature_diagnostic: bool = False
    token_tile: int = 1024
    vocab_tile: int = 4096
    clipped_grpo: bool = False
    fp32_logits: bool = False


@dataclass(frozen=True)
class ProjectionScores:
    selected: torch.Tensor  # [N,K]
    entropy: torch.Tensor  # [N] or [0]
    other: torch.Tensor  # [N] or [0]
    unit_selected: torch.Tensor  # [N] action-only diagnostic or [0]


def _columns(ids: torch.Tensor, start: int, width: int) -> torch.Tensor:  # [C,K]
    local = ids - start
    return torch.where((local >= 0) & (local < width), local, width)


def _outside(columns: torch.Tensor, width: int, other_start: int) -> torch.Tensor:  # [C,W]
    # The sentinel column absorbs every ID outside this tile, including padding.
    mask = torch.ones((columns.shape[0], width + 1), device=columns.device, dtype=torch.bool)
    return mask.scatter_(1, columns[:, other_start:], False)[:, :width]


def _temper(logits: torch.Tensor, req: ProjectionRequest) -> torch.Tensor:
    if req.native_temperature:
        return (logits / req.temperature).float()
    return logits.float() / req.temperature


def project_logits(inputs: torch.Tensor, weight: torch.Tensor, *, fp32: bool) -> torch.Tensor:
    """Project [N,D] to [N,V] for inference or custom backward. Request FP32 before rounding."""
    if not fp32:
        return inputs @ weight.t()
    with torch.autocast(device_type=inputs.device.type, enabled=False):
        if inputs.is_cuda and inputs.dtype in (torch.float16, torch.bfloat16):
            return torch.mm(inputs, weight.t(), out_dtype=torch.float32)
        # CPU has no mm(out_dtype=...) kernel. Autocast must not round the logits to BF16.
        return torch.mm(inputs.float(), weight.float().t())


def _project(hidden: torch.Tensor, weight: torch.Tensor, req: ProjectionRequest) -> torch.Tensor:
    return project_logits(hidden, weight, fp32=True) if req.fp32_logits else F.linear(hidden, weight)


def _shift(base: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
    # Empty partitions have max=-inf, so pick an origin without evaluating -inf - (-inf).
    return base - torch.where(torch.isfinite(offset), offset, 0.0)


def _tile_statistics(
    logits: torch.Tensor, outside: torch.Tensor | None, entropy: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-tile maxima, mass and centered first moment for online normalization."""
    if logits.is_cuda:
        from cosmos_framework.posttrain.model.tiled_projection_triton import tile_statistics

        return tile_statistics(logits, outside, entropy)
    maximum = logits.amax(dim=-1)
    centered = _shift(logits, maximum[:, None])
    exp = centered.exp()
    moment = (exp * centered.nan_to_num()).sum(dim=-1) if entropy else torch.zeros_like(maximum)
    if outside is None:
        return maximum, exp.sum(dim=-1), moment, torch.full_like(maximum, -math.inf), torch.zeros_like(maximum)
    residual = logits.masked_fill(~outside, -math.inf)
    other_max = residual.amax(dim=-1)
    return maximum, exp.sum(dim=-1), moment, other_max, _shift(residual, other_max[:, None]).exp().sum(dim=-1)


def _merge(
    left_max: torch.Tensor, left_mass: torch.Tensor, right_max: torch.Tensor, right_mass: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    maximum = torch.maximum(left_max, right_max)
    left_scale = _shift(left_max, maximum)
    right_scale = _shift(right_max, maximum)
    return maximum, left_scale.exp() * left_mass, right_scale.exp() * right_mass, right_scale


def _collapse_statistics(
    stats: torch.Tensor, entropy: bool, has_other: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reduce the five compact records across vocabulary program blocks."""
    max_block, mass_block, moment_block, other_max_block, other_mass_block = stats.unbind(-1)
    maximum = max_block.amax(dim=1)
    shift = _shift(max_block, maximum[:, None])
    scale = shift.exp()
    scaled_mass = mass_block * scale
    moment = ((moment_block * scale) + scaled_mass * shift.nan_to_num()).sum(1) if entropy else moment_block[:, 0]
    if has_other:
        other_max = other_max_block.amax(1)
        other_mass = (other_mass_block * _shift(other_max_block, other_max[:, None]).exp()).sum(1)
    else:
        other_max, other_mass = other_max_block[:, 0], other_mass_block[:, 0]
    return maximum, scaled_mass.sum(1), moment, other_max, other_mass


def _forward_tile(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    ids: torch.Tensor,
    selected: torch.Tensor,
    start: int,
    req: ProjectionRequest,
    backend: ProjectionBackend,
    unit_selected: torch.Tensor | None = None,
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, torch.Tensor] | None]:
    if backend == "fused":
        from cosmos_framework.posttrain.model.fused_projection_triton import project_statistics

        stats = project_statistics(
            hidden,
            weight,
            ids,
            selected,
            start,
            req.temperature,
            req.native_temperature,
            req.entropy,
            req.other_start,
            unit_selected=unit_selected,
        )
        unit_stats = None
        if unit_selected is not None:
            maxima, masses = stats[..., 5], stats[..., 6]
            maximum = maxima.amax(1)
            unit_stats = maximum, (masses * _shift(maxima, maximum[:, None]).exp()).sum(1)
        return (selected, *_collapse_statistics(stats[..., :5], req.entropy, req.other_start is not None)), unit_stats
    raw = _project(hidden, weight, req)
    logits = _temper(raw, req)
    width = logits.shape[1]
    columns = _columns(ids, start, width)
    found = logits.gather(1, columns.clamp_max(width - 1))
    selected = torch.where(columns < width, found, selected)
    outside = None if req.other_start is None else _outside(columns, width, req.other_start)
    unit_stats = None
    if unit_selected is not None:
        raw = raw.float()
        action_column = columns[:, 0]
        raw_action = raw.gather(1, action_column.clamp_max(width - 1)[:, None]).squeeze(1)
        unit_selected.copy_(torch.where(action_column < width, raw_action, unit_selected))
        unit_max = raw.amax(1)
        unit_stats = unit_max, _shift(raw, unit_max[:, None]).exp().sum(1)
    return (selected, *_tile_statistics(logits, outside, req.entropy)), unit_stats


def _tile_gradient(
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
    if logits.is_cuda:
        from cosmos_framework.posttrain.model.tiled_projection_triton import tile_gradient

        return tile_gradient(
            logits,
            outside,
            maximum,
            log_mass,
            entropy,
            other_maximum,
            other_log_mass,
            mass_gradient,
            entropy_gradient,
            other_gradient,
            native_output_dtype,
        )
    lp = _shift(logits, maximum[:, None]) - log_mass[:, None]
    p = lp.exp()
    selected_prob = p if native_output_dtype is None else lp.to(native_output_dtype).float().exp()
    grad = -selected_prob * mass_gradient[:, None]
    if entropy_gradient is not None:
        grad -= entropy_gradient[:, None] * p * (lp.nan_to_num() + entropy[:, None])
    if outside is not None:
        # Mask before exponentiation. A support logit can overflow in the
        # complement's coordinate system.
        active = outside & torch.isfinite(other_maximum[:, None])
        other_lp = (_shift(logits, other_maximum[:, None]) - other_log_mass[:, None]).masked_fill(~active, -math.inf)
        residual_prob = other_lp.exp()
        if native_output_dtype is not None:
            residual_prob = residual_prob - p
        grad += other_gradient[:, None] * residual_prob
    return grad


def _backward_tile(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    ids: torch.Tensor,
    d_selected: torch.Tensor,
    maxima: torch.Tensor,
    log_mass: torch.Tensor,
    entropy: torch.Tensor,
    other_maxima: torch.Tensor,
    other_log_mass: torch.Tensor,
    mass_gradient: torch.Tensor,
    d_entropy: torch.Tensor | None,
    d_other: torch.Tensor | None,
    start: int,
    req: ProjectionRequest,
    backend: ProjectionBackend,
) -> torch.Tensor:
    other_start = req.other_start if d_other is not None else None
    if backend == "fused":
        from cosmos_framework.posttrain.model.fused_projection_triton import project_derivative

        return project_derivative(
            hidden,
            weight,
            ids,
            d_selected,
            maxima,
            log_mass,
            entropy,
            other_maxima,
            other_log_mass,
            mass_gradient,
            d_entropy,
            maxima if d_other is None else d_other,
            start,
            req.temperature,
            req.native_temperature,
            other_start,
            native_output=req.native_output,
        )
    logits = _temper(_project(hidden, weight, req), req)
    width = logits.shape[1]
    columns = _columns(ids, start, width)
    outside = None if other_start is None else _outside(columns, width, other_start)
    grad = _tile_gradient(
        logits,
        outside,
        maxima,
        log_mass,
        entropy,
        other_maxima,
        other_log_mass,
        mass_gradient,
        d_entropy,
        maxima if d_other is None else d_other,
        hidden.dtype if req.native_output and hidden.dtype != torch.float32 else None,
    )
    additions = F.pad(grad, (0, 1)).scatter_add_(1, columns, d_selected)[:, :width]
    if req.native_temperature and not req.fp32_logits:
        additions = additions.to(hidden.dtype)
    return (additions / req.temperature).to(hidden.dtype).float()


class _TiledProjection(torch.autograd.Function):
    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(
        ctx: Any, hidden: torch.Tensor, weight: torch.Tensor, req: ProjectionRequest, backend: ProjectionBackend
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        rows, vocabulary = hidden.shape[0], weight.shape[0]
        selected = hidden.new_empty(req.ids.shape, dtype=torch.float32)
        maxima = hidden.new_full((rows,), -math.inf, dtype=torch.float32)
        log_mass = torch.empty_like(maxima)
        other_maxima = torch.full_like(maxima, -math.inf)
        other_log_mass = torch.empty_like(maxima)
        entropy = torch.empty_like(maxima) if req.entropy else maxima[:0]
        other = torch.empty_like(maxima) if req.other_start is not None else maxima[:0]
        unit = torch.empty_like(maxima) if req.unit_temperature_diagnostic else maxima[:0]
        for token_start in range(0, rows, req.token_tile):
            tokens = slice(token_start, token_start + req.token_tile)
            ids = req.ids[tokens]
            selected_raw = torch.full_like(selected[tokens], -math.inf)
            maximum = maxima[tokens]
            other_max = other_maxima[tokens]
            mass = torch.zeros_like(maximum)
            moment = torch.zeros_like(maximum)
            other_mass = torch.zeros_like(maximum)
            unit_raw = torch.full_like(maximum, -math.inf) if req.unit_temperature_diagnostic else None
            unit_maximum, unit_mass = maximum, mass
            for start in range(0, vocabulary, req.vocab_tile):
                tile, unit_stats = _forward_tile(
                    hidden[tokens],
                    weight[start : start + req.vocab_tile],
                    ids,
                    selected_raw,
                    start,
                    req,
                    backend,
                    unit_raw,
                )
                selected_raw, tile_max, tile_mass, tile_moment, tile_other_max, tile_other_mass = tile
                if unit_stats is not None:
                    unit_maximum, before_unit, added_unit, _ = _merge(unit_maximum, unit_mass, *unit_stats)
                    unit_mass = before_unit + added_unit
                new_max, old_mass, new_mass, tile_shift = _merge(maximum, mass, tile_max, tile_mass)
                if req.entropy:
                    old_shift = _shift(maximum, new_max)
                    moment = (
                        moment * old_shift.exp()
                        + old_mass * old_shift.nan_to_num()
                        + tile_moment * tile_shift.exp()
                        + new_mass * tile_shift.nan_to_num()
                    )
                maximum, mass = new_max, old_mass + new_mass
                if req.other_start is not None:
                    other_max, old_other, new_other, _ = _merge(other_max, other_mass, tile_other_max, tile_other_mass)
                    other_mass = old_other + new_other
            maxima[tokens] = maximum
            log_mass[tokens] = mass.log()
            selected[tokens] = _shift(selected_raw, maximum[:, None]) - log_mass[tokens, None]
            if unit_raw is not None:
                unit[tokens] = _shift(unit_raw, unit_maximum) - unit_mass.log()
            if req.entropy:
                entropy[tokens] = log_mass[tokens] - moment / mass
            if req.other_start is not None:
                other_maxima[tokens] = other_max
                other_log_mass[tokens] = other_mass.log()
                other[tokens] = _shift(other_max, maximum) + other_log_mass[tokens] - log_mass[tokens]
        ctx.req = req
        ctx.backend = backend
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(hidden, weight, maxima, log_mass, entropy, other_maxima, other_log_mass)
        ctx.mark_non_differentiable(unit)
        return selected, entropy, other, unit

    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    @once_differentiable
    def backward(
        ctx: Any,
        grad_selected: torch.Tensor | None,
        grad_entropy: torch.Tensor | None,
        grad_other: torch.Tensor | None,
        _grad_unit: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None]:
        hidden, weight, maxima, log_mass, entropy, other_maxima, other_log_mass = ctx.saved_tensors
        req: ProjectionRequest = ctx.req
        rows, vocabulary = hidden.shape[0], weight.shape[0]
        dh = torch.zeros_like(hidden, dtype=torch.float32) if ctx.needs_input_grad[0] else None
        dw = torch.empty_like(weight) if ctx.needs_input_grad[1] else None
        d_selected = torch.zeros_like(req.ids, dtype=torch.float32) if grad_selected is None else grad_selected
        d_selected = d_selected.masked_fill(req.ids == -1, 0.0)
        d_other = torch.zeros_like(maxima) if grad_other is None else grad_other
        d_other = d_other.masked_fill(~torch.isfinite(other_maxima), 0.0)
        # Native-dtype log-softmax backward uses the rounded saved output.
        # The entropy and complement still use FP32 normalization.
        mass_gradient = d_selected.sum(dim=-1)
        if not req.native_output or hidden.dtype == torch.float32:
            mass_gradient = mass_gradient + d_other
        for start in range(0, vocabulary, req.vocab_tile):
            vocab = slice(start, start + req.vocab_tile)
            weight_tile = weight[vocab]
            dw_tile = torch.zeros_like(weight_tile, dtype=torch.float32) if dw is not None else None
            weight_work = weight_tile.float() if dh is not None else None
            for token_start in range(0, rows, req.token_tile):
                tokens = slice(token_start, token_start + req.token_tile)
                additions = _backward_tile(
                    hidden[tokens],
                    weight_tile,
                    req.ids[tokens],
                    d_selected[tokens],
                    maxima[tokens],
                    log_mass[tokens],
                    entropy[tokens],
                    other_maxima[tokens],
                    other_log_mass[tokens],
                    mass_gradient[tokens],
                    grad_entropy[tokens] if grad_entropy is not None and req.entropy else None,
                    d_other[tokens] if grad_other is not None else None,
                    start,
                    req,
                    ctx.backend,
                )
                if dh is not None and weight_work is not None:
                    dh[tokens].addmm_(additions, weight_work)
                if dw_tile is not None:
                    dw_tile.addmm_(additions.t(), hidden[tokens].float())
            if dw is not None and dw_tile is not None:
                dw[vocab] = dw_tile
        return None if dh is None else dh.to(hidden.dtype), dw, None, None


def tiled_projection(
    hidden: torch.Tensor, weight: torch.Tensor, req: ProjectionRequest, *, backend: ProjectionBackend = "tiled"
) -> ProjectionScores:
    """Project selected hidden states and return only compact differentiable statistics."""
    if isinstance(hidden, DTensor) or isinstance(weight, DTensor):
        raise NotImplementedError("tiled policy projection requires locally complete hidden states and lm_head")
    if hidden.ndim != 2 or weight.ndim != 2 or hidden.shape[1] != weight.shape[1] or weight.shape[0] == 0:
        raise ValueError("tiled policy projection needs [N,H] hidden states and [V,H] head weights")
    if req.ids.ndim != 2 or req.ids.shape[0] != hidden.shape[0] or req.ids.dtype != torch.long:
        raise ValueError("tiled policy projection needs long token IDs shaped [N,K]")
    if req.unit_temperature_diagnostic and not req.ids.shape[1]:
        raise ValueError("unit-temperature policy diagnostics require a selected action column")
    if req.other_start is not None and not 0 <= req.other_start <= req.ids.shape[1]:
        raise ValueError("other_start must be a column boundary in the selected IDs")
    if not math.isfinite(req.temperature) or req.temperature <= 0 or min(req.token_tile, req.vocab_tile) < 1:
        raise ValueError("temperature must be finite and positive and both tile sizes must be positive")
    if hidden.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise NotImplementedError(f"tiled policy projection does not support {hidden.dtype}")
    if backend not in ("tiled", "fused"):
        raise ValueError(f"unknown policy projection backend: {backend}")
    if backend == "fused" and req.fp32_logits:
        raise ValueError("FP32 output logits require the tiled backend")
    if backend == "fused" and (
        not hidden.is_cuda or torch.cuda.get_device_capability(hidden.device) not in ((10, 0), (10, 3))
    ):
        raise NotImplementedError("fused policy projection requires CUDA SM100 or SM103; use the tiled backend")
    dtype = (
        torch.get_autocast_dtype(hidden.device.type) if torch.is_autocast_enabled(hidden.device.type) else hidden.dtype
    )
    if (
        hidden.is_cuda
        and dtype == torch.float32
        and os.environ.get("NVIDIA_TF32_OVERRIDE") != "0"
        and (
            os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") == "1"
            or torch.get_float32_matmul_precision() != "highest"
        )
    ):
        raise NotImplementedError(
            "FP32 policy projection requires IEEE CUDA matmul. Set NVIDIA_TF32_OVERRIDE=0 before launching "
            "the FP32 policy, or use BF16 projection or the default dense backend."
        )
    # Cast each GEMM operand once and let the cast's autograd edge return the
    # gradient in the original dtype, including when embedding and head are tied.
    with torch.autocast(device_type=hidden.device.type, enabled=False):
        outputs = _TiledProjection.apply(hidden.to(dtype), weight.to(dtype), req, backend)
    selected, entropy, other, unit = outputs
    return ProjectionScores(selected.to(dtype) if req.native_output else selected, entropy, other, unit)
