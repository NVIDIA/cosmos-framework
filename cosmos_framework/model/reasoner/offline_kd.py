# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Offline KD loss for pack-plan pretraining: Megatron-LM's offline KD (the scaling ladder's ``kd/loss.py``).

Per supervised position: ``obj = has ? (1 - alpha) CE + alpha T^2 KL : CE``, KL(teacher top-k + tail || student) with
the scaling ladder's tail treatments (``bucket``, ``sampled``, ``data_draw``, ``drop``, optional exact y; ``_kd_terms``).
KL reads the student only through its log-probs ``s = z / T - lse`` at y, the teacher's ids and the draws, so the
chunked CE kernel does the vocabulary-wide work as for CE: its loss gives ``lse = CE + z_y`` and its in-place derivative
``D = softmax(z) - onehot(y)``. With ``G = dL/ds`` (autograd on the gathered values), ``dL/dz = c softmax(z)`` off the
gathered ids, ``c = ce_scale - sum(G)``: ``c`` folds into the CE path's per-row coefficient. Each gathered id gets its
whole ``dL/dz`` (a repeated id's ``G`` summed) from the saved FP32 log-probs, rounded once into the tile. Only T != 1
needs a tempered pass over the tile; the bucket tail's forward replaces the CE kernel by one row-max pass
(``offline_kd_kernels``). ``alpha == 0`` is the CE path bit for bit. Report and stops follow Megatron's
``make_loss_func``, ``kd_packplan.check_teacher_batch`` and ``kd_recipe``.
"""

from __future__ import annotations

import bisect
import inspect
import json
from dataclasses import dataclass
from types import MethodType
from typing import Any, NamedTuple

import torch
import torch.distributed as dist
from torch import nn
from torch.autograd.function import once_differentiable
from torch.distributed.tensor import DTensor

from cosmos_framework.contracts.loss_statistics import LossStatistics
from cosmos_framework.contracts.offline_kd import (
    DROPPED_NEXT,
    TEACHER_FLOAT_KEYS,
    TEACHER_FORWARD_KEYS,
    OfflineKDConfig,
)
from cosmos_framework.contracts.training import IGNORE_INDEX
from cosmos_framework.model.reasoner.fused_ce import FusedWeightedCEModelSpec, FusedWeightedCEOutput
from cosmos_framework.model.reasoner.qwen35_caption.chunked_weighted_ce import _logits_ce
from cosmos_framework.model.reasoner.qwen35_caption.losses import production_pack_mean

TAIL_FLOOR = 1e-6  # Scaling-ladder floor on the student's tail mass, before a log.
MASS_EPS = 1e-30  # Scaling-ladder floor on the teacher's masses, before a log.
FOLD_MIN = 2.0**-4  # Smallest |row_scale| folded into the CE coefficient (tile entries are value / row_scale).


class DataDrawCalibration:
    """Scaling ladder ``DataDrawCalibration``: ``c`` per ``p_tail`` bin (``len(c) == len(edges) + 1``)."""

    def __init__(self, edges: list[float], c: list[float]) -> None:
        if len(c) != len(edges) + 1:
            raise ValueError(f"calibration needs len(c) == len(edges) + 1, got {len(c)} / {len(edges)}")
        self.edges, self.c = [float(x) for x in edges], [float(x) for x in c]
        self._tensors: dict[tuple[torch.dtype, torch.device], tuple[torch.Tensor, torch.Tensor]] = {}

    @classmethod
    def from_json(cls, path: str) -> DataDrawCalibration:
        with open(path) as f:
            table = json.load(f)
        return cls(table["edges"], table["c"])

    def lookup(self, p_tail: torch.Tensor) -> torch.Tensor:
        key = (p_tail.dtype, p_tail.device)
        if key not in self._tensors:  # Built once per dtype and device, not per call.
            self._tensors[key] = tuple(
                torch.tensor(x, dtype=p_tail.dtype, device=p_tail.device) for x in (self.edges, self.c)
            )
        edges, c = self._tensors[key]
        return c[torch.bucketize(p_tail, edges)]


@dataclass(frozen=True)
class OfflineKDStatistics(LossStatistics):
    """CE statistics plus the local KD report sums (``METRIC_SUMS`` order; float64)."""

    metric_sums: torch.Tensor | None = None


class TeacherRows(NamedTuple):
    topk_ids: torch.Tensor  # int64 [N,k], -1 = no row
    topk_logp: torch.Tensor  # float32 [N,k]
    tail_logp: torch.Tensor  # float32 [N]
    sample_ids: torch.Tensor  # int64 [N, tail_samples], -1 = no draw
    sample_logp: torch.Tensor  # float32 [N, tail_samples]
    next_logp: torch.Tensor  # float32 [N], log p_y
    has: torch.Tensor  # bool [N]


def _kd_terms(
    s: torch.Tensor,
    rows: TeacherRows,
    targets: torch.Tensor,
    config: OfflineKDConfig,
    calibration: DataDrawCalibration | None,
    log_q_tail: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    """``(kl, p_tail, y_outside, tail_term)`` from the student's log-probs ``s`` [N, 1 + k + m] at y, the teacher's
    top-k ids and the draws (the scaling ladder's ``topk_forward_kl`` / ``forward_kl_tail``, term for term).
    ``log_q_tail`` [N]: the log of the student's mass outside the top k (and outside y if ``exact_y`` and y is not in the
    top k) summed directly (bucket), used for ``q_r`` in place of ``1 - (top-k mass)`` (``- q_y`` too for ``exact_y``).
    ``q_r`` then depends on ``log_q_tail`` only, not on ``s``: the backward differentiates the tail through it and adds
    its exact ``dL/dz`` (``_ChunkedOfflineKD.backward``)."""
    k = rows.topk_ids.shape[1]
    s_y, s_k, s_m = s[:, 0], s[:, 1 : 1 + k], s[:, 1 + k :]
    ids, lp, zero = rows.topk_ids, rows.topk_logp, s.new_zeros(())
    ninf = torch.full_like(s_k, float("-inf"))
    mapped = ids >= 0
    p_tail = rows.tail_logp.exp() + torch.where(mapped, zero, lp.exp()).sum(-1)  # unmapped mass joins the tail
    s_top = torch.logsumexp(torch.where(mapped, s_k, ninf), dim=-1).clamp(max=0.0)
    y_outside = (~((ids == targets[:, None]) & mapped).any(-1)).to(s.dtype)
    lp = torch.where(mapped, lp, ninf)
    p_k = lp.exp()
    top = torch.where(p_k > 0, p_k * (lp - s_k), zero).sum(-1)
    q_tail = (-torch.expm1(s_top)).clamp(min=TAIL_FLOOR)
    if config.tail == "drop":
        p_top = p_k.sum(-1, keepdim=True).clamp(min=MASS_EPS)
        kl = torch.where(p_k > 0, p_k / p_top * (lp - torch.log(p_top) - s_k), zero).sum(-1)
        return kl, p_tail, y_outside, torch.zeros_like(kl)
    y_term, p_r, q_r = zero, p_tail, q_tail
    if config.exact_y:
        lp_y = torch.where(y_outside > 0, rows.next_logp, torch.full_like(s_y, float("-inf")))
        y_term = torch.where(lp_y.exp() > 0, lp_y.exp() * (lp_y - s_y), zero)
        p_r = (p_tail - lp_y.exp()).clamp(min=0.0)
        q_r = (q_tail - torch.where(y_outside > 0, s_y.exp(), zero)).clamp(min=TAIL_FLOOR)
    if log_q_tail is not None:  # summed directly: 1 - (top-k mass) is good only to ~1e-7 absolute, near the floor
        q_r = log_q_tail.exp().clamp(min=TAIL_FLOOR)
    if config.tail == "bucket":
        tail_term = torch.where(p_r > 0, p_r * (torch.log(p_r.clamp(min=MASS_EPS)) - torch.log(q_r)), zero)
        if not config.exact_y:  # topk_forward_kl: the variant entries are 0
            return top + tail_term, p_tail, torch.zeros_like(top), torch.zeros_like(top)
    elif config.tail == "sampled":
        term = rows.sample_logp - s_m
        if config.exact_y:
            term = torch.where(rows.sample_ids == targets[:, None], zero, term)  # a draw that hit y contributes 0
        slot = rows.sample_ids >= 0
        n = slot.sum(-1).to(s.dtype)
        tail_term = torch.where(n > 0, p_tail * torch.where(slot, term, zero).sum(-1) / n.clamp(min=1.0), zero)
    else:  # data_draw
        c = calibration.lookup(p_tail) if calibration is not None else torch.ones_like(p_tail)
        tail_term = torch.where(y_outside > 0, c * (-s_y), zero)
    return top + y_term + tail_term, p_tail, y_outside, tail_term


def _row_log_normalizers(logits: torch.Tensor, temperature: float) -> tuple[torch.Tensor, ...]:
    """Per row: ``m = max(z)``, ``log(sum(exp(z - m)))`` and ``log(sum(exp((z - m) / T)))``, FP32 (Megatron-LM's
    ``topk_kl_div``). CUDA: one Triton pass, imported here as the CE kernel does (no triton in CPU-only environments)."""
    if logits.is_cuda:
        from cosmos_framework.model.reasoner.offline_kd_kernels import row_log_normalizers

        return row_log_normalizers(logits, temperature)
    m = logits.amax(dim=-1).float()
    x = logits.float() - m[:, None]
    log_d = x.exp().sum(-1).log()
    return m, log_d, log_d if temperature == 1.0 else (x / temperature).exp().sum(-1).log()


def _top_k_mask(topk_ids: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Bucket tail: ``fill`` for ``tile.scatter_reduce_(1, topk_ids.clamp(min=0), fill, "amin")``, which overwrites the
    masked ids in a logits tile (-1, no id: left alone) so that the row pass sums the student's mass outside them.
    The lowest finite value, not -inf: a row whose top k lists the whole vocabulary keeps a finite max (and adds
    exp(lowest - m) = 0). Built once for all rows: per tile, its small ops would add launches to the loop."""
    return torch.where(topk_ids >= 0, torch.finfo(dtype).min, float("inf")).to(dtype)


def _add_top_k(
    m_out: torch.Tensor,
    log_d_out: torch.Tensor,
    log_dt_out: torch.Tensor,
    topk_ids: torch.Tensor,
    z_topk: torch.Tensor,
    temperature: float,
) -> tuple[torch.Tensor, ...]:
    """The whole rows' normalizers from ``_row_log_normalizers`` of the masked tiles and the top-k ids' FP32 logits
    ``z_topk`` [N, k]: ``m = max(z)``, ``log(sum(exp(z - m)))``, ``lse = log(sum(exp((z - m) / T)))`` and ``log_q``, the
    log of the student's mass at T outside the masked ids (the top k; exact_y: and y). Summed directly, that mass is
    good to FP32's relative precision; as ``1 - (top-k mass)`` (``- q_y``) it is good only to ~1e-7 absolute, so a tail
    near the 1e-6 floor could land on the floor's other side."""
    ids, order = topk_ids.sort(-1)
    # A repeated id is added back once, which keeps the normalizers right; _kd_terms' derivative would count it twice,
    # but repeats never reach the loss (the loader's id_repeat rule, pack_plan_teacher.py).
    first = torch.nn.functional.pad(ids[:, 1:] != ids[:, :-1], (1, 0), value=True)
    z_top = torch.where((ids >= 0) & first, z_topk.gather(1, order), float("-inf"))
    m = torch.maximum(m_out, z_top.amax(-1))
    z_top, shift = z_top - m[:, None], m_out - m
    log_d = torch.logaddexp(log_d_out + shift, torch.logsumexp(z_top, -1))
    if temperature == 1.0:
        return m, log_d, log_d, log_d_out + shift - log_d
    log_tail = log_dt_out + shift / temperature
    lse = torch.logaddexp(log_tail, torch.logsumexp(z_top / temperature, -1))
    return m, log_d, lse, log_tail - lse


class _ChunkedOfflineKD(torch.autograd.Function):
    """The chunked CE path (``chunked_weighted_ce._ChunkedConversationCE``) with the KD objective per tile."""

    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(
        ctx: Any,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        lengths: torch.Tensor,
        teacher: TeacherRows,
        config: OfflineKDConfig,
        calibration: DataDrawCalibration | None,
        chunk_size: int,
    ) -> tuple[torch.Tensor, ...]:
        compute_weight = weight.to(hidden.dtype)
        indices = (targets != IGNORE_INDEX).nonzero(as_tuple=True)[0]
        owners = torch.repeat_interleave(
            torch.arange(lengths.numel(), device=hidden.device), lengths, output_size=targets.numel()
        ).index_select(0, indices)
        valid_targets = targets.index_select(0, indices)
        counts = torch.bincount(owners, minlength=lengths.numel())
        rows = TeacherRows(*(field.index_select(0, indices) for field in teacher))
        rows = rows._replace(
            sample_ids=rows.sample_ids[:, : config.tail_samples], sample_logp=rows.sample_logp[:, : config.tail_samples]
        )
        token_ce = torch.empty(indices.numel(), dtype=torch.float32, device=hidden.device)
        lse = torch.empty_like(token_ce)  # logsumexp(z / T), T != 1; logsumexp((z - m) / T) for bucket
        # Bucket: z is taken relative to its row max m and s = (z - m) / T - log(sum(exp((z - m) / T))), as Megatron-LM's
        # topk_kl_div (an lse rounded at |max logit| puts a concentrated row's tail off by up to ~2x); the same pass sums
        # the tail q_tail outside the top k directly (on the tile with the top k masked, _add_top_k after the loop) and
        # gives CE; exact_y also masks y outside the top k, so the pass sums q_r. Other tails and alpha 0 keep the CE
        # kernel's values bit for bit.
        shifted = config.tail == "bucket" and bool(config.alpha)
        gather_ids = torch.cat((valid_targets[:, None], rows.topk_ids, rows.sample_ids), dim=1).clamp(min=0)
        k, masked_ids = rows.topk_ids.shape[1], rows.topk_ids  # columns first : 1 + k of gather_ids
        if shifted and config.exact_y:
            y_in = (rows.topk_ids == valid_targets[:, None]).any(-1)
            masked_ids = torch.cat((torch.where(y_in, -1, valid_targets)[:, None], rows.topk_ids), dim=1)
        first = 1 + k - masked_ids.shape[1]
        z_gathered = torch.empty(gather_ids.shape, dtype=torch.float32, device=hidden.device)
        row_max, log_d = torch.empty_like(token_ce), torch.empty_like(token_ce)  # bucket: outside the top k
        mask = None
        for start in range(0, indices.numel(), chunk_size):
            stop = min(start + chunk_size, indices.numel())
            logits = (hidden.index_select(0, indices[start:stop]) @ compute_weight.t()).contiguous()
            z_gathered[start:stop] = logits.gather(1, gather_ids[start:stop]).float()
            if shifted:
                if mask is None:  # in the tiles' dtype
                    mask = _top_k_mask(masked_ids, logits.dtype)
                logits.scatter_reduce_(1, gather_ids[start:stop, first : 1 + k], mask[start:stop], "amin")
                row_max[start:stop], log_d[start:stop], lse[start:stop] = _row_log_normalizers(
                    logits, config.temperature
                )
            else:
                token_ce[start:stop] = _logits_ce(logits, valid_targets[start:stop], gradients=False)
                if config.temperature != 1.0:
                    lse[start:stop] = torch.logsumexp(logits.float() / config.temperature, dim=-1)
        log_q = None
        if shifted:  # all rows at once: per tile, these small ops would add a launch each
            row_max, log_d, lse, log_q = _add_top_k(
                row_max, log_d, lse, masked_ids, z_gathered[:, first : 1 + k], config.temperature
            )
            z_gathered -= row_max[:, None]
            token_ce = log_d - z_gathered[:, 0]
        elif config.temperature == 1.0:
            lse = token_ce + z_gathered[:, 0]  # The CE kernel's CE = lse - z_y.
        s = z_gathered / config.temperature - lse[:, None]
        kl, p_tail, y_outside, tail_term = _kd_terms(s, rows, valid_targets, config, calibration, log_q)
        alpha, t2, has = config.alpha, config.temperature**2, rows.has
        kl = torch.where(has, kl, 0.0)
        token_objective = torch.where(has, (1.0 - alpha) * token_ce + alpha * t2 * kl, token_ce) if alpha else token_ce
        sums = torch.stack([torch.where(has, x, 0.0).sum() for x in (t2 * kl, p_tail, y_outside, tail_term)])
        bucket_ce = token_ce if shifted else None  # bucket: CE from the row normalizers, for q_y in the backward
        ctx.save_for_backward(
            hidden, compute_weight, indices, valid_targets, owners, gather_ids, s, log_q, bucket_ce, *rows
        )
        ctx.chunk_size, ctx.config, ctx.calibration, ctx.weight_dtype = chunk_size, config, calibration, weight.dtype
        objective_sums = torch.segment_reduce(token_objective, "sum", lengths=counts)
        ce_sums = torch.segment_reduce(token_ce, "sum", lengths=counts)
        ctx.mark_non_differentiable(ce_sums, sums, counts)
        return objective_sums, ce_sums, sums, counts

    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    @once_differentiable
    def backward(ctx: Any, grad_losses: torch.Tensor, *unused: torch.Tensor | None) -> tuple[torch.Tensor | None, ...]:
        hidden, weight, indices, targets, owners, gather_ids, s, log_q, bucket_ce, *fields = ctx.saved_tensors
        config, rows = ctx.config, TeacherRows(*fields)
        grad_hidden = torch.zeros_like(hidden) if ctx.needs_input_grad[0] else None
        grad_weight = torch.zeros_like(weight, dtype=torch.float32) if ctx.needs_input_grad[1] else None
        if config.alpha:  # G = dL/ds for the CE weight 1, at all positions at once
            s = s.detach().requires_grad_(True)
            log_q = None if log_q is None else log_q.detach().requires_grad_(True)
            inputs = (s,) if log_q is None else (s, log_q)
            kd_scale = torch.where(rows.has, config.alpha * config.temperature**2, 0.0)
            with torch.enable_grad():
                kl = _kd_terms(s, rows, targets, config, ctx.calibration, log_q)[0]
                grads = torch.autograd.grad((kd_scale * torch.where(rows.has, kl, 0.0)).sum(), inputs)
            grad = torch.where(rows.has[:, None], grads[0], 0.0) / config.temperature  # NaN only in masked rows
            ce_scale = torch.where(rows.has, 1.0 - config.alpha, 1.0)
            total = grad.sum(-1)
            if log_q is not None:
                # Bucket: the tail term -a log q_r (a = kd_scale p_r, 0 at the floor) reads the student through the
                # summed q_r = sum of r outside the masked ids M (top k; exact_y: and y). Its exact dL/dz is
                # a r_j / T at j in M and -a (1 / q_r - 1) r_i / T elsewhere: tail_a = a / T, and the tail's share of
                # total is tail_a (1 / q_r - 1) = tail_a expm1(-log q_r) from the summed q_r. Written as the
                # derivative of 1 - sum(r over M), it was (tail_a / q_r) r_j - (tail_a / q_r) r_j + tail_a r_j at j:
                # terms ~1e5 cancelled in FP32, so a masked id takes tail_a r_j directly.
                tail_a = torch.where(rows.has, -grads[1], 0.0) / config.temperature  # d/d log q_r = -a
                total_m = total  # the coefficient of -r at a masked id: without the tail's share
                total = total + torch.where(tail_a != 0, tail_a * torch.expm1(-log_q), 0.0)
                # Columns 1 : 1 + k (ids >= 0) and, exact_y, column 0 (y: in M when outside the top k, else a top-k id)
                # are M's ids; a column of the same id (a draw, a -1 slot clamped to 0) is in M too.
                y_source = torch.full_like(targets[:, None], config.exact_y, dtype=torch.bool)
                source = torch.cat(
                    (y_source, rows.topk_ids >= 0, torch.zeros_like(rows.sample_ids, dtype=torch.bool)), 1
                )
            # dL/dz = ce_scale (q - onehot(y)) - total r + G at the ids (r = softmax(z / T), q at T 1). Each gathered
            # entry is computed whole in FP32 (a repeated id's G summed) and rounded once: separately rounded parts
            # lose a small difference of large terms.
            # T 1 folds row_scale into the CE coefficient (gathered entries carry value / fold). A row whose row_scale
            # is too small to divide by is scaled in place and folds 1. With G <= 0 (sampled, drop) row_scale >= 1 -
            # alpha, so only bucket (data_draw, alpha near 1: conservatively) can have one; only they pay the host read.
            fold, small_rows = None, []
            if config.temperature == 1.0:
                row_scale = ce_scale - total
                small = row_scale.abs() < FOLD_MIN
                fold = torch.where(small, 1.0, row_scale)
                if config.tail in ("bucket", "data_draw") or 1.0 - config.alpha < FOLD_MIN:
                    small_index = small.nonzero()[:, 0]
                    small_rows = small_index.tolist()
        for start in range(0, indices.numel(), ctx.chunk_size):
            stop = min(start + ctx.chunk_size, indices.numel())
            positions = indices[start:stop]
            inputs = hidden.index_select(0, positions)
            logits = (inputs @ weight.t()).contiguous()
            tempered = dense = None
            if config.alpha and config.temperature != 1.0:  # d s / d z needs softmax(z / T)
                if bucket_ce is None:
                    tempered = torch.softmax(logits.float() / config.temperature, dim=-1)
                    dense = torch.softmax(logits.float(), dim=-1)  # FP32 q: the kernel's rounded D would cancel
                else:  # bucket: the forward's row normalizers, not a row sum that loses small entries next to a peak
                    z_y = logits.gather(1, targets[start:stop, None]).float()
                    log_t = z_y / config.temperature - s[start:stop, :1].detach()  # logsumexp(z / T)
                    z = logits.float()  # FP32 logits: the same tensor, so nothing below writes into it
                    tempered = (z / config.temperature).sub_(log_t).exp_()
                    dense = (z - (z_y + bucket_ce[start:stop, None])).exp_()  # z_y + CE = logsumexp(z)
                    del z  # not kept alive through the projections below
                tempered.mul_(total[start:stop, None])
            ce = _logits_ce(logits, targets[start:stop], gradients=True)  # The CE path's own derivative.
            coefficients = grad_losses.index_select(0, owners[start:stop])[:, None]
            if config.alpha:
                ids = gather_ids[start:stop]
                same = (ids[:, :, None] == ids[:, None, :]).to(grad.dtype)  # [rows, n, n]: columns of the same id
                value = (same * grad[start:stop, None, :]).sum(-1)  # each column: the G of its id, summed once
                is_y = same[:, :, 0]
                r = s[start:stop].exp()  # softmax(z / T) at the gathered ids, as G saw it: total r cancels against G
                q = r if dense is None else dense.gather(1, ids)  # softmax(z)
                # q_y = exp(-CE): no rounding of CE + z_y. The bucket tail takes the forward's CE from the row normalizers
                # (FP32: ~6e-8 absolute in q_y - 1), not the CE kernel's CE rounded at |max logit| nor, at T != 1, the
                # dense FP32 softmax, whose row sum loses the many small entries next to a peak.
                q_y = torch.exp(-(ce if bucket_ce is None else bucket_ce[start:stop]))
                q = torch.where(is_y > 0, q_y[:, None], q)
                if log_q is None:
                    value += ce_scale[start:stop, None] * (q - is_y) - total[start:stop, None] * r
                else:  # bucket: a masked id's tail part is tail_a r (see above), not a difference of large terms
                    masked = (same * source[start:stop, None, :]).amax(-1) > 0
                    coefficient = torch.where(masked, total_m[start:stop, None], total[start:stop, None])
                    value += ce_scale[start:stop, None] * (q - is_y) - coefficient * r
                    value += torch.where(masked, tail_a[start:stop, None] * r, 0.0)
                if tempered is None:
                    lo, hi = bisect.bisect_left(small_rows, start), bisect.bisect_left(small_rows, stop)
                    if hi > lo:  # row_scale too small to fold: scale those rows' D in place (rare)
                        picked = small_index[lo:hi] - start
                        part = logits.index_select(0, picked).float().mul_(row_scale[start:stop][picked, None])
                        logits.index_copy_(0, picked, part.to(logits.dtype))
                    logits.scatter_(1, ids, (value / fold[start:stop, None]).to(logits.dtype))
                    coefficients = coefficients * fold[start:stop, None]
                else:
                    logits.copy_(dense.mul_(ce_scale[start:stop, None]).sub_(tempered).scatter_(1, ids, value))
            # From here on, a copy of the CE path's gradient projection (chunked_weighted_ce, unchanged): that file is
            # left as it is, and its loop has no hook for the KD tile above.
            weighted_logits: torch.Tensor | None = None
            if grad_weight is not None:
                weighted_logits = (
                    logits * coefficients if logits.dtype == torch.float32 else logits.float().mul_(coefficients)
                )
            if grad_hidden is not None and logits.dtype in (torch.float16, torch.bfloat16):
                projected = (logits @ weight).to(hidden.dtype)
                projected.mul_(coefficients)
                grad_hidden.index_copy_(0, positions, projected)
            if grad_hidden is not None and logits.dtype not in (torch.float16, torch.bfloat16):
                logits.mul_(coefficients)
                grad_hidden.index_copy_(0, positions, (logits @ weight).to(hidden.dtype))
            if grad_weight is not None:
                assert weighted_logits is not None
                with torch.autocast(device_type=hidden.device.type, enabled=False):
                    grad_weight.addmm_(weighted_logits.t(), inputs.to(logits.dtype).float())
        grad_weight = None if grad_weight is None else grad_weight.to(ctx.weight_dtype)
        return grad_hidden, grad_weight, None, None, None, None, None, None


def check_teacher_batch(
    targets: torch.Tensor,
    has: torch.Tensor,
    next_token: torch.Tensor,
    top_id: torch.Tensor,
    vocab: int,
    min_coverage: float | None,
    *,
    group: dist.ProcessGroup | None = None,
) -> int:
    """Megatron ``kd_packplan.check_teacher_batch`` plus the teacher-vocabulary check, in one host read: stop on a row
    off its label, on coverage below ``min_coverage`` and on a teacher id outside the student's vocabulary; return the
    rows the loader's token check dropped. Under CP each shard is judged on its own rows, as Megatron's ranks, and the
    flags are reduced over ``group`` (the loss-count reduction's: WORLD) so that every rank stops together."""
    on = targets != IGNORE_INDEX
    covered = has & on
    dropped = (next_token == DROPPED_NEXT) & ~has & on
    counts = torch.stack((on.sum(), covered.sum(), dropped.sum()))  # this shard's
    floor = -1.0 if min_coverage is None else min_coverage
    short = ((counts[0] > 0) & (counts[1] + counts[2] < floor * counts[0])).long()
    flags = torch.stack(((covered & (next_token != targets)).sum(), short, top_id.long()))
    if group is not None:
        dist.all_reduce(flags[:1], group=group)
        dist.all_reduce(flags[1:], op=dist.ReduceOp.MAX, group=group)
    wrong, any_short, top, n_on, n_cov, n_dropped, own_short = torch.cat((flags, counts, short[None])).tolist()
    if wrong:
        raise RuntimeError(f"[offline-kd] {wrong} teacher rows are not on their own label")
    if top >= vocab:  # Megatron refuses a teacher vocabulary larger than the student's (vocab_limit) at start.
        raise ValueError(f"[offline-kd] teacher or target id {top} is outside the student vocabulary of {vocab}")
    if any_short:
        where = (
            f"KD coverage {n_cov}/{n_on} = {n_cov / n_on:.6f} (+ {n_dropped} dropped by the token check)"
            if own_short
            else "another rank's KD coverage"
        )
        raise RuntimeError(f"[offline-kd] {where} < {min_coverage}: loss positions without a teacher row")
    return n_dropped


def fused_offline_kd_loss(
    hidden_states: torch.Tensor,
    labels: torch.Tensor,
    lm_head_weight: torch.Tensor,
    teacher: dict[str, torch.Tensor],
    config: OfflineKDConfig,
    *,
    calibration: DataDrawCalibration | None = None,
    cu_seq_lens: torch.Tensor | None = None,
    context_parallel_group: dist.ProcessGroup | None = None,
    chunk_size: int,
    local_microbatch_mean: bool = False,
) -> tuple[torch.Tensor, OfflineKDStatistics]:
    """Evaluate pre-aligned next-token targets [B,T]. Match token CE normalization: use the global token
    count by default, or the complete training pack's supervised-token count for the production recipe."""
    if isinstance(lm_head_weight, DTensor):
        raise ValueError("Offline KD must execute inside the FSDP root with its gathered lm_head weight")
    batch, length = labels.shape
    dtypes = {key: teacher[key].dtype for key in TEACHER_FLOAT_KEYS if key in teacher}
    if set(teacher) != set(TEACHER_FORWARD_KEYS) or any(dtype != torch.float32 for dtype in dtypes.values()):
        raise ValueError(
            f"[offline-kd] teacher rows need {TEACHER_FORWARD_KEYS} with FP32 log-probs: {sorted(teacher)}, {dtypes}"
        )
    draws = teacher["teacher_sample_ids"].shape[-1]
    widths = {
        "teacher_topk_ids": config.top_k,
        "teacher_topk_logp": config.top_k,
        "teacher_sample_ids": draws,
        "teacher_sample_logp": draws,
    }
    for key, value in teacher.items():
        expected = (batch, length, widths[key]) if key in widths else (batch, length)
        if tuple(value.shape) != expected:
            raise ValueError(f"[offline-kd] {key} has shape {tuple(value.shape)}, expected {expected}")
    if config.tail == "sampled" and draws < config.tail_samples:
        raise ValueError(f"[offline-kd] the teacher rows carry {draws} draws, tail_samples needs {config.tail_samples}")
    # The backward tile holds softmax(z) in the logits dtype before the row scale (|row_scale| >> 1 in the bucket tail):
    # FP16 flushes entries below 2^-25 to 0 that the scaled gradient would keep. Checked before the first collective, so
    # a shard without targets stops with its peers. The KD recipes train in BF16.
    device = hidden_states.device.type
    logits_dtype = torch.get_autocast_dtype(device) if torch.is_autocast_enabled(device) else hidden_states.dtype
    if logits_dtype == torch.float16:
        raise ValueError("[offline-kd] FP16 logits are not supported: train in BF16 or FP32")
    targets = labels.reshape(-1)
    # The loss also gathers the target: a pack cut mid-document can carry an out-of-range id only in its last label.
    top_id = torch.cat(
        (teacher["teacher_topk_ids"].reshape(-1), teacher["teacher_sample_ids"].reshape(-1), targets)
    ).max()
    has = teacher["teacher_has"].reshape(-1).to(torch.bool)
    n_dropped = check_teacher_batch(
        targets,
        has,
        teacher["teacher_next_token"].reshape(-1),
        top_id,
        lm_head_weight.shape[0],
        config.min_coverage,
        group=dist.group.WORLD if dist.is_available() and dist.is_initialized() else None,  # the loss-count group below
    )
    rows = TeacherRows(
        teacher["teacher_topk_ids"].reshape(batch * length, -1).to(torch.int64),
        teacher["teacher_topk_logp"].reshape(batch * length, -1),
        teacher["teacher_tail_logp"].reshape(-1),
        teacher["teacher_sample_ids"].reshape(batch * length, -1).to(torch.int64),
        teacher["teacher_sample_logp"].reshape(batch * length, -1),
        teacher["teacher_next_logp"].reshape(-1),
        has,
    )
    if cu_seq_lens is None:
        lengths = torch.full((batch,), length, dtype=torch.long, device=hidden_states.device)
    else:  # Global boundaries; under CP, clipped to this shard's targets (empty segments allowed), as the CE path.
        offset = 0 if context_parallel_group is None else dist.get_rank(context_parallel_group) * length
        full = length if context_parallel_group is None else length * dist.get_world_size(context_parallel_group)
        boundaries = cu_seq_lens.to(torch.long)
        edges = boundaries.tolist() if boundaries.ndim == 1 else []
        bad = len(edges) < 2 or edges[0] != 0 or edges[-1] != full or any(a >= b for a, b in zip(edges[:-1], edges[1:]))
        if batch != 1 or bad:
            raise ValueError(
                "Packed offline KD requires one row whose increasing boundaries cover the complete sequence"
            )
        lengths = (boundaries - offset).clamp(0, length).diff().to(hidden_states.device)
    objective_sums, ce_sums, sums, counts = _ChunkedOfflineKD.apply(
        hidden_states.reshape(batch * length, -1),
        lm_head_weight,
        targets,
        lengths,
        rows,
        config,
        calibration,
        chunk_size,
    )
    numerator = objective_sums.sum()
    denominator = counts.sum()  # int64: one update can hold more valid tokens than FP32 counts exactly.
    global_denominator = denominator.detach().clone()
    world_size = 1
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(global_denominator, op=dist.ReduceOp.SUM)
        world_size = dist.get_world_size()
    # Megatron averages whole-pack means across data ranks and accumulation steps.
    loss = (
        production_pack_mean(numerator, denominator, context_parallel_group)
        if local_microbatch_mean
        else numerator / global_denominator.clamp(min=1) * world_size
    )  # []
    kl, tail_mass, y_outside, tail_term = sums.detach().double().unbind()
    covered = (has & (targets != IGNORE_INDEX)).sum().double()
    metric_sums = torch.stack(
        (
            ce_sums.detach().double().sum(),
            objective_sums.detach().double().sum(),
            kl,
            covered,
            tail_mass,
            torch.tensor(float(n_dropped), dtype=torch.float64, device=covered.device),
            y_outside,
            tail_term,
            denominator.double(),
        )
    )
    return loss, OfflineKDStatistics(
        objective_numerator=numerator.detach(),
        objective_denominator=denominator.detach(),
        global_objective_denominator=global_denominator.detach(),
        token_ce_sum=ce_sums.sum().detach(),
        valid_token_count=denominator.detach(),
        per_sample_objective_numerator=objective_sums.detach(),
        per_sample_objective_denominator=counts.detach(),
        per_sample_token_ce_sum=ce_sums.detach(),
        per_sample_valid_token_count=counts.detach().to(torch.long),
        metric_sums=metric_sums,
    )


def configure_offline_kd(
    model: nn.Module,
    spec: FusedWeightedCEModelSpec,
    config: OfflineKDConfig,
    *,
    chunk_size: int,
    backend: str,
    exponent: float,
    local_microbatch_mean: bool = False,
) -> None:
    """Score batches carrying teacher rows with the KD objective, after ``configure_fused_weighted_ce``.

    A training batch without rows stops the run (Megatron ``PackPlanSide.provider``); a validation batch scores CE. The teacher keys are published in the forward signature so ``HFModel`` forwards them.
    """
    if not getattr(model, "_cosmos_fused_weighted_ce", False) or backend != "chunked" or exponent != 0:
        raise ValueError("Offline KD requires the chunked fused weighted CE with weighted_ce_exponent=0")
    config.check()  # Logged by OfflineKDMetrics when the config is validated.
    calibration = DataDrawCalibration.from_json(config.data_draw_calibration) if config.data_draw_calibration else None
    ce_forward = model.forward

    def forward(self: nn.Module, *args: Any, **kwargs: Any) -> FusedWeightedCEOutput:
        teacher = {key: kwargs.pop(key) for key in TEACHER_FORWARD_KEYS if key in kwargs}
        # The mode picks the objective, not grad recording: a reentrant checkpoint runs a training forward without grad.
        # Megatron tests grad recording, but its recompute never covers the loss; i4's AC wraps blocks only, too.
        if not self.training:  # Validation scores CE, as Megatron's.
            return ce_forward(*args, **kwargs)
        if not teacher:
            raise RuntimeError("[offline-kd] a training microbatch without teacher rows")
        for key in TEACHER_FLOAT_KEYS:  # The loader's int32 bit views of the FP32 log-probs (_pack_teacher_batch).
            if key in teacher and teacher[key].dtype == torch.int32:
                teacher[key] = teacher[key].view(torch.float32)
        labels = kwargs.pop("labels", None)
        aligned = kwargs.pop("labels_are_next_token_targets", False)
        if labels is None or not aligned:
            raise ValueError("Offline KD requires pre-aligned next-token targets")
        group = getattr(self, "_cosmos_cp_group", None)
        if group is not None:  # The CP shard of the teacher rows, as shard_text_batch slices the labels.
            local, size = labels.shape[1], dist.get_world_size(group)
            if any(value.shape[1] != local * size for value in teacher.values()):
                raise ValueError(f"[offline-kd] teacher rows must cover the {local * size} positions of the CP row")
            start = dist.get_rank(group) * local
            teacher = {key: value[:, start : start + local] for key, value in teacher.items()}
        kwargs.pop("logits_to_keep", None)
        kwargs["use_cache"] = False
        kwargs["return_dict"] = True
        hidden = spec.forward_hidden(*args, **kwargs)
        loss, stats = fused_offline_kd_loss(
            hidden,
            labels,
            spec.head_weight(),
            teacher,
            config,
            calibration=calibration,
            local_microbatch_mean=local_microbatch_mean,
            cu_seq_lens=kwargs.get("cu_seq_lens_q"),
            context_parallel_group=group,
            chunk_size=chunk_size,
        )
        return FusedWeightedCEOutput(loss, stats)

    params = [inspect.Parameter("self", inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    params += list(inspect.signature(ce_forward).parameters.values())
    params += [inspect.Parameter(key, inspect.Parameter.KEYWORD_ONLY, default=None) for key in TEACHER_FORWARD_KEYS]
    forward.__signature__ = inspect.Signature(sorted(params, key=lambda p: p.kind))  # type: ignore[attr-defined]
    model.forward = MethodType(forward, model)
