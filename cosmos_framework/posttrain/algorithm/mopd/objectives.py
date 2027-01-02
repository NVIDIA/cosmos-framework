# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""MOPD's two distillation objectives (arXiv 2606.30406 §3.2) over the shared same-token skeleton.

With p the student's CURRENT full-vocabulary distribution (gradient kept) and q a frozen teacher:

- eq.(4), sampled-token policy gradient, on each scored realized token y::

      A = clamp(log q(y) - sg(s(y)), -c, c)      s = log p (source=trainer) or the rollout logprob
      loss = -A * log p(y)

  ``source=rollout`` only replaces the student score inside A; the factor multiplied by A is always
  the current forward. No old-logprob pass, no ratio, no clipping of the policy term.

- eq.(5), corrected top-k, over the teacher's own top-K ids T at each scored position::

      loss = sum_{v in T} [ p(v) * (log p(v) - log q(v)) - p(v) + q(v) ]

  p(v) is normalized over the FULL vocabulary (the logsumexp keeps its gradient), never renormalized
  inside T, and q is the teacher's own full-vocabulary probability.

Both reduce ``seq-mean-token-mean``: each episode (one row on the single-turn path) weighs the same
however many tokens it has, and the skeleton divides by the DP-mean episode count once
(``OBJECTIVE_WEIGHT_SUM``). Low-precision logits are upcast one chunk at a time. For
native FP32 logits, backward fills one dense derivative directly, without per-chunk slice gradients.
"""

from __future__ import annotations

from typing import Any, cast

import torch
from torch.autograd.function import once_differentiable
from torch.utils.checkpoint import checkpoint

from cosmos_framework.posttrain.algorithm.opd import (
    FullLogitsLoss,
    FullLogitsRule,
    ScoredBatch,
    _concat_support,
    _support_logprobs,
    make_scored_objective,
)
from cosmos_framework.posttrain.algorithm.primitives.objective import OBJECTIVE_WEIGHT_SUM, MetricAdapter, Objective
from cosmos_framework.posttrain.config.mopd import (
    CORRECTED_TOPK,
    FIXED_FIELDS,
    OBJECTIVES,
    SAMPLED_TOKEN_PG,
    STUDENT_LOGPROB_SOURCES,
    ResolvedObjective,
)
from cosmos_framework.posttrain.data.packer.base import DataPacker

# Rows per checkpointed chunk: bounds the transient fp32 block to CHUNK_ROWS x V x 4 bytes (~0.5 GiB at V=248k).
CHUNK_ROWS = 512
LOSS_TYPE = FIXED_FIELDS["loss_type"]  # seq-mean-token-mean

METRIC_ADAPTER = MetricAdapter(
    names={
        "opd_loss": "loss_avg",
        "opd_n": "valid_sequence_count",
        "opd_valid_tokens": "valid_token_count",
        "opd_pg_advantage": "mopd_advantage_mean",
        "opd_pg_advantage_abs": "mopd_advantage_abs_mean",
        "opd_pg_clip_fraction": "mopd_advantage_clip_fraction",
        "opd_pg_teacher_logprob": "mopd_teacher_sampled_logprob_mean",
        "opd_pg_student_logprob": "mopd_student_sampled_logprob_mean",
        "opd_topk_divergence": "mopd_topk_loss",
        "opd_topk_student_mass": "mopd_student_topk_mass",
        "opd_topk_teacher_mass": "mopd_teacher_topk_mass",
        OBJECTIVE_WEIGHT_SUM: "weight_sum",
    },
    internal_prefix="opd_",
    phases=frozenset({"train"}),
    weighted_by={
        "opd_loss": OBJECTIVE_WEIGHT_SUM,
        **{
            name: "opd_valid_tokens"
            for name in (
                "opd_pg_advantage",
                "opd_pg_advantage_abs",
                "opd_pg_clip_fraction",
                "opd_pg_teacher_logprob",
                "opd_pg_student_logprob",
                "opd_topk_divergence",
                "opd_topk_student_mass",
                "opd_topk_teacher_mass",
            )
        },
    },
)


class _FP32SupportLogprobs(torch.autograd.Function):
    """Avoid a full [N,V] slice backward for every 512 scored positions of a dense FP32 head."""

    @staticmethod
    def forward(ctx: Any, logits: torch.Tensor, ids: torch.Tensor, chunk_rows: int) -> torch.Tensor:
        norm = logits.new_empty((len(logits), 1))  # [N,1]
        for start in range(0, len(logits), chunk_rows):
            rows = slice(start, start + chunk_rows)
            torch.logsumexp(logits[rows], dim=-1, keepdim=True, out=norm[rows])
        ctx.save_for_backward(logits, ids, norm)
        ctx.chunk_rows = chunk_rows
        return logits.gather(1, ids) - norm  # [N,K]

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        logits, ids, norm = ctx.saved_tensors
        # dZ = scatter_add(dY) - softmax(Z) * sum(dY). Reuse the result as the probability workspace.
        dz = torch.empty_like(logits)  # [N,V]
        for start in range(0, len(logits), ctx.chunk_rows):
            rows = slice(start, start + ctx.chunk_rows)
            block = dz[rows]
            torch.sub(logits[rows], norm[rows], out=block)
            block.exp_().mul_(-grad[rows].sum(dim=-1, keepdim=True))
            block.scatter_add_(1, ids[rows], grad[rows])
        return dz, None, None


def chunked_support_logprobs(
    student_logits: torch.Tensor, support_ids: torch.Tensor, chunk_rows: int = CHUNK_ROWS
) -> torch.Tensor:  # student_logits: [N,V], support_ids: [N,K], returns [N,K] fp32
    """Full-vocabulary student logprobs at ``support_ids``, recomputed chunk by chunk in backward."""
    if student_logits.dtype == torch.float32 and student_logits.shape[0] > chunk_rows:
        return cast(torch.Tensor, _FP32SupportLogprobs.apply(student_logits, support_ids, chunk_rows))
    pieces = [
        checkpoint(
            _support_logprobs,
            student_logits[start : start + chunk_rows],
            support_ids[start : start + chunk_rows],
            use_reentrant=False,
        )
        for start in range(0, student_logits.shape[0], chunk_rows)
    ]
    if not pieces:
        return student_logits.new_zeros((0, support_ids.shape[-1]), dtype=torch.float32)
    # Non-reentrant checkpoint returns the tensor from _support_logprobs unchanged.
    return torch.cat(cast(list[torch.Tensor], pieces))


def make_corrected_topk_per_token(top_k: int) -> FullLogitsLoss:
    """eq.(5) per scored position over exactly ``top_k`` teacher ids, plus support-mass diagnostics."""
    if top_k < 1:
        raise ValueError(f"corrected_topk needs top_k >= 1, got {top_k!r}")

    def per_token(scored: ScoredBatch) -> tuple[torch.Tensor, dict[str, float]]:
        support_ids, teacher_logprobs = _concat_support(
            scored.signals, scored.device, vocab_size=scored.student_logits.shape[-1]
        )  # [N,K], [N,K]
        if support_ids.shape[-1] != top_k:
            raise ValueError(f"teacher returned top-{support_ids.shape[-1]} support, the objective needs top-{top_k}")
        return _corrected_topk(scored.student_logits, support_ids, teacher_logprobs)

    return per_token


def _corrected_topk(
    student_logits: torch.Tensor, support_ids: torch.Tensor, teacher_logprobs: torch.Tensor
) -> tuple[torch.Tensor, dict[str, float]]:  # [N,V], [N,K], [N,K] -> [N]
    student_logprobs = chunked_support_logprobs(student_logits, support_ids)  # [N,K]
    student = student_logprobs.exp()  # [N,K]
    teacher = teacher_logprobs.exp()  # [N,K]
    values = (student * (student_logprobs - teacher_logprobs) - student + teacher).sum(dim=-1)  # [N]
    return values, {
        "opd_topk_divergence": float(values.detach().mean()),
        "opd_topk_student_mass": float(student.detach().sum(dim=-1).mean()),
        "opd_topk_teacher_mass": float(teacher.sum(dim=-1).mean()),
    }


def _sampled_teacher_logprobs(scored: ScoredBatch) -> torch.Tensor:  # returns [N] fp32
    values = []
    for index, signal in enumerate(scored.signals):
        logprobs = signal.sampled_logprobs
        if not isinstance(logprobs, torch.Tensor) or logprobs.ndim != 1:
            raise ValueError(f"TeacherSignal {index} sampled_logprobs must be a materialized [T] tensor")
        if not bool(torch.isfinite(logprobs).all()) or bool((logprobs > 1.0e-4).any()):
            raise ValueError(f"TeacherSignal {index} sampled_logprobs must be finite logprobs <= 0")
        values.append(logprobs.to(device=scored.device, dtype=torch.float32))
    return torch.cat(values)


def make_sampled_pg_per_token(advantage_clip: float, student_logprob_source: str) -> FullLogitsLoss:
    """eq.(4) per scored position for one clip bound and student-score source."""
    if not advantage_clip > 0.0:
        raise ValueError(f"advantage_clip must be positive, got {advantage_clip!r}")
    if student_logprob_source not in STUDENT_LOGPROB_SOURCES:
        raise ValueError(
            f"student_logprob_source must be one of {STUDENT_LOGPROB_SOURCES}, got {student_logprob_source!r}"
        )

    def per_token(scored: ScoredBatch) -> tuple[torch.Tensor, dict[str, float]]:
        current = chunked_support_logprobs(scored.student_logits, scored.sampled_ids.unsqueeze(-1))[:, 0]  # [N]
        teacher = _sampled_teacher_logprobs(scored)  # [N]
        if student_logprob_source == "trainer":
            score = current.detach()  # [N]
        else:
            if scored.rollout_logprobs is None:
                raise ValueError("student_logprob_source='rollout' needs policy_info['rollout_logprobs']")
            score = scored.rollout_logprobs.to(dtype=torch.float32)  # [N]
            if not bool(torch.isfinite(score).all()):
                raise ValueError("student_logprob_source='rollout' got non-finite rollout logprobs")
        raw = teacher - score  # [N]
        advantage = raw.clamp(-advantage_clip, advantage_clip)  # [N], no graph: teacher and score are fixed
        values = -advantage * current  # [N]
        return values, {
            "opd_pg_advantage": float(advantage.mean()),
            "opd_pg_advantage_abs": float(advantage.abs().mean()),
            "opd_pg_clip_fraction": float((raw.abs() > advantage_clip).float().mean()),
            "opd_pg_teacher_logprob": float(teacher.mean()),
            "opd_pg_student_logprob": float(current.detach().mean()),
        }

    return per_token


# Every diagnostic each per-token rule reports. A rank with no row (a probe, an empty shard) reports the same keys
# at zero with a zero token weight, because the trainer all-reduces one value per public metric across ranks.
PG_DIAGNOSTICS = (
    "opd_pg_advantage",
    "opd_pg_advantage_abs",
    "opd_pg_clip_fraction",
    "opd_pg_teacher_logprob",
    "opd_pg_student_logprob",
)
TOPK_DIAGNOSTICS = ("opd_topk_divergence", "opd_topk_student_mass", "opd_topk_teacher_mass")


def objective_rule(objective: ResolvedObjective) -> FullLogitsRule:
    """The per-token rule of one resolved ``rl.distillation.objective``."""
    if objective.name == SAMPLED_TOKEN_PG:
        source = objective.student_logprob_source
        if source is None or objective.advantage_clip is None:
            raise ValueError("resolved sampled_token_pg needs student_logprob_source and advantage_clip")
        return FullLogitsRule(
            make_sampled_pg_per_token(float(objective.advantage_clip), source),
            objective.payload,
            dict.fromkeys(PG_DIAGNOSTICS, 0.0),
            source == "rollout",
        )
    if objective.name == CORRECTED_TOPK:
        if objective.top_k is None:
            raise ValueError("resolved corrected_topk needs top_k")
        return FullLogitsRule(
            make_corrected_topk_per_token(int(objective.top_k)),
            objective.payload,
            dict.fromkeys(TOPK_DIAGNOSTICS, 0.0),
            False,
        )
    raise ValueError(f"MOPD objective must be one of {OBJECTIVES}, got {objective.name!r}")


def make_mopd_objective(
    packer: DataPacker,
    objective: ResolvedObjective,
    *,
    temperature: float,
    identity: dict[str, Any] | None = None,
) -> Objective:
    """The single-turn MOPD objective for one resolved ``rl.distillation.objective``."""
    rule = objective_rule(objective)
    return make_scored_objective(
        packer,
        rule,
        loss_type=LOSS_TYPE,
        temperature=temperature,
        label=f"MOPD {objective.name} objective",
        metric_adapter=METRIC_ADAPTER,
        identity=identity,
    )
