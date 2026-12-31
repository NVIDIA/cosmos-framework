# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""PPO policy and value objectives over recorded rows (``algorithm/ppo/rows.py``), one row per forward.

Each call takes one row or none. A row is materialized on the training rank from its recording
(``data/packer/agent_episode.py::load_segment``), which re-checks the bytes against the pinned digest;
the row's chain positions must be sampled tokens of that recording and its behavior logprobs the
recorded ones. Position ``p`` is predicted at ``p - 1``, so only those positions reach the LM head
(``logits_to_keep``) and their fp32 log-softmax at the run's sampling temperature -- the distribution the
recorded processed logprobs are of -- is chunked (``algorithm/primitives/selected_logprobs.py``);
the critic reads its values at the same positions, after the actor's own multimodal preparation
(``prepare_policy_capability`` on the critic's base model), so both see the same image placement.
An empty call runs a two-token probe with zero weight, so every rank enters the same FSDP and vision
collectives whatever its share of rows.

The reduction is the role's ``loss_reduction`` (``config/rl.py::PPO_LOSS_REDUCTIONS``):

* ``token_mean``: every chain action of the optimizer window weighs the same, ``L = Σ_t ℓ_t / T``;
* ``prompt_mean``: every prompt of the window weighs the same, its samples' actions pooled,
  ``L = (1/P) Σ_p Σ_{rows of p} Σ_t ℓ_t / M_p`` with ``M_p`` the prompt's chain actions in the batch;
* ``sample_mean``: every sample -- one whole episode, however many rows it spans -- weighs the same, its
  actions equally, ``L = (1/S) Σ_s Σ_{rows of s} Σ_t ℓ_t / M_s`` with ``M_s`` the episode's chain actions
  (``PPORowTargets.sample_tokens``). With one sample per prompt it is ``prompt_mean``.

A row contributes the numerator ``Σ_t ℓ_t · w`` and the mass ``n · w`` (``w = 1``, ``1/M_p`` or ``1/M_s``);
the trainer divides the window's accumulated numerators by its summed DP-mean mass
(``OBJECTIVE_WEIGHT_SUM``). A window holds whole prompts, so its masses add up to ``T``, ``P`` or ``S`` and
neither the rank split nor the row split of an episode changes the gradient.

The ratio's π_old is the role's ``old_logprob_source``: ``recompute`` reads the anchor the actor fixed for
the whole batch before its first optimizer step (``RowAnchorLogprobs``), ``bypass`` the recorded behavior
logprobs; a missing or unexpected anchor is an error, never a fallback. Either way the behavior logprobs
are checked against the recording and give the train/rollout gap.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Protocol

import torch

from cosmos_framework.posttrain.algorithm.ppo.losses import ppo_policy_loss, ppo_value_loss
from cosmos_framework.posttrain.algorithm.ppo.rows import (
    PPORowTargets,
    PPOSequenceRow,
    RowCriticScore,
    row_anchor,
    row_scores,
)
from cosmos_framework.posttrain.algorithm.primitives.logprob_gap import logprob_gap_stats
from cosmos_framework.posttrain.algorithm.primitives.objective import (
    OBJECTIVE_WEIGHT_SUM,
    MetricAdapter,
    Objective,
    Reduction,
    normalization_scale,
)
from cosmos_framework.posttrain.algorithm.primitives.policy_forward import (
    forward_policy,
    prepare_policy_capability,
    project_policy,
    row_projection_request,
    tiled_policy_vocab_size,
)
from cosmos_framework.posttrain.algorithm.primitives.selected_logprobs import target_logprobs
from cosmos_framework.posttrain.config.rl import PPO_LOSS_REDUCTIONS, PPO_OLD_LOGPROB_SOURCES
from cosmos_framework.posttrain.schema.trajectory import Trajectory
from cosmos_framework.posttrain.utils.dist import raise_if_any_rank_failed, rank_mean_count, run_rank_converged

TOKEN_MEAN, PROMPT_MEAN, SAMPLE_MEAN = PPO_LOSS_REDUCTIONS
LOSS_REDUCTIONS = PPO_LOSS_REDUCTIONS
RECOMPUTE, BYPASS = PPO_OLD_LOGPROB_SOURCES

_ROW_POLICY_METRIC_ADAPTER = MetricAdapter(
    internal_prefix="ppo_",
    names={
        "ppo_policy_loss": "policy_loss",
        "ppo_clip_fraction": "clip_fraction",
        "ppo_dual_clip_fraction": "dual_clip_fraction",
        "ppo_ratio_mean": "ratio_mean",
        "ppo_approx_kl": "approx_kl",
        "ppo_valid_tokens": "valid_token_count",
        "ppo_rows": "rows",
        "ppo_logprob_gap_mean": "logprob_gap_mean",
        "ppo_logprob_gap_p99": "logprob_gap_p99",
        "ppo_logprob_gap_frac": "logprob_gap_frac",
        OBJECTIVE_WEIGHT_SUM: "weight_sum",
    },
    phases=frozenset({"train"}),
    weighted_by={
        "ppo_policy_loss": OBJECTIVE_WEIGHT_SUM,
        "ppo_clip_fraction": "ppo_valid_tokens",
        "ppo_dual_clip_fraction": "ppo_valid_tokens",
        "ppo_ratio_mean": "ppo_valid_tokens",
        "ppo_approx_kl": "ppo_valid_tokens",
        "ppo_logprob_gap_mean": "ppo_valid_tokens",
        "ppo_logprob_gap_p99": "ppo_valid_tokens",
        "ppo_logprob_gap_frac": "ppo_valid_tokens",
    },
)
_ROW_VALUE_METRIC_ADAPTER = MetricAdapter(
    internal_prefix="ppo_",
    names={
        "ppo_value_loss": "value_loss",
        "ppo_critic_loss": "critic_loss",
        "ppo_value_clip_fraction": "value_clip_fraction",
        "ppo_valid_tokens": "valid_token_count",
        "ppo_rows": "rows",
        OBJECTIVE_WEIGHT_SUM: "weight_sum",
    },
    phases=frozenset({"train"}),
    weighted_by={
        "ppo_value_loss": OBJECTIVE_WEIGHT_SUM,
        "ppo_critic_loss": OBJECTIVE_WEIGHT_SUM,
        "ppo_value_clip_fraction": "ppo_valid_tokens",
    },
)


def _public(adapter: MetricAdapter, internal: str) -> str:
    return f"train/{adapter.names[internal]}"


# The public keys a role recombines over an optimizer window (``roles/trainer/ppo_runtime.py``).
ROW_POLICY_WINDOW_WEIGHTED = frozenset(
    _public(_ROW_POLICY_METRIC_ADAPTER, key) for key in _ROW_POLICY_METRIC_ADAPTER.weighted_by
)
ROW_VALUE_WINDOW_WEIGHTED = frozenset(
    _public(_ROW_VALUE_METRIC_ADAPTER, key) for key in _ROW_VALUE_METRIC_ADAPTER.weighted_by
)
# The role receipt's metrics also reported per epoch (``<name>_epoch<e>``, public ``train/<name>_epoch<e>``):
# with one minibatch per epoch the first epoch's ratio is the fixed anchor's against unchanged weights, the
# next ones measure the updates' drift.
ROW_POLICY_EPOCH_METRICS = frozenset(
    _ROW_POLICY_METRIC_ADAPTER.names[key]
    for key in (
        "ppo_policy_loss",
        "ppo_ratio_mean",
        "ppo_clip_fraction",
        "ppo_dual_clip_fraction",
        "ppo_approx_kl",
        "ppo_logprob_gap_mean",
    )
)
ROW_VALUE_EPOCH_METRICS = frozenset(
    _ROW_VALUE_METRIC_ADAPTER.names[key] for key in ("ppo_value_loss", "ppo_critic_loss", "ppo_value_clip_fraction")
)


@dataclass(frozen=True)
class RowForward:
    """One row materialized on the training rank."""

    row: PPOSequenceRow
    critic: RowCriticScore | None
    targets: PPORowTargets | None
    input_ids: torch.Tensor  # [1,L]
    predict: torch.Tensor  # [N] the positions predicting the chain actions
    actions: torch.Tensor  # [N] the sampled chain action token ids
    behavior: torch.Tensor  # [N] float32 recorded raw logprobs
    anchor: torch.Tensor | None  # [N] float32 π_old the actor fixed for the batch, under "recompute"
    media: dict[str, torch.Tensor]


def materialize_row(trajectory: Trajectory) -> RowForward:
    """Read a row's recording and prove its chain positions and behavior logprobs against it."""
    from cosmos_framework.posttrain.data.packer.agent_episode import load_segment

    row, critic, _reference, targets = row_scores(trajectory)
    anchor = row_anchor(trajectory)
    sequence = load_segment(row.recording)
    positions = torch.tensor(row.positions, dtype=torch.long)  # [N]
    sampled = sequence.loss_mask.nonzero().squeeze(-1)  # [S]
    index = torch.searchsorted(sampled, positions)  # [N]
    if bool((index >= sampled.numel()).any()) or not torch.equal(
        sampled[index.clamp(max=sampled.numel() - 1)], positions
    ):
        raise ValueError(f"PPO row {row.row_id}: a chain position is not a token the policy sampled")
    behavior = sequence.logprobs[index]  # [N]
    if not torch.equal(behavior, torch.tensor(row.old_logprobs, dtype=torch.float32)):
        raise ValueError(f"PPO row {row.row_id}: behavior logprobs differ from its recording")
    excluded = torch.tensor(row.excluded, dtype=torch.long)  # [E]
    if excluded.numel() and not bool(torch.isin(excluded, sampled).all()):
        raise ValueError(f"PPO row {row.row_id}: an excluded position is not a sampled token")
    return RowForward(
        row=row,
        critic=critic,
        targets=targets,
        input_ids=sequence.token_ids[None],
        predict=positions - 1,
        actions=sequence.token_ids[positions],
        behavior=behavior,
        anchor=None if anchor is None else torch.tensor(anchor.action_logprobs, dtype=torch.float32),
        media=sequence.media,
    )


def _one_row(trajectories: list[Trajectory]) -> RowForward | None:
    if len(trajectories) > 1:
        raise ValueError(f"PPO row forwards take one row per call, got {len(trajectories)}")
    return materialize_row(trajectories[0]) if trajectories else None


class _RowInputs(Protocol):
    """The common part of a recorded forward, independent of PPO targets or MOPD teacher signals."""

    @property
    def input_ids(self) -> torch.Tensor: ...  # [1,L]

    @property
    def predict(self) -> torch.Tensor: ...  # [N]

    @property
    def media(self) -> dict[str, torch.Tensor]: ...


def _batch(forward: _RowInputs | None, *, keep_logits: bool) -> dict[str, Any]:
    """The model inputs of one row, or of the zero-weight probe."""
    if forward is None:
        input_ids = torch.zeros((1, 2), dtype=torch.long)  # [1,2]
        batch: dict[str, Any] = {"input_ids": input_ids}
        if keep_logits:
            batch["logits_to_keep"] = torch.zeros(1, dtype=torch.long)
    else:
        input_ids = forward.input_ids
        batch = {"input_ids": input_ids, **forward.media}
        if keep_logits:
            batch["logits_to_keep"] = forward.predict
    batch["attention_mask"] = torch.ones_like(input_ids)  # [1,L]
    return batch


def row_logits(model: Any, forward: _RowInputs | None) -> torch.Tensor:
    """The policy logits at the row's predicting positions ([1,N,V]), or the probe's ([1,1,V])."""
    return logits_from_row_batch(model, _batch(forward, keep_logits=True))


def logits_from_row_batch(model: Any, batch: dict[str, Any]) -> torch.Tensor:
    """Dense logits at the selected positions of a recorded row, pack or probe."""
    net = getattr(model, "net", model)
    expected = int(batch["logits_to_keep"].numel())
    prepared = run_rank_converged(
        lambda: prepare_policy_capability(model, batch),
        "PPO row forward preflight",
        raise_errors=raise_if_any_rank_failed,
    )
    output = forward_policy(model, net, prepared)
    logits = output if isinstance(output, torch.Tensor) else output.logits  # [1,K,V]
    if tuple(logits.shape[:2]) != (1, expected):
        raise RuntimeError(f"the policy returned logits {tuple(logits.shape)} for {expected} kept positions")
    return logits


def _row_logprobs(model: Any, forward: RowForward | None, temperature: float) -> torch.Tensor:
    if tiled_policy_vocab_size(model) is None:
        logits = row_logits(model, forward)
        if forward is None:
            return (logits.sum() * 0.0).reshape(1)
        return target_logprobs(logits[0], forward.actions.to(logits.device), temperature)
    prepared = run_rank_converged(
        lambda: prepare_policy_capability(model, _batch(forward, keep_logits=False)),
        "PPO row projection preflight",
        raise_errors=raise_if_any_rank_failed,
    )
    device = prepared["input_ids"].device
    if forward is None:
        positions = actions = torch.empty(0, dtype=torch.long, device=device)
    else:
        positions, actions = forward.predict.to(device), forward.actions.to(device)
    (scores,) = project_policy(model, prepared, row_projection_request(positions, actions, temperature=temperature))
    return scores.selected[:, 0]


def row_values(model: Any, forward: RowForward | None) -> torch.Tensor:
    """The critic's values at every position of the row ([1,L]), or of the probe."""
    base = getattr(model, "base_model", model)
    batch = _batch(forward, keep_logits=False)
    prepared = run_rank_converged(
        lambda: prepare_policy_capability(base, batch), "PPO row value preflight", raise_errors=raise_if_any_rank_failed
    )
    values = model(**prepared)  # [1,L]
    if not isinstance(values, torch.Tensor) or values.ndim != 2 or values.shape[0] != 1:
        raise RuntimeError(f"the value model must return [1,L] values, got {type(values).__name__}")
    return values


def _weight(forward: RowForward, loss_reduction: str) -> float:
    """The row's weight ``w``: 1, ``1/M_p`` or ``1/M_s``."""
    if loss_reduction == PROMPT_MEAN:
        return 1.0 / forward.row.prompt_tokens
    if loss_reduction == SAMPLE_MEAN:
        return 1.0 / forward.targets.sample_tokens
    return 1.0


def _require_reduction(loss_reduction: str) -> str:
    if loss_reduction not in LOSS_REDUCTIONS:
        raise ValueError(f"loss_reduction must be one of {LOSS_REDUCTIONS}, got {loss_reduction!r}")
    return loss_reduction


def _old_logprobs(forward: RowForward, old_logprob_source: str) -> torch.Tensor:
    """The row's π_old: the batch's fixed anchor (``recompute``) or the behavior logprobs (``bypass``)."""
    if old_logprob_source == RECOMPUTE:
        if forward.anchor is None:
            raise ValueError(f"PPO row {forward.row.row_id}: no fixed π_old under old_logprob_source='recompute'")
        return forward.anchor
    if forward.anchor is not None:
        raise ValueError(f"PPO row {forward.row.row_id}: an anchor under old_logprob_source='bypass'")
    return forward.behavior


def make_ppo_row_policy_objective(
    *,
    policy_clip: float,
    loss_reduction: str,
    old_logprob_source: str,
    temperature: float,
    dual_clip: float | None = None,
) -> Objective:
    """The clipped PPO surrogate over one recorded row's chain actions at ``temperature``, optionally dual-clipped."""
    loss_reduction = _require_reduction(loss_reduction)
    if old_logprob_source not in PPO_OLD_LOGPROB_SOURCES:
        raise ValueError(f"old_logprob_source must be one of {PPO_OLD_LOGPROB_SOURCES}, got {old_logprob_source!r}")
    if not 0.0 < float(policy_clip) < 1.0:
        raise ValueError(f"policy_clip must be finite and in (0, 1), got {policy_clip!r}")
    if dual_clip is not None and (not math.isfinite(float(dual_clip)) or float(dual_clip) <= 1.0):
        raise ValueError(f"dual_clip must be finite and > 1 or None, got {dual_clip!r}")
    policy_clip = float(policy_clip)
    dual_clip = None if dual_clip is None else float(dual_clip)

    def objective(model: Any, trajectories: list[Trajectory]) -> tuple[torch.Tensor, dict[str, Any]]:
        device = next(getattr(model, "net", model).parameters()).device

        def prepare_row() -> RowForward | None:
            if loss_reduction == SAMPLE_MEAN and tiled_policy_vocab_size(model) is not None:
                validator = getattr(model, "validate_sample_mean_ppo_projection", None)
                if callable(validator):
                    validator()
            return _one_row(trajectories)

        forward = run_rank_converged(prepare_row, "PPO row materialization", raise_errors=raise_if_any_rank_failed)
        current = _row_logprobs(model, forward, temperature)
        if forward is None:
            return current.sum(), {
                "ppo_policy_loss": 0.0,
                "ppo_clip_fraction": 0.0,
                "ppo_dual_clip_fraction": 0.0,
                "ppo_ratio_mean": 0.0,
                "ppo_approx_kl": 0.0,
                "ppo_valid_tokens": 0,
                "ppo_rows": 0,
                "ppo_logprob_gap_mean": 0.0,
                "ppo_logprob_gap_p99": 0.0,
                "ppo_logprob_gap_frac": 0.0,
                OBJECTIVE_WEIGHT_SUM: rank_mean_count(0, device),
            }
        if forward.targets is None:
            raise ValueError(f"PPO row {forward.row.row_id} carries no training targets")
        behavior = forward.behavior.to(device)  # [N]
        old = _old_logprobs(forward, old_logprob_source).to(device)  # [N]
        advantages = torch.tensor(forward.targets.advantages, dtype=torch.float32, device=device)  # [N]
        mask = torch.ones_like(current, dtype=torch.bool)  # [N]
        mean_loss, stats = ppo_policy_loss(current, old, advantages, mask, policy_clip=policy_clip, dual_clip=dual_clip)
        count = int(current.numel())
        weight = _weight(forward, loss_reduction)
        denom = rank_mean_count(count * weight, device)
        loss = mean_loss * (count * weight) * normalization_scale(denom)  # []
        gap = logprob_gap_stats(current.detach(), behavior)
        with torch.no_grad():
            # Diagnostics against π_old: the k3 estimate of KL(π_old || π) on the sampled actions, and the share
            # of negative-advantage actions whose loss the dual clip bounds (ratio above it).
            log_ratio = (current.detach().double() - old.double()).clamp(-20.0, 20.0)  # [N]
            ratio = log_ratio.exp()  # [N]
            approx_kl = float((ratio - 1.0 - log_ratio).mean())
            dual_bound = (
                float(((advantages < 0.0) & (ratio > dual_clip)).double().mean()) if dual_clip is not None else 0.0
            )
        return loss, {
            "ppo_policy_loss": float(stats["policy_loss"]),
            "ppo_clip_fraction": float(stats["clip_fraction"]),
            "ppo_dual_clip_fraction": dual_bound,
            "ppo_ratio_mean": float(stats["ratio_mean"]),
            "ppo_approx_kl": approx_kl,
            "ppo_valid_tokens": count,
            "ppo_rows": 1,
            "ppo_logprob_gap_mean": gap.mean,
            "ppo_logprob_gap_p99": gap.p99,
            "ppo_logprob_gap_frac": gap.gt_threshold_frac,
            OBJECTIVE_WEIGHT_SUM: denom,
        }

    return Objective(
        objective,
        reduction=Reduction.TOKEN_SUM,
        metric_adapter=_ROW_POLICY_METRIC_ADAPTER,
        identity={
            "algorithm": "ppo_row_policy",
            "policy_clip": policy_clip,
            "loss_reduction": loss_reduction,
            "old_logprob_source": old_logprob_source,
            "dual_clip": dual_clip,
        },
    )


def make_ppo_row_value_objective(*, value_clip: float, value_coef: float, loss_reduction: str) -> Objective:
    """The clipped value loss over one recorded row's chain action states."""
    loss_reduction = _require_reduction(loss_reduction)
    value_clip, value_coef = float(value_clip), float(value_coef)
    if not value_clip > 0.0 or not value_coef >= 0.0:
        raise ValueError(f"value_clip must be > 0 and value_coef >= 0, got {value_clip!r}, {value_coef!r}")

    def objective(model: Any, trajectories: list[Trajectory]) -> tuple[torch.Tensor, dict[str, Any]]:
        device = next(getattr(model, "net", model).parameters()).device
        forward = run_rank_converged(
            lambda: _one_row(trajectories), "PPO row materialization", raise_errors=raise_if_any_rank_failed
        )
        values = row_values(model, forward)  # [1,L]
        if forward is None:
            return values.sum() * 0.0, {
                "ppo_value_loss": 0.0,
                "ppo_critic_loss": 0.0,
                "ppo_value_clip_fraction": 0.0,
                "ppo_valid_tokens": 0,
                "ppo_rows": 0,
                OBJECTIVE_WEIGHT_SUM: rank_mean_count(0, device),
            }
        if forward.critic is None or forward.targets is None:
            raise ValueError(f"PPO row {forward.row.row_id} carries no old values or targets")
        current = values[0, forward.predict.to(device)]  # [N]
        old = torch.tensor(forward.critic.values, dtype=torch.float32, device=device)  # [N]
        returns = torch.tensor(forward.targets.returns, dtype=torch.float32, device=device)  # [N]
        mask = torch.ones_like(current, dtype=torch.bool)  # [N]
        mean_loss, stats = ppo_value_loss(current, old, returns, mask, value_clip=value_clip)
        critic_loss = value_coef * mean_loss  # []
        count = int(current.numel())
        weight = _weight(forward, loss_reduction)
        denom = rank_mean_count(count * weight, device)
        loss = critic_loss * (count * weight) * normalization_scale(denom)  # []
        return loss, {
            "ppo_value_loss": float(stats["value_loss"]),
            "ppo_critic_loss": float(critic_loss.detach()),
            "ppo_value_clip_fraction": float(stats["value_clip_fraction"]),
            "ppo_valid_tokens": count,
            "ppo_rows": 1,
            OBJECTIVE_WEIGHT_SUM: denom,
        }

    return Objective(
        objective,
        reduction=Reduction.TOKEN_SUM,
        metric_adapter=_ROW_VALUE_METRIC_ADAPTER,
        identity={
            "algorithm": "ppo_row_value",
            "value_clip": value_clip,
            "value_coef": value_coef,
            "loss_reduction": loss_reduction,
        },
    )


def score_row_values(model: Any, trajectory: Trajectory | None) -> RowCriticScore | None:
    """Forward-only critic values of one row (``None``: the probe): one per chain action state, and each
    response's closing state, at the position of its last action."""
    forward = run_rank_converged(
        lambda: _one_row([trajectory] if trajectory is not None else []),
        "PPO row materialization",
        raise_errors=raise_if_any_rank_failed,
    )
    with torch.no_grad():
        values = row_values(model, forward)  # [1,L]
    if forward is None:
        return None
    sequence_values = values[0].float().cpu()  # [L]
    closing = [forward.row.positions[response.start + response.length - 1] for response in forward.row.responses]
    score = RowCriticScore(
        values=tuple(sequence_values[forward.predict].tolist()),
        bootstraps=tuple(sequence_values[torch.tensor(closing)].tolist()),
    )
    return score


def score_row_logprobs(model: Any, trajectory: Trajectory | None, temperature: float) -> tuple[float, ...] | None:
    """Forward-only logprobs at ``temperature`` of one row's chain actions (``None``: the probe), through the
    training forward's own path: the frozen reference's score, and the actor's anchor of a batch."""
    forward = run_rank_converged(
        lambda: _one_row([trajectory] if trajectory is not None else []),
        "PPO row materialization",
        raise_errors=raise_if_any_rank_failed,
    )
    with torch.no_grad():
        current = _row_logprobs(model, forward, temperature)
        if forward is None:
            return None
    return tuple(current.float().cpu().tolist())


__all__ = [
    "BYPASS",
    "LOSS_REDUCTIONS",
    "PROMPT_MEAN",
    "RECOMPUTE",
    "ROW_POLICY_EPOCH_METRICS",
    "ROW_POLICY_WINDOW_WEIGHTED",
    "ROW_VALUE_EPOCH_METRICS",
    "ROW_VALUE_WINDOW_WEIGHTED",
    "SAMPLE_MEAN",
    "TOKEN_MEAN",
    "RowForward",
    "make_ppo_row_policy_objective",
    "make_ppo_row_value_objective",
    "materialize_row",
    "row_logits",
    "row_values",
    "score_row_logprobs",
    "score_row_values",
]
