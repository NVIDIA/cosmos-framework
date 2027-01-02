# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""MOPD over recorded Harbor episodes: rows of root-agent actions, reduced per episode.

A row is one recorded forward of an episode (``schema.RecordedSegment``: an agent serving segment
or a refused generation) and the root agent's sampled tokens it holds. ``positions`` are their
unshifted indices (``data/packer/agent_episode.py::episode_actions``). Tool results, copied history,
framework text and a subagent's tokens stay in the row as context and are never scored.
``episode_tokens`` is M_i, the root-chain actions of the row's whole episode. With ℓ the per-token
rule of the run's objective (``objectives.objective_rule``)::

    L = (1/E) Σ_i Σ_{t ∈ G_i} ℓ_it / M_i

Every episode weighs the same however its rows split it. A row contributes the numerator
Σ_t ℓ_t / M_i and the mass |row| / M_i, and the masses of one episode sum to one. The trainer
divides a window's accumulated numerators once by the DP-mean mass (``OBJECTIVE_WEIGHT_SUM``). This
is the single-turn ``seq-mean-token-mean`` reduction with segments. It is not agent GRPO's
prompt-level M_p, which would make an episode's weight depend on its siblings' lengths.

Rows travel as single-transition ``Trajectory`` objects whose ``obs.representations["dataset_row"]``
carries the routing value of the episode's task, so the single-turn router assigns them unchanged.
A teacher writes its ``TeacherSignal`` on the transition with one signal row per position, in order.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from cosmos_framework.posttrain.algorithm.mopd.objectives import METRIC_ADAPTER, objective_rule
from cosmos_framework.posttrain.algorithm.opd import (
    ScoredBatch,
    _converged_finalize,
    _require_full_logits,
    _scored_metrics,
    _scored_signal,
)
from cosmos_framework.posttrain.algorithm.ppo.row_objective import logits_from_row_batch, row_logits
from cosmos_framework.posttrain.algorithm.primitives.objective import Objective, Reduction
from cosmos_framework.posttrain.config.mopd import ResolvedObjective
from cosmos_framework.posttrain.data.packer.recorded import pack_recorded_batch
from cosmos_framework.posttrain.schema.trajectory import ObsBundle, RecordedSegment, Status, Trajectory, Transition
from cosmos_framework.posttrain.utils.dist import run_rank_converged

MOPD_ROW_KEY = "mopd_row"


@dataclass(frozen=True)
class MOPDRow:
    """One recorded forward of a Harbor episode and the root-chain actions it holds."""

    row_id: str
    episode_id: str
    group_id: str  # the task the episode answers
    policy_version: int
    recording: RecordedSegment
    positions: tuple[int, ...]  # unshifted indices of the root agent's sampled tokens, ascending
    episode_tokens: int  # M_i: the root-chain actions of the whole episode

    def __post_init__(self) -> None:
        object.__setattr__(self, "positions", tuple(self.positions))
        if any(type(position) is not int for position in self.positions):
            raise TypeError(f"MOPD row {self.row_id}: positions must be exact integers")
        if (
            not self.positions
            or self.positions[0] < 1
            or any(b <= a for a, b in zip(self.positions, self.positions[1:]))
        ):
            raise ValueError(f"MOPD row {self.row_id}: positions must be non-empty, ascending and conditioned")
        if self.positions[-1] >= self.recording.tokens:
            raise ValueError(
                f"MOPD row {self.row_id}: a position lies past the recording's {self.recording.tokens} tokens"
            )
        if self.recording.weight_version != self.policy_version:
            raise ValueError(
                f"MOPD row {self.row_id}: its recording is not one of policy version {self.policy_version}"
            )
        if type(self.episode_tokens) is not int or self.episode_tokens < len(self.positions):
            raise ValueError(f"MOPD row {self.row_id}: M_i {self.episode_tokens!r} is below its own actions")


def row_trajectory(row: MOPDRow, route: dict[str, str]) -> Trajectory:
    """One row as the single-transition wire object; ``route`` is what the router reads."""
    transition = Transition(
        obs=ObsBundle(id=row.group_id, representations={"dataset_row": dict(route)}),
        policy_info={"weight_version": row.policy_version},
        recorded=row.recording,
        algo_extra={MOPD_ROW_KEY: row},
    )
    return Trajectory(
        transitions=[transition],
        id=row.row_id,
        session=row.episode_id,
        status=Status.COMPLETED,
        group_id=row.group_id,
    )


def mopd_row(trajectory: Trajectory) -> MOPDRow:
    if len(trajectory.transitions) != 1 or not isinstance(
        trajectory.transitions[0].algo_extra.get(MOPD_ROW_KEY), MOPDRow
    ):
        raise ValueError(f"trajectory {trajectory.id!r} is not a recorded MOPD row")
    transition = trajectory.transitions[0]
    row: MOPDRow = transition.algo_extra[MOPD_ROW_KEY]
    if (row.row_id, row.episode_id, row.group_id, row.recording) != (
        trajectory.id,
        trajectory.session,
        trajectory.group_id,
        transition.recorded,
    ):
        raise ValueError(f"recorded MOPD row identity mismatch for {trajectory.id!r}")
    return row


@dataclass(frozen=True)
class RecordedForward:
    """One row materialized on a model rank: what the student's loss and a teacher's score both index."""

    row: MOPDRow
    input_ids: torch.Tensor  # [1,L]
    predict: torch.Tensor  # [N] the positions predicting the row's actions
    actions: torch.Tensor  # [N] the sampled action token ids
    behavior: torch.Tensor  # [N] float32 recorded rollout logprobs (processed at the service temperature, 1.0)
    media: dict[str, torch.Tensor]


def materialize(trajectory: Trajectory) -> RecordedForward:
    """Read a row's recording and prove its positions are tokens the policy sampled there."""
    from cosmos_framework.posttrain.data.packer.agent_episode import load_segment

    row = mopd_row(trajectory)
    sequence = load_segment(row.recording)
    positions = torch.tensor(row.positions, dtype=torch.long)  # [N]
    sampled = sequence.loss_mask.nonzero().squeeze(-1)  # [S]
    index = torch.searchsorted(sampled, positions)  # [N]
    if bool((index >= sampled.numel()).any()) or not torch.equal(
        sampled[index.clamp(max=sampled.numel() - 1)], positions
    ):
        raise ValueError(f"MOPD row {row.row_id}: a position is not a token the policy sampled")
    return RecordedForward(
        row=row,
        input_ids=sequence.token_ids[None],
        predict=positions - 1,
        actions=sequence.token_ids[positions],
        behavior=sequence.logprobs[index],
        media=sequence.media,
    )


def converged_forward(
    trajectory: Trajectory | None, context: str, *, text_only: bool = False
) -> RecordedForward | None:
    """``materialize`` on every rank in lockstep (``None``: this rank runs the zero-weight probe).

    ``text_only`` refuses a row that carries media, on every rank at once.
    """

    def local() -> RecordedForward | None:
        if trajectory is None:
            return None
        forward = materialize(trajectory)
        if text_only and forward.media:
            raise ValueError(f"MOPD row {forward.row.row_id} carries media; a text-only teacher scores rows without")
        return forward

    return run_rank_converged(local, context)


def make_recorded_mopd_objective(
    objective: ResolvedObjective, *, identity: dict[str, Any] | None = None, token_budget: int | None = None
) -> Objective:
    """Score an ordered set of teacher-signed rows in one student forward, reduced per episode."""
    rule = objective_rule(objective)

    def fn(model: Any, trajectories: list[Trajectory]) -> tuple[torch.Tensor, dict[str, Any]]:
        def prepare_rows() -> tuple[list[RecordedForward], dict[str, Any] | None]:
            _require_full_logits(model, "MOPD recorded objective")
            if token_budget is None and len(trajectories) > 1:
                raise ValueError(f"recorded MOPD rows run one per forward, got {len(trajectories)}")
            rows = [materialize(trajectory) for trajectory in trajectories]
            if token_budget is None or not rows:
                return rows, None
            if any(row.media for row in rows):
                raise ValueError("MOPD sequence packing requires text-only recorded rows")
            if len(rows) > 1 and sum(row.input_ids.shape[1] for row in rows) > token_budget:
                raise ValueError("MOPD pack exceeds train_token_budget")
            batch = pack_recorded_batch([row.input_ids for row in rows], [row.predict for row in rows])
            return rows, batch

        net = getattr(model, "net", model)
        device = next(net.parameters()).device
        rows, batch = run_rank_converged(prepare_rows, "MOPD recorded row materialization")
        if batch is None:
            logits = row_logits(model, rows[0] if rows else None)  # [1,N,V], or the probe's [1,1,V]
        else:
            logits = logits_from_row_batch(model, batch)  # [1,sum(N_i),V]
        widths = [int(row.predict.numel()) for row in rows]

        def finalize_local() -> tuple[torch.Tensor, float, dict[str, float]]:
            if not rows:
                return logits.sum() * 0.0, 0.0, rule.empty_diagnostics
            signals = [
                _scored_signal(trajectory.transitions[0], count, signal_kind=rule.signal_kind)
                for trajectory, count in zip(trajectories, widths, strict=True)
            ]
            scored = ScoredBatch(
                logits[0],
                torch.cat([row.actions for row in rows]).to(device),
                signals,
                widths,
                torch.cat([row.behavior for row in rows]).to(device) if rule.rollout_scores else None,
                device,
            )
            values, diagnostics = rule.per_token(scored)  # [N]
            # One episode can straddle several packs. Every segment keeps its whole episode's divisor.
            parts = values.split(widths)
            terms = [part.sum() / row.row.episode_tokens for part, row in zip(parts, rows, strict=True)]
            mass = sum(n / row.row.episode_tokens for n, row in zip(widths, rows, strict=True))
            return torch.stack(terms).sum(), mass, diagnostics

        loss, denominator, diagnostics = _converged_finalize(
            finalize_local, device, context="MOPD recorded row finalization"
        )
        return loss, _scored_metrics(loss, denominator, widths, diagnostics)

    return Objective(
        fn,
        reduction=Reduction.TOKEN_SUM,
        metric_adapter=METRIC_ADAPTER,
        identity={} if identity is None else identity,
    )
