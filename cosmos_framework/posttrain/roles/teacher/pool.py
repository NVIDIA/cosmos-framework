# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Score the rows routed to one teacher, passing other rows through on the FSDP chain.

An independent teacher receives its own slice; shared-device teachers receive the whole batch.
Each checks its rows with the shared :class:`TeacherRouter`. All lanes of a ranked teacher hold the
same batch, so they select the same rows and agree on whether to call the engine at all: a teacher
with no routed row makes no scoring call on any lane. Rows of other teachers are never touched.

A tensor-parallel engine (vLLM) answers on its leader lane, which returns the whole batch while the
other lanes return a status. A partitioned engine (FSDP) has every lane score and return its own
share of the routed rows; the leader lane also returns the rows of other teachers, so the lanes'
results partition the batch and the next consumer concatenates them.

Completeness holds by construction. The router assigns every row exactly one teacher (or raises),
each teacher refuses a routed row that already carries a signal, and after scoring each teacher
checks that every routed row it signed carries the payload the objective consumes. A routed row the
engine leaves unsigned is an empty completion, which the objective excludes from every denominator.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Final, Generic, Protocol, TypeVar

from cosmos_framework.posttrain.algorithm.mopd.routing import TeacherRouter
from cosmos_framework.posttrain.roles.teacher.base import (
    TeacherBody,
    TeacherContractError,
    TeacherRankStatus,
    TeacherScoreResult,
)
from cosmos_framework.posttrain.roles.teacher.vllm import VLLMTeacher, _rank_world
from cosmos_framework.posttrain.schema import ObsBundle, TeacherSignal, Trajectory, Transition

SAMPLED = "sampled"
TOPK = "topk"


@dataclass(frozen=True)
class SignalReceipt:
    """Small leader-only record, stripped when attaching the signal to the accepted source row."""

    teacher: str
    tokens: int
    # Only recorded episodes can lose admission after scoring, even in a mixed microbatch.
    recorded_means: dict[str, float] | None


class _ReportingTeacher(TeacherBody, Protocol):
    def batch_stats(self) -> dict[str, float | int]: ...


class _SharedTeacher(_ReportingTeacher, Protocol):
    def onload(self) -> float: ...
    def offload(self) -> float: ...
    def offloaded(self) -> bool: ...


_BodyT = TypeVar("_BodyT", bound=_ReportingTeacher, covariant=True)


class RoutedTeacher(Generic[_BodyT]):
    """A :class:`TeacherBody` that scores only the rows ``router`` assigns to ``teacher_id``.

    Args:
        body: The engine-backed teacher (e.g. ``VLLMTeacher``) asked to emit ``payload``.
        teacher_id: This teacher's id in ``rl.distillation.teachers``.
        router: The run's routing rule.
        payload: ``"sampled"`` (realized-token logprobs) or ``"topk"`` (a ``top_k``-wide support).
        top_k: The support width the objective needs; required for ``"topk"``.
    """

    def __init__(
        self,
        body: _BodyT,
        teacher_id: str,
        router: TeacherRouter,
        *,
        payload: str,
        top_k: int | None = None,
    ) -> None:
        if payload not in (SAMPLED, TOPK):
            raise ValueError(f"payload must be {SAMPLED}|{TOPK}, got {payload!r}")
        if (payload == TOPK) != (top_k is not None):
            raise ValueError("top_k is required for, and only for, the top-k payload")
        self.body: Final[_BodyT] = body
        self.teacher_id = teacher_id
        self.router = router
        self.payload = payload
        self.top_k = top_k
        self._last_batch_stats: dict[str, float | int] | None = None

    def score(self, trajectories: list[Trajectory]) -> TeacherScoreResult:
        """Attach this teacher's signal to its routed rows; the leader returns the whole batch."""
        self._last_batch_stats = None
        routed = [trajectory for trajectory in trajectories if self.router.assign(trajectory) == self.teacher_id]
        for trajectory in routed:
            if trajectory.transitions[0].targets is not None:
                raise TeacherContractError(
                    f"trajectory {trajectory.id!r} reached teacher {self.teacher_id!r} already carrying a signal"
                )
        engine_stats: dict[str, float | int] = {}
        result: Any = None
        if routed:
            result = self.body.score(routed)
            engine_stats = self.body.batch_stats()
        rank, world_size = _rank_world()
        output: TeacherScoreResult
        if self.partitioned:
            # Every lane returns its scored share; the leader also carries the rows of other teachers.
            own = list(result) if routed else []
            for trajectory in own:
                if trajectory.transitions[0].targets is not None:
                    self._require_payload(trajectory)
            routed_ids = {id(trajectory) for trajectory in routed}
            passthrough = [trajectory for trajectory in trajectories if id(trajectory) not in routed_ids]
            output = [*own, *(passthrough if rank == 0 else [])]
        elif rank == 0:
            # Only the leader holds the attached signals.
            for trajectory in routed:
                transition = trajectory.transitions[0]
                if transition.targets is not None:
                    self._require_payload(trajectory)
                elif transition.recorded is not None or len(transition.action) != int(
                    transition.algo_extra.get("n_ignore_prefix_tokens", 0)
                ):
                    raise TeacherContractError(f"teacher {self.teacher_id!r} left {trajectory.id!r} unscored")
            output = trajectories
        elif routed:
            if not isinstance(result, TeacherRankStatus):
                raise TeacherContractError(f"teacher {self.teacher_id!r} returned no status on lane {rank}")
            output = result
        else:
            output = TeacherRankStatus(
                rank=rank,
                world_size=world_size,
                request_digest="",
                signal_digest="",
                attempts=0,
                scored_sequences=0,
                scored_tokens=0,
            )
        # Identical on every lane; the engine's own report counts the rows it actually signed.
        self._last_batch_stats = {"train/mopd_teacher_rows": len(routed), **engine_stats}
        return output

    def score_signals(self, trajectories: list[Trajectory]) -> TeacherScoreResult:
        """Consume the independent scoring copy. Do not publish another copy of prompts/media.

        The eventual reward/admission output owns the original training rows. Only the
        teacher's new targets need bulk storage on this return path.
        """
        result = self.score(trajectories)
        if isinstance(result, TeacherRankStatus):
            return result
        compact: list[Trajectory] = []
        for row in result:
            transition = row.transitions[0]
            signal = transition.targets
            tokens = 0
            means = None
            if signal is not None:
                topk, sampled = signal.topk_logprobs, signal.sampled_logprobs
                tokens = len(topk if topk is not None else sampled)
                if transition.recorded is not None:
                    if not isinstance(self.body, VLLMTeacher):
                        raise TeacherContractError("streaming recorded signals require an independent vLLM teacher")
                    means = self.body.take_recorded_means(row.id)
            receipt = SignalReceipt(self.teacher_id, tokens, means)
            credit = Transition(
                obs=ObsBundle(id=transition.obs.id),
                recorded=transition.recorded,
                targets=signal,
                policy_info={"weight_version": transition.policy_info["weight_version"]},
                algo_extra={"teacher_receipt": receipt},
            )
            compact.append(Trajectory(id=row.id, group_id=row.group_id, session=row.session, transitions=[credit]))
        return compact

    @property
    def partitioned(self) -> bool:
        """Whether each lane scores and returns a share of the rows (FSDP) rather than the leader all."""
        return bool(getattr(self.body, "partitioned", False))

    def onload(self: RoutedTeacher[_SharedTeacher]) -> float:
        """Take the cards for a turn (a teacher on the student's cards)."""
        return self.body.onload()

    def offload(self: RoutedTeacher[_SharedTeacher]) -> float:
        """Release the cards after a turn."""
        return self.body.offload()

    def offloaded(self: RoutedTeacher[_SharedTeacher]) -> bool:
        return self.body.offloaded()

    def batch_stats(self) -> dict[str, float | int]:
        """Consume the tensor-free diagnostics of the latest successful :meth:`score` call."""
        if self._last_batch_stats is None:
            raise RuntimeError(f"teacher {self.teacher_id!r} has no completed report; score must succeed first")
        stats, self._last_batch_stats = self._last_batch_stats, None
        return stats

    def _require_payload(self, trajectory: Trajectory) -> None:
        signal = trajectory.transitions[0].targets
        if not isinstance(signal, TeacherSignal):
            raise TeacherContractError(f"teacher {self.teacher_id!r} attached a non-TeacherSignal to {trajectory.id!r}")
        if self.payload == SAMPLED:
            if signal.sampled_logprobs is None:
                raise TeacherContractError(
                    f"teacher {self.teacher_id!r} returned no sampled logprobs for {trajectory.id!r}"
                )
            return
        ids = signal.topk_ids
        if ids is None or signal.topk_logprobs is None:
            raise TeacherContractError(f"teacher {self.teacher_id!r} returned no top-k support for {trajectory.id!r}")
        if int(ids.shape[-1]) != self.top_k:
            raise TeacherContractError(
                f"teacher {self.teacher_id!r} returned a top-{int(ids.shape[-1])} support for {trajectory.id!r}, "
                f"the objective needs top-{self.top_k}"
            )
