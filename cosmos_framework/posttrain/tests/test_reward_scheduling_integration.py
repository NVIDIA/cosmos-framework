# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Request scheduling preserves the real group-provider/worker publication boundary."""

from __future__ import annotations

import threading

import pytest

from cosmos_framework.posttrain.algorithm.annotators.advantage import group_relative
from cosmos_framework.posttrain.algorithm.reward import (
    BoundRewardProvider,
    RewardCandidate,
    RewardCandidateResult,
    RewardContractError,
    RewardGroupRequest,
    RewardGroupResult,
    RewardProvider,
    RewardProviderResult,
    RewardProviderSpec,
)
from cosmos_framework.posttrain.roles.reward.scheduling import RequestDeadline, RequestScheduler
from cosmos_framework.posttrain.roles.reward.worker import RewardWorker
from cosmos_framework.posttrain.schema import ObsBundle, Status, Trajectory, Transition


def _trajectories() -> list[Trajectory]:
    return [
        Trajectory(
            id=f"{group_id}_{index}",
            group_id=group_id,
            status=Status.COMPLETED,
            transitions=[
                Transition(
                    obs=ObsBundle(id=group_id),
                    policy_info={"completion_text": completion},
                    done=True,
                )
            ],
        )
        for group_id in ("group_a", "group_b")
        for index, completion in enumerate(("short", "a longer completion"))
    ]


def _bind(provider: RewardProvider, *, is_remote: bool) -> BoundRewardProvider:
    return BoundRewardProvider(
        "length_judge",
        RewardProviderSpec(factory=lambda: provider, is_remote=is_remote),
        provider,
    )


class _WholeGroupLengthReward:
    """A comparative provider with actor-thread ownership, such as a local model judge."""

    actor_thread: int
    calls: list[tuple[str, tuple[str, ...]]]

    def __init__(self) -> None:
        self.actor_thread = threading.get_ident()
        self.calls = []

    def evaluate(self, request: RewardGroupRequest) -> RewardGroupResult:
        assert threading.get_ident() == self.actor_thread
        self.calls.append((request.group_id, tuple(candidate.trajectory_id for candidate in request.candidates)))
        maximum = max(len(candidate.completion) for candidate in request.candidates)
        return RewardGroupResult(
            group_id=request.group_id,
            items=tuple(
                RewardCandidateResult(
                    trajectory_id=candidate.trajectory_id,
                    result=RewardProviderResult(terms={"task": float(len(candidate.completion) == maximum)}),
                )
                for candidate in request.candidates
            ),
        )


class _ScheduledLengthReward:
    """An opted-in pointwise provider; group assembly remains the provider's responsibility."""

    actor_thread: int
    fail_group: str | None
    reverse_results: bool
    completed: list[str]
    transport_threads: set[int]
    active: int
    _lock: threading.Lock

    def __init__(self, *, reverse_results: bool = False) -> None:
        self.actor_thread = threading.get_ident()
        self.fail_group = None
        self.reverse_results = reverse_results
        self.completed = []
        self.transport_threads = set()
        self.active = 0
        self._lock = threading.Lock()

    def evaluate(self, request: RewardGroupRequest) -> RewardGroupResult:
        first_completed = threading.Event()

        def prepare(candidate: RewardCandidate, deadline: RequestDeadline) -> RewardCandidate:
            assert threading.get_ident() == self.actor_thread
            assert deadline.expires_monotonic > deadline.started_monotonic
            return candidate

        def evaluate(candidate: RewardCandidate, deadline: RequestDeadline) -> RewardCandidateResult:
            assert deadline.expires_monotonic > deadline.started_monotonic
            with self._lock:
                self.active += 1
                self.transport_threads.add(threading.get_ident())
            try:
                if self.fail_group == request.group_id and candidate == request.candidates[1]:
                    assert first_completed.wait(timeout=5), "first admitted result never completed"
                    raise RewardContractError("scheduled candidate failed after an earlier result")
                result = RewardCandidateResult(
                    trajectory_id=candidate.trajectory_id,
                    result=RewardProviderResult(terms={"task": float(len(candidate.completion))}),
                )
                with self._lock:
                    self.completed.append(candidate.trajectory_id)
                if candidate == request.candidates[0]:
                    first_completed.set()
                return result
            finally:
                with self._lock:
                    self.active -= 1

        items = RequestScheduler(max_concurrency=2, total_deadline_s=10).run(
            request.candidates, prepare=prepare, evaluate=evaluate
        )
        return RewardGroupResult(
            group_id=request.group_id,
            items=tuple(reversed(items)) if self.reverse_results else items,
        )


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("is_remote", [False, True])
def test_group_provider_keeps_actor_thread_and_complete_group_without_scheduler_opt_in(is_remote: bool) -> None:
    provider = _WholeGroupLengthReward()
    trajectories = _trajectories()
    worker = RewardWorker([_bind(provider, is_remote=is_remote)], training_group_size=2)

    scored = worker.score(trajectories)

    assert provider.calls == [
        ("group_a", ("group_a_0", "group_a_1")),
        ("group_b", ("group_b_0", "group_b_1")),
    ]
    assert [trajectory.final_reward for trajectory in scored] == [0.0, 1.0, 0.0, 1.0]


@pytest.mark.L0
@pytest.mark.CPU
def test_scheduled_failure_settles_before_worker_convergence_and_publishes_no_partial_batch() -> None:
    provider = _ScheduledLengthReward()
    trajectories = _trajectories()
    converged: list[Exception | None] = []

    def converge(error: Exception | None, stage: str) -> None:
        assert threading.get_ident() == provider.actor_thread
        assert provider.active == 0
        assert stage == "reward provider and combiner planning"
        converged.append(error)

    worker = RewardWorker(
        [_bind(provider, is_remote=True)],
        annotators=(group_relative(group_size=2),),
        training_group_size=2,
        failure_convergence=converge,
    )
    worker.score_with_report(trajectories)
    old_rewards = [trajectory.transitions[-1].reward for trajectory in trajectories]
    old_reward_values = [reward.copy() if reward is not None else None for reward in old_rewards]
    old_advantages = [trajectory.transitions[-1].advantage for trajectory in trajectories]
    old_metadata = [trajectory.transitions[-1].algo_extra.copy() for trajectory in trajectories]
    for trajectory in trajectories:
        trajectory.transitions[-1].policy_info["completion_text"] += " changed"
    provider.fail_group = "group_b"
    provider.completed.clear()

    with pytest.raises(RewardContractError, match="scheduled candidate failed"):
        worker.score_with_report(trajectories)

    assert {"group_a_0", "group_a_1", "group_b_0"} == set(provider.completed)
    assert provider.transport_threads and provider.actor_thread not in provider.transport_threads
    assert len(converged) == 2 and converged[0] is None and isinstance(converged[1], RewardContractError)
    for trajectory, reward, reward_values, advantage, metadata in zip(
        trajectories, old_rewards, old_reward_values, old_advantages, old_metadata, strict=True
    ):
        transition = trajectory.transitions[-1]
        assert transition.reward is reward
        assert transition.reward == reward_values
        assert transition.advantage == advantage
        assert transition.algo_extra == metadata
    # A failed score returns no batch for the downstream replay edge, and cannot
    # expose either a partial report or the previous successful batch's report.
    with pytest.raises(RuntimeError, match="no completed reward report"):
        worker.batch_stats()
    with pytest.raises(RuntimeError, match="no completed provider report"):
        worker.provider_report()


@pytest.mark.L0
@pytest.mark.CPU
def test_completed_scheduled_requests_cannot_bypass_group_correlation_validation() -> None:
    provider = _ScheduledLengthReward(reverse_results=True)
    trajectories = _trajectories()[:2]
    worker = RewardWorker([_bind(provider, is_remote=True)], training_group_size=2)

    with pytest.raises(RewardContractError, match="trajectory_ids out of order"):
        worker.score_with_report(trajectories)

    assert set(provider.completed) == {trajectory.id for trajectory in trajectories}
    assert provider.active == 0
    assert all(trajectory.transitions[-1].reward is None for trajectory in trajectories)
    assert all(trajectory.transitions[-1].advantage is None for trajectory in trajectories)
    with pytest.raises(RuntimeError, match="no completed reward report"):
        worker.batch_stats()
