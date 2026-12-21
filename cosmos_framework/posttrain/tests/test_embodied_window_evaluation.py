# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""A plain chunk rollout answers fixed-case evaluation, and LIBERO subsets keep per-episode checks."""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pytest

from cosmos_framework.posttrain.embodied.rollout import RolloutInfo
from cosmos_framework.posttrain.embodied.sims.libero.adapter import validated_episodes
from cosmos_framework.posttrain.embodied.sims.libero.protocol import fixed_manifest
from cosmos_framework.posttrain.embodied.window import ChunkResult, EvaluationRollout, evaluate_episodes

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


class _ChunkRollout:
    def __init__(self, weight_version: int = 0) -> None:
        self.seeds: list[int] = []
        self.weight_version = weight_version

    def act(self, obs_batch: Sequence[Mapping[str, Any]], *, seed: int) -> list[np.ndarray]:
        self.seeds.append(seed)
        return [np.full((2, 7), float(seed), dtype=np.float32) for _ in obs_batch]

    def describe(self) -> RolloutInfo:
        return RolloutInfo(
            name="chunk", action_dim=7, horizon=2, embodiment="libero_sim", weight_version=self.weight_version
        )


def _case_seed(context: Mapping[str, Any]) -> int:
    return context["seed"] + 100 * context["case"]["task_id"] + context["decision"]


class _Session:
    n_lanes = 1
    session_id = "evaluation"

    def __init__(self, case: dict) -> None:
        self.case, self.chunks = case, 0
        self.applied: list[np.ndarray] = []

    def observe(self) -> list[dict]:
        return [{"prompt": "task"}]

    def step_chunk(self, actions: Sequence[np.ndarray]) -> list[ChunkResult]:
        self.applied.append(actions[0])
        self.chunks += 1
        done = self.chunks == 1 + self.case["task_id"]
        episode = {**self.case, "success": done, "steps": 2 * self.chunks, "return": float(done)}
        return [ChunkResult(actions[0], {}, {}, (float(done), 0.0), done, False, episode if done else None)]

    def close(self) -> None:
        pass


class _Simulator:
    def __init__(self) -> None:
        self.sessions: dict[int, _Session] = {}

    def open_evaluation(self, case: dict, seed: int) -> _Session:
        self.sessions[case["task_id"]] = _Session(case)
        return self.sessions[case["task_id"]]


def _evaluate(cases: list[dict], *, version: int = 3) -> tuple[_ChunkRollout, _Simulator, dict]:
    rollout, simulator = _ChunkRollout(weight_version=version), _Simulator()
    policy = EvaluationRollout(rollout, version=version, seed_for=_case_seed)
    result = evaluate_episodes(simulator, policy, cases=cases, version=version, seed=7, decisions=4)
    return rollout, simulator, result


def test_a_chunk_rollout_closes_the_fixed_case_loop():
    cases = [{"task_id": 0, "init_state_id": 0}, {"task_id": 2, "init_state_id": 0}]
    rollout, simulator, result = _evaluate(cases)

    assert rollout.seeds == [7, 207, 208, 209]
    assert [row["success"] for row in result["episodes"]] == [True, True]
    np.testing.assert_array_equal(simulator.sessions[2].applied[-1], np.full((2, 7), 209.0, dtype=np.float32))


def test_a_case_draws_the_same_seeds_whatever_ran_before_it():
    """A preceding case that consumes more decisions must not shift the next case's seeds."""
    alone = _evaluate([{"task_id": 1, "init_state_id": 0}])[1].sessions[1].applied
    after = _evaluate([{"task_id": 2, "init_state_id": 0}, {"task_id": 1, "init_state_id": 0}])[1].sessions[1].applied

    np.testing.assert_array_equal(np.stack(alone), np.stack(after))


def test_a_rollout_serving_other_weights_is_refused_before_evaluation():
    with pytest.raises(ValueError, match="differs from the rollout's weight_version 2"):
        EvaluationRollout(_ChunkRollout(weight_version=2), version=3, seed_for=_case_seed)


@pytest.mark.parametrize("served", [3.0, True])
def test_a_weight_version_that_only_compares_equal_is_refused(served):
    rollout = _ChunkRollout(weight_version=served)  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="differs from the rollout's weight_version"):
        EvaluationRollout(rollout, version=int(served), seed_for=_case_seed)


def test_a_rollout_whose_weights_move_after_construction_is_refused_before_the_model_runs():
    rollout = _ChunkRollout(weight_version=3)
    policy = EvaluationRollout(rollout, version=3, seed_for=_case_seed)
    rollout.weight_version = 4
    with pytest.raises(ValueError, match="differs from the rollout's weight_version 4"):
        policy.act([{}], context={"policy_version": 3, "seed": 7, "case": {"task_id": 0}, "decision": 0})
    assert rollout.seeds == []


def test_a_different_policy_version_is_refused_before_the_model_runs():
    rollout = _ChunkRollout(weight_version=3)
    with pytest.raises(ValueError, match="policy version 4"):
        EvaluationRollout(rollout, version=3, seed_for=_case_seed).act([{}], context={"policy_version": 4})
    assert rollout.seeds == []


@pytest.mark.parametrize("version", [-1, 1.0, True])
def test_an_invalid_version_is_refused(version):
    with pytest.raises(ValueError, match="nonnegative integer"):
        EvaluationRollout(_ChunkRollout(), version=version, seed_for=_case_seed)


def test_evaluation_refuses_feedback():
    with pytest.raises(RuntimeError, match="does not accept environment feedback"):
        EvaluationRollout(_ChunkRollout(), version=0, seed_for=_case_seed).feedback([{}], context={})


def _row(task_id: int, steps: int = 32) -> dict:
    return {"task_id": task_id, "init_state_id": 0, "success": True, "steps": steps, "return": 1.0}


def test_a_libero_subset_is_scored_only_when_requested():
    manifest = fixed_manifest("eval")
    rows = [_row(0), _row(1)]

    with pytest.raises(ValueError, match="inventory"):
        validated_episodes(rows, manifest)
    episodes = validated_episodes(rows, manifest, require_complete=False)

    assert [episode.case_id for episode in episodes] == ["libero_spatial/0/0", "libero_spatial/1/0"]


@pytest.mark.parametrize(
    "rows",
    [
        pytest.param([], id="empty"),
        pytest.param([_row(0), _row(0)], id="duplicate"),
        pytest.param([{**_row(0), "init_state_id": 49}], id="outside-the-manifest"),
        pytest.param([_row(0, steps=31)], id="partial-chunk"),
    ],
)
def test_a_libero_subset_keeps_the_inventory_and_episode_checks(rows):
    with pytest.raises(ValueError):
        validated_episodes(rows, fixed_manifest("eval"), require_complete=False)
