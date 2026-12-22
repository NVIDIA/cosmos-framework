# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Episode and chunk interfaces share control semantics; these tests do not load physics."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from cosmos_framework.posttrain.embodied.driver import run_unit
from cosmos_framework.posttrain.embodied.embodiment import get_embodiment
from cosmos_framework.posttrain.embodied.rollouts.zero import ZeroRollout
from cosmos_framework.posttrain.embodied.sim import SimProtocolError
from cosmos_framework.posttrain.embodied.sims.libero.protocol import LiberoCase, execution_protocol
from cosmos_framework.posttrain.embodied.sims.libero.runtime import LiberoChunkSession, LiberoSimulator
from cosmos_framework.posttrain.embodied.sims.libero.tasks import build_work_units
from cosmos_framework.posttrain.embodied.sinks.null import NullSink
from cosmos_framework.posttrain.embodied.unit import Outcome

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


class CountingPhysics:
    def __init__(self, success_at: int | None) -> None:
        self.steps: int = 0
        self.success_at: int | None = success_at
        self.commands: list[np.ndarray] = []
        self.closed: bool = False

    def step(self, action: np.ndarray) -> tuple[dict, float, bool, dict]:
        self.commands.append(action.copy())
        self.steps += 1
        success = self.check_success()
        return {"step": self.steps}, float(success), success, {}

    def check_success(self) -> bool:
        return self.steps == self.success_at

    def close(self) -> None:
        self.closed = True


def observation(raw: dict, prompt: str) -> dict:
    return {
        "state": np.full(8, raw["step"], dtype=np.float32),
        "prompt": prompt,
        "image": np.zeros((4, 4, 3), dtype=np.uint8),
        "wrist_image": np.zeros((4, 4, 3), dtype=np.uint8),
    }


def executor(suite: str, profile: str, success_at: int | None) -> LiberoChunkSession:
    session = object.__new__(LiberoChunkSession)
    session.n_lanes, session.lane_offset, session.session_id = 1, 0, "controlled-physics"
    session.suite, session._protocol = suite, execution_protocol(suite, profile)
    session.execution_horizon, session.max_steps = (
        session._protocol.execution_horizon,
        session._protocol.max_episode_steps,
    )
    session._success_once, session._closed, session._auto_reset = [False], False, False
    session._envs = [CountingPhysics(success_at)]
    session._steps, session._decisions, session._previous_reward, session._returns = [0], [0], [0.0], [0.0]
    session._tasks, session._init_states, session._episodes = [0], [0], [0]
    session._vector = None
    session._observations = [observation({"step": 0}, "test instruction")]
    session._suite = SimpleNamespace(get_task=lambda _: SimpleNamespace(language="test instruction"))
    return session


@pytest.mark.parametrize("profile", ["default", "cosmos_libero10_sft"])
def test_single_step_preserves_chunk_action_conversion(profile: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(LiberoChunkSession, "_observation", staticmethod(observation))
    chunk, steps = executor("libero_10", profile, None), executor("libero_10", profile, None)
    actions = np.random.default_rng(2).uniform(-1, 1, (chunk.execution_horizon, 7)).astype(np.float32)
    result = chunk.step_chunk([actions])[0]
    rewards = [steps.step_control([action])[0].rewards[0] for action in actions]
    np.testing.assert_array_equal(chunk._envs[0].commands, steps._envs[0].commands)
    np.testing.assert_array_equal(result.next_observation["state"], steps.observe()[0]["state"])
    assert list(result.rewards) == rewards
    assert steps._envs[0].steps == len(actions)


@pytest.mark.parametrize(
    "suite,profile,expected_steps",
    [
        ("libero_10", "cosmos_libero10_sft", 3),
        ("libero_spatial", "default", 16),
    ],
)
def test_session_caches_observations_and_preserves_success_timing(
    suite: str,
    profile: str,
    expected_steps: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(LiberoChunkSession, "_observation", staticmethod(observation))
    monkeypatch.setattr(LiberoSimulator, "probe", lambda _: None)
    protocol = execution_protocol(suite, profile)
    sim = LiberoSimulator(
        embodiment="libero_sim",
        suite=suite,
        execution_profile=profile,
        n_lanes=1,
        max_steps=protocol.max_episode_steps,
        execution_horizon=protocol.execution_horizon,
    )
    native = executor(suite, profile, 3)
    physics = native._envs[0]
    monkeypatch.setattr(sim, "open_evaluation", lambda case, seed: native)
    unit = build_work_units([LiberoCase(0, 0, suite)], seed=0, execution_profile=profile)[0]
    session = sim.open(unit)
    assert session.advance_turn()
    assert session.observe([0])[0] is session.observe([0])[0]
    for _ in range(expected_steps):
        out = session.step({0: np.zeros(7)})[0]
        assert out.obs is session.observe([0])[0]
    assert session.done(0) and session.outcome(0) == Outcome.SUCCESS
    assert physics.steps == expected_steps
    assert session.step({}) == []
    with pytest.raises(SimProtocolError, match="completed"):
        session.step({0: np.zeros(7)})
    session.close()
    assert physics.closed
    with pytest.raises(SimProtocolError, match="closed"):
        session.observe([])


def test_standard_driver_runs_all_libero_cases(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(LiberoChunkSession, "_observation", staticmethod(observation))
    monkeypatch.setattr(LiberoSimulator, "probe", lambda _: None)
    profile, suite = "cosmos_libero10_sft", "libero_10"
    protocol = execution_protocol(suite, profile)
    sim = LiberoSimulator(
        embodiment="libero_sim",
        suite=suite,
        execution_profile=profile,
        n_lanes=2,
        max_steps=protocol.max_episode_steps,
        execution_horizon=protocol.execution_horizon,
    )
    physics: list[CountingPhysics] = []

    def make(case: dict[str, Any], seed: int) -> LiberoChunkSession:
        native = executor(suite, profile, 3 if case["init_state_id"] % 2 == 0 else None)
        physics.append(native._envs[0])
        return native

    monkeypatch.setattr(sim, "open_evaluation", make)
    unit = build_work_units([LiberoCase(0, i, suite) for i in range(3)], seed=0, execution_profile=profile, n_lanes=2)[
        0
    ]
    result = run_unit(unit, sim, ZeroRollout(7, 16, embodiment="libero_sim"), NullSink(), get_embodiment("libero_sim"))
    assert result.error is None
    assert [ep.steps for ep in result.episodes] == [3, protocol.max_episode_steps, 3]
    assert [ep.outcome for ep in result.episodes] == [Outcome.SUCCESS, Outcome.FAILURE, Outcome.SUCCESS]
    assert all(env.closed for env in physics)
