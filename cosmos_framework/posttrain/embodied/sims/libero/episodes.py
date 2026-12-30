# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Episode-work-unit LIBERO sessions over the same native executor as training."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np

from cosmos_framework.posttrain.embodied.embodiment import to_sim_obs
from cosmos_framework.posttrain.embodied.sim import SimProtocolError, StepOut
from cosmos_framework.posttrain.embodied.unit import EpisodeKey, Outcome, WorkUnit
from cosmos_framework.posttrain.schema.trajectory import ObsBundle

if TYPE_CHECKING:
    from cosmos_framework.posttrain.embodied.sims.libero.runtime import LiberoChunkSession, LiberoSimulator


class LiberoEpisodeSession:
    def __init__(self, simulator: LiberoSimulator, unit: WorkUnit, *, generation: int) -> None:
        if unit.suite != simulator.suite or int(unit.scenario["max_steps"]) != simulator.max_steps:
            raise SimProtocolError("LIBERO unit suite/step budget differs from its execution protocol")
        if unit.scenario.get("execution_profile") != simulator.execution_profile:
            raise SimProtocolError("LIBERO unit execution profile differs from the simulator")
        if unit.scenario.get("action_horizon") != simulator.execution_horizon:
            raise SimProtocolError("LIBERO replan cadence differs from its execution protocol")
        self._sim: LiberoSimulator = simulator
        self._unit: WorkUnit = unit
        self.generation: int = generation
        self._offset: int = 0
        self._closed: bool = False
        self._keys: tuple[EpisodeKey, ...] = ()
        self._native: list[LiberoChunkSession] = []
        self._obs: list[ObsBundle] = []
        self._steps: list[int] = []
        self._success: list[bool] = []
        self._returns: list[float] = []
        self._outcomes: dict[int, Outcome] = {}
        self._metrics: dict[int, dict[str, Any]] = {}

    @property
    def n_lanes(self) -> int:
        return len(self._keys)

    def _validate_session_and_lane(self, lane: int | None = None) -> None:
        if self._closed:
            raise SimProtocolError("LIBERO episode session is closed")
        if lane is not None and not 0 <= lane < self.n_lanes:
            raise SimProtocolError(f"invalid LIBERO lane {lane}")

    def _release(self) -> None:
        sessions, self._native = self._native, []
        error: Exception | None = None
        for session in sessions:
            try:
                session.close()
            except Exception as exc:  # noqa: BLE001 -- all lane resources must be released
                error = error or exc
        if error is not None:
            raise error

    def advance_turn(self) -> bool:
        self._validate_session_and_lane()
        if self._keys and len(self._outcomes) != self.n_lanes:
            raise SimProtocolError("cannot advance LIBERO turn with live lanes")
        self._release()
        self._keys = self._unit.episodes[self._offset : self._offset + self._sim.n_lanes]
        if not self._keys:
            return False
        self._offset += len(self._keys)
        self._obs, self._outcomes, self._metrics = [], {}, {}
        self._steps, self._success = [0] * self.n_lanes, [False] * self.n_lanes
        self._returns = [0.0] * self.n_lanes
        try:
            for key in self._keys:
                native = self._sim.open_evaluation(
                    {"task_id": int(self._unit.scenario["task_id"]), "init_state_id": key.instance, "suite": key.suite},
                    key.seed,
                )
                self._native.append(native)
                self._obs.append(to_sim_obs(native.observe()[0]))
        except BaseException:
            self.close()
            raise
        return True

    def lane_key(self, lane: int) -> EpisodeKey:
        self._validate_session_and_lane(lane)
        return self._keys[lane]

    def observe(self, lanes: Sequence[int]) -> list[ObsBundle]:
        self._validate_session_and_lane()
        for lane in lanes:
            self._validate_session_and_lane(lane)
        return [self._obs[lane] for lane in lanes]

    def step(self, actions: Mapping[int, Any], *, render: bool = True) -> list[StepOut]:
        self._validate_session_and_lane()
        for lane, action in actions.items():
            self._validate_session_and_lane(lane)
            if lane in self._outcomes:
                raise SimProtocolError("cannot step a completed LIBERO lane")
            if np.asarray(action).shape != (7,) or not np.isfinite(action).all():
                raise SimProtocolError("LIBERO requires a finite action of shape [7]")
        results = []
        protocol = self._sim._protocol
        for lane, action in actions.items():
            feedback = self._native[lane].step_control([np.asarray(action)])[0]
            self._steps[lane] += 1
            if not protocol.fixed_episode or not self._success[lane]:
                self._returns[lane] += sum(feedback.rewards)
            self._success[lane] = self._success[lane] or feedback.terminated
            at_limit = self._steps[lane] >= self._sim.max_steps
            # Legacy spatial evaluation judges success at a decision boundary, whereas
            # Cosmos LIBERO-10 stops on the successful control step. Preserve both rules.
            boundary = self._steps[lane] % protocol.execution_horizon == 0
            terminal = (
                not protocol.fixed_episode
                and self._success[lane]
                and (protocol.stop_on_success or boundary or at_limit)
            )
            truncated = at_limit and not terminal
            self._obs[lane] = to_sim_obs(feedback.next_observation)
            if terminal or truncated:
                success = self._success[lane]
                self._outcomes[lane] = Outcome.SUCCESS if success else Outcome.FAILURE
                self._metrics[lane] = {
                    "success": success,
                    "return": self._returns[lane],
                    "suite": self._sim.suite,
                    "steps": self._steps[lane],
                    "task_id": int(self._unit.scenario["task_id"]),
                    "init_state_id": self._keys[lane].instance,
                    "execution_profile": self._sim.execution_profile,
                    "reset_steps": protocol.reset_steps,
                    "execution_horizon": protocol.execution_horizon,
                    "action_transform": protocol.action_transform,
                }
            results.append(StepOut(lane, self._obs[lane], float(feedback.rewards[0]), terminal, truncated))
        return results

    def done(self, lane: int) -> bool:
        self._validate_session_and_lane(lane)
        return lane in self._outcomes

    def outcome(self, lane: int) -> Outcome:
        self._validate_session_and_lane(lane)
        if lane not in self._outcomes:
            raise SimProtocolError("LIBERO episode is not terminal")
        return self._outcomes[lane]

    def metrics(self, lane: int) -> Mapping[str, Any]:
        self.outcome(lane)
        return copy.deepcopy(self._metrics[lane])

    def dropped_obs_keys(self) -> tuple[str, ...]:
        self._validate_session_and_lane()
        return ()

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                self._release()
            finally:
                self._keys, self._obs = (), []
