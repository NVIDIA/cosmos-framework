# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""A closed loop for the vLLM-Omni rollout adapters, with no engine and no checkpoint.

``embodied/rollouts/{pi05,gr00t}.py`` sit between two things this venv cannot have: a
vLLM-Omni engine on one side and a simulator on the other. Both sides are Protocols, so both
can be stood in for -- and the thing BETWEEN them, ``driver.run_unit``, is then the real
production loop rather than a re-implementation of it. That is the whole point of this module:
the observe -> act -> observe cycle under test is the one that ships.

Three pieces:

:class:`ObsContract` + :class:`ContractSimulator`
    A simulator that publishes exactly the observation keys a model's recipe declares. Not a
    second ``sims/example.py``: that one hardcodes one 7-wide embodiment, and the two models
    here disagree on state width (π0.5 reads 8) and on key names, so the contract has to be a
    parameter. It also records every action the loop applies, which is what makes "the right
    actions reached the simulator" assertable rather than inferred from a green run.

:class:`RecordingOmniBody`
    Stands in for ``roles/rollout/vllm_omni.py::OmniPolicyBody`` on its ``infer_batch``
    contract, recording what the adapter sent and returning a chunk derived from the seed.

:func:`run_contract_unit`
    Wires the two into ``driver.run_unit``.

**Undeclared observation keys are deliberate and load-bearing.** ``EmbodimentMap`` declares
cameras and ONE proprio key, but GR00T's recipe reads three state components
(``eef_9d``, ``gripper_position``, ``joint_position``). ``embodiment.to_policy_obs`` forwards
the whole raw dict and adds ``task_name``, so keys the embodiment does not declare still reach
the policy -- ``check_obs`` only requires that the declared ones are present. :attr:`ObsContract.
extra_vectors` is how a recipe's extra state components get published, and the fact that this
works is the reason the GR00T adapter does not need an embodiment of its own.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from cosmos_framework.posttrain.embodied.embodiment import EmbodimentMap, to_sim_obs
from cosmos_framework.posttrain.embodied.sim import SimCapabilities, SimProtocolError, StepOut
from cosmos_framework.posttrain.embodied.unit import EpisodeKey, Outcome, WorkUnit


@dataclass(frozen=True)
class ObsContract:
    """Exactly what one lane's observation carries, every step."""

    embodiment: EmbodimentMap
    camera_hw: tuple[int, int] = (64, 64)
    #: Raw key -> width, for state components the embodiment does not declare. See the module
    #: docstring for why these reach the policy anyway.
    extra_vectors: Mapping[str, int] = field(default_factory=dict)

    def observation(self, *, seed: int, step: int) -> dict[str, np.ndarray]:
        """The raw flattened observation for one lane at one step.

        Keyed off ``(seed, step)`` so a lane's stream is reproducible AND advances -- a
        constant observation would let an adapter that caches its input pass every test here.
        Cameras are ``uint8`` and state is ``float32`` because both models refuse anything
        else rather than casting (``Gr00tPolicyBody._require_image``,
        ``Pi05Processor.encode``), so emitting a float camera would test the refusal path on
        every step instead of the loop.
        """
        rng = np.random.default_rng((seed, step))
        height, width = self.camera_hw
        obs: dict[str, np.ndarray] = {
            key: rng.integers(0, 256, (height, width, 3), dtype=np.uint8) for key in self.embodiment.cameras.values()
        }
        obs[self.embodiment.proprio_key] = rng.standard_normal(self.embodiment.state_dim).astype(np.float32)
        for key, size in self.extra_vectors.items():
            obs[key] = rng.standard_normal(int(size)).astype(np.float32)
        return obs


class ContractSession:
    """One turn's worth of lanes over :class:`ObsContract`.

    Follows ``sims/example.py::ExampleSession`` on the parts that are protocol rather than
    taste -- nothing bound in ``__init__``, ``n_lanes`` describing the CURRENT turn,
    ``observe()`` returning the cached object ``step()`` emitted, the outcome latched when the
    episode ends. Those are ``sim.SimSession``'s invariants and an adapter test that broke
    them would be exercising a loop the driver never runs.
    """

    def __init__(
        self,
        unit: WorkUnit,
        *,
        contract: ObsContract,
        n_lanes: int,
        max_steps: int,
        generation: int,
        success_after: int | None,
        applied: list[tuple[int, np.ndarray]],
    ) -> None:
        self._contract = contract
        self._max_steps = max_steps
        self._generation = generation
        self._success_after = success_after
        #: Shared with the simulator so the record outlives `close()`; the driver closes the
        #: session in a `finally`, and a test that has to keep the session alive to read what
        #: happened would be asserting against a loop that had not finished.
        self._applied = applied
        width = max(1, n_lanes)
        eps = list(unit.episodes)
        self._turns = [tuple(eps[i : i + width]) for i in range(0, len(eps), width)]
        self._turn = -1
        self._bound: tuple[EpisodeKey, ...] = ()
        self._obs_cache: dict[int, Any] = {}
        self._steps: dict[int, int] = {}
        self._done: dict[int, bool] = {}
        self._outcome: dict[int, Outcome | None] = {}
        self._closed = False

    @property
    def n_lanes(self) -> int:
        return len(self._bound)

    @property
    def generation(self) -> int:
        return self._generation

    def _check_open(self) -> None:
        if self._closed:
            raise SimProtocolError("session is closed")

    def lane_key(self, lane: int) -> EpisodeKey:
        self._check_open()
        return self._bound[lane]

    def _render(self, lane: int) -> Any:
        obs = to_sim_obs(self._contract.observation(seed=self._bound[lane].seed, step=self._steps[lane]))
        self._obs_cache[lane] = obs
        return obs

    def observe(self, lanes: Sequence[int]) -> list[Any]:
        self._check_open()
        return [self._obs_cache[lane] for lane in lanes]

    def dropped_obs_keys(self) -> tuple[str, ...]:
        return ()

    def step(self, actions: Mapping[int, Any], *, render: bool = True) -> list[StepOut]:
        """Apply one action row per lane, recording each.

        The width check RAISES rather than recording and moving on. A chunk of the wrong width
        is refused by ``OmniChunkRollout._chunk`` on the way out of the adapter, so a
        simulator that accepted one here would let that refusal be deleted without a test
        going red -- the loop would still run, applying actions that mean different joints.
        """
        self._check_open()
        del render
        outs = []
        for lane in sorted(actions):
            row = np.asarray(actions[lane])
            expected = self._contract.embodiment.action_dim
            if row.shape != (expected,):
                raise SimProtocolError(
                    f"lane {lane} was handed an action of shape {row.shape}; embodiment "
                    f"{self._contract.embodiment.name!r} declares action_dim={expected}"
                )
            self._applied.append((lane, row))
            self._steps[lane] += 1
            truncated = self._steps[lane] >= self._max_steps
            terminated = self._success_after is not None and self._steps[lane] >= self._success_after
            self._done[lane] = terminated or truncated
            if self._done[lane] and self._outcome[lane] is None:
                self._outcome[lane] = Outcome.SUCCESS if terminated else Outcome.FAILURE
            outs.append(
                StepOut(
                    lane=lane,
                    obs=self._render(lane),
                    reward=1.0 if terminated else 0.0,
                    terminated=terminated,
                    truncated=truncated and not terminated,
                )
            )
        return outs

    def done(self, lane: int) -> bool:
        self._check_open()
        return self._done[lane]

    def outcome(self, lane: int) -> Outcome:
        self._check_open()
        return self._outcome[lane] or Outcome.FAILURE

    def metrics(self, lane: int) -> dict:
        return {"steps": self._steps[lane]}

    def advance_turn(self) -> bool:
        self._check_open()
        self._turn += 1
        if self._turn >= len(self._turns):
            self._bound = ()
            return False
        self._bound = self._turns[self._turn]
        self._steps = {i: 0 for i in range(len(self._bound))}
        self._done = dict.fromkeys(self._steps, False)
        self._outcome = dict.fromkeys(self._steps, None)
        self._obs_cache = {}
        for lane in range(len(self._bound)):
            self._render(lane)
        return True

    def close(self) -> None:
        self._closed = True
        self._bound = ()
        self._obs_cache = {}


class ContractSimulator:
    """``sim.Simulator`` over an :class:`ObsContract`. Registered nowhere -- see :func:`run_contract_unit`."""

    def __init__(
        self,
        contract: ObsContract,
        *,
        n_lanes: int = 1,
        max_steps: int = 8,
        success_after: int | None = None,
    ) -> None:
        self._contract = contract
        self._n_lanes = n_lanes
        self._max_steps = max_steps
        self._success_after = success_after
        self._generation = 0
        #: Every ``(lane, action)`` the loop applied, in order, across every turn.
        self.applied: list[tuple[int, np.ndarray]] = []

    def capabilities(self) -> SimCapabilities:
        emb = self._contract.embodiment
        return SimCapabilities(
            protocol_version=1,
            backend="contract",
            backend_version="0",
            embodiment=emb.name,
            max_lanes=self._n_lanes,
            camera_shapes=dict.fromkeys(emb.cameras, self._contract.camera_hw),
            proprio_width=emb.state_dim,
        )

    def probe(self) -> None:
        pass

    def open(self, unit: WorkUnit) -> ContractSession:
        self._generation += 1
        return ContractSession(
            unit,
            contract=self._contract,
            n_lanes=self._n_lanes,
            max_steps=self._max_steps,
            generation=self._generation,
            success_after=self._success_after,
            applied=self.applied,
        )

    def wants_restart(self) -> bool:
        return False

    def gpu_uuid(self) -> str | None:
        return None

    def close(self) -> None:
        pass


class RecordingOmniBody:
    """Stands in for ``OmniPolicyBody`` on the ``infer_batch`` contract, and records the call.

    Signature copied from ``roles/rollout/vllm_omni.py::OmniPolicyBody.infer_batch`` --
    ``(obs_list, *, seed, weight_version, sampling_mode)`` -- so a change to that contract
    breaks these tests at the call, which is the point of standing in for it rather than
    accepting ``**kwargs``.

    **The seed is required, not defaulted**, mirroring the real π0.5 body's refusal of a
    non-integer seed. ``OmniChunkRollout`` passing a seed is a claim this makes testable:
    without this check, an adapter that stopped seeding would still produce a green run.
    """

    def __init__(
        self,
        *,
        action_dim: int,
        rows: int,
        inspect: Callable[[Sequence[Mapping[str, Any]]], Any] | None = None,
        wrap: bool = True,
    ) -> None:
        self._action_dim = int(action_dim)
        self._rows = int(rows)
        #: Called with the whole batch the adapter built, BEFORE any chunk is returned. The
        #: GR00T tests pass the real ``Gr00tPolicyBody._build_robot_obs`` here, so the payload
        #: the adapter forwards is consumed by production code rather than by an assertion
        #: that restates production code.
        self._inspect = inspect
        #: Whether to return ``{"action": chunk}`` or the bare array. Both shapes are live --
        #: ``Gr00tPolicyBody`` returns dicts, some OSS paths return arrays -- and
        #: ``OmniChunkRollout._chunk`` accepts either.
        self._wrap = wrap
        #: One entry per ``infer_batch`` call, in order.
        self.batches: list[list[Mapping[str, Any]]] = []
        self.seeds: list[Any] = []
        self.weight_versions: list[Any] = []
        #: ``"default"`` when the caller sent none, the real body's default.
        self.sampling_modes: list[str] = []

    @property
    def calls(self) -> int:
        return len(self.batches)

    def infer_batch(
        self,
        obs_list: Sequence[Mapping[str, Any]],
        *,
        seed: Any = None,
        weight_version: Any = None,
        sampling_mode: str = "default",
    ) -> list[Any]:
        if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
            raise ValueError(f"this body requires an explicit nonnegative integer seed, got {seed!r}")
        self.batches.append([dict(obs) for obs in obs_list])
        self.seeds.append(seed)
        self.weight_versions.append(weight_version)
        self.sampling_modes.append(sampling_mode)
        if self._inspect is not None:
            self._inspect(obs_list)
        chunks = [
            np.random.default_rng((seed, index)).standard_normal((self._rows, self._action_dim)).astype(np.float32)
            for index in range(len(obs_list))
        ]
        return [{"action": chunk} for chunk in chunks] if self._wrap else chunks


def run_contract_unit(
    rollout: Any,
    contract: ObsContract,
    *,
    task: str,
    episodes: int = 2,
    lanes: int = 2,
    max_steps: int = 8,
    success_after: int | None = None,
) -> tuple[Any, ContractSimulator]:
    """Drive ``rollout`` through the real ``driver.run_unit``. Returns ``(UnitResult, simulator)``.

    The embodiment is passed to ``run_unit`` as an object and never registered. ``MAPS`` is
    process-global and ``register_embodiment`` refuses a name that is already taken by a
    different map, so a test helper that registered one would leak a name into every other
    test in the session for no benefit -- ``run_unit`` takes the map directly and nothing in
    the loop resolves it by name.
    """
    from cosmos_framework.posttrain.embodied.driver import run_unit
    from cosmos_framework.posttrain.embodied.registry import build_sink

    sim = ContractSimulator(contract, n_lanes=lanes, max_steps=max_steps, success_after=success_after)
    unit = WorkUnit.make(
        suite="contract",
        # `task` and `max_steps` are the two keys the DRIVER itself reads -- the first for the
        # policy-side observation, the second as the truncation budget the session honours.
        scenario={"task": task, "max_steps": max_steps},
        episodes=tuple(EpisodeKey(suite="contract", task=task, instance=i, seed=1000 + i) for i in range(episodes)),
        est_minutes=0.01,
    )
    return run_unit(unit, sim, rollout, build_sink("null"), contract.embodiment), sim
