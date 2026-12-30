# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""GR00T-N1.7 behind ``embodied/rollout.py::Rollout``: the pinned contract, and the closed loop.

Three things, and the first two are why this file is named in
``embodied/rollouts/gr00t.py``'s docstring:

*The constants.* ``GR00T_ACTION_DIM`` and ``GR00T_EXECUTION_HORIZON`` are RESTATED in the
rollout module so it imports free -- ``configs/gr00t_n1d7_droid.py`` pulls
``algorithm.flow_bc``, and the registry's value is that naming a rollout costs no engine.
Restating is only safe if something compares the copies, which is
:func:`test_the_restated_constants_match_the_recipe`.

*The payload.* ``Gr00tPolicyBody._build_robot_obs`` is a standalone seam reading only
``self.config`` -- ``tests/test_roles_rollout_gr00t_body.py`` already drives it on a body built
with ``object.__new__``. So the observation this adapter forwards is handed to the REAL builder
here rather than to an assertion that restates it.

*The loop.* The real ``embodied/driver.py::run_unit`` over a stand-in simulator, with
``_build_robot_obs`` as the inspector, so a payload the production builder would reject fails
the smoke test.

**What this does NOT establish**, restating the caveat in the rollout module and in
``docs/eval/gr00t.md``: the simulator here publishes the recipe's declared env keys BECAUSE
THE TEST CONFIGURES IT TO. RoboLab requires conversion of its raw end-effector pose to
``eef_9d`` and of the default 17D output to 8D joint/gripper controls. These tests exercise
the default path, not the dedicated RoboLab conversion in ``model/gr00t/serving/robolab.py``;
no weights are loaded.

L0/CPU: the body is injected through ``OmniChunkRollout``'s ``body=`` seam. The recipe and
``model/gr00t/serving/body.py`` are imported inside the tests that need them, since neither is
needed to exercise the adapter itself.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pytest

from cosmos_framework.posttrain.embodied.embodiment import EmbodimentMap
from cosmos_framework.posttrain.embodied.rollouts.gr00t import (
    GR00T_ACTION_DIM,
    GR00T_EXECUTION_HORIZON,
    Gr00tRollout,
)
from cosmos_framework.posttrain.tests.helpers.embodied_contract_sim import (
    ObsContract,
    RecordingOmniBody,
    run_contract_unit,
)

_EXTERIOR = "observation/exterior_image_1_left"
_WRIST = "observation/wrist_image_left"
_EEF = "observation/eef_9d"
_GRIPPER = "observation/gripper_position"
_JOINTS = "observation/joint_position"

#: The recipe's own env-side keys. ``eef_9d`` and ``gripper_position`` are published as
#: UNDECLARED keys: ``EmbodimentMap`` carries one proprio key, the recipe reads three state
#: components, and ``to_policy_obs`` forwards the whole raw dict -- which is why this adapter
#: needs no embodiment of its own. See ``helpers/embodied_contract_sim.py``.
GR00T_DROID_CONTRACT = ObsContract(
    embodiment=EmbodimentMap(
        name="gr00t_droid_contract",
        cameras={"exterior": _EXTERIOR, "wrist": _WRIST},
        proprio_key=_JOINTS,
        action_dim=GR00T_ACTION_DIM,
        state_dim=7,
    ),
    camera_hw=(32, 32),
    extra_vectors={_EEF: 9, _GRIPPER: 1},
)


def _obs(task: str = "put the spoon in the drawer", **overrides: Any) -> dict:
    obs: dict[str, Any] = {
        _EXTERIOR: np.full((32, 32, 3), 3, dtype=np.uint8),
        _WRIST: np.full((32, 32, 3), 7, dtype=np.uint8),
        _EEF: np.array([0, 0, 0, 1, 0, 0, 0, 1, 0], dtype=np.float32),
        _GRIPPER: np.array([0.4], dtype=np.float32),
        _JOINTS: np.arange(7, dtype=np.float32),
        "task_name": task,
    }
    obs.update(overrides)
    return obs


def _real_builder() -> Any:
    """``Gr00tPolicyBody._build_robot_obs``, bound to the recipe, with no engine behind it.

    The same construction ``tests/test_roles_rollout_gr00t_body.py`` uses, and the reason the
    adapter can be checked against production code instead of a transcription of it.
    """
    from cosmos_framework.posttrain.configs.gr00t_n1d7_droid import make_model_config
    from cosmos_framework.posttrain.model.gr00t.serving.body import Gr00tPolicyBody

    body = object.__new__(Gr00tPolicyBody)
    # `prompt_key` is the one field the adapter overrides: the driver names the instruction
    # `task_name` (`embodiment.to_policy_obs`) while the config defaults to "prompt".
    body.config = make_model_config(prompt_key="task_name")
    return body


def _rollout(*, rows: int = GR00T_EXECUTION_HORIZON, inspect: Any = None) -> tuple[Gr00tRollout, RecordingOmniBody]:
    body = RecordingOmniBody(action_dim=GR00T_ACTION_DIM, rows=rows, inspect=inspect)
    return Gr00tRollout(body=body), body


# ── the pinned contract ──────────────────────────────────────────────────────


@pytest.mark.L0
@pytest.mark.CPU
def test_the_restated_constants_match_the_recipe() -> None:
    """``embodied/rollouts/gr00t.py`` restates these so it imports free; this is what stops them drifting."""
    from cosmos_framework.posttrain.configs.gr00t_n1d7_droid import make_model_config

    config = make_model_config()
    assert GR00T_ACTION_DIM == config.action_dim
    assert GR00T_EXECUTION_HORIZON == config.execution_horizon


@pytest.mark.L0
@pytest.mark.CPU
def test_the_registry_name_resolves_without_an_engine() -> None:
    """``build_rollout`` finds the module by NAME -- ``rollouts/gr00t.py`` -> ``"gr00t"``.

    Worth a test because the lazy ``__import__`` means a renamed module fails only at bind
    time, inside a Ray actor constructor, as "no rollout named 'gr00t'".
    """
    from cosmos_framework.posttrain.embodied.registry import build_rollout

    rollout = build_rollout("gr00t", body=RecordingOmniBody(action_dim=GR00T_ACTION_DIM, rows=8))
    assert isinstance(rollout, Gr00tRollout)


class _ConfigBody:
    """Stands in for ``Gr00tPolicyBody``: records the recipe config and emits its execution horizon."""

    def __init__(self, config: Any, **_kwargs: Any) -> None:
        self.config = config

    def infer_batch(self, obs_list: Sequence[Mapping[str, Any]], **_kwargs: Any) -> list[dict[str, np.ndarray]]:
        rows = int(self.config.execution_horizon)
        return [{"action": np.ones((rows, GR00T_ACTION_DIM), dtype=np.float32)} for _ in obs_list]  # [H, D]


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("execution_horizon", [4, 16])
def test_execution_horizon_configures_the_body_and_the_reported_horizon(
    execution_horizon: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``execution_horizon`` is a recipe override, not a slice of the default eight-row chunk.

    A smaller value must shorten what the body emits and what ``describe()`` reports before the
    first inference. A larger value still inside ``training_prefix`` must lengthen both. Either
    one left on ``OmniChunkRollout`` would leave the recipe at eight rows.
    """
    import cosmos_framework.posttrain.model.gr00t.serving.body as body_mod

    monkeypatch.setattr(body_mod, "Gr00tPolicyBody", _ConfigBody)
    from cosmos_framework.posttrain.embodied.registry import build_rollout

    rollout = build_rollout("gr00t", execution_horizon=execution_horizon, denoising_steps=2)
    config = rollout._body.config

    assert config.execution_horizon == execution_horizon
    assert config.denoising_steps == 2
    assert config.execution_horizon <= config.training_prefix <= config.model_action_horizon
    assert rollout.describe().horizon == execution_horizon
    (chunk,) = rollout.act([_obs()])
    assert chunk.shape == (execution_horizon, GR00T_ACTION_DIM)  # [H, D]
    assert rollout.describe().horizon == execution_horizon


@pytest.mark.L0
@pytest.mark.CPU
def test_an_illegal_execution_horizon_fails_in_the_recipe() -> None:
    """The ordering check runs while the body is built, not after a default chunk has been served."""
    from cosmos_framework.posttrain.embodied.registry import build_rollout

    with pytest.raises(ValueError, match="execution_horizon <= training_prefix"):
        build_rollout("gr00t", execution_horizon=999)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("execution_horizon", [16.5, 8.0, "8", True])
def test_a_non_integer_execution_horizon_is_rejected_not_truncated(execution_horizon: Any) -> None:
    """Coercing 16.5 to 16 would silently change the replanning cadence and skip the recipe check."""
    from cosmos_framework.posttrain.embodied.registry import build_rollout

    with pytest.raises(TypeError, match="execution_horizon must be an integer"):
        build_rollout("gr00t", execution_horizon=execution_horizon)


@pytest.mark.L0
@pytest.mark.CPU
def test_describe_reports_the_execution_horizon_not_the_model_horizon() -> None:
    """The body truncates to ``execution_horizon`` before the chunk reaches the adapter.

    Reporting the 40-row ``model_action_horizon`` would both misdescribe the array ``act``
    returns and misstate the closed-loop cadence, since the driver re-queries on exactly the
    rows it was given.
    """
    from cosmos_framework.posttrain.configs.gr00t_n1d7_droid import make_model_config

    config = make_model_config()
    rollout, _ = _rollout()
    info = rollout.describe()

    assert info.horizon == config.execution_horizon
    assert info.horizon < config.model_action_horizon
    assert (info.action_dim, info.embodiment, info.name) == (17, "droid", "gr00t-n1.7:droid")


# ── the observation payload ──────────────────────────────────────────────────


@pytest.mark.L0
@pytest.mark.CPU
def test_the_forwarded_observation_is_consumed_by_the_real_builder() -> None:
    """The adapter does not map cameras or state; ``Gr00tPolicyBody`` owns that and validates it.

    So the assertion is on the REAL builder's output: if the adapter dropped a key, renamed
    one, or handed over something that is not a mapping, this raises from production code.
    """
    builder = _real_builder()
    built: list[tuple[dict, str]] = []
    rollout, _ = _rollout(inspect=lambda batch: built.append(builder._build_robot_obs([dict(o) for o in batch])))

    rollout.act([_obs(), _obs("close the drawer")])

    (robot_obs, _first_prompt), *rest = built
    assert rest == []
    assert set(robot_obs["video"]) == {"exterior_image_1_left", "wrist_image_left"}
    for value in robot_obs["video"].values():
        assert value.shape == (2, 1, 32, 32, 3)  # [B, T=1, H, W, C]
    assert set(robot_obs["state"]) == {"eef_9d", "gripper_position", "joint_position"}
    assert robot_obs["state"]["joint_position"].shape == (2, 1, 7)
    assert robot_obs["language"]["annotation.language.language_instruction"] == [
        ["put the spoon in the drawer"],
        ["close the drawer"],
    ]


@pytest.mark.L0
@pytest.mark.CPU
def test_the_driver_payload_is_not_shared_with_the_body() -> None:
    """A body that mutated its input would otherwise reach back into the observation the sink records."""
    rollout, body = _rollout()
    obs = _obs()
    rollout.act([obs])

    (sent,) = body.batches[0]
    assert sent is not obs
    assert set(sent) == set(obs)


@pytest.mark.L0
@pytest.mark.CPU
def test_a_missing_recipe_key_fails_in_the_builder_naming_the_env_key() -> None:
    """The adapter forwards whatever the sim sent, so the recipe's own error is the one a reader gets.

    That is the intended division: ``camera_map`` / ``state_map`` are the mapping, and a
    simulator that does not publish those keys is the embodiment gap ``docs/eval/gr00t.md``
    describes -- not something the adapter can paper over.
    """
    builder = _real_builder()
    obs = _obs()
    del obs[_EEF]
    with pytest.raises(KeyError) as excinfo:
        builder._build_robot_obs([obs])
    message = str(excinfo.value)
    assert _EEF in message and "gr00t.camera_map / gr00t.state_map" in message


# ── the closed loop ─────────────────────────────────────────────────────────


@pytest.mark.L0
@pytest.mark.CPU
def test_the_closed_loop_runs_with_the_real_builder_vetting_every_request() -> None:
    """The end-to-end smoke test: real ``run_unit``, real observation builder, no engine.

    ``max_steps=20`` against the 8-row execution horizon forces three re-plans per lane, which
    is what makes this a test of the cadence rather than of a single inference.
    """
    builder = _real_builder()
    seen: list[Sequence[Mapping[str, Any]]] = []

    def inspect(batch: Sequence[Mapping[str, Any]]) -> None:
        builder._build_robot_obs([dict(obs) for obs in batch])
        seen.append(batch)

    rollout, body = _rollout(inspect=inspect)
    result, sim = run_contract_unit(
        rollout,
        GR00T_DROID_CONTRACT,
        task="put the spoon in the drawer",
        episodes=2,
        lanes=2,
        max_steps=20,
    )

    assert result.error is None, result.error
    assert [ep.steps for ep in result.episodes] == [20, 20]

    # 20 steps / 8 rows -> 3 requests, the last one only partly consumed.
    assert body.calls == 3
    assert len(seen) == 3
    assert body.seeds == [0, 1, 2]

    # 2 lanes x 20 steps, every row 17 wide. `ContractSession.step` raises on any other width.
    assert len(sim.applied) == 40
    assert all(row.shape == (GR00T_ACTION_DIM,) for _, row in sim.applied)


@pytest.mark.L0
@pytest.mark.CPU
def test_the_task_instruction_reaches_the_policy_from_the_work_unit() -> None:
    """``run_unit`` builds the payload with ``task=unit.scenario["task"]``; the adapter reads ``task_name``."""
    rollout, body = _rollout(rows=1)
    result, _ = run_contract_unit(
        rollout,
        GR00T_DROID_CONTRACT,
        task="open the top drawer",
        episodes=1,
        lanes=1,
        max_steps=3,
    )
    assert result.error is None, result.error
    assert {obs["task_name"] for batch in body.batches for obs in batch} == {"open the top drawer"}
