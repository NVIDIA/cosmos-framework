# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""π0.5 behind ``embodied/rollout.py::Rollout``: the observation mapping, and the closed loop.

Two halves:

*The mapping.* ``embodied/rollouts/pi05.py`` turns the driver's flattened observation into the
four fields ``model/pi05/processing.py::Pi05Processor.encode`` validates. Every case below is
a property ``encode`` asserts a layer later, where the error names a tensor rather than an
observation key -- so the point of checking it here is the error, not the refusal.

*The loop.* ``test_the_closed_loop_runs...`` drives the real ``embodied/driver.py::run_unit``
over a stand-in simulator and a stand-in body, so the observe -> act -> observe cycle under
test is the production one.

**What this does NOT establish.** No weights are loaded; ``Pi05PolicyBody`` needs a vLLM-Omni
engine, a GPU and the staged RLinf checkpoint. These tests say the adapter builds a payload
π0.5's processor accepts and that the driver round-trips it; they say nothing about the
policy's behaviour, and a real-weight smoke test remains unrun.

L0/CPU throughout: the body is injected through ``OmniChunkRollout``'s documented ``body=``
seam, so nothing here imports torch or vLLM-Omni -- except the one sampling-mode test that
hands the adapter's mode to the real ``Pi05PolicyBody``, which skips without torch.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from cosmos_framework.posttrain.embodied.embodiment import EmbodimentMap
from cosmos_framework.posttrain.embodied.rollouts.pi05 import (
    PI05_ACTION_DIM,
    PI05_STATE_DIM,
    Pi05Rollout,
)
from cosmos_framework.posttrain.tests.helpers.embodied_contract_sim import (
    ObsContract,
    RecordingOmniBody,
    run_contract_unit,
)

_IMAGE = "libero::agentview::rgb"
_WRIST = "libero::wrist::rgb"
_STATE = "libero::proprio"

#: Not registered. ``run_unit`` takes the map as an object, and ``MAPS`` is process-global --
#: see ``helpers/embodied_contract_sim.py::run_contract_unit``.
#:
#: ``state_dim`` is 8 because π0.5 reads an 8-element state, which is also why
#: ``embodied/sims/example.py`` cannot drive this model unchanged: ``EXAMPLE_EMBODIMENT``
#: declares 7, and ``to_record_view`` refuses to pad.
PI05_LIBERO_CONTRACT = ObsContract(
    embodiment=EmbodimentMap(
        name="pi05_libero_contract",
        cameras={"head": _IMAGE, "wrist": _WRIST},
        proprio_key=_STATE,
        action_dim=PI05_ACTION_DIM,
        state_dim=PI05_STATE_DIM,
    ),
    camera_hw=(32, 32),
)


def _obs(**overrides: Any) -> dict:
    obs = {
        _IMAGE: np.zeros((32, 32, 3), dtype=np.uint8),
        _WRIST: np.ones((32, 32, 3), dtype=np.uint8),
        _STATE: np.arange(PI05_STATE_DIM, dtype=np.float32),
        "task_name": "pick up the black bowl",
    }
    obs.update(overrides)
    return obs


def _rollout(*, rows: int = 5, **kw: Any) -> tuple[Pi05Rollout, RecordingOmniBody]:
    body = RecordingOmniBody(action_dim=PI05_ACTION_DIM, rows=rows)
    rollout = Pi05Rollout(
        image_key=_IMAGE,
        wrist_image_key=_WRIST,
        state_key=_STATE,
        body=body,
        **kw,
    )
    return rollout, body


# ── the declared contract ────────────────────────────────────────────────────


@pytest.mark.L0
@pytest.mark.CPU
def test_the_action_chunk_default_matches_the_model_config() -> None:
    """``horizon`` is the configured chunk, so the adapter's default must not drift from the model's.

    Read off ``model/pi05/config.py`` rather than restated: that module imports cleanly on CPU,
    so there is no reason for this number to live in two places unchecked.
    """
    from cosmos_framework.posttrain.model.pi05.config import Pi05ModelConfig

    config = Pi05ModelConfig(checkpoint_path="unused", tokenizer_path="unused", norm_stats_path="unused")
    rollout, _ = _rollout()
    assert rollout.describe().horizon == config.action_chunk


@pytest.mark.L0
@pytest.mark.CPU
def test_the_registry_name_resolves_without_an_engine() -> None:
    """``build_rollout`` finds the module by NAME -- ``rollouts/pi05.py`` -> ``"pi05"``.

    Worth a test because the lazy ``__import__`` means a renamed module fails only at bind
    time, inside a Ray actor constructor, as "no rollout named 'pi05'".
    """
    from cosmos_framework.posttrain.embodied.registry import build_rollout

    rollout = build_rollout(
        "pi05",
        image_key=_IMAGE,
        wrist_image_key=_WRIST,
        state_key=_STATE,
        body=RecordingOmniBody(action_dim=PI05_ACTION_DIM, rows=5),
    )
    assert isinstance(rollout, Pi05Rollout)


@pytest.mark.L0
@pytest.mark.CPU
def test_describe_reports_the_seven_dof_libero_action() -> None:
    rollout, _ = _rollout()
    info = rollout.describe()
    assert (info.action_dim, info.embodiment, info.name) == (7, "libero", "pi05:libero")


# ── the sampler ─────────────────────────────────────────────────────────────


@pytest.mark.L0
@pytest.mark.CPU
def test_every_request_asks_the_body_for_ode_sampling() -> None:
    """Left at ``infer_batch``'s default, ``Pi05PolicyBody`` runs the Flow-SDE PPO sampler.

    The reference evaluator samples by ODE, so a request that dropped the mode would score
    differently on the production body with the same weights and seeds. Covered on both seed
    paths: the request counter, and the explicit per-case seed fixed-case evaluation passes.
    """
    rollout, body = _rollout()
    rollout.act([_obs(), _obs()])
    rollout.act([_obs()], seed=11)
    assert body.sampling_modes == ["ode", "ode"]


@pytest.mark.L0
@pytest.mark.CPU
def test_the_closed_loop_samples_by_ode_on_every_re_plan() -> None:
    rollout, body = _rollout(rows=5)
    result, _ = run_contract_unit(
        rollout,
        PI05_LIBERO_CONTRACT,
        task="pick up the black bowl",
        episodes=2,
        lanes=2,
        max_steps=12,
    )
    assert result.error is None, result.error
    assert body.sampling_modes == ["ode"] * body.calls and body.calls == 3


@pytest.mark.L0
@pytest.mark.CPU
def test_the_mode_sent_is_the_one_the_production_body_runs_by_ode() -> None:
    """The real ``Pi05PolicyBody`` puts the adapter's mode into the request it sends the worker.

    ``_configure_sampling_mode`` refuses any mode but ``"ode"``, and ``_parse_output`` returns
    plain actions -- no PPO trace -- only for an ODE payload.
    """
    pytest.importorskip("torch")
    from cosmos_framework.posttrain.model.pi05.serving.body import Pi05PolicyBody

    rollout, body = _rollout()
    rollout.act([_obs()])
    (mode,) = body.sampling_modes
    params = SimpleNamespace(extra_args={})
    object.__new__(Pi05PolicyBody)._configure_sampling_mode(params, mode)
    assert params.extra_args == {"sampling_mode": "ode"}


# ── the observation mapping ──────────────────────────────────────────────────


@pytest.mark.L0
@pytest.mark.CPU
def test_the_four_fields_the_processor_reads_are_built_and_nothing_else() -> None:
    """``Pi05Processor.encode`` indexes exactly ``image``, ``wrist_image``, ``state``, ``prompt``."""
    rollout, body = _rollout()
    rollout.act([_obs()])

    (sent,) = body.batches[0]
    assert set(sent) == {"image", "wrist_image", "state", "prompt"}
    assert sent["image"].shape == (32, 32, 3) and sent["image"].dtype == np.uint8
    assert np.all(sent["wrist_image"] == 1)  # routed from the wrist key, not the head key
    assert sent["prompt"] == "pick up the black bowl"


@pytest.mark.L0
@pytest.mark.CPU
def test_the_state_is_narrowed_to_the_width_the_processor_asserts() -> None:
    """``encode`` requires ``state.shape == (8,)``; a wider proprio vector is a legal simulator output."""
    rollout, body = _rollout()
    rollout.act([_obs(**{_STATE: np.arange(20, dtype=np.float32)})])
    state = body.batches[0][0]["state"]
    assert state.shape == (PI05_STATE_DIM,)
    assert np.array_equal(state, np.arange(PI05_STATE_DIM))


@pytest.mark.L0
@pytest.mark.CPU
def test_a_short_state_is_refused_rather_than_padded() -> None:
    """Padding would hand the policy invented proprioception that ``encode``'s own check then accepts."""
    rollout, _ = _rollout()
    with pytest.raises(ValueError, match="invented"):
        rollout.act([_obs(**{_STATE: np.zeros(4, dtype=np.float32)})])


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("prompt", ["", None, 3], ids=["empty", "none", "int"])
def test_a_task_instruction_that_is_not_a_real_string_is_refused(prompt: Any) -> None:
    """``encode`` requires a ``str`` and accepts an empty one -- which is never what a task meant,
    and is invisible in a success rate."""
    rollout, _ = _rollout()
    with pytest.raises(ValueError, match="non-empty task instruction"):
        rollout.act([_obs(task_name=prompt)])


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("key", [_IMAGE, _WRIST, _STATE, "task_name"])
def test_a_missing_key_names_the_key_and_sends_the_reader_to_the_mapping(key: str) -> None:
    rollout, _ = _rollout()
    obs = _obs()
    del obs[key]
    with pytest.raises(KeyError) as excinfo:
        rollout.act([obs])
    message = str(excinfo.value)
    assert repr(key) in message and "rollout" in message


@pytest.mark.L0
@pytest.mark.CPU
def test_a_float_camera_is_refused_rather_than_cast() -> None:
    rollout, _ = _rollout()
    with pytest.raises(ValueError, match="HWC RGB"):
        rollout.act([_obs(**{_WRIST: np.zeros((32, 32, 3), dtype=np.float32)})])


# ── the closed loop ─────────────────────────────────────────────────────────


@pytest.mark.L0
@pytest.mark.CPU
def test_the_closed_loop_runs_and_re_queries_on_the_chunk_boundary() -> None:
    """The end-to-end smoke test: real ``run_unit``, real chunk slicing, no engine.

    ``max_steps=12`` against a 5-row chunk is chosen so the loop MUST re-plan: the driver
    consumes one row per step and re-queries when the rows run out, so a 5-row chunk over 12
    steps is three inferences per lane. A budget shorter than the chunk would exercise one
    inference and prove nothing about the cadence.
    """
    rollout, body = _rollout(rows=5)
    result, sim = run_contract_unit(
        rollout,
        PI05_LIBERO_CONTRACT,
        task="pick up the black bowl",
        episodes=2,
        lanes=2,
        max_steps=12,
    )

    assert result.error is None, result.error
    assert len(result.episodes) == 2
    assert [ep.steps for ep in result.episodes] == [12, 12]

    # Both lanes ride ONE batched request per re-plan: 12 steps / 5 rows -> 3 requests.
    assert body.calls == 3
    assert body.seeds == [0, 1, 2]
    assert [len(batch) for batch in body.batches] == [2, 2, 2]

    # 2 lanes x 12 steps, every row the declared width.
    assert len(sim.applied) == 24
    assert all(row.shape == (PI05_ACTION_DIM,) for _, row in sim.applied)


@pytest.mark.L0
@pytest.mark.CPU
def test_the_loop_advances_the_observation_the_policy_sees() -> None:
    """observe -> act -> UPDATED observation. A stale or cached observation would be invisible otherwise.

    The simulator keys its observation off ``(episode seed, step)``, so two consecutive
    requests differing means the loop really re-read the world rather than replaying the
    first bundle.
    """
    rollout, body = _rollout(rows=1)
    result, _ = run_contract_unit(
        rollout,
        PI05_LIBERO_CONTRACT,
        task="pick up the black bowl",
        episodes=1,
        lanes=1,
        max_steps=4,
    )

    assert result.error is None, result.error
    assert body.calls == 4  # a 1-row chunk re-plans every step
    states = [batch[0]["state"] for batch in body.batches]
    for earlier, later in zip(states, states[1:]):
        assert not np.array_equal(earlier, later)


@pytest.mark.L0
@pytest.mark.CPU
def test_the_loop_records_the_terminal_outcome_the_session_latched() -> None:
    """``run_unit`` reads ``outcome()`` after the step loop, so the scoring path is exercised too."""
    rollout, _ = _rollout(rows=5)
    result, _ = run_contract_unit(
        rollout,
        PI05_LIBERO_CONTRACT,
        task="pick up the black bowl",
        episodes=1,
        lanes=1,
        max_steps=12,
        success_after=6,
    )
    assert result.error is None, result.error
    (episode,) = result.episodes
    assert episode.outcome.name == "SUCCESS"
    assert episode.steps == 6
