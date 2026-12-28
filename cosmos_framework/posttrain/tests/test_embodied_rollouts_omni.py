# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""The shared half of the vLLM-Omni rollout adapters: seeding, batching, chunk validation.

``embodied/rollouts/omni.py`` is what π0.5 and GR00T-N1.7 have in common behind
``embodied/rollout.py::Rollout``. Tested here once rather than twice through each model,
because every case below is about the ADAPTATION -- what the body is handed, what the driver
is handed back -- and none of it reads a checkpoint.

L0/CPU: the base imports numpy and ``embodied`` core only, which
``test_import_discipline.py::test_the_backends_import_without_their_engines`` separately
requires of it. The body is injected through the documented ``body=`` seam.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pytest

from cosmos_framework.posttrain.embodied.rollouts.omni import OmniChunkRollout, require_hwc_uint8
from cosmos_framework.posttrain.tests.helpers.embodied_contract_sim import RecordingOmniBody


class _Probe(OmniChunkRollout):
    """The smallest concrete subclass: forwards the observation, refuses to build a body."""

    def _build_body(self, **body_kw: Any) -> Any:
        raise AssertionError(f"these tests inject a body; _build_body called with {sorted(body_kw)}")

    def _to_body_obs(self, obs: Mapping[str, Any]) -> dict:
        return dict(obs)


def _probe(*, rows: int = 3, action_dim: int = 4, horizon: int = 3, **kw: Any) -> tuple[_Probe, RecordingOmniBody]:
    body = RecordingOmniBody(action_dim=action_dim, rows=rows)
    rollout = _Probe(action_dim=action_dim, horizon=horizon, embodiment="probe", name="probe", body=body, **kw)
    return rollout, body


@pytest.mark.L0
@pytest.mark.CPU
def test_an_injected_body_is_never_built() -> None:
    """The ``body=`` seam is what lets these tests exist: constructing the real one needs an engine."""
    rollout, _ = _probe()
    assert rollout.describe().name == "probe"


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"action_dim": 0}, "action_dim >= 1"),
        ({"horizon": 0}, "horizon >= 1"),
        ({"seed": -1}, "nonnegative integer seed"),
        ({"seed": 2.9}, "nonnegative integer seed"),
        ({"seed": True}, "nonnegative integer seed"),
        ({"seed": -0.5}, "nonnegative integer seed"),
    ],
)
def test_the_constructor_refuses_a_contract_it_cannot_serve(kwargs: dict, match: str) -> None:
    """Named here, before a checkpoint is loaded, rather than by ``validate_rollout`` at bind time.

    ``int()`` is not applied first. ``2.9``, ``True`` and ``-0.5`` would otherwise become ``2``,
    ``1`` and ``0``, and a reproducibility run would not use the seed it was given.
    """
    base = {"action_dim": 4, "horizon": 3, "embodiment": "probe", "name": "probe", "body": object()}
    with pytest.raises(ValueError, match=match):
        _Probe(**{**base, **kwargs})


@pytest.mark.L0
@pytest.mark.CPU
def test_an_empty_batch_costs_nothing_and_consumes_no_seed() -> None:
    """``run_unit`` only queries lanes that need a chunk, so an empty batch is reachable.

    The seed assertion is the real content: consuming one here would make the NEXT request's
    seed depend on how many times the driver happened to call ``act`` with nothing to do, and
    the reproducibility claim in ``_next_seed`` would be false.
    """
    rollout, body = _probe()
    assert rollout.act([]) == []
    assert body.calls == 0

    rollout.act([{"x": 1}])
    assert body.seeds == [0]


@pytest.mark.L0
@pytest.mark.CPU
def test_each_request_gets_a_fresh_seed_from_the_declared_base() -> None:
    rollout, body = _probe(seed=7)
    for _ in range(3):
        rollout.act([{"x": 1}, {"x": 2}])
    assert body.seeds == [7, 8, 9]


@pytest.mark.L0
@pytest.mark.CPU
def test_an_explicit_seed_is_used_as_given_and_leaves_the_counter_alone() -> None:
    rollout, body = _probe(seed=7)
    rollout.act([{"x": 1}], seed=40)
    rollout.act([{"x": 1}])
    assert body.seeds == [40, 7]


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("seed", [-1, 2.9, True])
def test_an_explicit_seed_outside_the_contract_is_refused(seed: Any) -> None:
    rollout, body = _probe()
    with pytest.raises(ValueError, match="nonnegative integer seed"):
        rollout.act([{"x": 1}], seed=seed)
    assert body.calls == 0


@pytest.mark.L0
@pytest.mark.CPU
def test_the_declared_weight_version_reaches_the_body() -> None:
    """The body's weight gate reads it; a rollout that dropped it would serve stale weights silently."""
    rollout, body = _probe(weight_version=5)
    rollout.act([{"x": 1}])
    assert body.weight_versions == [5]


@pytest.mark.L0
@pytest.mark.CPU
def test_no_sampling_mode_is_sent_unless_the_subclass_names_one() -> None:
    """The base leaves the body on its own default; GR00T relies on that."""
    rollout, body = _probe()
    rollout.act([{"x": 1}])
    assert body.sampling_modes == ["default"]


@pytest.mark.L0
@pytest.mark.CPU
def test_a_subclass_sampling_mode_reaches_the_body_on_every_request() -> None:
    class _Ode(_Probe):
        _sampling_mode = "ode"

    body = RecordingOmniBody(action_dim=4, rows=3)
    rollout = _Ode(action_dim=4, horizon=3, embodiment="probe", name="probe", body=body)
    rollout.act([{"x": 1}])
    rollout.act([{"x": 1}], seed=9)
    assert body.sampling_modes == ["ode", "ode"]


@pytest.mark.L0
@pytest.mark.CPU
def test_two_rollouts_on_one_seed_serve_identical_chunks() -> None:
    """What ``_next_seed``'s reproducibility statement means, made concrete."""
    first, _ = _probe(seed=3)
    second, _ = _probe(seed=3)
    for _ in range(2):
        left = first.act([{"x": 1}, {"x": 2}])
        right = second.act([{"x": 1}, {"x": 2}])
        for a, b in zip(left, right, strict=True):
            assert np.array_equal(a, b)


@pytest.mark.L0
@pytest.mark.CPU
def test_a_body_that_returns_the_wrong_number_of_chunks_is_refused() -> None:
    """The driver pairs chunks to lanes BY POSITION, so a short list hands a lane another lane's actions."""

    class _Short(RecordingOmniBody):
        def infer_batch(self, obs_list, **kw):  # noqa: ANN001, ANN003
            return super().infer_batch(obs_list, **kw)[:1]

    body = _Short(action_dim=4, rows=3)
    rollout = _Probe(action_dim=4, horizon=3, embodiment="probe", name="probe", body=body)
    with pytest.raises(ValueError, match="another lane's actions"):
        rollout.act([{"x": 1}, {"x": 2}])


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("wrap", [True, False])
def test_both_live_body_output_shapes_are_accepted(wrap: bool) -> None:
    """``Gr00tPolicyBody`` returns ``{"action": ...}``; some OSS paths return a bare array."""
    body = RecordingOmniBody(action_dim=4, rows=3, wrap=wrap)
    rollout = _Probe(action_dim=4, horizon=3, embodiment="probe", name="probe", body=body)
    (chunk,) = rollout.act([{"x": 1}])
    assert chunk.shape == (3, 4)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    "row, match",
    [
        (np.zeros(4, dtype=np.float32), r"\[H, action_dim\]"),
        (np.zeros((2, 3, 4), dtype=np.float32), r"\[H, action_dim\]"),
        (np.zeros((0, 4), dtype=np.float32), "re-query forever"),
        (np.zeros((3, 5), dtype=np.float32), "flailing robot"),
        (np.full((3, 4), np.nan, dtype=np.float32), "non-finite"),
    ],
    ids=["rank1", "rank3", "empty", "wrong-width", "nan"],
)
def test_a_chunk_the_loop_would_apply_without_complaint_is_refused(row: np.ndarray, match: str) -> None:
    """Every case here is silent downstream: ``run_unit`` slices a row per step and the sim applies it.

    The empty case is the one that does not even fail -- the lane's ``idxs[lane] >=
    len(chunks[lane])`` is true immediately and stays true, so the driver re-queries forever.
    """
    rollout, _ = _probe()
    with pytest.raises(ValueError, match=match):
        rollout._chunk(row, 0)


@pytest.mark.L0
@pytest.mark.CPU
def test_the_declared_horizon_is_corrected_from_the_first_inference_once(capsys) -> None:  # noqa: ANN001
    """``horizon`` is provenance -- nothing branches on it -- so a disagreement is reported, not raised."""
    rollout, _ = _probe(rows=9, horizon=3)
    assert rollout.describe().horizon == 3

    rollout.act([{"x": 1}])
    assert rollout.describe().horizon == 9
    assert "declared horizon 3" in capsys.readouterr().out

    rollout.act([{"x": 1}])
    assert capsys.readouterr().out == ""


@pytest.mark.L0
@pytest.mark.CPU
def test_execution_horizon_truncates_and_never_to_nothing() -> None:
    """A second truncation changes the closed-loop cadence, so it is opt-in and floored at one row."""
    rollout, _ = _probe(rows=8, horizon=8, execution_horizon=3)
    (chunk,) = rollout.act([{"x": 1}])
    assert chunk.shape == (3, 4)


@pytest.mark.L0
@pytest.mark.CPU
def test_the_horizon_reported_is_what_the_model_emits_not_what_is_executed(capsys) -> None:  # noqa: ANN001
    """``RolloutInfo.horizon`` answers "what does the model emit"; ``execution_horizon`` is the other question."""
    rollout, _ = _probe(rows=8, horizon=2, execution_horizon=3)
    rollout.act([{"x": 1}])
    capsys.readouterr()
    assert rollout.describe().horizon == 8


@pytest.mark.L0
@pytest.mark.CPU
def test_a_camera_is_refused_rather_than_cast() -> None:
    """``astype(uint8)`` on a float frame yields plausible pixels no downstream check can catch."""
    with pytest.raises(ValueError, match="valid-looking pixels"):
        require_hwc_uint8({"cam": np.zeros((4, 4, 3), dtype=np.float32)}, "cam", "who")


@pytest.mark.L0
@pytest.mark.CPU
def test_an_rgba_camera_is_narrowed_to_rgb() -> None:
    """The b1k cameras measurably emit 4 channels; ``to_record_view`` narrows the same way for the sink."""
    frame = require_hwc_uint8({"cam": np.zeros((4, 4, 4), dtype=np.uint8)}, "cam", "who")
    assert frame.shape == (4, 4, 3)


@pytest.mark.L0
@pytest.mark.CPU
def test_a_missing_camera_names_the_key_and_what_was_present() -> None:
    with pytest.raises(KeyError) as excinfo:
        require_hwc_uint8({"other": 1}, "cam", "who")
    message = str(excinfo.value)
    assert "'cam'" in message and "other" in message
