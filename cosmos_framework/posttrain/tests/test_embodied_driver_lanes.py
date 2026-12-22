# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Lockstep lanes in ``run_unit``: publish at finish, re-run only what has not landed, batch records."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cosmos_framework.posttrain.embodied import embodiment as emb_mod
from cosmos_framework.posttrain.embodied.driver import run_unit
from cosmos_framework.posttrain.embodied.registry import build_sim
from cosmos_framework.posttrain.embodied.rollouts.zero import ZeroRollout
from cosmos_framework.posttrain.embodied.sinks.package import PackageSink
from cosmos_framework.posttrain.embodied.unit import EpisodeKey, Outcome, WorkUnit, unlanded_unit

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

# The example backend's script at max_steps=6: even instances succeed at step 3, odd ones truncate at 6.
MAX_STEPS = 6


class _Encoder:
    def __init__(self, path: str, **_: object) -> None:
        self.path = path

    def add_frame(self, frame: np.ndarray) -> None:
        pass

    def finish(self) -> None:
        open(self.path, "w").close()

    def abort(self) -> None:
        pass


class _FailingRollout(ZeroRollout):
    """Raises on the ``fail_on``-th policy call, like a policy server that dies mid-batch."""

    def __init__(self, fail_on: int) -> None:
        super().__init__(7)
        self.calls, self.fail_on = 0, fail_on

    def act(self, obs_batch, **kw):
        self.calls += 1
        if self.calls == self.fail_on:
            raise RuntimeError("policy server went away")
        return super().act(obs_batch, **kw)


class _RecordingSim:
    """The example simulator, recording the units it is asked to open."""

    def __init__(self, lanes: int) -> None:
        self.inner = build_sim("example", n_lanes=lanes, max_steps=MAX_STEPS)
        self.opened: list[WorkUnit] = []

    def open(self, unit):
        self.opened.append(unit)
        return self.inner.open(unit)

    def __getattr__(self, name):
        return getattr(self.inner, name)


def _unit(n: int = 2) -> WorkUnit:
    return WorkUnit.make(
        suite="demo",
        scenario={"task": "demo", "max_steps": MAX_STEPS, "num_envs": n},
        episodes=tuple(EpisodeKey(suite="demo", task="demo", instance=i, seed=i) for i in range(n)),
        est_minutes=1.0,
    )


def _run(unit, sim, rollout, sink):
    return run_unit(unit, sim, rollout, sink, emb_mod.get_embodiment("example"))


def test_a_finished_lane_is_published_at_its_step_and_survives_a_later_fault(tmp_path):
    sink = PackageSink(str(tmp_path), encoder_factory=_Encoder)
    unit = _unit()
    # Both lanes query on steps 1-3; lane 0 finishes on step 3; the 5th call is lane 1 alone.
    res = _run(unit, _RecordingSim(2), _FailingRollout(fail_on=5), sink)
    assert res.error is not None and "policy server went away" in res.error
    (ep,) = res.episodes
    assert (ep.key.instance, ep.outcome, ep.finished_at_batch_step) == (0, Outcome.SUCCESS, 3)
    assert sink.already_landed(unit.episodes[0]) is not None
    assert sink.already_landed(unit.episodes[1]) is None
    assert res.missing(unit) == {unit.episodes[1].slug()}
    (batch,) = res.batches
    assert batch["complete"] is False and batch["lanes"][0]["finished_at_batch_step"] == 3


def test_a_redispatched_unit_runs_only_its_unlanded_episodes(tmp_path):
    sink = PackageSink(str(tmp_path), encoder_factory=_Encoder)
    unit = _unit()
    _run(unit, _RecordingSim(2), _FailingRollout(fail_on=5), sink)
    landed_dir = sink.staged_path(unit.episodes[0])
    before = os.stat(os.path.join(landed_dir, "READY")).st_mtime_ns

    sim = _RecordingSim(2)
    res = _run(unit, sim, ZeroRollout(7), sink)
    assert res.error is None and res.missing(unit) == set()
    assert res.skipped_landed == (unit.episodes[0].slug(),)
    (opened,) = sim.opened
    assert [e.instance for e in opened.episodes] == [1]
    assert opened.scenario["num_envs"] == 1 and opened.scenario["requeue_of"] == unit.unit_id
    assert os.stat(os.path.join(landed_dir, "READY")).st_mtime_ns == before, "a landed package is never rewritten"


def test_a_complete_batch_records_idle_steps_and_the_time_split(tmp_path):
    res = _run(_unit(), _RecordingSim(2), ZeroRollout(7), PackageSink(str(tmp_path), encoder_factory=_Encoder))
    (batch,) = res.batches
    assert (batch["complete"], batch["num_envs"], batch["batch_steps"], batch["policy_calls"]) == (True, 2, 6, 6)
    assert [lane["idle_steps"] for lane in batch["lanes"]] == [3, 0]
    assert {"policy_s", "sim_step_s", "publish_s", "wall_s"} <= set(batch)
    assert {e.batch_id for e in res.episodes} == {batch["batch_id"]}


def test_unlanded_unit_keeps_episode_identity_and_narrows_the_batch():
    unit = _unit(4)
    narrow = unlanded_unit(unit, [unit.episodes[1].slug(), unit.episodes[3].slug()])
    assert narrow.episodes == (unit.episodes[0], unit.episodes[2])
    assert narrow.scenario["num_envs"] == 2 and narrow.scenario["requeue_of"] == unit.unit_id
    assert narrow.unit_id != unit.unit_id
    assert unlanded_unit(unit, []) is unit
    with pytest.raises(ValueError):
        unlanded_unit(unit, [e.slug() for e in unit.episodes])


@pytest.mark.parametrize(
    "prefix,expected", [(None, [1, 2, 3, 4, 1, 2]), (0, [1, 2, 3, 4, 1, 2]), (2, [1, 2, 1, 2, 1, 2])]
)
def test_execution_prefix_changes_queries_without_changing_collection_default(
    tmp_path: Path, prefix: int | None, expected: list[int]
) -> None:
    class ChunkPolicy(ZeroRollout):
        def act(self, obs_batch: Sequence[Mapping[str, Any]], **kwargs: Any) -> list[np.ndarray]:
            return [np.repeat(np.arange(1, 5, dtype=np.float32)[:, None], 7, axis=1) for _ in obs_batch]

    scenario = {"task": "demo", "max_steps": MAX_STEPS, "num_envs": 1}
    if prefix is not None:
        scenario["action_horizon"] = prefix
    key = EpisodeKey("demo", "demo", 1, 0)
    unit = WorkUnit.make(suite="demo", scenario=scenario, episodes=[key], est_minutes=1)
    sink = PackageSink(str(tmp_path), encoder_factory=_Encoder)
    result = _run(unit, _RecordingSim(1), ChunkPolicy(7, horizon=4), sink)
    assert result.error is None and result.episodes[0].steps == MAX_STEPS
    with np.load(os.path.join(sink.staged_path(key), "frames.npz")) as frames:
        np.testing.assert_array_equal(frames["action"][:, 0], expected)
