# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""``campaign.plan.plan_units``: deterministic, content-addressed units from a config."""

from __future__ import annotations

import pytest

from cosmos_framework.posttrain.campaign.plan import plan_units

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _plan(**kw):
    args = {"suite": "demo", "tasks": ["a", "b"], "instances": [0, 1, 2, 3, 4], "seed": 3, "max_steps": 10}
    return plan_units(**{**args, **kw})


def test_equal_configs_plan_equal_unit_ids():
    assert [u.unit_id for u in _plan()] == [u.unit_id for u in _plan()]


def test_every_scenario_input_changes_the_unit_ids():
    base = {u.unit_id for u in _plan()}
    for change in ({"seed": 4}, {"max_steps": 11}, {"scenario": {"mode": "train"}}):
        assert base.isdisjoint(u.unit_id for u in _plan(**change)), change


def test_units_hold_lanes_times_turns_instances_in_the_given_order():
    units = _plan(tasks=["a"], num_envs=2, episodes_per_scene=2)
    assert [[e.instance for e in u.episodes] for u in units] == [[0, 1, 2, 3], [4]]
    assert [u.scenario["num_envs"] for u in units] == [2, 1]


def test_per_task_instances_and_step_budgets():
    units = _plan(instances={"a": [5], "b": [6, 7]}, max_steps={"a": 3, "b": 9})
    assert [(u.scenario["task"], u.scenario["max_steps"], [e.instance for e in u.episodes]) for u in units] == [
        ("a", 3, [5]),
        ("b", 9, [6]),
        ("b", 9, [7]),
    ]


def test_backend_scenario_keys_cannot_override_the_planned_ones():
    (unit, *_) = _plan(scenario={"task": "other", "max_steps": 1, "mode": "train"})
    assert (unit.scenario["task"], unit.scenario["max_steps"], unit.scenario["mode"]) == ("a", 10, "train")


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"instances": [1, 1]}, ValueError),
        ({"instances": {"a": [0]}}, KeyError),
        ({"max_steps": 0}, ValueError),
        ({"num_envs": 0}, ValueError),
    ],
)
def test_malformed_plans_are_refused(change, error):
    with pytest.raises(error):
        _plan(**change)


def test_lane_width_can_differ_per_task():
    units = _plan(num_envs={"a": 2, "b": 1})
    assert [(u.scenario["task"], u.scenario["num_envs"], len(u.episodes)) for u in units] == [
        ("a", 2, 2),
        ("a", 2, 2),
        ("a", 1, 1),
        ("b", 1, 1),
        ("b", 1, 1),
        ("b", 1, 1),
        ("b", 1, 1),
        ("b", 1, 1),
    ]
