# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cosmos_framework.tools.tokenizer.radar.cluster_score import spec

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_parse_arm_and_pair() -> None:
    assert spec.parse_arm("a=/d/a") == ("a", None, Path("/d/a"))
    assert spec.parse_arm("s@front_left=/d/x=y") == ("s", "front_left", Path("/d/x=y"))
    assert spec.parse_pair("a:b") == ("a", "b")


@pytest.mark.parametrize("text", ["a", "=/d", "a=", "../x=/d", "a b=/d", "a@=/d", "a@b/c=/d", "a@all=/d"])
def test_bad_arm_text_is_refused(text: str) -> None:
    with pytest.raises(ValueError):
        spec.parse_arm(text)


@pytest.mark.parametrize("text", ["a", "a:", ":b", "a:a", "a:b/c"])
def test_bad_pair_text_is_refused(text: str) -> None:
    with pytest.raises(ValueError):
        spec.parse_pair(text)


def test_plan_expands_a_surround_pair_per_shared_sensor() -> None:
    plan = spec.build_plan(
        ["s@front_center=/d/s1", "s@rear_left=/d/s2", "t@front_center=/d/t1", "t@rear_left=/d/t2", "a=/d/a", "b=/d/b"],
        ["s:t", "a:b", "s:t"],
    )
    assert [u.name for u in plan.units] == ["s@front_center", "s@rear_left", "t@front_center", "t@rear_left", "a", "b"]
    assert plan.pairs == (("s@front_center", "t@front_center"), ("s@rear_left", "t@rear_left"), ("a", "b"))
    groups = plan.groups()
    assert list(groups) == ["front_center", "rear_left", "all"]
    assert groups["rear_left"][1] == (("s@rear_left", "t@rear_left"),)
    assert [u.name for u in groups["all"][0]] == ["a", "b"]


def test_plan_refuses_inconsistent_input() -> None:
    with pytest.raises(ValueError, match="given twice"):
        spec.build_plan(["a=/x", "a=/y"], [])
    with pytest.raises(ValueError, match="both with and without sensors"):
        spec.build_plan(["a=/x", "a@s=/y"], [])
    with pytest.raises(ValueError, match="no arm 'c'"):
        spec.build_plan(["a=/x", "b=/y"], ["a:c"])
    with pytest.raises(ValueError, match="different sensors"):
        spec.build_plan(["a@s=/x", "a@t=/x2", "b@s=/y"], ["a:b"])
    with pytest.raises(ValueError, match="no arms"):
        spec.build_plan([], [])


def test_spec_file_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "spec.json"
    path.write_text(json.dumps({"arms": {"a": "/d/a", "s": {"sensors": {"front_left": "/d/s"}}}, "pairs": ["a:a2"]}))
    arms, pairs = spec.load_spec_file(path)
    assert arms == ["a=/d/a", "s@front_left=/d/s"] and pairs == ["a:a2"]
    path.write_text(json.dumps({"arms": {"a": {"oops": 1}}}))
    with pytest.raises(ValueError, match="must be a directory"):
        spec.load_spec_file(path)
    path.write_text(json.dumps({"arms": {}}))
    with pytest.raises(ValueError, match="non-empty"):
        spec.load_spec_file(path)


def test_plan_json_round_trip() -> None:
    plan = spec.build_plan(["a=/d/a", "b=/d/b"], ["a:b"])
    assert spec.Plan.from_json(json.loads(json.dumps(plan.to_json()))) == plan
    with pytest.raises(KeyError):
        plan.unit("zzz")


def test_plan_refuses_pairs_that_would_share_one_headline_key() -> None:
    arms = ["x=/d/x", "y=/d/y", "z=/d/z", "x-vs-y=/d/xy", "y-vs-z=/d/yz"]
    # x:(y-vs-z) and (x-vs-y):z are both stored as "x-vs-y-vs-z"
    with pytest.raises(ValueError, match="x-vs-y-vs-z"):
        spec.build_plan(arms, ["x:y-vs-z", "x-vs-y:z"])
    assert len(spec.build_plan(arms, ["x:y-vs-z", "x:z"]).pairs) == 2


def test_decode_argv_lives_in_the_lightweight_spec_module() -> None:
    unit = spec.Unit("a", None, Path("/d/a"))
    assert spec.decode_argv("run {dump_dir} {out_dir}", unit, Path("/o")) == ["run", "/d/a", "/o"]
    with pytest.raises(ValueError, match="unknown placeholder"):
        spec.decode_argv("run {nope}", unit, Path("/o"))


@pytest.mark.parametrize("command", ["", " ", "  \t "])
def test_a_blank_decode_command_is_refused(command: str) -> None:
    with pytest.raises(ValueError, match="empty"):
        spec.decode_argv(command, spec.Unit("a", None, Path("/d/a")), Path("/o"))


@pytest.mark.parametrize("command", ["''", '""', "'' {dump_dir}", "{sensor} x"])
def test_an_empty_decode_program_is_refused_after_placeholders_are_filled_in(command: str) -> None:
    """A quoted empty program parses as [''] (and an empty ``{sensor}`` expands to ''): there is nothing to run."""
    with pytest.raises(ValueError, match="empty"):
        spec.decode_argv(command, spec.Unit("a", None, Path("/d/a")), Path("/o"))
