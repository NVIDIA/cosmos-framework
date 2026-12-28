# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU regression controls for the two Harbor tasks. These action pairs are never training data."""

from __future__ import annotations

import asyncio
import json
import subprocess

import pytest
from harbor.verifier.verifier import AddTestsDirError

from examples.harbor.adapter import HarborSession


def _session(root, split="train", seed=None):
    return HarborSession(split, root / "work", root / "logs", seed=seed)


@pytest.mark.parametrize(("split", "correct_pair"), [("train", "AB"), ("eval", "BB")])
@pytest.mark.parametrize("pair", ["AA", "AB", "BA", "BB"])
def test_all_decisions_are_graded_by_the_task(tmp_path, split, correct_pair, pair):
    session = _session(tmp_path, split)
    key, code = pair
    assert session.choices() == ["A", "B"]
    assert session.tools[0]["function"]["name"] == "lookup"
    first = session.step("lookup", {"key": key})
    assert first["done"] is False
    assert session.choices() == ["A", "B"]
    assert session.tools[0]["function"]["name"] == "submit"
    assert not session.paths.reward_text_path.exists()
    last = session.apply(f"submit {code}")
    assert last == {"observation": "Submission recorded.", "done": True}
    assert session.done and session.choices() == [] and session.tools == []
    assert (session.workspace / "lookup.txt").read_bytes() == f"{key}\n".encode()
    assert (session.workspace / "submit.txt").read_bytes() == f"{code}\n".encode()
    expected = int(pair == correct_pair)
    assert asyncio.run(session.verify()) == expected
    assert session.paths.reward_text_path.read_text() == f"{expected}\n"
    assert session.paths.test_stdout_path.is_file()
    with pytest.raises(ValueError):
        session.choose("A")
    with pytest.raises(ValueError):
        asyncio.run(session.verify())


@pytest.mark.parametrize(("split", "seeds"), [("train", (0, 3, 9)), ("eval", (1, 5, 2))])
def test_policy_observation_depends_only_on_the_requested_record(tmp_path, split, seeds):
    # Same target, three controlled tables. Change first the requested row, then only the hidden one.
    sessions = [_session(tmp_path / str(i), split, seed) for i, seed in enumerate(seeds)]
    tables = [json.loads((s.workspace / "records.json").read_bytes()) for s in sessions]
    assert all(t["target"] == "A" for t in tables)
    assert [(t["rows"]["A"], t["rows"]["B"]) for t in tables] == [("B", "B"), ("A", "B"), ("B", "A")]
    for s in sessions:
        assert (s.instruction, s.tools, s.choices()) == (sessions[0].instruction, sessions[0].tools, ["A", "B"])
    observations = [s.choose("A") for s in sessions]
    assert observations[0] != observations[1]
    assert observations[0] == observations[2]
    for s in sessions:
        assert s.choices() == ["A", "B"]
        assert s.tools == sessions[0].tools
    assert [s.choose("B") for s in sessions] == ["Submission recorded."] * 3
    assert [asyncio.run(s.verify()) for s in sessions] == [1.0, 0.0, 1.0]


def test_invalid_actions_and_incomplete_attempts_cannot_be_graded(tmp_path):
    s = _session(tmp_path)
    for command in ("submit B", "lookup C", "lookup ../A", "lookup A\nsubmit B", "lookup A "):
        with pytest.raises(ValueError):
            s.apply(command)
    for name, args in (("submit", {"code": "B"}), ("lookup", {"key": "A", "other": "B"}), ("read", {})):
        with pytest.raises(ValueError):
            s.step(name, args)
    with pytest.raises(ValueError):
        asyncio.run(s.verify())
    assert not (s.workspace / "lookup.txt").exists()
    s.apply("lookup A")
    with pytest.raises(ValueError):
        s.apply("lookup B")
    with pytest.raises(ValueError):
        asyncio.run(s.verify())
    assert not (s.workspace / "submit.txt").exists()
    assert not s.paths.reward_text_path.exists()


@pytest.mark.parametrize("name", ["lookup.txt", "submit.txt", "records.json"])
def test_invalid_file_is_a_verifier_error_not_a_zero(tmp_path, name):
    s = _session(tmp_path)
    s.choose("A")
    s.choose("B")
    (s.workspace / name).write_bytes(b"invalid\n")
    with pytest.raises(subprocess.CalledProcessError):
        asyncio.run(s.verify())
    assert not s.paths.reward_text_path.exists()
    with pytest.raises(ValueError):
        asyncio.run(s.verify())


@pytest.mark.parametrize("problem", ["stale", "script", "reference"])
def test_untrusted_grading_state_stops_before_execution(tmp_path, problem):
    s = _session(tmp_path)
    s.choose("A")
    s.choose("A")
    if problem == "stale":
        s.paths.reward_text_path.write_text("1\n")
    else:
        name = "test.sh" if problem == "script" else "expected.json"
        (s.task.paths.tests_dir / name).write_text("changed\n")
    with pytest.raises(AddTestsDirError) as exc:
        asyncio.run(s.verify())
    assert isinstance(exc.value.__cause__, ValueError)
    assert not s.paths.test_stdout_path.exists()


def test_workspace_and_output_paths_are_isolated(tmp_path):
    with pytest.raises(ValueError):
        HarborSession("train", tmp_path, tmp_path / "logs")
    outside = tmp_path / "outside"
    outside.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError):
        HarborSession("eval", alias, tmp_path / "logs")
    s = _session(tmp_path)
    (s.workspace / "lookup.txt").symlink_to(outside / "unexpected")
    with pytest.raises(FileExistsError):
        s.choose("A")
    assert not any(outside.iterdir())
