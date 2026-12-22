# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""The Env cell's PPO rows: only the root agent's chain trains, indexed and counted the same way everywhere."""

from __future__ import annotations

from pathlib import Path

import pytest

from cosmos_framework.posttrain.algorithm.ppo.rows import trajectory_to_row
from cosmos_framework.posttrain.data.packer.agent_episode import SamplingContract, load_segment
from cosmos_framework.posttrain.roles.env.agent_episodes import AttemptRecord
from cosmos_framework.posttrain.roles.env.agent_ppo_episodes import AgentPPOEpisodeRole
from cosmos_framework.posttrain.tests.helpers.agent_episode_trace import SegmentPlan, logprob, write_episode

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _plans() -> list[SegmentPlan]:
    # Segment 0: the root agent's reply (r00), a subagent's reply sharing the segment (r01).
    # Segment 1: a subagent's own segment (r10). Segment 2: the root agent's last reply (r20).
    return [
        SegmentPlan([([5, 6, 7], [11, 12, 13]), ([8], [14, 15])]),
        SegmentPlan([([5, 9], [21, 22, 23])]),
        SegmentPlan([([5, 6, 7, 11, 12, 13, 8, 14, 15, 4], [31, 32, 33, 34])]),
    ]


def _write(root: Path, name: str, **kwargs: object) -> AttemptRecord:
    directory = write_episode(
        root / name,
        _plans(),
        weight_version=0,
        session_id=name,
        subagent={"r01", "r10"},
        trial=root / f"{name}-trial",
        **kwargs,
    )
    return AttemptRecord(name, "task", "completed", 1.0, str(directory))


def test_rows_hold_only_the_root_chain_and_keep_subagent_tokens_as_context(tmp_path: Path) -> None:
    role = AgentPPOEpisodeRole(SamplingContract(temperature=1.0), 512, 1)
    attempt = _write(tmp_path, "e")
    (verdict,) = role.admit([attempt], 0)
    # Admitted tokens of the chain only: 3 + 4 of the 12 the episode sampled.
    assert verdict.admitted and verdict.trained_tokens == 7
    rows = [trajectory_to_row(t) for t in role.rows([attempt])]
    # The subagent's own segment is no row; the others are renumbered in lineage order.
    assert [(row.row_id, row.row, row.rows, row.recording.segment_id) for row in rows] == [
        ("e/000", 0, 2, "seg0"),
        ("e/001", 1, 2, "seg2"),
    ]
    first, last = rows
    assert first.positions == (3, 4, 5) and first.excluded == (7, 8)
    assert last.positions == (10, 11, 12, 13) and last.excluded == ()
    assert [(r.request_id, r.step, r.start, r.length) for row in rows for r in row.responses] == [
        ("r00", 0, 0, 3),
        ("r20", 1, 0, 4),
    ]
    # One index for the recording, the behavior logprobs and the targets: positions into the row's tokens.
    for row in rows:
        sequence = load_segment(row.recording)
        tokens = sequence.token_ids[list(row.positions)].tolist()
        assert row.old_logprobs == pytest.approx([logprob(token) for token in tokens])
        assert all(bool(sequence.loss_mask[p]) for p in (*row.positions, *row.excluded))
    # M_p counts the prompt's chain actions only.
    assert {row.prompt_tokens for row in rows} == {7}


def test_m_p_counts_the_chain_actions_of_every_episode_of_the_prompt(tmp_path: Path) -> None:
    role = AgentPPOEpisodeRole(SamplingContract(temperature=1.0), 512, 2)
    attempts = [_write(tmp_path, "a"), _write(tmp_path, "b")]
    assert all(verdict.admitted for verdict in role.admit(attempts, 0))
    rows = [trajectory_to_row(t) for t in role.rows(attempts)]
    assert len(rows) == 4 and {row.prompt_tokens for row in rows} == {14}
    assert {row.episode_id for row in rows} == {"a", "b"} and {row.group_id for row in rows} == {"task"}


def test_an_episode_whose_chain_cannot_be_proven_is_refused_with_its_reason(tmp_path: Path) -> None:
    role = AgentPPOEpisodeRole(SamplingContract(temperature=1.0), 512, 1)
    directory = write_episode(tmp_path / "e", _plans(), weight_version=0, subagent={"r01", "r10"})
    attempt = AttemptRecord("e", "task", "completed", 1.0, str(directory))
    (verdict,) = role.admit([attempt], 0)
    assert not verdict.admitted and "belongs to no recorded agent" in verdict.reason
    with pytest.raises(ValueError, match="were not admitted"):
        role.rows([attempt])
