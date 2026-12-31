# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""rl.mask_truncated_completions on agent GRPO: an episode cut at the generation budget that earned no positive
reward leaves the loss; its reward still counts in the group baseline and its tokens leave the token divisor."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from cosmos_framework.posttrain.algorithm.agent_grpo import make_recorded_objective
from cosmos_framework.posttrain.config.rl import GRPOConfig
from cosmos_framework.posttrain.data.packer.agent_episode import PROMPT_TRAINED_TOKENS, SamplingContract, read_episode
from cosmos_framework.posttrain.roles.env.agent_episodes import AgentEpisodeRole, AttemptRecord
from cosmos_framework.posttrain.tests.helpers.agent_episode_trace import SegmentPlan, write_episode

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

# Two segments of 5 and 2 trained tokens: 7 per episode.
PLANS = [SegmentPlan([([5, 6, 7, 8], [11, 12, 13]), ([14, 15], [16, 17])]), SegmentPlan([([5, 9], [21, 22])])]


def _edit_trace(directory: Path, change) -> None:
    trace = json.loads((directory / "trace.json").read_text())
    change(trace)
    (directory / "trace.json").write_text(json.dumps(trace))


def _cut(directory: Path) -> Path:
    """The episode's last generation ended at the engine's token budget."""
    _edit_trace(directory, lambda trace: trace["requests"][-1].update(finish_reason="length"))
    return directory


def _read(directory: Path):
    return read_episode(directory, weight_version=3, sampling=SamplingContract(temperature=1.0), max_tokens=64)


def test_a_cut_generation_marks_its_episode_and_a_superseded_one_does_not(tmp_path: Path) -> None:
    assert not _read(write_episode(tmp_path / "plain", PLANS)).truncated
    assert _read(_cut(write_episode(tmp_path / "cut", PLANS))).truncated
    # A generation a retry superseded was never acted on: its cut does not mark the episode.
    superseded = write_episode(tmp_path / "superseded", PLANS)
    marker = {"request_id": "lost", "status": "superseded", "superseded_by": "r00", "finish_reason": "length"}
    _edit_trace(
        superseded, lambda trace: trace["requests"].append({**marker, "started_at": 99.0, "completed_at": 99.5})
    )
    assert not _read(superseded).truncated


def _group(tmp_path: Path, rewards: list[float], cut: set[int]) -> list[AttemptRecord]:
    attempts = []
    for index, reward in enumerate(rewards):
        directory = write_episode(tmp_path / f"e{index}", PLANS, session_id=f"s{index}")
        if index in cut:
            _cut(directory)
        attempts.append(AttemptRecord(f"e{index}", "task", "completed", reward, str(directory)))
    return attempts


def _rows(role: AgentEpisodeRole, attempts: list[AttemptRecord]) -> tuple[dict, list]:
    assert all(verdict.admitted for verdict in role.admit(attempts, 3))
    return role.masking(attempts), role.rows(attempts)


def _advantages(rows: list) -> dict[str, float]:
    return {row.id.split("/")[0]: row.transitions[0].advantage for row in rows}


def test_off_every_episode_trains_as_before(tmp_path: Path) -> None:
    attempts = _group(tmp_path, [1.0, 0.0, 0.0, 0.5], cut={0, 1})
    masking, rows = _rows(AgentEpisodeRole(SamplingContract(temperature=1.0), 64, 4), attempts)
    assert masking == {"truncated_episodes": 2, "masked_episodes": 0, "masked_tokens": 0, "trained_episodes": 4}
    assert len(rows) == 8 and {row.transitions[0].algo_extra[PROMPT_TRAINED_TOKENS] for row in rows} == {4 * 7}


def test_on_a_cut_episode_without_a_positive_reward_leaves_the_loss(tmp_path: Path) -> None:
    rewards = [1.0, 0.0, 0.0, 0.5]
    # Episode 0 was cut but the grader passed it: it trains. Episode 1 was cut with reward 0: it leaves.
    attempts = _group(tmp_path, rewards, cut={0, 1})
    off = _advantages(
        _rows(AgentEpisodeRole(SamplingContract(temperature=1.0), 64, 4), _group(tmp_path / "off", rewards, set()))[1]
    )
    role = AgentEpisodeRole(SamplingContract(temperature=1.0), 64, 4, mask_truncated=True)
    verdicts = role.admit(attempts, 3)
    assert all(v.admitted for v in verdicts)
    masking, rows = role.masking(attempts), role.rows(attempts)
    assert [v.truncated for v in verdicts] == [True, True, False, False]
    assert [v.masked_tokens for v in verdicts] == [0, 7, 0, 0]
    for verdict in verdicts:
        episode_rows = [row for row in rows if row.id.startswith(verdict.episode_id + "/")]
        assert verdict.trained_rows == len(episode_rows)
        tokens = 0
        for row in episode_rows:
            segment = row.transitions[0].recorded
            assert segment is not None
            tokens += segment.trained_tokens
        assert verdict.trained_tokens - verdict.masked_tokens == tokens
    assert masking == {"truncated_episodes": 2, "masked_episodes": 1, "masked_tokens": 7, "trained_episodes": 3}
    kept = _advantages(rows)
    assert sorted(kept) == ["e0", "e2", "e3"]
    # The advantages are the full group's: the left-out reward still counts in the baseline.
    assert kept == pytest.approx({name: off[name] for name in kept})
    # The token divisor counts the kept episodes only.
    assert {row.transitions[0].algo_extra[PROMPT_TRAINED_TOKENS] for row in rows} == {3 * 7}


def test_on_a_group_of_cut_failures_gives_no_rows(tmp_path: Path) -> None:
    attempts = _group(tmp_path, [0.0, 0.0], cut={0, 1})
    masking, rows = _rows(AgentEpisodeRole(SamplingContract(temperature=1.0), 64, 2, mask_truncated=True), attempts)
    assert masking == {
        "truncated_episodes": 2,
        "masked_episodes": 2,
        "masked_tokens": 14,
        "trained_episodes": 0,
    }
    assert rows == []


def test_the_rule_joins_the_objective_exact_resume_identity_only_when_on() -> None:
    base = dict(
        loss_type="prompt-mean-token-mean",
        kl_beta=0.0,
        temperature=1.0,
        use_rollout_logprobs_for_loss=True,
        epsilon_low=0.2,
        epsilon_high=0.2,
        lower_bound_ratio=3.0,
    )
    off = make_recorded_objective(SimpleNamespace(**base, mask_truncated_completions=False)).identity
    assert off == {"agent_actions": "root_chain_v2", "temperature": 1.0, "logprobs_mode": "processed_logprobs"}
    on = make_recorded_objective(SimpleNamespace(**base, mask_truncated_completions=True)).identity
    assert on == {**off, "left_out_episodes": "cut_without_positive_reward"}
    assert GRPOConfig().mask_truncated_completions is False
