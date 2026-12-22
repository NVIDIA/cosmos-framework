# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Offline RFT episode reading (read_rft_episode) and root-agent filtering."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from cosmos_framework.posttrain.data.packer import agent_episode
from cosmos_framework.posttrain.data.packer.agent_episode import (
    IneligibleEpisode,
    episode_actions,
    load_segment,
    read_episode,
    read_rft_episode,
    root_episode,
)
from cosmos_framework.posttrain.roles.rollout.serving.sampling import SamplingContract
from cosmos_framework.posttrain.tests.helpers.agent_episode_trace import SegmentPlan, write_episode

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _patch_trace(directory: Path, *, weight_version: int | None) -> None:
    path = directory / "trace.json"
    trace = json.loads(path.read_text())
    trace["metadata"]["weight_version"] = weight_version
    path.write_text(json.dumps(trace))


def test_read_rft_episode_accepts_fixed_weight_evaluation_and_read_episode_stays_strict(tmp_path: Path) -> None:
    directory = write_episode(
        tmp_path / "ep",
        [SegmentPlan([([10, 11], [12, 13]), ([14], [15, 16])])],
        purpose="evaluation",
        logprobs_mode="raw_logprobs",
        sampling={"temperature": 1.0},
    )
    _patch_trace(directory, weight_version=None)
    # Remove token_logprobs from segment and remove requests/ to verify RFT requires neither.
    segment_path = directory / "segments" / "000000.json"
    segment = json.loads(segment_path.read_text())
    segment.pop("token_logprobs")
    segment_path.write_text(json.dumps(segment))
    shutil.rmtree(directory / "requests")

    # Online RL path stays strictly guarded.
    with pytest.raises(IneligibleEpisode, match="purpose 'evaluation' is not training"):
        read_episode(directory, weight_version=0, sampling=SamplingContract(temperature=1.0), max_tokens=64)

    # RFT path admits fixed-weight evaluation trace without logprobs or request inputs.
    episode = read_rft_episode(directory, max_tokens=64, sampling=SamplingContract(temperature=1.0))
    assert episode.weight_version is None
    assert len(episode.segments) == 1
    assert episode.segments[0].weight_version is None
    root_ep = root_episode(episode, episode_actions(episode))
    assert len(root_ep.segments) == 1
    loaded = load_segment(root_ep.segments[0], require_model_inputs=False)
    assert loaded.token_ids.tolist() == [10, 11, 12, 13, 14, 15, 16]
    assert loaded.loss_mask.tolist() == [False, False, True, True, False, True, True]
    assert loaded.logprobs.numel() == 0

    # Optional SamplingContract still rejects mismatched temperature when requested.
    with pytest.raises(IneligibleEpisode, match="temperature=1.0"):
        read_rft_episode(directory, max_tokens=64, sampling=SamplingContract(temperature=0.7))

    # Passing sampling=None allows any recorded sampling parameters.
    unconstrained = read_rft_episode(directory, max_tokens=64, sampling=None)
    assert unconstrained.trained_tokens == 4

    # Structural token/mask bugs are still refused.
    bad = json.loads(segment_path.read_text())
    bad["loss_mask"][0] = 1
    segment_path.write_text(json.dumps(bad))
    with pytest.raises(IneligibleEpisode, match="first token is marked sampled"):
        read_rft_episode(directory, max_tokens=64)


def test_read_rft_episode_filters_claude_code_subagent_segments(tmp_path: Path) -> None:
    # Both segments open with the same prompt. Only the first turn of the mixed segment is a root call.
    root = {"kind": "claude-code", "session_id": "s"}
    child = {**root, "agent_id": "explore"}
    directory = write_episode(
        tmp_path / "claude",
        [
            SegmentPlan([([100, 1, 2, 100, 3], [4, 5]), ([6], [7])]),
            SegmentPlan([([100, 1, 2, 100, 3], [7, 8])]),
        ],
        purpose="evaluation",
        logprobs_mode="raw_logprobs",
        agent="claude-code",
        origins={"r00": root, "r01": child, "r10": child},
        events=[],
    )
    _patch_trace(directory, weight_version=None)
    episode = read_rft_episode(directory, max_tokens=64, sampling=SamplingContract(temperature=1.0))
    root_ep = root_episode(episode, episode_actions(episode))
    assert len(root_ep.segments) == 1 and root_ep.segments[0].index == 0
    loaded = load_segment(root_ep.segments[0], require_model_inputs=False)
    assert loaded.token_ids.tolist() == [100, 1, 2, 100, 3, 4, 5, 6, 7]
    assert loaded.loss_mask.tolist() == [False] * 5 + [True, True, False, False]


def test_legacy_claude_rft_keeps_rewritten_prompts_without_origin(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(agent_episode, "_WARNED_FALLBACK_AGENTS", set())
    directory = write_episode(
        tmp_path / "legacy",
        [SegmentPlan([([100, 1, 2, 100, 3], [4, 5])]), SegmentPlan([([100, 9, 9, 100, 6], [7, 8])])],
        purpose="evaluation",
        agent="claude-code",
    )
    episode = read_rft_episode(directory, max_tokens=64)
    assert root_episode(episode, episode_actions(episode)).segments == episode.segments
    assert "agent 'claude-code' carries no request-level origin" in caplog.text


def test_dsh_cannot_reuse_a_single_message_event_for_two_generations(tmp_path: Path) -> None:
    directory = write_episode(tmp_path / "dsh", [SegmentPlan([([1], [2]), ([3], [4])])], purpose="evaluation")
    path = directory / "trace.json"
    trace = json.loads(path.read_text())
    trace["requests"][1]["response_id"] = trace["requests"][0]["response_id"]
    path.write_text(json.dumps(trace))
    with pytest.raises(IneligibleEpisode, match="generation r01 belongs to no recorded agent"):
        episode_actions(read_rft_episode(directory, max_tokens=64))
