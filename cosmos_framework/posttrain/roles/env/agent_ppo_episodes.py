# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Env-side admission of published agent attempts for PPO and their conversion to recorded rows.

Admission shares the agent GRPO cell's root-chain view of an
episode (``data/packer/agent_episode.py::episode_actions``): the generations' order and their attribution
to the root agent's chain must be provable, else the episode is refused with the reason. Rows are the
public PPO rows (``algorithm/ppo/rows.py``): one per recorded segment or refused generation that holds a
chain action, its chain positions grouped into responses that carry their step in the chain, a
subagent's sampled tokens listed as excluded. ``M_p`` counts the chain actions of every episode of the
prompt in the batch. Each episode's verifier reward is its terminal reward; a scored episode is a true
termination.
"""

from __future__ import annotations

import json
from pathlib import Path

from cosmos_framework.posttrain.algorithm.ppo.rows import PPOResponse, PPOSequenceRow, row_to_trajectory
from cosmos_framework.posttrain.data.packer.agent_episode import (
    ActionSpan,
    Episode,
    SamplingContract,
)
from cosmos_framework.posttrain.roles.env.agent_episodes import AgentEpisodeRole, AttemptRecord
from cosmos_framework.posttrain.schema import RecordedSegment, Trajectory


def _row_logprobs(episode: Episode, segment: RecordedSegment) -> dict[int, float]:
    """The recorded raw logprob of each sampled token of one row, by unshifted position."""
    directory = Path(episode.directory)
    if segment.failed:
        trace = json.loads((directory / "trace.json").read_text())
        record = next(r for r in trace["requests"] if r["request_id"] == segment.last_request_id)
        start = record["prompt_tokens"]
        return {start + offset: float(value) for offset, value in enumerate(record["output_logprobs"])}
    recorded = json.loads((directory / "segments" / f"{segment.index:06d}.json").read_text())
    return {
        index: float(value)
        for index, (keep, value) in enumerate(zip(recorded["loss_mask"], recorded["token_logprobs"], strict=True))
        if keep
    }


def episode_rows(
    episode: Episode,
    spans: tuple[ActionSpan, ...],
    *,
    episode_id: str,
    group_id: str,
    reward: float,
    prompt_tokens: int,
) -> list[PPOSequenceRow]:
    """One episode's rows: those holding a chain action, numbered among themselves in lineage order."""
    kept = [row for row in range(len(episode.segments)) if any(span.main and span.row == row for span in spans)]
    rows: list[PPOSequenceRow] = []
    step = 0
    for number, row in enumerate(kept):
        segment = episode.segments[row]
        logprobs = _row_logprobs(episode, segment)
        positions: list[int] = []
        responses: list[PPOResponse] = []
        excluded: list[int] = []
        for span in (span for span in spans if span.row == row):
            window = range(span.start, span.start + span.length)
            if not span.main:
                excluded.extend(window)
                continue
            if span.length:
                responses.append(PPOResponse(span.request_id, step, len(positions), span.length))
                positions.extend(window)
                step += 1
        if episode.weight_version is None:
            raise ValueError(f"PPO episode {episode_id} has no committed weight_version")
        rows.append(
            PPOSequenceRow(
                row_id=f"{episode_id}/{number:03d}",
                episode_id=episode_id,
                group_id=group_id,
                row=number,
                rows=len(kept),
                policy_version=episode.weight_version,
                recording=segment,
                positions=tuple(positions),
                old_logprobs=tuple(logprobs[position] for position in positions),
                responses=tuple(responses),
                excluded=tuple(sorted(excluded)),
                terminal_reward=reward,
                terminated=True,
                truncated=False,
                prompt_tokens=prompt_tokens,
            )
        )
    return rows


class AgentPPOEpisodeRole(AgentEpisodeRole):
    """Admit published attempts for PPO and emit their recorded rows; ``group_size`` is samples per prompt."""

    def __init__(self, sampling: SamplingContract, max_tokens: int, samples_per_prompt: int) -> None:
        super().__init__(sampling, max_tokens, samples_per_prompt)

    def rows(self, attempts: list[AttemptRecord]) -> list[Trajectory]:
        """The PPO rows of the admitted attempts; every attempt must have been admitted."""
        missing = [attempt.episode_id for attempt in attempts if attempt.episode_id not in self._admitted]
        if missing:
            raise ValueError(f"{len(missing)} attempt(s) were not admitted, first {missing[0]}")
        chain_actions: dict[str, int] = {}
        for attempt in attempts:
            actions = sum(span.length for span in self._spans[attempt.episode_id] if span.main)
            chain_actions[attempt.group_id] = chain_actions.get(attempt.group_id, 0) + actions
        trajectories = [
            row_to_trajectory(row)
            for attempt in attempts
            for row in episode_rows(
                self._admitted[attempt.episode_id],
                self._spans[attempt.episode_id],
                episode_id=attempt.episode_id,
                group_id=attempt.group_id,
                reward=float(attempt.reward),
                prompt_tokens=chain_actions[attempt.group_id],
            )
        ]
        self.discard()
        return trajectories


__all__ = ["AgentPPOEpisodeRole", "episode_rows"]
