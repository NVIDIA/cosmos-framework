# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Critic validation metrics: prompt means of per-episode errors against the episodes' returns, two baselines."""

from __future__ import annotations

import pytest

from cosmos_framework.posttrain.algorithm.ppo.critic_validation import critic_check
from cosmos_framework.posttrain.algorithm.ppo.rows import PPOResponse, PPOSequenceRow, RowCriticScore
from cosmos_framework.posttrain.schema import RecordedSegment

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _rows(
    episode: str, group: str, reward: float, rows: list[list[list[float]]]
) -> list[tuple[PPOSequenceRow, RowCriticScore]]:
    """An episode's rows; each row lists its responses, each response its actions' old values."""
    out, step = [], 0
    for number, responses in enumerate(rows):
        positions, items, values = [], [], []
        for response in responses:
            items.append(PPOResponse(f"{episode}-{step}", step, len(positions), len(response)))
            positions += range(10 + 3 * len(positions), 10 + 3 * len(positions) + len(response))
            values += response
            step += 1
        row = PPOSequenceRow(
            row_id=f"{episode}/{number}",
            episode_id=episode,
            group_id=group,
            row=number,
            rows=len(rows),
            policy_version=0,
            recording=RecordedSegment("/r", number, "0" * 64, "last", "s", f"{episode}{number}", 500, 50, 0),
            positions=tuple(positions),
            old_logprobs=(-0.1,) * len(positions),
            responses=tuple(items),
            excluded=(),
            terminal_reward=reward,
            terminated=True,
            truncated=False,
            prompt_tokens=100,
        )
        out.append((row, RowCriticScore(tuple(values), (0.0,) * len(items))))
    return out


def _batch() -> list[tuple[PPOSequenceRow, RowCriticScore]]:
    # Prompt p has a long two-row episode (return 1) and a short one (return 0); prompt q one episode (return 1).
    return [
        *_rows("long", "p", 1.0, [[[0.5, 0.5], [1.0]], [[0.0, 0.0, 1.0]]]),
        *_rows("short", "p", 0.0, [[[0.5]]]),
        *_rows("other", "q", 1.0, [[[1.0, 0.0]]]),
    ]


def test_every_metric_is_a_prompt_mean_of_episode_means() -> None:
    check = critic_check(_batch(), constant=0.25)
    # Per-episode mean squared errors: long (0.25+0.25+0+1+1+0)/6, short 0.25, other (0+1)/2.
    long, short, other = 2.5 / 6, 0.25, 0.5
    assert check.mse == pytest.approx(((long + short) / 2 + other) / 2)
    assert check.zero_mse == pytest.approx(((1.0 + 0.0) / 2 + 1.0) / 2)
    assert check.constant == 0.25
    assert check.constant_mse == pytest.approx(((0.5625 + 0.0625) / 2 + 0.5625) / 2)
    assert check.value_mean == pytest.approx(((3.0 / 6 + 0.5) / 2 + 0.5) / 2)
    assert check.return_mean == pytest.approx(((1.0 + 0.0) / 2 + 1.0) / 2)
    # The first chain action of each episode; every response's first action; the last response's actions.
    assert check.first_action_mse == pytest.approx(((0.25 + 0.25) / 2 + 0.0) / 2)
    assert check.response_start_mse == pytest.approx(((0.25 + 0.0 + 1.0) / 3 + 0.25) / 2 / 2 + 0.0 / 2)
    assert check.final_response_mse == pytest.approx(((1.0 + 1.0 + 0.0) / 3 + 0.25) / 2 / 2 + 0.5 / 2)
    assert (check.prompts, check.episodes, check.actions) == (2, 3, 9)
    # Explained variance with the same weights: 1 - Var_w(R - V) / Var_w(R).
    residual_mean = ((1.0 - 3.0 / 6 + 0.0 - 0.5) / 2 + (1.0 - 0.5)) / 2
    residual = (
        (
            sum((1.0 - v - residual_mean) ** 2 for v in (0.5, 0.5, 1.0, 0.0, 0.0, 1.0)) / 6
            + (0.0 - 0.5 - residual_mean) ** 2
        )
        / 2
        + sum((1.0 - v - residual_mean) ** 2 for v in (1.0, 0.0)) / 2
    ) / 2
    spread = (((1.0 - 0.75) ** 2 + (0.0 - 0.75) ** 2) / 2 + (1.0 - 0.75) ** 2) / 2
    assert check.explained_variance == pytest.approx(1.0 - residual / spread)


def test_an_untrained_critic_is_its_own_zero_baseline() -> None:
    zero = [(row, RowCriticScore((0.0,) * len(row.positions), critic.bootstraps)) for row, critic in _batch()]
    check = critic_check(zero, constant=0.0)
    # Bit-for-bit: the same prompt means of the same squares.
    assert check.mse == check.zero_mse == check.constant_mse


def test_explained_variance_is_undefined_when_every_episode_scored_alike() -> None:
    same = [
        *_rows("a", "p", 1.0, [[[0.2, 0.4]]]),
        *_rows("b", "q", 1.0, [[[0.9]]]),
    ]
    check = critic_check(same, constant=0.5)
    assert check.explained_variance is None and check.mse > 0.0


def test_a_long_episode_does_not_outweigh_its_prompt() -> None:
    # Two prompts, one with a 50-action episode: its prompt still weighs one half.
    batch = [*_rows("long", "p", 1.0, [[[0.0] * 50]]), *_rows("short", "q", 0.0, [[[1.0]]])]
    assert critic_check(batch, constant=0.0).mse == pytest.approx(1.0)
    # A token mean would weigh the long episode's 50 errors against the short one's single error.
    biased = [*_rows("long", "p", 1.0, [[[0.5] * 50]]), *_rows("short", "q", 0.0, [[[1.0]]])]
    check = critic_check(biased, constant=0.0)
    token_mean = (50 * 0.25 + 1.0) / 51
    assert check.mse == pytest.approx((0.25 + 1.0) / 2) and check.mse != pytest.approx(token_mean)


def test_a_check_refuses_values_that_do_not_align() -> None:
    (row, critic), *rest = _batch()
    with pytest.raises(ValueError, match="do not align"):
        critic_check([(row, RowCriticScore(critic.values[:-1], critic.bootstraps)), *rest], constant=0.0)
    with pytest.raises(ValueError, match="needs validation rows"):
        critic_check([], constant=0.0)
