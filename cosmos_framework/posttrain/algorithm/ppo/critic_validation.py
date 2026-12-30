# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""How well a critic's values predict held-out episodes' returns: record-only quality metrics.

The validation episodes never train either role. Their targets are Monte-Carlo returns with no
discount and no shaping, so every chain action's target is its episode's verifier reward. Every
metric is a prompt mean: a token's squared error is averaged over its episode's chain actions, then
over the prompt's episodes, then over the prompts, so neither a long episode nor a prompt sampled
more often dominates. Reported against two baselines, the zero predictor (an untrained critic's
zero-initialized head) and a constant (the mean return the critic has trained on so far).
``explained_variance`` is ``1 - Var_w(R - V) / Var_w(R)`` with the same weights, and undefined
(``None``) when every validation episode scored the same.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from cosmos_framework.posttrain.algorithm.ppo.rows import PPOSequenceRow, RowCriticScore


@dataclass(frozen=True)
class CriticCheck:
    """Record-only critic quality over one fixed validation set."""

    mse: float
    explained_variance: float | None
    value_mean: float
    return_mean: float
    first_action_mse: float  # each episode's first chain action
    response_start_mse: float  # the first action of every response
    final_response_mse: float  # the actions of each episode's last response
    zero_mse: float  # the baseline V = 0
    constant: float
    constant_mse: float  # the baseline V = constant
    prompts: int
    episodes: int
    actions: int


def _prompt_mean(errors: dict[str, dict[str, list[float]]]) -> float:
    """Mean over prompts of the mean over their episodes of each episode's mean."""
    means = [
        sum(sum(values) / len(values) for values in episodes.values()) / len(episodes)
        for episodes in errors.values()
        if episodes
    ]
    return sum(means) / len(means)


def critic_check(rows: Sequence[tuple[PPOSequenceRow, RowCriticScore]], *, constant: float) -> CriticCheck:
    """Score one validation set's old values; ``constant`` is the second baseline's prediction."""
    if not rows:
        raise ValueError("a critic check needs validation rows")
    if not math.isfinite(constant):
        raise ValueError(f"the constant baseline must be finite, got {constant!r}")
    episodes: dict[str, list[tuple[PPOSequenceRow, RowCriticScore]]] = {}
    for row, score in rows:
        if len(score.values) != len(row.positions):
            raise ValueError(f"validation row {row.row_id}: values do not align with its positions")
        episodes.setdefault(row.episode_id, []).append((row, score))
    # Per episode: its chain values in chain order, the return, and the indices of the token subsets.
    chains: dict[str, tuple[str, list[float], float, set[int], set[int]]] = {}
    for episode_id, members in episodes.items():
        members.sort(key=lambda member: member[0].row)
        values: list[float] = []
        starts: set[int] = set()
        final: set[int] = set()
        for row, score in members:
            for response in row.responses:
                starts.add(len(values) + response.start)
            values.extend(score.values)
        last_row, _last_score = members[-1]
        last = last_row.responses[-1]
        offset = len(values) - len(last_row.positions)
        final.update(range(offset + last.start, offset + last.start + last.length))
        chains[episode_id] = (last_row.group_id, values, last_row.terminal_reward, starts, final)

    def by_prompt(error: Callable[[float, float], float], subset: Callable[[int, set, set], bool]) -> float:
        table: dict[str, dict[str, list[float]]] = {}
        for episode_id, (group_id, values, target, starts, final) in chains.items():
            chosen = [error(value, target) for index, value in enumerate(values) if subset(index, starts, final)]
            if chosen:
                table.setdefault(group_id, {})[episode_id] = chosen
        return _prompt_mean(table)

    def square(value: float, target: float) -> float:
        return (value - target) ** 2

    every = lambda index, starts, final: True  # noqa: E731
    mse = by_prompt(square, every)
    value_mean = by_prompt(lambda value, target: value, every)
    return_mean = by_prompt(lambda value, target: target, every)
    spread = by_prompt(lambda value, target: (target - return_mean) ** 2, every)
    residual_mean = by_prompt(lambda value, target: target - value, every)
    residual = by_prompt(lambda value, target: (target - value - residual_mean) ** 2, every)
    return CriticCheck(
        mse=mse,
        explained_variance=None if spread == 0.0 else 1.0 - residual / spread,
        value_mean=value_mean,
        return_mean=return_mean,
        first_action_mse=by_prompt(square, lambda index, starts, final: index == 0),
        response_start_mse=by_prompt(square, lambda index, starts, final: index in starts),
        final_response_mse=by_prompt(square, lambda index, starts, final: index in final),
        zero_mse=by_prompt(lambda value, target: target**2, every),
        constant=constant,
        constant_mse=by_prompt(lambda value, target: (constant - target) ** 2, every),
        prompts=len({group_id for group_id, *_rest in chains.values()}),
        episodes=len(chains),
        actions=sum(len(values) for _group, values, *_rest in chains.values()),
    )


__all__ = ["CriticCheck", "critic_check"]
