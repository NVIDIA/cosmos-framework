# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Token-balanced selection hands each replayed segment to exactly one rank and one forward."""

from __future__ import annotations

import pytest

from cosmos_framework.posttrain.schema import ObsBundle, RecordedSegment, Trajectory, Transition
from cosmos_framework.posttrain.workers.dispatch import balanced_micro_count, balanced_plan, select_chunk

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _row(name: str, tokens: int, group: str = "g") -> Trajectory:
    segment = RecordedSegment("d", 0, "0" * 64, "r", "s", name, tokens, 1, 1)
    return Trajectory(transitions=[Transition(obs=ObsBundle(id=group), recorded=segment)], id=name, group_id=group)


def test_every_row_runs_once_and_ranks_balance_tokens() -> None:
    lengths = [34000, 30000, 21000, 12000, 9000, 8000, 8000, 7000, 3000]
    rows = [_row(f"r{index}", tokens) for index, tokens in enumerate(lengths)]
    count = balanced_micro_count(rows, 4)
    chunks = {
        rank: [
            select_chunk(rows, mini=0, micro=m, n_mini=1, n_micro=count, dp_rank=rank, dp_world=4, balance=True)
            for m in range(count)
        ]
        for rank in range(4)
    }
    selected = [item.id for rank in chunks.values() for chunk in rank for item in chunk]
    assert sorted(selected) == sorted(row.id for row in rows)
    assert all(len(chunk) <= 1 for rank in chunks.values() for chunk in rank)
    loads = [sum(row.transitions[0].recorded.tokens for chunk in chunks[rank] for row in chunk) for rank in range(4)]
    # Greedy longest-first: [34k], [30k], [21k 8k 7k], [12k 9k 8k 3k] tokens.
    assert loads == [34000, 30000, 36000, 32000]
    # Shorter ranks receive empty chunks (probe forwards) so every rank runs `count` forwards.
    assert {len(chunks[rank]) for rank in chunks} == {count}
    assert any(chunk == [] for rank in chunks.values() for chunk in rank)


def test_the_plan_is_independent_of_arrival_order() -> None:
    rows = [_row(f"r{index}", 1000 * (index % 5 + 1), group=f"g{index % 3}") for index in range(11)]
    shuffled = rows[5:] + rows[:5]
    assert [[r.id for r in rank] for rank in balanced_plan(rows, 3)] == [
        [r.id for r in rank] for rank in balanced_plan(shuffled, 3)
    ]


def test_a_window_size_other_than_the_plan_is_refused() -> None:
    rows = [_row(f"r{index}", 100 + index) for index in range(5)]
    count = balanced_micro_count(rows, 2)
    with pytest.raises(ValueError, match="token-balanced plan"):
        select_chunk(rows, mini=0, micro=0, n_mini=1, n_micro=count + 1, dp_rank=0, dp_world=2, balance=True)
    with pytest.raises(ValueError, match="n_mini=1"):
        select_chunk(rows, mini=0, micro=0, n_mini=2, n_micro=count, dp_rank=0, dp_world=2, balance=True)
