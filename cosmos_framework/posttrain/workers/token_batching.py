# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Deterministic token-budget packs, planned together across model data lanes."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from cosmos_framework.posttrain.workers.train_order import row_token_count


@dataclass(frozen=True)
class TokenBatchDescriptor:
    """Planning-only row facts; the payload reference stays owned by its producer."""

    id: str
    group_id: str | None
    tokens: int
    row_ref: Any


def token_batch_plan(
    items: list[Any],
    n_mini: int,
    dp_world: int,
    token_budget: int,
    *,
    token_count: Callable[[Any], int] = row_token_count,
) -> list[list[list[list[Any]]]]:
    """Return [optimizer mini][microstep][data lane][sample], preserving mini membership.

    After sorting, every round assigns a sample or closes a pack at each visited lane:
    planning is linear in samples plus emitted slots. Longest/shortest rounds reverse
    their directions independently. A longest round always forces a shortest round.
    A sample exceeding the budget occupies a singleton pack and is never truncated.
    """
    if n_mini < 1 or dp_world < 1 or token_budget < 1 or not items or len(items) % n_mini:
        raise ValueError("Token batching needs a nonempty divisible mini-batch and positive lanes/budget")
    ordered = sorted(items, key=lambda item: (str(item.group_id), str(item.id)))
    width = len(ordered) // n_mini
    plan: list[list[list[list[Any]]]] = []
    for offset in range(0, len(ordered), width):
        rows = sorted(ordered[offset : offset + width], key=token_count, reverse=True)
        lengths = [token_count(row) for row in rows]
        left, right = 0, len(rows) - 1
        steps: list[list[list[Any]]] = []
        longest_forward, shortest_forward = True, False
        while left <= right:
            packs: list[list[Any]] = [[] for _ in range(dp_world)]
            occupancy = [0] * dp_world
            active = list(range(dp_world))
            force_shortest = False
            while active and left <= right:
                fullest = max(occupancy[r] for r in active)
                longest = not force_shortest and (fullest == 0 or lengths[left] <= token_budget - fullest)
                forward = longest_forward if longest else shortest_forward
                if longest:
                    longest_forward = not longest_forward
                else:
                    shortest_forward = not shortest_forward
                closed: set[int] = set()
                for rank in active if forward else reversed(active):
                    if left > right:
                        break
                    index = left if longest else right
                    if packs[rank] and occupancy[rank] + lengths[index] > token_budget:
                        closed.add(rank)  # The shortest cannot fit; this pack is finished.
                        continue
                    packs[rank].append(rows[index])
                    occupancy[rank] += lengths[index]
                    if lengths[index] > token_budget:
                        closed.add(rank)  # Oversized samples run alone.
                    if longest:
                        left += 1
                    else:
                        right -= 1
                active = [rank for rank in active if rank not in closed]
                force_shortest = longest
            steps.append(packs)
        plan.append(steps)
    return plan


def partition_token_rows(items: list[Any], *, dp_world: int, n_mini: int, train_token_budget: int) -> list[list[Any]]:
    """All (microstep, data-lane) slots; mini-window sizes come from the prepared plan."""
    return [
        pack
        for steps in token_batch_plan(items, n_mini, dp_world, train_token_budget)
        for packs in steps
        for pack in packs
    ]


def token_partition_slots(
    *,
    packing_micro_counts: tuple[int, ...],
    n_mini: int,
    n_micro: int,
    mini: int,
    micro: int,
    shuffle: bool = False,
    balance: bool = False,
    **_: Any,
) -> int | None:
    """Expose the prepared plan's size while checking the current optimizer window."""
    if shuffle or balance:
        raise ValueError("Token packing cannot combine with agent balancing or episode shuffling")
    if len(packing_micro_counts) != n_mini or any(count < 1 for count in packing_micro_counts):
        raise ValueError("Token packing requires one positive microstep count per optimizer window")
    if not 0 <= mini < n_mini:
        return None
    if n_micro != packing_micro_counts[mini]:
        raise ValueError("Token packing microstep count differs from the planned optimizer window")
    return sum(packing_micro_counts) if 0 <= micro < n_micro else None


def token_partition_slot(*, packing_micro_counts: tuple[int, ...], mini: int, micro: int, **_: Any) -> int:
    """Flatten variable-length mini windows into the shared partition's slot order."""
    return sum(packing_micro_counts[:mini]) + micro


def select_token_chunk(
    items: list[Any],
    *,
    mini: int,
    micro: int,
    n_mini: int,
    n_micro: int,
    dp_rank: int,
    dp_world: int,
    train_token_budget: int,
    packing_micro_counts: tuple[int, ...] = (),
    ahead_pass: bool = False,
    shuffle: bool = False,
    balance: bool = False,
    balance_train_samples: bool = False,
) -> list[Any]:
    """Local/fallback selection of the same pack served by the leader's cached partition.

    ``ahead_pass`` only controls bulk readers. Token packing owns length balancing, so
    ``balance_train_samples`` does not change this plan. Agent balancing/shuffling are incompatible.
    """
    if shuffle or balance:
        raise ValueError("Token packing cannot combine with agent balancing or episode shuffling")
    world = max(dp_world, 1)
    plan = token_batch_plan(items, n_mini, world, train_token_budget)
    counts = tuple(len(steps) for steps in plan)
    if packing_micro_counts and packing_micro_counts != counts:
        raise ValueError("Token packing counts differ from the prepared plan")
    slots = token_partition_slots(packing_micro_counts=counts, n_mini=n_mini, n_micro=n_micro, mini=mini, micro=micro)
    return plan[mini][micro][dp_rank] if slots is not None and 0 <= dp_rank < world else []
