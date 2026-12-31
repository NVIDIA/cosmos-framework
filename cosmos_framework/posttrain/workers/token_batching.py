# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Deterministic token-budget packs, planned together across model data lanes."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from cosmos_framework.posttrain.workers.packing_strategies import packing_strategy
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
    strategy: str = "long_short",
    alignment: int = 1,
    token_count: Callable[[Any], int] = row_token_count,
    linear_weight: int | None = None,
) -> list[list[list[list[Any]]]]:
    """Return [optimizer mini][microstep][data lane][sample], preserving mini membership.

    The canonical order fixes update membership and breaks length ties independently of
    producer order. Each strategy sees only one window of lengths, never a payload.
    """
    if n_mini < 1 or dp_world < 1 or token_budget < 1 or not items or len(items) % n_mini:
        raise ValueError("Token batching needs a nonempty divisible mini-batch and positive lanes/budget")
    if type(alignment) is not int or alignment < 1:
        raise ValueError("Document alignment must be a positive token multiple")
    planner = packing_strategy(strategy, linear_weight=linear_weight)
    ordered = sorted(items, key=lambda item: (str(item.group_id), str(item.id)))
    width = len(ordered) // n_mini
    plan: list[list[list[list[Any]]]] = []
    for offset in range(0, len(ordered), width):
        rows = sorted(ordered[offset : offset + width], key=token_count, reverse=True)
        lengths = [token_count(row) for row in rows]
        if min(lengths) <= 0:
            raise ValueError("Token packing needs positive row lengths")
        raw_lengths = lengths
        if alignment > 1:
            # Charge for physical gaps, conservatively reserving the last gap as well.
            # Keep ordering, admission, masks, teacher signatures and telemetry in real tokens.
            lengths = [n + (-n) % alignment for n in lengths]
        steps = planner(lengths, dp_world, token_budget, raw_lengths)
        plan.append([[[rows[i] for i in pack] for pack in step] for step in steps])
    return plan


# The Agent controller has the source metadata already. Distribute its immutable ID
# layout once so a teacher's differently partitioned output cannot change the plan.
_RecordingIdentity = tuple[Any, str | None, str | None, int | None]
AgentSlots = tuple[tuple[tuple[str, int, _RecordingIdentity | None], ...], ...]


def _source_identity(row: Any) -> _RecordingIdentity:
    (transition,) = row.transitions
    if transition.recorded is None:
        raise ValueError(f"Missing agent recording for {row.id}")
    return transition.recorded, row.session, row.group_id, transition.policy_info.get("weight_version")


def agent_slots(steps: list[list[list[Any]]], *, signed: bool = False) -> AgentSlots:
    # With a separate teacher batch, pin the original Recording (including its digest,
    # exclusions and version). An ID and length alone cannot detect a stale score.
    return tuple(
        tuple((str(row.id), row_token_count(row), _source_identity(row) if signed else None) for row in pack)
        for step in steps
        for pack in step
    )


def _join_agent_rows(items: list[Any], slots: AgentSlots, world: int) -> list[list[Any]]:
    """Join the selected plan to the actual (possibly teacher-scored) rows, exactly once."""
    by_id = {str(item.id): item for item in items}
    if len(by_id) != len(items) or not slots or len(slots) % world:
        raise ValueError("Invalid agent packing slots or duplicate source row")
    out: list[list[Any]] = []
    for slot in slots:
        pack = []
        for key, length, identity in slot:
            row = by_id.pop(key, None)
            if row is None or row_token_count(row) != length:
                raise ValueError(f"Missing, duplicate or changed agent row {key!r}")
            if identity is not None and identity != _source_identity(row):
                raise ValueError(f"Scored agent recording differs from the selected row {key!r}")
            pack.append(row)
        out.append(pack)
    if by_id:
        raise ValueError("Unexpected agent rows outside the packing plan")
    return out


def partition_token_rows(
    items: list[Any],
    *,
    dp_world: int,
    n_mini: int,
    train_token_budget: int,
    token_pack_strategy: str = "long_short",
    recorded_slots: AgentSlots | None = None,
) -> list[list[Any]]:
    """All (microstep, data-lane) slots; mini-window sizes come from the prepared plan."""
    if recorded_slots is not None:
        return _join_agent_rows(items, recorded_slots, dp_world)
    return [
        pack
        for steps in token_batch_plan(items, n_mini, dp_world, train_token_budget, strategy=token_pack_strategy)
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
    token_pack_strategy: str = "long_short",
    recorded_slots: AgentSlots | None = None,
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
    if recorded_slots is not None:
        if n_mini != 1 or len(recorded_slots) != n_micro * world or packing_micro_counts != (n_micro,):
            raise ValueError("Agent packing slots differ from the prepared window")
        if mini != 0 or not 0 <= micro < n_micro or not 0 <= dp_rank < world:
            return []
        return _join_agent_rows(items, recorded_slots, world)[micro * world + dp_rank]
    plan = token_batch_plan(items, n_mini, world, train_token_budget, strategy=token_pack_strategy)
    counts = tuple(len(steps) for steps in plan)
    if packing_micro_counts and packing_micro_counts != counts:
        raise ValueError("Token packing counts differ from the prepared plan")
    slots = token_partition_slots(packing_micro_counts=counts, n_mini=n_mini, n_micro=n_micro, mini=mini, micro=micro)
    return plan[mini][micro][dp_rank] if slots is not None and 0 <= dp_rank < world else []
