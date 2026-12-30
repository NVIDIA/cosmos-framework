# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""The ingress selection predicate: one owner for the mini, micro and dp axes."""

import hashlib
import itertools
import random
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest

from cosmos_framework.posttrain.roles.core.dispatch import DISPATCH
from cosmos_framework.posttrain.workers.dispatch import (
    partition_train_rows,
    select_chunk,
    train_partition_slot,
    train_partition_slots,
)
from cosmos_framework.posttrain.workers.worker_group import Partition


@dataclass
class _Item:
    group_id: str
    id: str
    # One item per episode, the shape text GRPO produces: `select_chunk` falls back to `id` and
    # each item is its own DP unit.
    session: str | None = None


@dataclass
class _LegacyItem:
    """The pre-feature duck type: selection historically required only these two fields."""

    group_id: str
    id: str


def _items(n: int) -> list[_Item]:
    """n fake trajectories with the two fields the canonical key reads.

    `group_id` is zero-padded so the canonical string sort agrees with construction order (unpadded
    ids like "g10" < "g2" sort differently from the order they were built in). That lets a test
    spell the canonical order as `sorted(...)` without restating the key.
    """
    return [_Item(group_id=f"g{i // 4:04d}", id=f"t{i:03d}") for i in range(n)]


def _legacy_select_chunk(
    items: list,
    *,
    mini: int,
    micro: int,
    n_mini: int,
    n_micro: int,
    dp_rank: int,
    dp_world: int,
) -> list:
    """The exact selector from the MR base, kept as the disabled-path oracle."""
    ordered = sorted(items, key=lambda item: (str(item.group_id), str(item.id)))
    mini_len = len(ordered) // n_mini
    chunk = ordered[mini * mini_len : (mini + 1) * mini_len]
    micro_len = mini_len // n_micro
    chunk = chunk[micro * micro_len : (micro + 1) * micro_len]
    if dp_world <= 1:
        return chunk
    return [item for index, item in enumerate(chunk) if index % dp_world == dp_rank]


@pytest.mark.L0
@pytest.mark.CPU
def test_length_order_groups_across_prompts_within_each_optimizer_step() -> None:
    lengths = [1, 9, 2, 9, 3, 8, 4, 7, 14, 6, 15, 5, 16, 4, 17, 3]
    rows = [
        SimpleNamespace(
            id=i,
            group_id=f"p{i // 4}",
            transitions=[SimpleNamespace(policy_info={"completion_boundary": {"full_sequence_token_count": length}})],
        )
        for i, length in enumerate(lengths)
    ]
    # Each row lists ranks 0–3 in one microstep. IDs 1 and 3 tie on length. Microsteps 1 and 3
    # list their rank block in reverse (snake order), so rank 0 does not always get the longest row.
    expected_ids = (((1, 3, 5, 7), (0, 2, 4, 6)), ((14, 12, 10, 8), (15, 13, 11, 9)))
    for mini, steps in enumerate(expected_ids):
        for micro, rank in itertools.product(range(len(steps)), range(4)):
            selected = select_chunk(
                rows[::-1],
                mini=mini,
                micro=micro,
                n_mini=2,
                n_micro=2,
                dp_rank=rank,
                dp_world=4,
                balance_train_samples=True,
            )
            assert [row.id for row in selected] == [steps[micro][rank]]


def _length_rows(lengths: list[int]) -> list[SimpleNamespace]:
    return [
        SimpleNamespace(
            id=f"t{i:03d}",
            group_id=f"p{i // 4:04d}",
            transitions=[SimpleNamespace(policy_info={"completion_boundary": {"full_sequence_token_count": length}})],
        )
        for i, length in enumerate(lengths)
    ]


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("balance_train_samples", [False, True])
def test_leader_metadata_partition_matches_actor_selection(balance_train_samples: bool) -> None:
    """The leader-side `apply_partition` slices must equal each rank's `select_chunk` result."""
    from cosmos_framework.posttrain.workers.ray import _HostImpl

    host = _HostImpl.__new__(_HostImpl)
    # Distinct pseudo-random lengths with ties, so length order, snake order and ID ties all matter.
    rows = _length_rows([(i * 37) % 23 + 1 for i in range(96)])
    for n_mini, n_micro, dp_world in itertools.product([1, 2, 3], [1, 2, 4], [1, 2, 3, 4, 8]):
        if len(rows) % (n_mini * n_micro):
            continue
        # Two producers, as the grid hands the leader one metadata list per source cell.
        slices = host.apply_partition(
            "cosmos_framework.posttrain.workers.dispatch:partition_train_rows",
            "cosmos_framework.posttrain.workers.dispatch:concat_batches",
            dp_world,
            {"n_mini": n_mini, "n_micro": n_micro, "balance_train_samples": balance_train_samples},
            rows[1::2][::-1],
            rows[::2],
        )
        index = 0
        for mini, micro, rank in itertools.product(range(n_mini), range(n_micro), range(dp_world)):
            selected = select_chunk(
                rows,
                mini=mini,
                micro=micro,
                n_mini=n_mini,
                n_micro=n_micro,
                dp_rank=rank,
                dp_world=dp_world,
                balance_train_samples=balance_train_samples,
            )
            assert [row.id for row in slices[index]] == [row.id for row in selected], (n_mini, n_micro, dp_world)
            index += 1
        assert index == len(slices)


@pytest.mark.L0
@pytest.mark.CPU
def test_snake_order_alternates_the_longest_row_across_ranks() -> None:
    """With one row per rank per microstep, rank 0 is not always the longest row of its microstep."""
    rows = _length_rows(list(range(1, 17)))
    length = {row.id: i + 1 for i, row in enumerate(rows)}
    heaviest = []
    for micro in range(4):
        lengths = []
        for rank in range(4):
            (selected,) = select_chunk(
                rows,
                mini=0,
                micro=micro,
                n_mini=1,
                n_micro=4,
                dp_rank=rank,
                dp_world=4,
                balance_train_samples=True,
            )
            lengths.append(length[selected.id])
        assert sorted(lengths, reverse=True) == list(range(16 - 4 * micro, 12 - 4 * micro, -1))
        heaviest.append(lengths.index(max(lengths)))
    assert heaviest == [0, 3, 0, 3]


@pytest.mark.L0
@pytest.mark.CPU
def test_length_order_requires_realized_sequence_length() -> None:
    row = SimpleNamespace(id="missing-length", transitions=[SimpleNamespace(policy_info={})], group_id="p")
    with pytest.raises(ValueError, match="missing-length"):
        select_chunk([row], mini=0, micro=0, n_mini=1, n_micro=1, dp_rank=0, dp_world=1, balance_train_samples=True)


@pytest.mark.L0
@pytest.mark.CPU
def test_selection_is_an_exact_partition() -> None:
    """Every item claimed by exactly ONE (rank, mini, micro) triple — never twice, never dropped.
    This is the 1/dp_world**2 regression test: a double-shard drops items and fails here."""
    # Both batch sizes are multiples of 64 = max(n_mini) * max(n_micro) * max(dp_world), so
    # `chunk_len % dp_world == 0` (the precondition select_chunk is documented to assume)
    # holds for every combination below and "equal shares, always" is achievable.
    cases = itertools.product([64, 128], [1, 2, 4], [1, 2, 4], [1, 2, 4])
    for batch, n_mini, n_micro, dp_world in cases:
        items = _items(batch)
        claimed: list[str] = []
        for rank, mini, micro in itertools.product(range(dp_world), range(n_mini), range(n_micro)):
            got = select_chunk(
                items,
                mini=mini,
                micro=micro,
                n_mini=n_mini,
                n_micro=n_micro,
                dp_rank=rank,
                dp_world=dp_world,
            )
            assert len(got) == batch // (n_mini * n_micro * dp_world)  # equal shares, always
            claimed.extend(item.id for item in got)
        assert sorted(claimed) == sorted(item.id for item in items)
        assert len(claimed) == len(set(claimed))


@pytest.mark.L0
@pytest.mark.CPU
def test_default_dp_axis_matches_the_legacy_rank_mapping() -> None:
    """Without the opt-in, each rank must retain its exact pre-feature item assignment."""
    items = _items(64)
    for dp_world in [1, 2, 4, 8]:
        for rank in range(dp_world):
            kwargs = dict(mini=0, micro=0, n_mini=1, n_micro=1, dp_rank=rank, dp_world=dp_world)
            got = select_chunk(items, **kwargs)
            expected = _legacy_select_chunk(items, **kwargs)
            assert [item.id for item in got] == [item.id for item in expected]


@pytest.mark.L0
@pytest.mark.CPU
def test_default_matches_legacy_for_every_axis_and_item_shape() -> None:
    """The disabled branch ignores new episode metadata and accepts the old duck type."""
    bare = [_LegacyItem(group_id=f"g{i // 4:04d}", id=f"t{i:03d}") for i in range(64)]
    episodic = [_Item(group_id=f"g{i // 4:04d}", id=f"t{i:03d}", session=f"session-{i // 2}") for i in range(64)]
    for items in (bare, episodic):
        for n_mini, n_micro, dp_world in itertools.product([1, 2, 4], repeat=3):
            for rank, mini, micro in itertools.product(range(dp_world), range(n_mini), range(n_micro)):
                kwargs = {
                    "mini": mini,
                    "micro": micro,
                    "n_mini": n_mini,
                    "n_micro": n_micro,
                    "dp_rank": rank,
                    "dp_world": dp_world,
                }
                got = select_chunk(items, **kwargs)
                expected = _legacy_select_chunk(items, **kwargs)
                assert [item.id for item in got] == [item.id for item in expected]


@pytest.mark.L0
@pytest.mark.CPU
def test_the_permutation_is_opt_in_deterministic_and_not_the_sort() -> None:
    """Three things, each of which fails silently on its own.

    Off by default, or an opt-in switch is not opt-in and every existing caller's training order
    moves under it. Deterministic when on, because ranks chunk the same whole batch independently
    and a permutation that differed between them would hand two ranks the same item and drop
    another -- no error, just a quietly wrong batch. And actually a permutation: one that
    degenerated back to the sort would restore the ordering it exists to break (an episode's steps
    share one advantage; consecutive optimizer steps must not all be that episode's), again with
    no symptom but a training curve.
    """
    items = _items(64)
    kwargs = dict(mini=0, micro=0, n_mini=1, n_micro=1, dp_rank=0, dp_world=1)
    canonical = sorted(item.id for item in items)

    # Default: the sort, untouched. This is the contract every caller that does not ask for a
    # permutation still gets, and it is what makes leaving `shuffle` off byte-identical.
    assert [item.id for item in select_chunk(items, **kwargs)] == canonical

    shuffled = [item.id for item in select_chunk(items, shuffle=True, **kwargs)]
    assert shuffled == [item.id for item in select_chunk(list(reversed(items)), shuffle=True, **kwargs)]
    assert shuffled != canonical
    assert sorted(shuffled) == canonical  # a permutation, not a filter


@pytest.mark.L0
@pytest.mark.CPU
def test_enabled_path_keeps_each_episode_on_one_dp_rank() -> None:
    """Episode-first partitioning is part of the opt-in and never leaks into the default path."""
    items = [_Item(group_id="g", id=f"t{i:03d}", session=f"session-{i // 2}") for i in range(8)]
    enabled = [
        select_chunk(
            items,
            mini=0,
            micro=0,
            n_mini=1,
            n_micro=1,
            dp_rank=rank,
            dp_world=2,
            shuffle=True,
        )
        for rank in range(2)
    ]
    owner: dict[str, int] = {}
    for rank, share in enumerate(enabled):
        for item in share:
            prior = owner.setdefault(str(item.session), rank)
            assert prior == rank
    assert set(owner) == {f"session-{i}" for i in range(4)}


@pytest.mark.L0
@pytest.mark.CPU
def test_short_batch_raises_instead_of_silently_dropping_the_tail() -> None:
    """A length not divisible by n_mini*n_micro would floor-divide its tail into oblivion. The
    conservation law keeps the batch exact today, but a short batch is structurally reachable
    (`ExperienceBuffer.select` slices `pool[:size]`) and the dynamic-filter TODO would make it
    live — so the predicate must fail loud, not train on a silent 24/31 subset."""
    items = _items(31)  # 31 = 4*2*3 + 7; mini_len=7, micro_len=3 -> 4*2*3=24 used, 7 vanish
    with pytest.raises(ValueError, match="not a multiple of"):
        select_chunk(items, mini=0, micro=0, n_mini=4, n_micro=2, dp_rank=0, dp_world=1)


@pytest.mark.L0
@pytest.mark.CPU
def test_exact_multiple_does_not_raise() -> None:
    """The guard's boundary: a length that IS a multiple of n_mini*n_micro (here 24) is accepted,
    even when it is not separately a multiple of dp_world — the dp interleave never drops."""
    got = select_chunk(_items(24), mini=0, micro=0, n_mini=4, n_micro=2, dp_rank=0, dp_world=1)
    assert len(got) == 24 // (4 * 2)  # 3 items per chunk, tail-free


# ---------------------------------------------------------------------------------------------
# Frozen oracle: `select_chunk` and the helpers it needs, verbatim from 19cf0426ff5
# (`cosmos_framework/posttrain/workers/dispatch.py`), comments dropped. Test-only duplication so the
# partition-backed selector is compared against a copy that cannot drift with the code under test.
# ---------------------------------------------------------------------------------------------


def _oracle_row_tokens(item: Any) -> int:
    recorded = item.transitions[0].recorded if len(item.transitions) == 1 else None
    if recorded is None:
        raise ValueError(f"token-balanced dispatch needs single-segment rows, got {item.id!r}")
    return int(recorded.tokens)


def _oracle_balanced_plan(items: list[Any], dp_world: int) -> list[list[Any]]:
    if dp_world < 1:
        raise ValueError(f"invalid model-DP world {dp_world}")
    ordered = sorted(items, key=lambda item: (-_oracle_row_tokens(item), str(item.group_id), str(item.id)))
    plan: list[list[Any]] = [[] for _ in range(dp_world)]
    loads = [0] * dp_world
    for item in ordered:
        rank = min(range(dp_world), key=lambda index: (loads[index], index))
        plan[rank].append(item)
        loads[rank] += _oracle_row_tokens(item)
    return plan


def _oracle_balanced_micro_count(items: list[Any], dp_world: int) -> int:
    return max(len(rows) for rows in _oracle_balanced_plan(items, dp_world))


def _oracle_sample_length(item: Any) -> int:
    if len(item.transitions) == 1:
        boundary = item.transitions[0].policy_info.get("completion_boundary")
        length = boundary.get("full_sequence_token_count") if isinstance(boundary, dict) else None
        if type(length) is int and length > 0:
            return length
    raise ValueError(
        f"balance_train_samples requires a single-turn trajectory with a full sequence token count: {item.id!r}"
    )


def _oracle_ordered_microbatch_rows(
    items: list[Any], n_mini: int, n_micro: int, *, dp_world: int, balance_train_samples: bool = False
) -> tuple[list[Any], int]:
    n_chunks = n_mini * n_micro
    if len(items) % n_chunks:
        raise ValueError(
            f"select_chunk got {len(items)} items, not a multiple of n_mini*n_micro={n_chunks}: "
            f"the mini/micro floor divisions would silently drop the {len(items) % n_chunks}-item tail. "
            "The collected batch must be exact; a short batch means an upstream filter or abort changed the count."
        )
    ordered = sorted(items, key=lambda item: (str(item.group_id), str(item.id)))
    width = len(ordered) // n_chunks
    if balance_train_samples and ordered:
        mini_width = n_micro * width
        for start in range(0, len(ordered), mini_width):
            ordered[start : start + mini_width] = sorted(
                ordered[start : start + mini_width], key=_oracle_sample_length, reverse=True
            )
        if dp_world > 1:
            blocks = width // dp_world
            for step in range(n_chunks):
                for block in range(blocks):
                    if (step * blocks + block) % 2:
                        start = step * width + block * dp_world
                        ordered[start : start + dp_world] = ordered[start : start + dp_world][::-1]
    return ordered, width


def _select_chunk_at_19cf0426ff5(
    items: list[Any],
    *,
    mini: int,
    micro: int,
    n_mini: int,
    n_micro: int,
    dp_rank: int,
    dp_world: int,
    ahead_pass: bool = False,
    shuffle: bool = False,
    balance: bool = False,
    balance_train_samples: bool = False,
) -> list[Any]:
    n_chunks = n_mini * n_micro
    if balance_train_samples and (balance or shuffle):
        raise ValueError("balance_train_samples cannot be combined with agent balancing or episode shuffling")
    if balance:
        if shuffle or n_mini != 1:
            raise ValueError("token-balanced selection takes n_mini=1 and no shuffle: a window is one optimizer step")
        rows = _oracle_balanced_plan(items, max(dp_world, 1))[dp_rank if dp_world > 1 else 0]
        if n_micro != _oracle_balanced_micro_count(items, max(dp_world, 1)):
            raise ValueError(
                f"n_micro={n_micro} differs from the token-balanced plan's "
                f"{_oracle_balanced_micro_count(items, max(dp_world, 1))} "
                "forwards per rank; the driver and the ranks must derive one plan"
            )
        return rows[micro : micro + 1]
    if not shuffle:
        ordered, width = _oracle_ordered_microbatch_rows(
            items, n_mini, n_micro, dp_world=dp_world, balance_train_samples=balance_train_samples
        )
        mini_width = n_micro * width
        chunk = ordered[mini * mini_width : (mini + 1) * mini_width]
        chunk = chunk[micro * width : (micro + 1) * width]
        if dp_world <= 1:
            return chunk
        return chunk[dp_rank::dp_world] if 0 <= dp_rank < dp_world else []

    ordered = sorted(items, key=lambda item: (str(item.group_id), str(item.id)))
    units: list[str] = []
    members: dict[str, list] = {}
    for item in ordered:
        key = str(getattr(item, "session", None) or item.id)
        if key not in members:
            members[key] = []
            units.append(key)
        members[key].append(item)
    sizes = {len(members[key]) for key in units}
    if dp_world > 1 and (len(sizes) != 1 or len(units) % dp_world):
        raise ValueError(
            f"select_chunk cannot split {len(units)} units of sizes {sorted(sizes)} across "
            f"dp_world={dp_world}: the units must be equal-sized and divide the rank count, or the "
            f"ranks receive different numbers of micro-batches and deadlock rather than fail."
        )
    mine = (
        ordered
        if dp_world <= 1
        else [item for index, key in enumerate(units) if index % dp_world == dp_rank for item in members[key]]
    )
    if len(mine) % n_chunks:
        raise ValueError(
            f"select_chunk got {len(mine)} items for this rank, not a multiple of n_mini*n_micro="
            f"{n_mini}*{n_micro}={n_chunks}: the mini/micro floor divisions would silently drop the "
            f"{len(mine) % n_chunks}-item tail. The collected batch must be exact; a short batch "
            f"means an upstream filter or abort changed the count."
        )
    digest = hashlib.blake2b(
        "\n".join(f"{item.group_id}\x00{item.id}" for item in mine).encode(), digest_size=8
    ).digest()
    random.Random(int.from_bytes(digest, "big")).shuffle(mine)
    mini_len = len(mine) // n_mini
    chunk = mine[mini * mini_len : (mini + 1) * mini_len]
    micro_len = mini_len // n_micro
    return chunk[micro * micro_len : (micro + 1) * micro_len]


def _universal_rows(n: int) -> list[SimpleNamespace]:
    """Rows every selection mode can read: a 2-step episode `session`, a realized length with ties
    (`balance_train_samples`) and a replayed segment's token count (agent `balance`)."""
    return [
        SimpleNamespace(
            id=f"t{i:03d}",
            group_id=f"p{i // 4:04d}",
            session=f"s{i // 2:03d}",
            transitions=[
                SimpleNamespace(
                    policy_info={"completion_boundary": {"full_sequence_token_count": (i * 37) % 23 + 1}},
                    recorded=SimpleNamespace(tokens=(i * 37) % 23 + 1),
                )
            ],
        )
        for i in range(n)
    ]


def _outcome(fn: Any, *args: Any, **kwargs: Any) -> tuple[str, Any]:
    """A call's ids, or its error type and message, so raising combinations compare too."""
    try:
        return ("ok", [row.id for row in fn(*args, **kwargs)])
    except (ValueError, IndexError) as error:
        return ("raise", (type(error).__name__, str(error)))


_MODES = {
    "default": {},
    "balance_train_samples": {"balance_train_samples": True},
    "shuffle": {"shuffle": True},
    "balance": {"balance": True},
}


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("mode", list(_MODES))
def test_partition_train_rows_matches_legacy_selector(mode: str) -> None:
    """Every (mini, micro, rank) selection is one slot of the partition and equals the frozen selector."""
    flags = _MODES[mode]
    batches = [_universal_rows(96)[::-1], _universal_rows(7)] if mode == "balance" else [_universal_rows(96)[::-1]]
    compared = 0
    for items in batches:
        for dp_world in [1, 2, 3, 4]:
            n_micros = {1, 2, 4}
            if mode == "balance":
                n_micros.add(_oracle_balanced_micro_count(items, dp_world))
            for n_mini, n_micro in itertools.product([1, 2, 3], sorted(n_micros)):
                world = max(dp_world, 1)
                try:
                    slots = partition_train_rows(items, dp_world=dp_world, n_mini=n_mini, n_micro=n_micro, **flags)
                    failure = None
                except ValueError as error:
                    slots, failure = [], ("ValueError", str(error))
                for mini, micro, rank in itertools.product(range(n_mini), range(n_micro), range(dp_world)):
                    kwargs = dict(mini=mini, micro=micro, n_mini=n_mini, n_micro=n_micro, dp_rank=rank)
                    legacy = _outcome(_select_chunk_at_19cf0426ff5, items, dp_world=dp_world, **kwargs, **flags)
                    got = _outcome(select_chunk, items, dp_world=dp_world, **kwargs, **flags)
                    assert got == legacy, (mode, n_mini, n_micro, dp_world, mini, micro, rank)
                    if legacy[0] == "raise":
                        assert failure == legacy[1]
                        continue
                    assert failure is None
                    assert len(slots) == n_mini * n_micro * world
                    index = train_partition_slot(mini=mini, micro=micro, n_micro=n_micro) * world + rank
                    assert [row.id for row in slots[index]] == legacy[1]
                    compared += 1
    assert compared > 0


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    "flags",
    [
        {"balance_train_samples": True, "shuffle": True},
        {"balance_train_samples": True, "balance": True},
        {"balance": True, "shuffle": True},
    ],
)
def test_invalid_mode_combinations_raise_like_the_legacy_selector(flags: dict[str, bool]) -> None:
    items = _universal_rows(8)
    kwargs = dict(mini=0, micro=0, n_mini=1, n_micro=1, dp_rank=0, dp_world=2)
    legacy = _outcome(_select_chunk_at_19cf0426ff5, items, **kwargs, **flags)
    assert legacy[0] == "raise"
    assert _outcome(select_chunk, items, **kwargs, **flags) == legacy
    with pytest.raises(ValueError) as error:
        partition_train_rows(items, dp_world=2, n_mini=1, n_micro=1, **flags)
    assert ("ValueError", str(error.value)) == legacy[1]


@pytest.mark.L0
@pytest.mark.CPU
def test_train_partition_slots_gates_like_the_grid() -> None:
    assert train_partition_slots(n_mini=1, n_micro=1, mini=0, micro=0) is None
    assert train_partition_slots(n_mini=2, n_micro=2, mini=1, micro=1, shuffle=True) == 4
    assert train_partition_slots(n_mini=1, n_micro=1, mini=0, micro=0, shuffle=True) is None
    assert train_partition_slots(n_mini=2, n_micro=2, mini=2, micro=0, shuffle=True) is None
    assert train_partition_slots(n_mini=2, n_micro=2, mini=0, micro=2, shuffle=True) is None
    assert train_partition_slots(n_mini=1, n_micro=3, mini=0, micro=2, balance=True) == 3
    assert train_partition_slots(n_mini=1, n_micro=3, mini=0, micro=3, balance=True) is None
    assert train_partition_slots(n_mini=2, n_micro=2, mini=0, micro=0, balance=True) is None
    assert train_partition_slots(n_mini=2, n_micro=2, mini=1, micro=1) == 4
    assert train_partition_slots(n_mini=2, n_micro=2, mini=1, micro=1, balance_train_samples=True) == 4
    assert train_partition_slots(n_mini=2, n_micro=2, mini=2, micro=0) is None
    assert train_partition_slots(n_mini=2, n_micro=2, mini=0, micro=2) is None
    assert train_partition_slots(n_mini=2, n_micro=2, mini=-1, micro=0) is None
    assert train_partition_slot(mini=1, micro=1, n_micro=2, n_mini=2, shuffle=False) == 3
    assert train_partition_slot(mini=0, micro=2, n_micro=3, n_mini=1, balance=True) == 2


def _token_rows(tokens: list[int]) -> list[SimpleNamespace]:
    """Single-segment rows whose replayed token counts drive the agent balance plan."""
    return [
        SimpleNamespace(
            id=f"t{i:03d}",
            group_id="g0000",
            transitions=[SimpleNamespace(recorded=SimpleNamespace(tokens=count))],
        )
        for i, count in enumerate(tokens)
    ]


@pytest.mark.L0
@pytest.mark.CPU
def test_balance_short_rank_gets_empty_slot() -> None:
    # Token counts 5,4,3,2,1 balance as rank 0 -> t000,t003,t004 and rank 1 -> t001,t002, so rank 1's last slot is empty.
    items = _token_rows([5, 4, 3, 2, 1])
    kw = dict(n_mini=1, n_micro=3, balance=True)
    slots = partition_train_rows(items, dp_world=2, **kw)
    assert [[row.id for row in slot] for slot in slots] == [["t000"], ["t001"], ["t003"], ["t002"], ["t004"], []]
    assert train_partition_slots(mini=0, micro=2, **kw) == 3
    for micro in range(3):
        for rank in range(2):
            chosen = select_chunk(items, mini=0, micro=micro, dp_rank=rank, dp_world=2, **kw)
            assert chosen == slots[train_partition_slot(mini=0, micro=micro, **kw) * 2 + rank]
    assert select_chunk(items, mini=0, micro=2, dp_rank=1, dp_world=2, **kw) == []


@pytest.mark.L0
@pytest.mark.CPU
def test_train_batch_edge_declares_the_train_row_partition() -> None:
    for method in ("train", "compute_old_logprobs"):
        assert DISPATCH[("trainer", method, "batch")].partition == Partition(
            fn="cosmos_framework.posttrain.workers.dispatch:partition_train_rows",
            slots="cosmos_framework.posttrain.workers.dispatch:train_partition_slots",
            slot="cosmos_framework.posttrain.workers.dispatch:train_partition_slot",
            routing_params=("ahead_pass",),
        )


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("mode", list(_MODES))
def test_actor_side_selection_reads_one_slot_without_building_the_partition(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The actor-side fallback equals its ``partition_train_rows`` slot but never builds the full partition.

    Under ``shuffle`` it also seeds and permutes only its own rank's share: one digest per call, where
    the full partition draws one per DP rank.
    """
    from cosmos_framework.posttrain.workers import dispatch

    flags = _MODES[mode]
    items = _universal_rows(96)[::-1]
    cases = []
    for dp_world in [1, 2, 4]:
        n_micros = [_oracle_balanced_micro_count(items, dp_world)] if mode == "balance" else [1, 2, 4]
        for n_mini, n_micro in itertools.product([1] if mode == "balance" else [1, 2, 3], n_micros):
            slots = partition_train_rows(items, dp_world=dp_world, n_mini=n_mini, n_micro=n_micro, **flags)
            cases.append((dp_world, n_mini, n_micro, slots))

    partition_calls: list[int] = []
    digests: list[int] = []
    real_blake2b = hashlib.blake2b

    def counting_partition(*args: Any, **kwargs: Any) -> list[list[Any]]:
        partition_calls.append(1)
        return partition_train_rows(*args, **kwargs)

    def counting_blake2b(*args: Any, **kwargs: Any) -> Any:
        digests.append(1)
        return real_blake2b(*args, **kwargs)

    monkeypatch.setattr(dispatch, "partition_train_rows", counting_partition)
    monkeypatch.setattr(dispatch, "hashlib", SimpleNamespace(blake2b=counting_blake2b))
    compared = 0
    for dp_world, n_mini, n_micro, slots in cases:
        for mini, micro, rank in itertools.product(range(n_mini), range(n_micro), range(dp_world)):
            digests.clear()
            got = select_chunk(
                items, mini=mini, micro=micro, n_mini=n_mini, n_micro=n_micro, dp_rank=rank, dp_world=dp_world, **flags
            )
            slot = train_partition_slot(mini=mini, micro=micro, n_micro=n_micro) * dp_world + rank
            assert [row.id for row in got] == [row.id for row in slots[slot]], (dp_world, n_mini, n_micro, mini, micro)
            assert len(digests) == (1 if mode == "shuffle" else 0)
            compared += 1
    assert compared > 0
    assert partition_calls == []


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("train_order", ["canonical", "length_snake", "episode_shuffle", "lpt", "lpt_token_budget"])
def test_actor_side_selection_reads_one_train_order_slot_without_building_the_partition(
    train_order: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every ``train_order`` policy: the actor-side fallback equals its ``partition_train_rows`` slot
    without calling it, and ``"episode_shuffle"`` seeds and permutes only its own rank's share."""
    from cosmos_framework.posttrain.workers import dispatch

    items = _universal_rows(96)[::-1]
    cases = []
    for dp_world in [1, 2, 4]:
        if train_order == "lpt":
            shapes = [(1, _oracle_balanced_micro_count(items, dp_world))]
        else:
            shapes = list(itertools.product([1, 2, 3], [1, 2, 4]))
        for n_mini, n_micro in shapes:
            kw: dict[str, Any] = dict(dp_world=dp_world, n_mini=n_mini, n_micro=n_micro, train_order=train_order)
            cases.append((kw, partition_train_rows(items, **kw)))

    partition_calls: list[int] = []
    digests: list[int] = []
    real_blake2b = hashlib.blake2b

    def counting_partition(*args: Any, **kwargs: Any) -> list[list[Any]]:
        partition_calls.append(1)
        return partition_train_rows(*args, **kwargs)

    def counting_blake2b(*args: Any, **kwargs: Any) -> Any:
        digests.append(1)
        return real_blake2b(*args, **kwargs)

    monkeypatch.setattr(dispatch, "partition_train_rows", counting_partition)
    monkeypatch.setattr(dispatch, "hashlib", SimpleNamespace(blake2b=counting_blake2b))
    compared = 0
    for kw, slots in cases:
        world = kw["dp_world"]
        for mini, micro, rank in itertools.product(range(kw["n_mini"]), range(kw["n_micro"]), range(world)):
            digests.clear()
            got = select_chunk(items, mini=mini, micro=micro, dp_rank=rank, **kw)
            slot = train_partition_slot(mini=mini, micro=micro, n_micro=kw["n_micro"]) * world + rank
            assert [row.id for row in got] == [row.id for row in slots[slot]], (kw, mini, micro, rank)
            assert len(digests) == (1 if train_order == "episode_shuffle" else 0)
            compared += 1
    assert compared > 0
    assert partition_calls == []
