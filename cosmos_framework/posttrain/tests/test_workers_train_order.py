# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""One train-row length accessor and one LPT primitive: ``workers/train_order`` is their single owner."""

from __future__ import annotations

import hashlib
import itertools
import random
from types import SimpleNamespace
from typing import Any

import pytest

from cosmos_framework.posttrain.algorithm.ppo.batch import _shard_permutation_seed, ppo_row_minibatches
from cosmos_framework.posttrain.algorithm.ppo.rows import PPOResponse, PPOSequenceRow, row_to_trajectory
from cosmos_framework.posttrain.data.packer.agent_episode import Episode, episode_trajectory
from cosmos_framework.posttrain.roles.core.dispatch import DISPATCH
from cosmos_framework.posttrain.schema import ObsBundle, RecordedSegment, Trajectory, Transition
from cosmos_framework.posttrain.workers.dispatch import (
    balanced_micro_count,
    balanced_plan,
    partition_train_rows,
    select_chunk,
    train_partition_slot,
    train_partition_slots,
)
from cosmos_framework.posttrain.workers.dispatch import ordered_microbatch_rows as dispatch_ordered_microbatch_rows
from cosmos_framework.posttrain.workers.train_order import (
    TRAIN_ORDERS,
    lpt_assign,
    lpt_budget_micro_count,
    lpt_rank_share,
    lpt_token_budget_bins,
    row_token_count,
    train_order_from_flags,
)
from cosmos_framework.posttrain.workers.train_order import (
    ordered_microbatch_rows as train_order_ordered_microbatch_rows,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

# --- Frozen oracle, do not edit: workers/dispatch.py:32-263 of a25a792ade5, every name prefixed `_a25_`. ---


def _a25_row_tokens(item: Any) -> int:
    """A replayed agent segment's length, the cost a token-balanced plan equalizes."""
    recorded = item.transitions[0].recorded if len(item.transitions) == 1 else None
    if recorded is None:
        raise ValueError(f"token-balanced dispatch needs single-segment rows, got {item.id!r}")
    return int(recorded.tokens)


def _a25_balanced_plan(items: list[Any], dp_world: int) -> list[list[Any]]:
    """Each DP rank's rows under a longest-processing-time plan, longest row first on every rank.

    A pure function of the rows (ties break on ``(group_id, id)``, then the lowest rank), so the
    driver and every rank derive the same plan. Rows are whole segments: one is one forward.
    """
    if dp_world < 1:
        raise ValueError(f"invalid model-DP world {dp_world}")
    ordered = sorted(items, key=lambda item: (-_a25_row_tokens(item), str(item.group_id), str(item.id)))
    plan: list[list[Any]] = [[] for _ in range(dp_world)]
    loads = [0] * dp_world
    for item in ordered:
        rank = min(range(dp_world), key=lambda index: (loads[index], index))
        plan[rank].append(item)
        loads[rank] += _a25_row_tokens(item)
    return plan


def _a25_balanced_micro_count(items: list[Any], dp_world: int) -> int:
    """The forwards every rank runs under ``_a25_balanced_plan``: the longest rank list (shorter ranks run probes)."""
    return max(len(rows) for rows in _a25_balanced_plan(items, dp_world))


def _a25_sample_length(item: Any) -> int:
    """Read the realized length from metadata without fetching token tensors."""
    if len(item.transitions) == 1:
        boundary = item.transitions[0].policy_info.get("completion_boundary")
        length = boundary.get("full_sequence_token_count") if isinstance(boundary, dict) else None
        if type(length) is int and length > 0:
            return length
    raise ValueError(
        f"balance_train_samples requires a single-turn trajectory with a full sequence token count: {item.id!r}"
    )


def _a25_ordered_microbatch_rows(
    items: list[Any], n_mini: int, n_micro: int, *, dp_world: int, balance_train_samples: bool = False
) -> tuple[list[Any], int]:
    """Order ordinary GRPO rows within each optimizer update and return the global microbatch width.

    Rank ``r`` of ``dp_world`` takes positions ``r, r + dp_world, ...`` of each microbatch window.
    ``_a25_partition_train_rows`` calls this both behind the actor-side ``select_chunk`` and on the
    leader through the edge's declared ``Partition``, with the same ``dp_world``, so the order (and
    therefore each rank's rows) is identical on both paths; ``dp_world`` affects the order only under
    ``balance_train_samples``.
    """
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
            # Stable sort retains the canonical ID order for ties and preserves optimizer-step membership.
            ordered[start : start + mini_width] = sorted(
                ordered[start : start + mini_width], key=_a25_sample_length, reverse=True
            )
        if dp_world > 1:
            # Snake (boustrophedon) order: reverse every other full block of dp_world consecutive rows
            # in each microbatch window, counting blocks across the whole batch, so the DP stride does
            # not always give rank 0 the longest row. Rows never leave their microbatch window.
            blocks = width // dp_world
            for step in range(n_chunks):
                for block in range(blocks):
                    if (step * blocks + block) % 2:
                        start = step * width + block * dp_world
                        ordered[start : start + dp_world] = ordered[start : start + dp_world][::-1]
    return ordered, width


def _a25_partition_train_rows(
    items: list[Any],
    *,
    dp_world: int,
    n_mini: int,
    n_micro: int,
    shuffle: bool = False,
    balance: bool = False,
    balance_train_samples: bool = False,
) -> list[list[Any]]:
    """Partition one train batch into every (optimizer step, DP rank) slot at once.

    The single owner of train-row selection: ``select_chunk`` returns one slot of this, and a
    ``Partition``-declaring edge computes all of them once per batch. Slots come in (step, rank)
    order, ``step = mini * n_micro + micro`` and ``world = max(dp_world, 1)``, so slot
    ``step * world + rank`` is rank ``rank``'s rows for that step.

    With all ordering options off (the default), this executes the legacy selector exactly: sort,
    chunk along mini/micro, then interleave each chunk across DP ranks. With ``shuffle=True``, the
    AlpaGym path instead splits the DP axis by episode, permutes each rank's share, and only then
    chunks it along mini/micro. With ``balance=True`` (``n_mini`` must be 1), each rank has
    ``n_micro`` slots, one replayed agent segment each under ``_a25_balanced_plan``; a rank whose plan
    list is shorter receives ``[]`` for the remaining slots.

    Args:
        items: The sole policy execution replica's trajectories, in any order. When ``shuffle`` is
            enabled, items sharing a ``session`` are one episode and stay on one rank; items without
            one are their own.
        dp_world: The full ``dp_replicate * dp_shard`` extent. Values at most one skip the interleave.
        n_mini: Mini-batches per loop step.
        n_micro: Micro-batches per optimizer step.
        shuffle: Episode-first DP split and a seeded per-rank permutation before chunking.
        balance: Token-balanced agent segments, one per micro-batch (see ``_a25_balanced_plan``).
        balance_train_samples: Length-ordered single-turn rows in snake order across DP ranks (see
            ``_a25_ordered_microbatch_rows``).

    Returns:
        ``n_mini * n_micro * max(dp_world, 1)`` row lists in (step, rank) order.

    Raises:
        ValueError: An invalid option combination, or a batch that cannot be divided exactly across
            the mini/micro (and, under ``shuffle``, DP) axes.
    """
    world = max(dp_world, 1)
    n_chunks = n_mini * n_micro
    if balance_train_samples and (balance or shuffle):
        raise ValueError("balance_train_samples cannot be combined with agent balancing or episode shuffling")
    if balance:
        if shuffle or n_mini != 1:
            raise ValueError("token-balanced selection takes n_mini=1 and no shuffle: a window is one optimizer step")
        plan = _a25_balanced_plan(items, world)
        forwards = max(len(rows) for rows in plan)
        if n_micro != forwards:
            raise ValueError(
                f"n_micro={n_micro} differs from the token-balanced plan's {forwards} "
                "forwards per rank; the driver and the ranks must derive one plan"
            )
        return [plan[rank][micro : micro + 1] for micro in range(n_micro) for rank in range(world)]
    if not shuffle:
        # DEFAULT MEANS LEGACY, literally rather than algebraically. The old order was sort -> mini ->
        # micro -> DP interleave, and it ignored `session` entirely. Keeping it as its own branch makes
        # the opt-in contract testable for every previously-valid item shape, including duck-typed
        # items with no `session` attribute.
        ordered, width = _a25_ordered_microbatch_rows(
            items, n_mini, n_micro, dp_world=dp_world, balance_train_samples=balance_train_samples
        )
        slots: list[list[Any]] = []
        for step in range(n_chunks):
            chunk = ordered[step * width : (step + 1) * width]
            slots.extend(chunk[rank::world] for rank in range(world))
        return slots

    ordered = sorted(items, key=lambda item: (str(item.group_id), str(item.id)))

    # DP FIRST, and by EPISODE -- the order the cosmos-rl baseline splits in. Its dispatcher hands
    # each policy rank whole rollouts (`received_rollouts=3` of a 6-rollout group at dp_shard=2);
    # the rank then flattens them, shuffles its own pool, and walks it one sample per optimizer
    # step. Splitting per ITEM instead would hand a rank steps from every episode, which covers the
    # same batch but pairs different steps at each update.
    #
    # An episode is `session`; items that do not carry one (one trajectory per item, as text GRPO
    # produces) fall back to `id`, which is unique, so every item is its own unit and this
    # degenerates to the per-item split exactly.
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
        # Both conditions are what make every rank's share the same LENGTH, and an unequal share is
        # not a wrong answer but a hang: ranks would run different numbers of forwards and desync
        # on the first collective inside one.
        raise ValueError(
            f"select_chunk cannot split {len(units)} units of sizes {sorted(sizes)} across "
            f"dp_world={dp_world}: the units must be equal-sized and divide the rank count, or the "
            f"ranks receive different numbers of micro-batches and deadlock rather than fail."
        )
    shares = (
        [ordered]
        if dp_world <= 1
        else [
            [item for index, key in enumerate(units) if index % dp_world == rank for item in members[key]]
            for rank in range(dp_world)
        ]
    )

    per_rank: list[list[list[Any]]] = []
    for mine in shares:
        if len(mine) % n_chunks:
            raise ValueError(
                f"select_chunk got {len(mine)} items for this rank, not a multiple of n_mini*n_micro="
                f"{n_mini}*{n_micro}={n_chunks}: the mini/micro floor divisions would silently drop the "
                f"{len(mine) % n_chunks}-item tail. The collected batch must be exact; a short batch "
                f"means an upstream filter or abort changed the count."
            )

        # Permute, because the canonical sort groups an episode's steps together and an advantage
        # broadcast across those steps then reaches the optimizer as a run: every step of episode k,
        # then every step of k+1, each run pushing one advantage. cosmos-rl draws `torch.randperm` over
        # its own pool before each pass (`alpagym_runtime/cosmos/trainer.py::_run_training_loop`); this
        # is that draw, and like it the permutation is per-rank, over the share the rank actually holds.
        #
        # OPT-IN, because it is a real change of training order and only one caller needs it. An entry
        # whose items each carry their own advantage -- one trajectory per item, as text GRPO produces
        # -- has no run to break up, and leaving it off keeps that path byte-identical to what it was
        # validated at.
        #
        # Seeded from the share's own canonical ids, NOT a global RNG: selection has to be a pure
        # function of its inputs so the pi_old ahead pass re-derives the same chunk for the same (mini,
        # micro), and reproducible across runs (prompt ids are monotonic -- `DatasetEnv.reset`).
        digest = hashlib.blake2b(
            "\n".join(f"{item.group_id}\x00{item.id}" for item in mine).encode(), digest_size=8
        ).digest()
        random.Random(int.from_bytes(digest, "big")).shuffle(mine)

        mini_len = len(mine) // n_mini
        micro_len = mini_len // n_micro
        per_rank.append(
            [
                mine[mini * mini_len : (mini + 1) * mini_len][micro * micro_len : (micro + 1) * micro_len]
                for mini in range(n_mini)
                for micro in range(n_micro)
            ]
        )
    return [per_rank[rank][step] for step in range(n_chunks) for rank in range(world)]


# --- End of frozen oracle. ---


def _row(
    name: str = "r",
    *,
    boundary: int | None = None,
    recorded: int | None = None,
    transitions: int = 1,
    group: str = "g",
) -> SimpleNamespace:
    policy_info = {} if boundary is None else {"completion_boundary": {"full_sequence_token_count": boundary}}
    one = SimpleNamespace(
        policy_info=policy_info, recorded=None if recorded is None else SimpleNamespace(tokens=recorded)
    )
    return SimpleNamespace(id=name, group_id=group, transitions=[one] * transitions)


def test_train_orders_vocabulary() -> None:
    assert TRAIN_ORDERS == ("canonical", "episode_shuffle", "length_snake", "lpt", "lpt_token_budget")


def test_row_token_count_reads_either_metadata_form() -> None:
    assert row_token_count(_row(boundary=17)) == 17
    assert row_token_count(_row(recorded=9)) == 9
    assert row_token_count(_row(boundary=12, recorded=12)) == 12
    with pytest.raises(ValueError, match="contradictory"):
        row_token_count(_row("bad", boundary=13, recorded=12))
    with pytest.raises(ValueError, match="rowX"):
        row_token_count(_row("rowX"))
    with pytest.raises(ValueError, match="rowY"):
        row_token_count(_row("rowY", boundary=5, transitions=2))
    with pytest.raises(ValueError, match="rowZ"):
        row_token_count(_row("rowZ", boundary=0))


def test_production_row_producers_emit_one_length_form() -> None:
    recording = RecordedSegment("/r", 0, "0" * 64, "last", "e0", "seg0", 500, 50, 0)
    ppo = PPOSequenceRow(
        row_id="e0/0",
        episode_id="e0",
        group_id="p",
        row=0,
        rows=1,
        policy_version=0,
        recording=recording,
        positions=(10, 11),
        old_logprobs=(-0.1, -0.1),
        responses=(PPOResponse("e0-0", 0, 0, 2),),
        excluded=(),
        terminal_reward=1.0,
        terminated=True,
        truncated=False,
        prompt_tokens=100,
    )
    ppo_row = row_to_trajectory(ppo)
    episode = Episode(directory="/e", session_id="s0", weight_version=0, segments=(recording,))
    episode_row = episode_trajectory(episode, reward=1.0, group_id="p", episode_id="e0")
    for row in (ppo_row, episode_row):
        assert "completion_boundary" not in row.transitions[0].policy_info
        assert row.transitions[0].recorded is not None
        assert row_token_count(row) == row.transitions[0].recorded.tokens == 500


@pytest.mark.parametrize("n", [1, 5, 7, 96])
def test_lpt_assign_matches_frozen_balanced_plan(n: int) -> None:
    rows = [_row(f"t{i:03d}", recorded=(i * 53) % 31 + 1, group=f"p{i // 4:04d}") for i in range(n)]
    for source in (rows, rows[::-1]):
        for world in range(1, 9):
            assert [[r.id for r in rank] for rank in balanced_plan(source, world)] == [
                [r.id for r in rank] for rank in _a25_balanced_plan(source, world)
            ]
            assert [[r.id for r in rank] for rank in lpt_assign(source, world)] == [
                [r.id for r in rank] for rank in _a25_balanced_plan(source, world)
            ]
            assert balanced_micro_count(source, world) == _a25_balanced_micro_count(source, world)


def test_invalid_bin_counts_raise() -> None:
    with pytest.raises(ValueError, match="invalid bin count 0"):
        lpt_assign([_row(recorded=1)], 0)
    with pytest.raises(ValueError, match="invalid model-DP world 0"):
        balanced_plan([_row(recorded=1)], 0)


def _ordering_rows(n: int, *, boundary: bool, recorded: bool) -> list[SimpleNamespace]:
    """Two-row episodes (``session``) with tied lengths, carrying the boundary form, the recorded form, or both."""
    rows = []
    for i in range(n):
        length = (i * 37) % 23 + 1
        policy_info = {"completion_boundary": {"full_sequence_token_count": length}} if boundary else {}
        transition = SimpleNamespace(
            policy_info=policy_info, recorded=SimpleNamespace(tokens=length) if recorded else None
        )
        rows.append(
            SimpleNamespace(
                id=f"t{i:03d}", group_id=f"p{i // 4:04d}", session=f"s{i // 2:03d}", transitions=[transition]
            )
        )
    return rows


_LEGACY_FLAGS: dict[str, dict[str, bool]] = {
    "canonical": {},
    "episode_shuffle": {"shuffle": True},
    "length_snake": {"balance_train_samples": True},
    "lpt": {"balance": True},
}

# Each mode runs only on the row shapes whose metadata it reads at a25a792ade5.
_FIXTURES: dict[str, tuple[str, ...]] = {
    "canonical": ("boundary", "recorded", "recorded7", "dual"),
    "episode_shuffle": ("boundary", "recorded", "recorded7", "dual"),
    "length_snake": ("boundary", "dual"),
    "lpt": ("recorded", "recorded7", "dual"),
}


def _fixture(name: str) -> list[SimpleNamespace]:
    if name == "boundary":
        return _ordering_rows(96, boundary=True, recorded=False)[::-1]
    if name == "recorded":
        return _ordering_rows(96, boundary=False, recorded=True)[::-1]
    if name == "recorded7":
        return _ordering_rows(7, boundary=False, recorded=True)
    return _ordering_rows(96, boundary=True, recorded=True)[::-1]


def _ids_or_error(fn: Any, *args: Any, **kwargs: Any) -> tuple[str, Any]:
    """A call's ids (per slot for a partition), or its error type and message, so raising calls compare too."""
    try:
        result = fn(*args, **kwargs)
    except (ValueError, IndexError) as error:
        return ("raise", (type(error).__name__, str(error)))
    if result and isinstance(result[0], list):
        return ("ok", [[row.id for row in slot] for slot in result])
    return ("ok", [row.id for row in result])


@pytest.mark.parametrize("mode", list(_LEGACY_FLAGS))
def test_partition_matches_a25a792ade5_for_every_mode_and_spelling(mode: str) -> None:
    legacy_flags = _LEGACY_FLAGS[mode]
    compared = 0
    for fixture in _FIXTURES[mode]:
        items = _fixture(fixture)
        for dp_world in [1, 2, 3, 4]:
            n_micros = {1, 2, 4}
            if mode == "lpt":
                n_micros.add(_a25_balanced_micro_count(items, dp_world))
            for n_mini, n_micro in itertools.product([1, 2, 3], sorted(n_micros)):
                world = max(dp_world, 1)
                shape = dict(dp_world=dp_world, n_mini=n_mini, n_micro=n_micro)
                frozen = _ids_or_error(_a25_partition_train_rows, items, **shape, **legacy_flags)
                for spelling in ({"train_order": mode}, legacy_flags):
                    where = (mode, fixture, spelling, n_mini, n_micro, dp_world)
                    assert _ids_or_error(partition_train_rows, items, **shape, **spelling) == frozen, where
                    for mini, micro, rank in itertools.product(range(n_mini), range(n_micro), range(dp_world)):
                        got = _ids_or_error(
                            select_chunk, items, mini=mini, micro=micro, dp_rank=rank, **shape, **spelling
                        )
                        if frozen[0] == "raise":
                            assert got == frozen, (*where, mini, micro, rank)
                            continue
                        index = train_partition_slot(mini=mini, micro=micro, n_micro=n_micro) * world + rank
                        assert got == ("ok", frozen[1][index]), (*where, mini, micro, rank)
                        compared += 1
    assert compared > 0


def test_train_order_conflicts_with_deprecated_flags() -> None:
    items = _ordering_rows(8, boundary=True, recorded=False)
    shape = dict(dp_world=2, n_mini=1, n_micro=2)
    with pytest.raises(ValueError, match="deprecated"):
        partition_train_rows(items, **shape, train_order="length_snake", balance_train_samples=True)
    with pytest.raises(ValueError, match="deprecated"):
        train_order_from_flags(train_order="canonical", shuffle=True)
    with pytest.raises(ValueError, match="deprecated"):
        train_order_from_flags(train_order="lpt_token_budget", shuffle=True)
    with pytest.raises(ValueError, match="unknown train_order"):
        partition_train_rows(items, **shape, train_order="snake")  # type: ignore[arg-type]
    assert partition_train_rows(items, **shape, train_order="canonical", shuffle=False, balance=False) == (
        partition_train_rows(items, **shape)
    )
    assert train_order_from_flags(train_order=None) == "canonical"
    assert train_order_from_flags(train_order=None, shuffle=True) == "episode_shuffle"
    assert train_order_from_flags(train_order=None, balance=True) == "lpt"
    assert train_order_from_flags(train_order=None, balance_train_samples=True) == "length_snake"
    with pytest.raises(ValueError, match="balance_train_samples cannot be combined"):
        train_order_from_flags(train_order=None, balance=True, balance_train_samples=True)
    with pytest.raises(ValueError, match="takes n_mini=1 and no shuffle"):
        train_order_from_flags(train_order=None, balance=True, shuffle=True)
    # ``"lpt_token_budget"`` is no longer reserved: it partitions into every (step, rank) slot.
    assert len(partition_train_rows(items, **shape, train_order="lpt_token_budget")) == 4


def test_train_partition_slots_accepts_train_order() -> None:
    assert train_partition_slots(n_mini=2, n_micro=2, mini=1, micro=1, train_order="canonical") == 4
    assert train_partition_slots(n_mini=2, n_micro=2, mini=1, micro=1, train_order="episode_shuffle") == 4
    assert train_partition_slots(n_mini=2, n_micro=2, mini=1, micro=1, train_order="length_snake") == 4
    assert train_partition_slots(n_mini=1, n_micro=3, mini=0, micro=2, train_order="lpt") == 3
    assert train_partition_slots(n_mini=2, n_micro=3, mini=0, micro=2, train_order="lpt") is None
    assert train_partition_slots(n_mini=1, n_micro=1, mini=0, micro=0, train_order="canonical") is None
    assert train_partition_slots(n_mini=2, n_micro=2, mini=1, micro=1, train_order="lpt_token_budget") == 4
    assert train_partition_slots(n_mini=1, n_micro=1, mini=0, micro=0, train_order="lpt_token_budget") is None
    assert train_partition_slots(n_mini=2, n_micro=2, mini=1, micro=1, train_order="canonical", shuffle=True) is None


def test_train_batch_edge_selects_train_order() -> None:
    params = DISPATCH[("trainer", "train", "batch")].select_params
    assert "train_order" in params
    for legacy in ("shuffle", "balance", "balance_train_samples"):
        assert legacy in params
    # The ahead pass and the train pass share one edge, so both select under the same token budget.
    assert DISPATCH[("trainer", "compute_old_logprobs", "batch")] is DISPATCH[("trainer", "train", "batch")]
    assert "train_token_budget" in params


def _token_rows(tokens: list[int]) -> list[SimpleNamespace]:
    """Single-turn boundary rows ``t000, t001, ...`` of one group with the given token counts."""
    return [_row(f"t{i:03d}", boundary=count, group="g0000") for i, count in enumerate(tokens)]


def _slot_ids(slots: list[list[Any]]) -> list[list[str]]:
    return [[row.id for row in slot] for slot in slots]


def test_lpt_token_budget_keeps_optimizer_step_membership() -> None:
    items = _ordering_rows(96, boundary=True, recorded=False)[::-1]
    compared = 0
    for dp_world, n_mini, n_micro in itertools.product([1, 2, 3, 4], [1, 2, 3], [1, 2, 4]):
        shape = dict(dp_world=dp_world, n_mini=n_mini, n_micro=n_micro)
        canonical = partition_train_rows(items, **shape, train_order="canonical")
        slots = partition_train_rows(items, **shape, train_order="lpt_token_budget")
        assert len(slots) == n_mini * n_micro * dp_world, shape
        ids = [row.id for slot in slots for row in slot]
        assert sorted(ids) == sorted(row.id for row in items) and len(set(ids)) == len(items), shape
        per_mini = n_micro * dp_world
        for mini in range(n_mini):
            got = {row.id for slot in slots[mini * per_mini : (mini + 1) * per_mini] for row in slot}
            want = {row.id for slot in canonical[mini * per_mini : (mini + 1) * per_mini] for row in slot}
            assert got == want, (shape, mini)
            compared += 1
    assert compared > 0


def test_lpt_token_budget_balances_microstep_loads() -> None:
    items = _token_rows([10, 9, 8, 7, 6, 5, 4, 3])
    slots = partition_train_rows(items, dp_world=2, n_mini=1, n_micro=2, train_order="lpt_token_budget")
    # LPT bins 0..3 are {t000, t007}, {t001, t006}, {t002, t005}, {t003, t004}, all 13 tokens. Equal
    # loads keep bin order: bins 0 and 1 form microstep 0, bins 2 and 3 microstep 1 in snake order.
    assert _slot_ids(slots) == [["t000", "t007"], ["t001", "t006"], ["t003", "t004"], ["t002", "t005"]]
    assert [sum(row_token_count(row) for row in slot) for slot in slots] == [13, 13, 13, 13]


def test_lpt_token_budget_slots_are_rank_uniform_and_empty_bins_are_probes() -> None:
    items = _token_rows([20, 3, 2])
    shape = dict(dp_world=2, n_mini=1, n_micro=2)
    slots = partition_train_rows(items, **shape, train_order="lpt_token_budget")
    # The two heaviest bins share microstep 0; microstep 1 keeps the last row, snake-placed on rank 1.
    assert _slot_ids(slots) == [["t000"], ["t001"], [], ["t002"]]
    # Every rank still receives one slot per microstep; the empty bin is a zero-weight probe forward.
    for micro, rank in itertools.product(range(2), range(2)):
        got = select_chunk(items, mini=0, micro=micro, dp_rank=rank, **shape, train_order="lpt_token_budget")
        assert [row.id for row in got] == _slot_ids(slots)[micro * 2 + rank]
    assert select_chunk(items, mini=0, micro=1, dp_rank=0, **shape, train_order="lpt_token_budget") == []

    skewed = _token_rows([10] + [1] * 10)
    one_step = partition_train_rows(skewed, dp_world=2, n_mini=1, n_micro=1, train_order="lpt_token_budget")
    assert [len(slot) for slot in one_step] == [1, 10]


def test_lpt_token_budget_is_arrival_order_invariant() -> None:
    items = _token_rows([(i * 37) % 23 + 1 for i in range(24)])
    shape = dict(dp_world=2, n_mini=2, n_micro=3)
    expected = _slot_ids(partition_train_rows(items, **shape, train_order="lpt_token_budget"))
    for arrival in (items[::-1], items[7:] + items[:7]):
        assert _slot_ids(partition_train_rows(arrival, **shape, train_order="lpt_token_budget")) == expected


def _microstep_row_counts(slots: list[list[Any]], *, n_mini: int, n_micro: int, dp_world: int) -> list[int]:
    """Global row count of every (mini, micro) microstep: the sum over its ``dp_world`` rank slots."""
    return [sum(len(slots[step * dp_world + rank]) for rank in range(dp_world)) for step in range(n_mini * n_micro)]


def test_lpt_token_budget_seeds_every_microstep() -> None:
    # W=4, n_micro=4, 12 rows per optimizer step: filling the (micro, rank) bins front to back leaves
    # the last microstep empty on every rank, and every objective refuses an all-rank-empty batch.
    items = _token_rows([(i * 37) % 23 + 1 for i in range(24)])
    shape = dict(dp_world=4, n_mini=2, n_micro=4)
    slots = partition_train_rows(items, **shape, train_order="lpt_token_budget")
    assert all(count >= 1 for count in _microstep_row_counts(slots, **shape)), _slot_ids(slots)
    # Fewer rows than bins: four rows at W=4, n_micro=2 still reach both microsteps. The three
    # heaviest share microstep 0 and the lightest is held back to seed microstep 1.
    shape = dict(dp_world=4, n_mini=1, n_micro=2)
    slots = partition_train_rows(items[:4], **shape, train_order="lpt_token_budget")
    assert _microstep_row_counts(slots, **shape) == [3, 1]
    compared = 0
    for dp_world, n_mini, n_micro in itertools.product([1, 2, 3, 4], [1, 2], [1, 2, 3, 4]):
        for per_mini in range(n_micro, 2 * n_micro * dp_world + 1):
            rows = _token_rows([(i * 37) % 23 + 1 for i in range(per_mini * n_mini)])
            shape = dict(dp_world=dp_world, n_mini=n_mini, n_micro=n_micro)
            slots = partition_train_rows(rows, **shape, train_order="lpt_token_budget")
            assert all(count >= 1 for count in _microstep_row_counts(slots, **shape)), (shape, per_mini)
            compared += 1
    assert compared > 0


def test_lpt_token_budget_refuses_fewer_rows_than_microsteps() -> None:
    items = _token_rows([5, 4, 3])
    with pytest.raises(ValueError, match=r"3 rows for one optimizer step, fewer than n_micro=4.*n_micro<=3"):
        partition_train_rows(items, dp_world=2, n_mini=1, n_micro=4, train_order="lpt_token_budget")
    with pytest.raises(ValueError, match=r"fewer than n_micro=4.*n_micro<=3"):
        lpt_token_budget_bins(items, n_micro=4, dp_world=2, token_budget=None)
    # Six rows over two optimizer steps leave three per step, still fewer than four microsteps.
    six = _token_rows([5, 4, 3, 2, 1, 1])
    with pytest.raises(ValueError, match=r"3 rows for one optimizer step, fewer than n_micro=4.*n_micro<=3"):
        partition_train_rows(six, dp_world=1, n_mini=2, n_micro=4, train_order="lpt_token_budget")
    # Rows with zero tokens never raise a bin's load, so they cannot seed a second microstep.
    zero = [_row(f"z{i}", recorded=0, group="g0000") for i in range(2)]
    with pytest.raises(ValueError, match="microstep 1 has no row on any rank"):
        lpt_token_budget_bins(zero, n_micro=2, dp_world=1, token_budget=None)


def test_lpt_token_budget_enforces_the_budget() -> None:
    items = _token_rows([8, 8, 8, 8])
    with pytest.raises(ValueError, match=r"n_micro>=2 \(got 1\)"):
        partition_train_rows(
            items, dp_world=2, n_mini=1, n_micro=1, train_order="lpt_token_budget", train_token_budget=10
        )
    slots = partition_train_rows(
        items, dp_world=2, n_mini=1, n_micro=2, train_order="lpt_token_budget", train_token_budget=10
    )
    assert all(sum(row_token_count(row) for row in slot) <= 10 for slot in slots)
    with pytest.raises(ValueError, match="row 't002' has 11 tokens, over train_token_budget=10"):
        lpt_token_budget_bins(_token_rows([8, 8, 11]), n_micro=4, dp_world=2, token_budget=10)
    assert lpt_budget_micro_count(items, dp_world=2, token_budget=10) == 2
    assert lpt_budget_micro_count(items, dp_world=2, token_budget=16) == 1
    with pytest.raises(ValueError, match="train_token_budget requires train_order='lpt_token_budget'"):
        partition_train_rows(
            items, dp_world=2, n_mini=1, n_micro=2, train_order="length_snake", train_token_budget=4096
        )
    for invalid in (0, -1, 2.5, True, "10"):
        with pytest.raises(ValueError, match="train_token_budget"):
            partition_train_rows(
                items,
                dp_world=2,
                n_mini=1,
                n_micro=2,
                train_order="lpt_token_budget",
                train_token_budget=invalid,  # type: ignore[arg-type]
            )
    with pytest.raises(ValueError, match=r"not a multiple of n_mini=3"):
        partition_train_rows(items, dp_world=2, n_mini=3, n_micro=1, train_order="lpt_token_budget")
    for bad_world in (0, -1):
        with pytest.raises(ValueError, match="dp_world"):
            lpt_token_budget_bins(items, n_micro=2, dp_world=bad_world, token_budget=10)
        with pytest.raises(ValueError, match="dp_world"):
            lpt_budget_micro_count(items, dp_world=bad_world, token_budget=10)
    for bad_budget in (0, -1):
        with pytest.raises(ValueError, match="token_budget"):
            lpt_token_budget_bins(items, n_micro=2, dp_world=2, token_budget=bad_budget)
        with pytest.raises(ValueError, match="token_budget"):
            lpt_budget_micro_count(items, dp_world=2, token_budget=bad_budget)


def _ppo_row(index: int) -> Trajectory:
    group = f"g{index % 6}"
    tokens = (index * 53) % 31 + 1
    segment = RecordedSegment("d", 0, "0" * 64, "r", "s", f"r{index}", tokens, 1, 1)
    return Trajectory(
        transitions=[Transition(obs=ObsBundle(id=group), recorded=segment)], id=f"r{index}", group_id=group
    )


def _a25_ppo_row_minibatches(
    rows: list[Trajectory], *, epochs: int, num_minibatches: int, seed: int, dp_rank: int, dp_world: int
) -> tuple[tuple[int, int, tuple[tuple[str, ...], ...]], ...]:
    """Frozen oracle, do not edit: a25a792ade5:algorithm/ppo/batch.py:285-327 under ``_a25_balanced_plan``."""
    prompts = sorted({str(row.group_id) for row in rows})
    schedule = []
    for epoch in range(epochs):
        order = list(prompts)
        random.Random(_shard_permutation_seed(seed, epoch, 0)).shuffle(order)
        start = 0
        for index in range(num_minibatches):
            size = len(order) // num_minibatches + int(index < len(order) % num_minibatches)
            chosen = set(order[start : start + size])
            start += size
            plan = _a25_balanced_plan([row for row in rows if str(row.group_id) in chosen], dp_world)
            width = max(len(ranked) for ranked in plan)
            own = [(row.id,) for row in plan[dp_rank]]
            schedule.append((epoch, index, tuple(own + [()] * (width - len(own)))))
    return tuple(schedule)


def test_ppo_row_minibatches_match_a25a792ade5() -> None:
    rows = [_ppo_row(i) for i in range(24)]
    for epochs, num_minibatches, seed, dp_world in itertools.product((1, 2), (1, 2, 3), (0, 7), (1, 2, 3, 4)):
        for rank in range(dp_world):
            got = ppo_row_minibatches(
                rows, epochs=epochs, num_minibatches=num_minibatches, seed=seed, dp_rank=rank, dp_world=dp_world
            )
            want = _a25_ppo_row_minibatches(
                rows, epochs=epochs, num_minibatches=num_minibatches, seed=seed, dp_rank=rank, dp_world=dp_world
            )
            assert [(m.epoch, m.minibatch_index, m.microbatches) for m in got] == list(want), (
                epochs,
                num_minibatches,
                seed,
                dp_world,
                rank,
            )


def test_lpt_rank_share_partitions_rows_like_the_frozen_plan() -> None:
    rows = [_ppo_row(i) for i in range(17)]
    for world in range(1, 6):
        shares = [lpt_rank_share(rows, dp_rank=rank, dp_world=world) for rank in range(world)]
        own_ids = [row.id for own, _ in shares for row in own]
        assert sorted(own_ids) == sorted(row.id for row in rows)
        assert len(set(own_ids)) == len(own_ids)
        for rank, (own, width) in enumerate(shares):
            assert own == _a25_balanced_plan(rows, world)[rank]
            assert width == _a25_balanced_micro_count(rows, world)
        with pytest.raises(ValueError, match="outside model data-parallel world"):
            lpt_rank_share(rows, dp_rank=world, dp_world=world)
        with pytest.raises(ValueError, match="outside model data-parallel world"):
            lpt_rank_share(rows, dp_rank=-1, dp_world=world)


def _busiest_rank_token_sum(slots: list[list[Any]], *, n_micro: int, dp_world: int) -> int:
    """Sum over one optimizer step's microsteps of the busiest rank's token load: the synchronized critical path."""
    return sum(
        max(sum(row_token_count(row) for row in slots[micro * dp_world + rank]) for rank in range(dp_world))
        for micro in range(n_micro)
    )


def test_lpt_token_budget_groups_similar_loads_into_one_microstep() -> None:
    # Review case: W=2, n_micro=4, four 1,000-token and four 100-token rows. Every rank waits for the
    # busiest rank in each synchronized microstep, so heavy bins must share microsteps.
    items = _token_rows([1000, 1000, 1000, 1000, 100, 100, 100, 100])
    shape = dict(dp_world=2, n_mini=1, n_micro=4)
    budgeted = partition_train_rows(items, **shape, train_order="lpt_token_budget")
    snake = partition_train_rows(items, **shape, train_order="length_snake")
    budgeted_cost = _busiest_rank_token_sum(budgeted, n_micro=4, dp_world=2)
    snake_cost = _busiest_rank_token_sum(snake, n_micro=4, dp_world=2)
    assert budgeted_cost <= snake_cost, (_slot_ids(budgeted), _slot_ids(snake))
    # The lower bound for one row per bin: microsteps take the rows sorted by length, W at a time.
    lengths = sorted((row_token_count(row) for row in items), reverse=True)
    assert budgeted_cost == sum(lengths[micro * 2] for micro in range(4))
    # Over many shapes the regrouping keeps the LPT bin loads, seeds every microstep, and agrees
    # with the actor-side single-slot selection.
    compared = 0
    for dp_world, n_micro in itertools.product([1, 2, 3, 4], [1, 2, 3, 4]):
        for per_step in range(n_micro, 3 * n_micro * dp_world + 1):
            rows = _token_rows([(i * 37) % 23 + 1 for i in range(per_step)])
            shape = dict(dp_world=dp_world, n_mini=1, n_micro=n_micro)
            slots = partition_train_rows(rows, **shape, train_order="lpt_token_budget")
            loads = sorted(sum(row_token_count(row) for row in slot) for slot in slots)
            assert loads == sorted(
                sum(row_token_count(row) for row in rows_in_bin) for rows_in_bin in lpt_assign(rows, n_micro * dp_world)
            ), (shape, per_step)
            assert all(count >= 1 for count in _microstep_row_counts(slots, **shape)), (shape, per_step)
            for micro, rank in itertools.product(range(n_micro), range(dp_world)):
                got = select_chunk(rows, mini=0, micro=micro, dp_rank=rank, **shape, train_order="lpt_token_budget")
                assert got == slots[micro * dp_world + rank], (shape, per_step, micro, rank)
            compared += 1
    assert compared > 0


def test_lpt_token_budget_refuses_a_collected_batch_short_of_the_configured_size() -> None:
    # Review case: eight trajectories configured, one aborted, seven collected; W=2, one mini, four micros.
    collected = _token_rows([(i * 37) % 23 + 1 for i in range(8)])[:7]
    shape = dict(dp_world=2, n_mini=1, n_micro=4)
    with pytest.raises(ValueError, match="not a multiple of n_mini\\*n_micro=4"):
        partition_train_rows(collected, **shape, train_order="length_snake")
    with pytest.raises(ValueError, match=r"got 7 rows, but the configured batch holds 8"):
        partition_train_rows(collected, **shape, train_order="lpt_token_budget", expected_rows=8)
    for micro, rank in itertools.product(range(4), range(2)):
        with pytest.raises(ValueError, match=r"got 7 rows, but the configured batch holds 8"):
            select_chunk(
                collected, mini=0, micro=micro, dp_rank=rank, **shape, train_order="lpt_token_budget", expected_rows=8
            )
    full = _token_rows([(i * 37) % 23 + 1 for i in range(8)])
    assert partition_train_rows(full, **shape, train_order="lpt_token_budget", expected_rows=8) == (
        partition_train_rows(full, **shape, train_order="lpt_token_budget")
    )
    for bad in (0, -1, True, 8.0):
        with pytest.raises(ValueError, match="expected_rows"):
            partition_train_rows(full, **shape, train_order="lpt_token_budget", expected_rows=bad)  # type: ignore[arg-type]
    assert (
        train_partition_slots(n_mini=1, n_micro=4, mini=0, micro=0, train_order="lpt_token_budget", expected_rows=8)
        == 4
    )
    assert "expected_rows" in DISPATCH[("trainer", "train", "batch")].select_params


def test_dispatch_ordered_microbatch_rows_keeps_the_deprecated_keyword() -> None:
    items = _token_rows([(i * 37) % 23 + 1 for i in range(8)])
    want = train_order_ordered_microbatch_rows(items, 1, 2, dp_world=2, length_snake=True)
    assert dispatch_ordered_microbatch_rows(items, 1, 2, dp_world=2, balance_train_samples=True) == want
    assert dispatch_ordered_microbatch_rows(items, 1, 2, dp_world=2, length_snake=True) == want
    canonical = train_order_ordered_microbatch_rows(items, 1, 2, dp_world=2)
    assert dispatch_ordered_microbatch_rows(items, 1, 2, dp_world=2) == canonical
    assert dispatch_ordered_microbatch_rows(items, 1, 2, dp_world=2, balance_train_samples=False) == canonical
    assert canonical != want
