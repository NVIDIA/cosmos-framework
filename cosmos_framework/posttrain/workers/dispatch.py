# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Pure routing and ingress selection for asymmetric worker meshes.

Ray-free module: routing is a pure function of producer and consumer shapes,
computed at submit time, never at bind. No imports of torch or ray at module level.
"""

from __future__ import annotations

import hashlib
import random
from typing import Any

from cosmos_framework.posttrain.workers.train_order import TrainOrder, lpt_token_budget_bins, train_order_from_flags
from cosmos_framework.posttrain.workers.train_order import balanced_micro_count as balanced_micro_count
from cosmos_framework.posttrain.workers.train_order import balanced_plan as balanced_plan
from cosmos_framework.posttrain.workers.train_order import ordered_microbatch_rows as _ordered_microbatch_rows


def ordered_microbatch_rows(
    items: list[Any],
    n_mini: int,
    n_micro: int,
    *,
    dp_world: int,
    length_snake: bool = False,
    balance_train_samples: bool = False,
) -> tuple[list[Any], int]:
    """``workers/train_order.py::ordered_microbatch_rows`` at its original import path and keyword.

    Existing callers spell the length-snake order ``balance_train_samples=True``, the keyword this
    function had before ``workers/train_order`` took it over; either spelling selects it.
    """
    return _ordered_microbatch_rows(
        items, n_mini, n_micro, dp_world=dp_world, length_snake=length_snake or balance_train_samples
    )


def concat_batches(batches: list) -> list:
    """Concatenate fan-in payload batches without changing producer order."""
    return [item for batch in batches for item in batch]


def select_model_dp(items: list[Any], *, dp_rank: int, dp_world: int) -> list[Any]:
    """Select one contiguous model-data-parallel shard from a complete ordered batch."""
    if type(dp_rank) is not int or type(dp_world) is not int or dp_world < 1 or not 0 <= dp_rank < dp_world:
        raise ValueError(f"invalid model-DP coordinate {dp_rank}/{dp_world}")
    if len(items) % dp_world:
        raise ValueError(f"batch size {len(items)} is not divisible by model-DP world {dp_world}")
    shard_size = len(items) // dp_world
    return items[dp_rank * shard_size : (dp_rank + 1) * shard_size]


def _check_expected_rows(items: list[Any], expected_rows: int | None) -> None:
    """Refuse a collected batch whose row count is not the configured one, before any partitioning.

    An aborted or filtered trajectory shortens the batch without changing the window shape, and an
    order that tolerates any row count (``"lpt_token_budget"``) would otherwise train the short
    batch as if it were whole.
    """
    if expected_rows is None:
        return
    if type(expected_rows) is not int or expected_rows < 1:
        raise ValueError(f"expected_rows must be a positive int, got {expected_rows!r}")
    if len(items) != expected_rows:
        raise ValueError(
            f"the train edge got {len(items)} rows, but the configured batch holds {expected_rows}: an upstream "
            "filter or abort changed the count, and the optimizer steps must train the configured batch"
        )


def _resolved_train_order(
    *,
    train_order: TrainOrder | None,
    shuffle: bool,
    balance: bool,
    balance_train_samples: bool,
    train_token_budget: int | None,
) -> TrainOrder:
    """The call's ordering policy, after validating ``train_token_budget`` against it."""
    order = train_order_from_flags(
        train_order=train_order, shuffle=shuffle, balance=balance, balance_train_samples=balance_train_samples
    )
    if train_token_budget is not None:
        if order != "lpt_token_budget":
            raise ValueError("train_token_budget requires train_order='lpt_token_budget'")
        if type(train_token_budget) is not int or train_token_budget < 1:
            raise ValueError(f"train_token_budget must be a positive int, got {train_token_budget!r}")
    return order


def _lpt_token_budget_slots(
    items: list[Any], *, world: int, n_mini: int, n_micro: int, train_token_budget: int | None
) -> list[list[Any]]:
    """Every ``"lpt_token_budget"`` slot, in (step, rank) order.

    Each optimizer step is an LPT plan over that step's rows, and every step's plan is validated
    (row count, budget) on every call, so a single-slot selection builds all of them too: that keeps
    its errors identical to the leader partition's.
    """
    if len(items) % n_mini:
        raise ValueError(
            f"select_chunk got {len(items)} items, not a multiple of n_mini={n_mini}: the mini floor "
            f"division would silently drop the {len(items) % n_mini}-item tail. The collected batch must "
            "be exact; a short batch means an upstream filter or abort changed the count."
        )
    # Optimizer-step membership is the canonical one (the same minis as "canonical" and
    # "length_snake"); only the per-microstep composition within a step changes. The bins of
    # mini `m` are already in (micro, rank) order, so slot `(m * n_micro + micro) * world + rank`
    # is `m * n_micro * world + b` with `b = micro * world + rank`.
    ordered = sorted(items, key=lambda item: (str(item.group_id), str(item.id)))
    mini_len = len(ordered) // n_mini
    return [
        rows
        for mini in range(n_mini)
        for rows in lpt_token_budget_bins(
            ordered[mini * mini_len : (mini + 1) * mini_len],
            n_micro=n_micro,
            dp_world=world,
            token_budget=train_token_budget,
        )
    ]


def _checked_balanced_plan(items: list[Any], *, world: int, n_mini: int, n_micro: int) -> list[list[Any]]:
    """``balanced_plan`` for an ``"lpt"`` call, after validating its window and forward count.

    The plan is a longest-processing-time assignment over the whole batch, so even one rank's rows
    need all of it: a single-slot selection cannot do less than build the plan once.
    """
    if n_mini != 1:
        raise ValueError("token-balanced selection takes n_mini=1 and no shuffle: a window is one optimizer step")
    plan = balanced_plan(items, world)
    forwards = max(len(rows) for rows in plan)
    if n_micro != forwards:
        raise ValueError(
            f"n_micro={n_micro} differs from the token-balanced plan's {forwards} "
            "forwards per rank; the driver and the ranks must derive one plan"
        )
    return plan


def _episode_units(items: list[Any], dp_world: int) -> tuple[list[Any], list[str], dict[str, list[Any]]]:
    """The canonical order and the episode units the ``"episode_shuffle"`` path splits across DP ranks.

    Returns ``(ordered, units, members)``: the canonically sorted rows, the episode keys in first-seen
    order, and each key's rows. Raises when the units cannot be dealt to ``dp_world`` ranks evenly.
    """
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
    return ordered, units, members


def _permuted_share(
    ordered: list[Any],
    units: list[str],
    members: dict[str, list[Any]],
    *,
    dp_world: int,
    rank: int,
    n_mini: int,
    n_micro: int,
) -> list[Any]:
    """DP rank ``rank``'s episode share of ``_episode_units``, in its seeded training permutation.

    Raises when the share does not divide into ``n_mini * n_micro`` chunks exactly.
    """
    n_chunks = n_mini * n_micro
    mine = (
        ordered
        if dp_world <= 1
        else [item for index, key in enumerate(units) if index % dp_world == rank for item in members[key]]
    )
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
    return mine


def partition_train_rows(
    items: list[Any],
    *,
    dp_world: int,
    n_mini: int,
    n_micro: int,
    train_order: TrainOrder | None = None,
    shuffle: bool = False,
    balance: bool = False,
    balance_train_samples: bool = False,
    train_token_budget: int | None = None,
    expected_rows: int | None = None,
) -> list[list[Any]]:
    """Partition one train batch into every (optimizer step, DP rank) slot at once.

    The single owner of train-row selection: ``select_chunk`` returns one slot of this (computing
    only that slot, through the same helpers), and a ``Partition``-declaring edge computes all of
    them once per batch. Slots come in (step, rank)
    order, ``step = mini * n_micro + micro`` and ``world = max(dp_world, 1)``, so slot
    ``step * world + rank`` is rank ``rank``'s rows for that step.

    The ordering policy is ``train_order`` (see ``workers/train_order.py``). Under ``"canonical"``
    (the default), this executes the legacy selector exactly: sort, chunk along mini/micro, then
    interleave each chunk across DP ranks. Under ``"episode_shuffle"``, the AlpaGym path instead
    splits the DP axis by episode, permutes each rank's share, and only then chunks it along
    mini/micro. Under ``"lpt"`` (``n_mini`` must be 1), each rank has ``n_micro`` slots, one
    replayed agent segment each under ``balanced_plan``; a rank whose plan list is shorter receives
    ``[]`` for the remaining slots. ``"length_snake"`` is the canonical path with length-ordered
    rows in snake order across DP ranks. Under ``"lpt_token_budget"``, each optimizer step keeps the
    canonical step's rows, placed into ``n_micro * world`` LPT (micro, rank) bins by
    ``lpt_token_budget_bins``; an empty bin is ``[]`` (a zero-weight probe forward), and
    ``train_token_budget``, when set, caps every bin's token load.

    ``shuffle``, ``balance`` and ``balance_train_samples`` are deprecated aliases, accepted for
    callers and tests that predate ``train_order``; mixing them with ``train_order`` raises (see
    ``train_order_from_flags``).

    Args:
        items: The sole policy execution replica's trajectories, in any order. Under
            ``"episode_shuffle"``, items sharing a ``session`` are one episode and stay on one rank;
            items without one are their own.
        dp_world: The full ``dp_replicate * dp_shard`` extent. Values at most one skip the interleave.
        n_mini: Mini-batches per loop step.
        n_micro: Micro-batches per optimizer step.
        train_order: The ordering policy; ``None`` derives it from the deprecated flags
            (``"canonical"`` when they are all off).
        shuffle: Deprecated alias of ``"episode_shuffle"``: episode-first DP split and a seeded
            per-rank permutation before chunking.
        balance: Deprecated alias of ``"lpt"``: token-balanced agent segments, one per micro-batch
            (see ``balanced_plan``).
        balance_train_samples: Deprecated alias of ``"length_snake"``: length-ordered single-turn rows
            in snake order across DP ranks (see ``ordered_microbatch_rows``).
        train_token_budget: The per-microstep token budget of every (micro, rank) bin; only valid
            with ``train_order="lpt_token_budget"``, and ``None`` leaves the bins uncapped.
        expected_rows: The configured row count of the whole batch; a batch of any other length is
            refused before partitioning. ``None`` skips the check (each order's own shape checks
            still apply).

    Returns:
        ``n_mini * n_micro * max(dp_world, 1)`` row lists in (step, rank) order.

    Raises:
        ValueError: An invalid option combination, an unknown ``train_order``, an invalid or
            over-run ``train_token_budget``, a batch whose length differs from ``expected_rows``, a
            batch that cannot be divided exactly across the mini/micro (and, under
            ``"episode_shuffle"``, DP) axes, or, under ``"lpt_token_budget"``, an optimizer step with
            fewer rows than ``n_micro``.
    """
    world = max(dp_world, 1)
    n_chunks = n_mini * n_micro
    _check_expected_rows(items, expected_rows)
    order = _resolved_train_order(
        train_order=train_order,
        shuffle=shuffle,
        balance=balance,
        balance_train_samples=balance_train_samples,
        train_token_budget=train_token_budget,
    )
    if order == "lpt_token_budget":
        return _lpt_token_budget_slots(
            items, world=world, n_mini=n_mini, n_micro=n_micro, train_token_budget=train_token_budget
        )
    if order == "lpt":
        plan = _checked_balanced_plan(items, world=world, n_mini=n_mini, n_micro=n_micro)
        return [plan[rank][micro : micro + 1] for micro in range(n_micro) for rank in range(world)]
    if order in ("canonical", "length_snake"):
        # DEFAULT MEANS LEGACY, literally rather than algebraically. The old order was sort -> mini ->
        # micro -> DP interleave, and it ignored `session` entirely. Keeping it as its own branch makes
        # the opt-in contract testable for every previously-valid item shape, including duck-typed
        # items with no `session` attribute.
        ordered, width = ordered_microbatch_rows(
            items, n_mini, n_micro, dp_world=dp_world, length_snake=(order == "length_snake")
        )
        slots: list[list[Any]] = []
        for step in range(n_chunks):
            chunk = ordered[step * width : (step + 1) * width]
            slots.extend(chunk[rank::world] for rank in range(world))
        return slots

    ordered, units, members = _episode_units(items, dp_world)
    per_rank: list[list[list[Any]]] = []
    for rank in range(world):
        mine = _permuted_share(ordered, units, members, dp_world=dp_world, rank=rank, n_mini=n_mini, n_micro=n_micro)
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


def train_partition_slots(
    *,
    n_mini: int,
    n_micro: int,
    mini: int,
    micro: int,
    train_order: TrainOrder | None = None,
    shuffle: bool = False,
    balance: bool = False,
    balance_train_samples: bool = False,
    train_token_budget: int | None = None,
    expected_rows: int | None = None,
) -> int | None:
    """Slots per rank when a call may read a precomputed ``partition_train_rows`` slot, else ``None``.

    Every mode qualifies with in-range coordinates: ``"canonical"`` and ``"length_snake"`` calls take
    ``n_mini * n_micro`` slots per rank when that is more than one, ``"episode_shuffle"`` likewise,
    and ``"lpt"`` takes ``n_micro`` (it requires ``n_mini == 1``; the grid's ``slots * world > 1``
    gate decides whether a single slot is worth partitioning). ``"lpt_token_budget"`` follows the
    default rule; ``train_token_budget`` and ``expected_rows`` never change the slot count. The policy resolves like
    ``partition_train_rows`` (``train_order`` or its deprecated flag aliases); a spelling that does
    not resolve returns ``None``, so actor-side selection raises its original error.
    """
    if not 0 <= mini < n_mini or not 0 <= micro < n_micro:
        return None
    try:
        order = train_order_from_flags(
            train_order=train_order, shuffle=shuffle, balance=balance, balance_train_samples=balance_train_samples
        )
    except ValueError:
        return None
    if order == "lpt":
        return n_micro if n_mini == 1 else None
    n_chunks = n_mini * n_micro
    if n_chunks <= 1:
        return None
    return n_chunks


def train_partition_slot(*, mini: int, micro: int, n_micro: int, **_: Any) -> int:
    """The optimizer-step slot index of a ``(mini, micro)`` call in ``partition_train_rows``."""
    return mini * n_micro + micro


def select_chunk(
    items: list[Any],
    *,
    mini: int,
    micro: int,
    n_mini: int,
    n_micro: int,
    dp_rank: int,
    dp_world: int,
    ahead_pass: bool = False,
    train_order: TrainOrder | None = None,
    shuffle: bool = False,
    balance: bool = False,
    balance_train_samples: bool = False,
    train_token_budget: int | None = None,
    expected_rows: int | None = None,
) -> list[Any]:
    """Select one consumer rank's mini-, micro-, and DP-sharded batch slice.

    This is slot ``(mini * n_micro + micro, rank)`` of ``partition_train_rows``, the single owner
    of the selection modes and their argument validation. It computes only that slot: the canonical
    order (``"canonical"`` and ``"length_snake"``) or the episode units and this rank's permuted
    share (``"episode_shuffle"``), never the other ranks' or steps' slots. ``"lpt"`` builds the
    global token-balanced plan once, which one rank's rows inherently need, and
    ``"lpt_token_budget"`` builds every step's bins so its budget errors match the leader partition's.

    Under ``train_order="canonical"`` (the default), this executes the legacy selector exactly: sort,
    chunk along mini/micro, then interleave the resulting chunk across DP ranks. Under
    ``"episode_shuffle"``, the AlpaGym path instead splits the DP axis by episode, permutes this
    rank's share, and only then chunks it along mini/micro. Keeping the complete legacy path behind
    the default branch is deliberate: episode metadata did not participate in selection before this
    option existed. ``shuffle``, ``balance`` and ``balance_train_samples`` are deprecated aliases of
    ``"episode_shuffle"``, ``"lpt"`` and ``"length_snake"``; mixing them with ``train_order`` raises.

    `ahead_pass` is ACCEPTED AND IGNORED here. It rides the same control-kwarg channel because it is
    a per-call ROUTING fact -- the batch is materialized twice this loop step, so `workers/grid.py`
    must size the bulk refcount for two readers -- not a selection input. Selection must stay a pure
    function of (mini, micro, dp), or the two passes would not produce identical chunks and the
    order-keyed π_old cache would mis-pair. Declared explicitly rather than swallowed by **_ so a
    typo in the kwarg name fails loudly instead of silently reverting the refcount.

    Args:
        items: The sole policy execution replica's trajectories, in any order. Under
            ``"episode_shuffle"``, items sharing a ``session`` are one episode and stay on one rank;
            items without one are their own.
        mini: Mini-batch index in ``[0, n_mini)``.
        micro: Micro-batch index in ``[0, n_micro)``.
        n_mini: Mini-batches per loop step.
        n_micro: Micro-batches per optimizer step.
        dp_rank: This rank's flattened model-DP coordinate.
        dp_world: The full ``dp_replicate * dp_shard`` extent. Values at most one skip the interleave.
        ahead_pass: Accepted and ignored; a routing fact for the bulk refcount, never a selection input.
        train_order: The ordering policy; ``None`` derives it from the deprecated flags
            (``"canonical"`` when they are all off) -- see ``partition_train_rows``.
        shuffle: Deprecated alias of ``"episode_shuffle"``: enable the episode-first split and
            permute this rank's share before chunking. Off by default -- see ``partition_train_rows``.
        balance_train_samples: Deprecated alias of ``"length_snake"``: group similar-length single-turn
            trajectories within each optimizer step, in snake order across DP ranks (see
            ``ordered_microbatch_rows``).
        balance: Deprecated alias of ``"lpt"``: one replayed agent segment per micro-batch under
            ``balanced_plan`` (``n_mini`` must be 1 and ``n_micro`` the plan's ``balanced_micro_count``);
            a rank whose list is shorter receives an empty chunk, which the objective turns into a
            zero-weight probe forward.
        train_token_budget: The per-microstep token budget under ``train_order="lpt_token_budget"``
            (see ``partition_train_rows``).
        expected_rows: The configured row count of the whole batch (see ``partition_train_rows``).

    Returns:
        This rank's items. The default path preserves canonical sorted order; the enabled path is a
        deterministic seeded permutation. An out-of-range ``mini``, ``micro`` or ``dp_rank`` selects
        nothing.

    Raises:
        ValueError: An invalid option combination, an unknown ``train_order``, an invalid or over-run
            ``train_token_budget``, a batch whose length differs from ``expected_rows``, or a batch that
            cannot be divided exactly across the mini/micro (and, under ``"episode_shuffle"``, DP) axes
            (see ``partition_train_rows``).
    """
    world = max(dp_world, 1)
    rank = dp_rank if dp_world > 1 else 0
    if not (0 <= mini < n_mini and 0 <= micro < n_micro and 0 <= rank < world):
        # Out-of-range coordinates select nothing, but still validate the batch and options exactly
        # as an in-range call would. No production caller reaches this, so its full cost is moot.
        partition_train_rows(
            items,
            dp_world=dp_world,
            n_mini=n_mini,
            n_micro=n_micro,
            train_order=train_order,
            shuffle=shuffle,
            balance=balance,
            balance_train_samples=balance_train_samples,
            train_token_budget=train_token_budget,
            expected_rows=expected_rows,
        )
        return []
    # From here on this computes ONLY slot ``(mini * n_micro + micro, rank)`` -- the actor-side
    # fallback runs once per rank per micro-step, so building every slot to keep one would multiply
    # its cost by ``n_mini * n_micro * dp_world``. Each branch mirrors ``partition_train_rows`` step for
    # step, through the same helpers, so the two agree slot for slot (and raise identically).
    _check_expected_rows(items, expected_rows)
    order = _resolved_train_order(
        train_order=train_order,
        shuffle=shuffle,
        balance=balance,
        balance_train_samples=balance_train_samples,
        train_token_budget=train_token_budget,
    )
    step = train_partition_slot(mini=mini, micro=micro, n_micro=n_micro)
    if order == "lpt_token_budget":
        # Every step's LPT bins are built and validated (see `_lpt_token_budget_slots`).
        slots = _lpt_token_budget_slots(
            items, world=world, n_mini=n_mini, n_micro=n_micro, train_token_budget=train_token_budget
        )
        return slots[step * world + rank]
    if order == "lpt":
        # The LPT plan is global; one rank's rows need all of it (see `_checked_balanced_plan`).
        plan = _checked_balanced_plan(items, world=world, n_mini=n_mini, n_micro=n_micro)
        return plan[rank][micro : micro + 1]
    if order in ("canonical", "length_snake"):
        ordered, width = ordered_microbatch_rows(
            items, n_mini, n_micro, dp_world=dp_world, length_snake=(order == "length_snake")
        )
        return ordered[step * width : (step + 1) * width][rank::world]
    ordered, units, members = _episode_units(items, dp_world)
    mine = _permuted_share(ordered, units, members, dp_world=dp_world, rank=rank, n_mini=n_mini, n_micro=n_micro)
    mini_len = len(mine) // n_mini
    micro_len = mini_len // n_micro
    return mine[mini * mini_len : (mini + 1) * mini_len][micro * micro_len : (micro + 1) * micro_len]


def route_sharded(P: int, R_c: int) -> tuple[str, int]:
    """Resolve data redistribution routing based on producer and consumer unit counts.

    Args:
        P: producer unit count (from declared sub-shape)
        R_c: consumer replica count

    Returns:
        tuple of (op, n) where op is "one", "reduce", or "split":
        - ("one", 1): P == R_c — 1:1 distinct units to replicas
        - ("reduce", n): P == n*R_c — n contiguous units per replica, reduced via callable
        - ("split", s): R_c == s*P — each unit shared by s replicas, split via callable

    Raises:
        ValueError: if either count is < 1, or if the counts are not evenly divisible (names P,
            R_c, and the suggested fix).
    """
    # Degenerate counts fail loud like everything else in this layer, rather than surfacing as a
    # ZeroDivisionError (R_c == 0, three frames down in `P % R_c`) or, worse, silently: P == 0 would
    # satisfy `0 % R_c == 0` and route ("reduce", 0), which `units_for_replica` turns into an empty
    # ref list — the consumer would reduce over NOTHING (a silent empty batch, no raise).
    if P < 1 or R_c < 1:
        raise ValueError(
            f"Sharded: producer units P={P} and consumer replicas R_c={R_c} must both be >= 1 — a "
            f"Sharded edge needs at least one producer unit and one consumer replica (P==0 routes an "
            f"empty batch through reduce; R_c==0 divides by zero). If P looks like 0, a producer WG "
            f"may be mis-declared; declare SPMD producers at ranks=1"
        )

    if P == R_c:
        return ("one", 1)

    if P % R_c == 0:
        n = P // R_c
        return ("reduce", n)

    if R_c % P == 0:
        s = R_c // P
        return ("split", s)

    # Not evenly divisible
    raise ValueError(
        f"Sharded: producer units P={P} and consumer replicas R_c={R_c} are not evenly divisible "
        f"— declare a mesh with matching counts, or (P<R_c) declare split= / (P>R_c) declare reduce=. "
        f"If the producer is a multi-rank SPMD helper, its mirrored rank lanes inflate P — declare it "
        f"at ranks=1 so its output counts as one unit per replica"
    )


def readers_for(Kc: int, n: int, op: str, *, select: bool, dp_world: int | None = None) -> int:
    """How many consumer ranks will each independently pull a given kept ref.

    This is the producer's `BulkStore` refcount: the entry pops only once every reader has pulled,
    so too low faults a later puller (`KeyError`) and too high leaks the entry.

    Without `select`, every rank of the consumer cell materializes the FULL kept slice, so all of
    them read each ref: `readers = Kc` (or `Kc·n` for a `split` fan-out, where each unit is also
    shared across the `n` producer units feeding a replica).

    With `select` (the dp interleave of `select_chunk`), a kept item belongs to ONE dp coordinate,
    so only the ranks SHARING that dp_rank pull it — and the ranks sharing a dp_rank are exactly the
    non-DP group (TP/PP), of size `Kc / dp_world`. That is the whole point: a rank in a different
    TP/PP position but the SAME dp_rank reads the SAME sample, so it must be counted. `dp_world`
    defaults to `Kc` — the current pure-DP case where every policy rank owns one DP coordinate and
    `readers == 1`. A future policy world with TP/PP has `dp_world < Kc`, so
    `readers == Kc / dp_world > 1`.

    Args:
        Kc: the consumer cell's rank width (its `(R, K)` sub-shape's K).
        n: the routing scale — `1` for `one`, the reduce/split count otherwise.
        op: the routing op, `"one"` | `"reduce"` | `"split"`.
        select: whether `select_chunk`'s dp interleave runs on this edge (the opt-in per-rank pull).
        dp_world: complete model-DP extent; `None` ⇒ `Kc` (no TP/PP inside the rank world).

    Returns:
        The reader count for one kept ref.

    Raises:
        ValueError: `select` and `dp_world` does not divide `Kc` — the shape and the parallelism
            factorization disagree, which would give a fractional (and therefore wrong) refcount.
    """
    total = Kc * n if op == "split" else Kc
    if not select:
        return total
    world = Kc if dp_world is None else dp_world
    if world < 1 or Kc % world:
        raise ValueError(
            f"dp_world={world} must be a positive divisor of Kc={Kc}: the consumer's rank width must "
            f"be a whole number of DP coordinates, else the per-ref reader count (Kc/dp_world, the non-DP "
            f"group size) is fractional — a leaked or early-popped BulkStore entry."
        )
    return total // world


def units_for_replica(op: str, n: int, P: int, r: int) -> list[int]:
    """Contiguous unit indices assigned to consumer replica r.

    Args:
        op: dispatch operation ("one", "reduce", or "split")
        n: parameter from route_sharded (count scaling)
        P: producer unit count
        r: consumer replica index

    Returns:
        list of producer unit indices for replica r.
    """
    if op == "one":
        return [r]
    elif op == "reduce":
        # n units per replica, replica r gets units [n*r, n*r+n-1]
        return list(range(n * r, n * r + n))
    elif op == "split":
        # Each unit shared across multiple replicas; replica r uses unit r // n
        return [r // n]
    else:
        raise ValueError(f"unknown routing op {op!r} (expected one|reduce|split)")


def split_index(op: str, n: int, r: int) -> int:
    """Determine which shard index this replica keeps under split operation.

    Args:
        op: dispatch operation ("one", "reduce", or "split")
        n: parameter from route_sharded (shard count for split)
        r: consumer replica index

    Returns:
        shard index for split, 0 for other operations.
    """
    if op == "split":
        return r % n
    return 0


def flat_units(shape: tuple) -> list[tuple]:
    """Row-major flattening of producer sub-shape into (r, k) cell indices.

    Produces the unit definition respecting declared sub-shape: units are producer cells,
    ordered row-major (replica-first, then rank).

    Args:
        shape: (R, K) tuple of producer replicas and ranks

    Returns:
        list of (r, k) tuples in row-major order.
    """
    if not shape or len(shape) != 2:
        raise ValueError(f"Expected 2-tuple shape, got {shape}")

    R, K = shape
    result = []
    for r in range(R):
        for k in range(K):
            result.append((r, k))
    return result
