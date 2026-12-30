# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Train-row length and ordering policy: the single owner of row token counts and LPT assignment.

Ray-free module: no imports of torch or ray at module level.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any, Literal, cast

from cosmos_framework.posttrain.workers.plan import SampleRef

TrainOrder = Literal["canonical", "episode_shuffle", "length_snake", "lpt", "lpt_token_budget"]
# ``"lpt_token_budget"`` places each optimizer step's rows into LPT (micro, rank) bins, optionally
# under a per-microstep token budget (see ``lpt_token_budget_bins``).
TRAIN_ORDERS: tuple[str, ...] = ("canonical", "episode_shuffle", "length_snake", "lpt", "lpt_token_budget")


def train_order_from_flags(
    *,
    train_order: str | None,
    shuffle: bool = False,
    balance: bool = False,
    balance_train_samples: bool = False,
) -> TrainOrder:
    """Resolve the train edge's one ordering policy from ``train_order`` or the deprecated flags.

    ``shuffle``, ``balance`` and ``balance_train_samples`` are deprecated aliases of
    ``"episode_shuffle"``, ``"lpt"`` and ``"length_snake"``; with all of them off and no
    ``train_order`` the policy is ``"canonical"``. Mixing the aliases with ``train_order`` raises.

    Raises:
        ValueError: ``train_order`` combined with a deprecated flag, an unknown ``train_order``, or
            an invalid combination of deprecated flags (the FU-2 messages).
    """
    if train_order is not None:
        if shuffle or balance or balance_train_samples:
            raise ValueError(
                f"train_order={train_order!r} cannot be combined with the deprecated "
                "shuffle/balance/balance_train_samples flags"
            )
        if train_order not in TRAIN_ORDERS:
            raise ValueError(f"unknown train_order {train_order!r}; expected one of {TRAIN_ORDERS}")
        # Membership in TRAIN_ORDERS, checked above, is exactly the TrainOrder vocabulary.
        return cast(TrainOrder, train_order)
    if balance_train_samples and (balance or shuffle):
        raise ValueError("balance_train_samples cannot be combined with agent balancing or episode shuffling")
    if balance and shuffle:
        raise ValueError("token-balanced selection takes n_mini=1 and no shuffle: a window is one optimizer step")
    if balance:
        return "lpt"
    if shuffle:
        return "episode_shuffle"
    if balance_train_samples:
        return "length_snake"
    return "canonical"


def try_row_token_count(item: Any) -> int | None:
    """Return a single-transition row's token length, or ``None`` when absent (raising on conflicts)."""
    if isinstance(item, SampleRef):
        return item.tokens
    recorded_tokens: int | None = None
    boundary_tokens: int | None = None
    transitions = getattr(item, "transitions", ())
    if len(transitions) == 1:
        transition = transitions[0]
        recorded = getattr(transition, "recorded", None)
        if recorded is not None:
            recorded_tokens = int(recorded.tokens)
        policy_info = getattr(transition, "policy_info", None)
        boundary = policy_info.get("completion_boundary") if policy_info is not None else None
        length = boundary.get("full_sequence_token_count") if isinstance(boundary, dict) else None
        if type(length) is int and length > 0:
            boundary_tokens = length
    if recorded_tokens is not None and boundary_tokens is not None and recorded_tokens != boundary_tokens:
        raise ValueError(
            f"contradictory row length metadata for {item.id!r}: recorded.tokens={recorded_tokens} "
            f"vs completion_boundary.full_sequence_token_count={boundary_tokens}"
        )
    return recorded_tokens if recorded_tokens is not None else boundary_tokens


def row_token_count(item: Any) -> int:
    """The token length of one single-transition train row, read from metadata without fetching tensors.

    Two producers, two forms of the same number. Single-turn rows carry
    ``policy_info["completion_boundary"]["full_sequence_token_count"]``
    (``roles/rollout/vllm.py:1065,1321``, ``roles/rollout/hf.py:366``, ``roles/teacher/vllm.py:1049``,
    ``data/packer/agent.py:102``). Replayed segments carry ``recorded.tokens``
    (``data/packer/agent_episode.py:405``, ``algorithm/ppo/rows.py:229``, whose ``policy_info`` is only
    ``{"weight_version": ...}``). A row carrying both must agree; neither form is preferred.

    Raises:
        ValueError: The row has no length, more than one transition, or two disagreeing lengths.
    """
    tokens = try_row_token_count(item)
    if tokens is not None:
        return tokens
    raise ValueError(
        f"row {item.id!r} has no token length: expected one transition carrying recorded.tokens "
        "or a positive completion_boundary.full_sequence_token_count"
    )


def lpt_assign(items: list[Any], n_bins: int, *, cost: Callable[[Any], int] = row_token_count) -> list[list[Any]]:
    """Each bin's rows under a longest-processing-time plan, longest row first in every bin.

    A pure function of the rows (ties break on ``(group_id, id)``, then the lowest bin), so the
    driver and every rank derive the same plan. Rows are whole segments: one is one forward.
    A teacher can balance by scored positions instead of the full sequence length.
    """
    if n_bins < 1:
        raise ValueError(f"invalid bin count {n_bins}")
    ordered = sorted(items, key=lambda item: (-cost(item), str(item.group_id), str(item.id)))
    plan: list[list[Any]] = [[] for _ in range(n_bins)]
    loads = [0] * n_bins
    for item in ordered:
        rank = min(range(n_bins), key=lambda index: (loads[index], index))
        plan[rank].append(item)
        loads[rank] += cost(item)
    return plan


def _check_budget_shape(*, dp_world: int, token_budget: int | None) -> None:
    """Refuse a DP world or token budget below one before it can reach a division or an empty bin set."""
    if dp_world < 1:
        raise ValueError(f"invalid model-DP world dp_world={dp_world}")
    if token_budget is not None and token_budget < 1:
        raise ValueError(f"token_budget must be at least 1, got {token_budget}")


def _check_rows_within_budget(rows: list[Any], token_budget: int) -> None:
    """Raise for the first row (in canonical order) that alone exceeds ``token_budget``: no bin count can hold it."""
    for row in sorted(rows, key=lambda item: (str(item.group_id), str(item.id))):
        tokens = row_token_count(row)
        if tokens > token_budget:
            raise ValueError(f"row {row.id!r} has {tokens} tokens, over train_token_budget={token_budget}")


def lpt_budget_micro_count(rows: list[Any], *, dp_world: int, token_budget: int) -> int:
    """The fewest microsteps that keep every (micro, rank) bin of ``lpt_assign`` within ``token_budget``.

    Searches upward from the load lower bound ``max(1, ceil(sum / (dp_world * token_budget)))``. The
    search terminates because every row fits the budget on its own (checked first), so one row per
    bin always qualifies.

    Raises:
        ValueError: ``dp_world`` or ``token_budget`` is below one, or a single row exceeds ``token_budget``.
    """
    _check_budget_shape(dp_world=dp_world, token_budget=token_budget)
    _check_rows_within_budget(rows, token_budget)
    total = sum(row_token_count(row) for row in rows)
    count = max(1, math.ceil(total / (dp_world * token_budget)))
    while True:
        bins = lpt_assign(rows, count * dp_world)
        if max(sum(row_token_count(row) for row in rows_in_bin) for rows_in_bin in bins) <= token_budget:
            return count
        count += 1


def _microstep_slots(bins: list[list[Any]], *, n_micro: int, dp_world: int) -> list[list[Any]]:
    """``n_micro * dp_world`` bins in (micro, rank) slot order, similar loads sharing a microstep.

    Bins sorted by load (heaviest first; ties keep non-empty bins first, then the lower index) fill
    the microsteps in order, ``dp_world`` at a time, except that each microstep stops early when the
    non-empty bins left would otherwise not reach every later microstep; empty bins pad the rest.
    For a fixed set of bin loads, these front-loaded consecutive groups of the sorted loads minimize
    the sum over microsteps of the busiest bin (the step's synchronized critical path) among the
    mappings that leave no microstep empty on every rank. Within a microstep the
    ranks take the bins in snake order (reversed on odd microsteps) so no rank always takes the
    heaviest bin. A pure function of the bins.

    Raises:
        ValueError: Fewer than ``n_micro`` bins hold a row (only possible with zero-token rows, which
            ``lpt_assign`` stacks on one bin), so some microstep would be empty on every rank.
    """
    loads = [sum(row_token_count(row) for row in rows) for rows in bins]
    order = sorted(range(len(bins)), key=lambda index: (-loads[index], not bins[index], index))
    filled = [index for index in order if bins[index]]
    empty = [index for index in order if not bins[index]]
    if len(filled) < n_micro:
        raise ValueError(
            f"train_order='lpt_token_budget': microstep {len(filled)} has no row on any rank (zero-token rows "
            "cannot seed a microstep); every objective refuses an all-rank-empty batch"
        )
    slots: list[list[Any]] = [[] for _ in range(n_micro * dp_world)]
    taken = 0
    for micro in range(n_micro):
        # Leave one non-empty bin for each later microstep.
        width = min(dp_world, len(filled) - taken - (n_micro - 1 - micro))
        group = filled[taken : taken + width]
        taken += width
        group += empty[: dp_world - width]
        empty = empty[dp_world - width :]
        ranks = range(dp_world) if micro % 2 == 0 else range(dp_world - 1, -1, -1)
        for rank, index in zip(ranks, group, strict=True):
            slots[micro * dp_world + rank] = bins[index]
    return slots


def lpt_token_budget_bins(rows: list[Any], *, n_micro: int, dp_world: int, token_budget: int | None) -> list[list[Any]]:
    """One optimizer step's rows in ``n_micro * dp_world`` LPT bins, in (micro, rank) order.

    Slot ``b`` is microstep ``b // dp_world`` of rank ``b % dp_world``, so the slots are the step's
    slots of ``partition_train_rows`` as they stand. ``lpt_assign`` balances the bin loads; which
    bins then share a microstep is chosen by ``_microstep_slots``: every rank waits for the busiest
    rank at each synchronized microstep, so the bins go to microsteps heaviest first, ``dp_world``
    at a time, and bins of similar load run together. Each microstep keeps at least one non-empty
    bin, because every objective refuses a microstep that is empty on all ranks ("got an empty
    batch"): ``lpt_assign`` gives each of the first ``n_micro * dp_world`` rows of positive length
    its own bin, so with at least ``n_micro`` such rows there are enough non-empty bins, and fewer
    rows than ``n_micro`` are refused. The mapping changes which (micro, rank) slot a bin lands in,
    never the multiset of bin loads, so the budget check and ``lpt_budget_micro_count`` are
    unaffected. A single bin may still be empty; its rank then runs a zero-weight probe forward for
    that microstep. With a ``token_budget``, every bin's token load must fit it: the step's
    membership is fixed, so an over-budget plan is refused with the microstep count that would fit,
    never repaired by moving rows.

    Why moving rows between microsteps leaves the optimizer step unchanged: microstep ``j`` on rank
    ``r`` returns ``loss_rj = N_rj / D_j`` with ``D_j = (1/W) Σ_r n_rj``, the DP mean of the unit
    counts (``utils/dist.py::rank_mean_count``; an empty bin reports zero units,
    ``algorithm/grpo.py``'s empty-shard path). Under ``Reduction.TOKEN_SUM`` at ``grad_accum > 1``,
    ``objective.backward`` backprops ``loss_rj · D_j = N_rj`` (``algorithm/primitives/objective.py``),
    the trainer scales once by ``1 / Σ_j D_j`` (``roles/trainer/llm.py``) and FSDP averages over
    the ``W`` ranks, so the step gradient is ``Σ_{rows ∈ step} ∇N_row / Σ_{rows ∈ step} n_row`` (the
    same identity holds at ``grad_accum == 1``). That needs ``N`` and ``n`` to be per-row additive,
    which every ``reduce_policy_gradient_loss`` type is, as is OPD; it then depends only on step
    membership, which this order keeps canonical. ``language_nft``'s token sum is additive too, but
    its objective also requires the configured global trajectory count in every microstep, which
    these bins do not keep, so ``LanguageNFTConfig`` refuses this order (``config/language_nft.py``).
    It does NOT hold for ``Reduction.MEAN`` (``loss / grad_accum``), which the GRPO loop refuses under this order
    (``entrypoints/grpo.py::require_composition_invariant_reduction``), nor for per-microstep
    composition-dependent terms such as MoE auxiliary balance losses. The π_old cache stays aligned:
    the partition is pure, the ahead and train passes read the same slot, and every rank enters each
    forward's collectives, an empty bin through the zero-weight probe; every microstep also holds at
    least one row globally, so no objective sees an all-rank-empty batch.

    Raises:
        ValueError: ``dp_world`` or ``token_budget`` is below one, a single row exceeds
            ``token_budget``, the step has fewer rows than ``n_micro``, a microstep is left without a
            row on every rank (only possible with zero-token rows), or a bin's load exceeds
            ``token_budget``.
    """
    _check_budget_shape(dp_world=dp_world, token_budget=token_budget)
    if token_budget is not None:
        _check_rows_within_budget(rows, token_budget)
    if len(rows) < n_micro:
        raise ValueError(
            f"train_order='lpt_token_budget' got {len(rows)} rows for one optimizer step, fewer than "
            f"n_micro={n_micro}: every microstep needs at least one row across the DP ranks, or every "
            f"rank's objective sees an empty batch; use n_micro<={len(rows)}"
        )
    bins = _microstep_slots(lpt_assign(rows, n_micro * dp_world), n_micro=n_micro, dp_world=dp_world)
    if token_budget is not None and any(
        sum(row_token_count(row) for row in rows_in_bin) > token_budget for rows_in_bin in bins
    ):
        needed = lpt_budget_micro_count(rows, dp_world=dp_world, token_budget=token_budget)
        raise ValueError(
            f"train_token_budget={token_budget}: an optimizer step needs n_micro>={needed} (got {n_micro}) "
            "to keep every microstep within budget"
        )
    return bins


def balanced_plan(items: list[Any], dp_world: int) -> list[list[Any]]:
    """Each DP rank's rows under ``lpt_assign``: a pure function of the rows, so the driver and every rank agree."""
    if dp_world < 1:
        raise ValueError(f"invalid model-DP world {dp_world}")
    return lpt_assign(items, dp_world)


def balanced_micro_count(items: list[Any], dp_world: int) -> int:
    """The forwards every rank runs under ``balanced_plan``: the longest rank list (shorter ranks run probes)."""
    return max(len(rows) for rows in balanced_plan(items, dp_world))


def lpt_rank_share(items: Sequence[Any], *, dp_rank: int, dp_world: int) -> tuple[list[Any], int]:
    """This rank's rows of a whole row set under ``lpt_assign``, and the forwards every rank runs.

    Every rank holds the whole row set and derives the same plan (a pure function of the rows), so the
    shares of all ranks partition it. Every rank runs ``width`` forwards, the longest share's length, so
    all enter the same collectives; a short rank runs zero-weight probes.

    Raises:
        ValueError: ``dp_rank`` is outside ``[0, dp_world)``, or ``dp_world`` is below one.
    """
    if not 0 <= dp_rank < dp_world:
        raise ValueError(f"dp_rank {dp_rank} is outside model data-parallel world {dp_world}")
    plan = lpt_assign(list(items), dp_world)
    return plan[dp_rank], max(len(share) for share in plan)


def ordered_microbatch_rows(
    items: list[Any], n_mini: int, n_micro: int, *, dp_world: int, length_snake: bool = False
) -> tuple[list[Any], int]:
    """Order ordinary GRPO rows within each optimizer update and return the global microbatch width.

    Rank ``r`` of ``dp_world`` takes positions ``r, r + dp_world, ...`` of each microbatch window.
    The actor-side ``select_chunk`` and the leader-side ``partition_train_rows`` (through the edge's
    declared ``Partition``) both call this with the same ``dp_world``, so the order (and
    therefore each rank's rows) is identical on both paths; ``dp_world`` affects the order only under
    ``length_snake``.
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
    if length_snake and ordered:
        mini_width = n_micro * width
        for start in range(0, len(ordered), mini_width):
            # Stable sort retains the canonical ID order for ties and preserves optimizer-step membership.
            ordered[start : start + mini_width] = sorted(
                ordered[start : start + mini_width], key=row_token_count, reverse=True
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
