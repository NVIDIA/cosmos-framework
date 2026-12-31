# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Pure driver-side sample references and per-cell splitting for ``data_plane='driver_planned'``.

End-to-end sample flow across ``ray.py -> plan.py -> grid.py -> ray.py``:
  1. **Publish & gather ``SampleRef``s:** each producer actor ``ray.put``s every sample individually
     into Plasma and returns ``list[SampleRef]``. ``gather_shards`` / ``gather_samples`` resolve those
     lightweight descriptors on the driver (surfacing follower errors) while payloads stay in Plasma.
  2. **Split on the driver:** ``plan_shards`` assigns experience shards across consumer replicas;
     ``plan_train_batches`` splits all ``SampleRef``s across ``(n_mini, n_micro, dp_world)`` via
     ``partition_train_rows`` into ``PerCell({(0, k): [ObjectRef, ...]})`` plans.
  3. **Send & materialize on the consumer:** ``GridBackend._align_one`` unwraps ``PerCell`` into
     ``RefList`` per cell ``(r, k)``, and ``_HostImpl._invoke_impl`` batch-fetches ``ray.get(refs)``.

Ray-free and torch-free at import: planning operates purely on ``SampleRef`` metadata.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SampleRef:
    """One published sample: its Ray ObjectRef (or eager value in CPU tests) plus index metadata."""

    ref: Any
    id: str
    group_id: str | None = None
    session: str | None = None
    tokens: int | None = None


@dataclass(frozen=True)
class PerCell:
    """One call's final per-cell assignment (``(replica, rank) -> list of ObjectRefs``)."""

    cells: dict[tuple[int, int], list[Any]]


@dataclass(frozen=True)
class RefList:
    """Grid-to-actor ingress tag marking a sequence of sample ObjectRefs to batch-fetch."""

    refs: tuple[Any, ...]


def _consumer_shape(consumer: Any) -> tuple[int, int]:
    if isinstance(consumer, tuple) and len(consumer) == 2:
        return int(consumer[0]), int(consumer[1])
    backend = getattr(consumer, "_backend", None)
    wg_shapes = getattr(backend, "wg_shapes", None)
    if isinstance(wg_shapes, dict) and getattr(consumer, "name", None) in wg_shapes:
        return tuple(wg_shapes[consumer.name])
    if backend is not None and hasattr(backend, "shape"):
        return tuple(backend.shape)
    return int(consumer.replicas), int(consumer.ranks)


def gather_shards(handle: Any) -> list[list[SampleRef]]:
    """Resolve all cells of ``handle`` (surfacing follower errors) and return per-replica sample lists."""
    replicas, ranks = handle.shape
    refs = [handle.ref_at(r, k) for r in range(replicas) for k in range(ranks)]
    try:
        import ray

        vals = list(ray.get(refs)) if refs and all(isinstance(ref, ray.ObjectRef) for ref in refs) else None
    except ImportError:
        vals = None
    if vals is None:
        vals = [handle._get(ref) for ref in refs]
    shards: list[list[SampleRef]] = []
    for r in range(replicas):
        leader = vals[r * ranks]
        if not isinstance(leader, (list, tuple)) or any(not isinstance(item, SampleRef) for item in leader):
            raise TypeError(f"expected list[SampleRef] from replica {r} leader, got {type(leader).__name__}")
        shards.append(list(leader))
    return shards


def gather_samples(handle: Any) -> list[SampleRef]:
    """Flatten all per-replica ``SampleRef`` lists of ``handle`` into one ordered list."""
    return [sample for shard in gather_shards(handle) for sample in shard]


def _member_sort_key(sample: SampleRef) -> tuple[int, int | str]:
    prefix = f"{sample.group_id}_k" if sample.group_id is not None else ""
    if prefix and sample.id.startswith(prefix):
        suffix = sample.id[len(prefix) :]
        if suffix.isdigit():
            return (0, int(suffix))
    return (1, sample.id)


def _has_cross_shard_groups(shards: Sequence[Sequence[SampleRef]]) -> bool:
    owner_by_group: dict[str, int] = {}
    for shard_idx, shard in enumerate(shards):
        for sample in shard:
            if sample.group_id is None:
                continue
            prev = owner_by_group.setdefault(sample.group_id, shard_idx)
            if prev != shard_idx:
                return True
    return False


def plan_shards(
    shards: Sequence[Sequence[SampleRef]],
    consumer: Any,
    *,
    group: int = 1,
) -> PerCell:
    """Assign ``shards`` across an experience consumer's replicas (mirroring across each replica's TP lanes).

    When ``group_id``s span multiple shards (e.g. chunk-spread rollout outputs) or ``group > 1`` is
    specified, regroups complete ``group_id`` units, validates exact sibling IDs
    ``[f"{gid}_k0", ..., f"{gid}_k{group-1}"]`` when ``group > 1``, and deals whole groups across
    consumer replicas.
    """
    replicas, ranks = _consumer_shape(consumer)
    if replicas < 1 or ranks < 1:
        raise ValueError(f"consumer shape must be positive, got {(replicas, ranks)}")

    if group <= 1 and not _has_cross_shard_groups(shards):
        if len(shards) == replicas:
            parts: Sequence[Sequence[SampleRef]] = shards
        else:
            flat = [sample for shard in shards for sample in shard]
            parts = [flat[r * len(flat) // replicas : (r + 1) * len(flat) // replicas] for r in range(replicas)]
        return PerCell(cells={(r, k): [s.ref for s in parts[r]] for r in range(replicas) for k in range(ranks)})

    groups: dict[str, list[SampleRef]] = {}
    seen_ids: set[str] = set()
    for shard in shards:
        for sample in shard:
            if sample.id in seen_ids:
                raise ValueError(f"duplicate sample id {sample.id!r} in rollout output")
            seen_ids.add(sample.id)
            gid = sample.group_id if sample.group_id is not None else sample.id
            groups.setdefault(gid, []).append(sample)

    ordered_groups: list[list[SampleRef]] = []
    for gid, members in groups.items():
        ordered = sorted(members, key=_member_sort_key) if len(members) > 1 else list(members)
        if group > 1:
            expected_ids = [f"{gid}_k{i}" for i in range(group)]
            actual_ids = [s.id for s in ordered]
            if actual_ids != expected_ids:
                raise ValueError(f"expected sibling IDs {expected_ids} for group {gid!r}, got {actual_ids}")
        ordered_groups.append(ordered)

    num_groups = len(ordered_groups)
    per_replica = [
        [s.ref for grp in ordered_groups[r * num_groups // replicas : (r + 1) * num_groups // replicas] for s in grp]
        for r in range(replicas)
    ]
    return PerCell(cells={(r, k): list(per_replica[r]) for r in range(replicas) for k in range(ranks)})


def route_samples(
    handle: Any,
    consumer: Any,
    *,
    group: int = 1,
) -> PerCell:
    """Gather ``SampleRef`` shards from ``handle`` and assign them onto ``consumer``'s cells."""
    return plan_shards(gather_shards(handle), consumer, group=group)


def plan_rollout_chunks(
    prompts: Any,
    consumer: Any,
    *,
    group: int,
    chunk_size: int | None = 0,
    version: int | None = None,
) -> tuple[PerCell, list[list[Any]] | None]:
    """Plan prompt ``PerCell`` and per-engine ``SampleChunk`` lists for ``rollout.generate(..., chunks=...)``.

    Returns ``(per_cell, None)`` when grouped generation applies (single engine, ``group == 1``,
    ``chunk_size == 0``, or ``chunk_size >= group``), else ``(per_cell, engine_chunks)``.
    """
    shards = gather_shards(prompts) if hasattr(prompts, "shape") and hasattr(prompts, "ref_at") else list(prompts)
    engines, tp = _consumer_shape(consumer)
    if engines < 1 or tp < 1:
        raise ValueError(f"consumer shape must be positive, got {(engines, tp)}")
    if engines == 1 or group == 1 or chunk_size == 0 or (chunk_size is not None and chunk_size >= group):
        return plan_shards(shards, consumer), None
    if version is None:
        raise ValueError("spread rollout placement requires the policy weight version")
    if len(shards) != engines:
        raise ValueError(f"spread rollout placement needs one prompt shard per engine: {len(shards)} != {engines}")
    from cosmos_framework.posttrain.roles.rollout.chunks import plan_spread

    spread = plan_spread(
        [[sample.id for sample in shard] for shard in shards],
        group=group,
        engines=engines,
        chunk_size=chunk_size,
        version=version,
    )
    engine_chunks = [[chunk for _, _, chunk in assigned] for assigned in spread.assignments]
    per_cell = PerCell(
        cells={
            (r, k): [shards[src][pos].ref for src, pos, _ in spread.assignments[r]]
            for r in range(engines)
            for k in range(tp)
        }
    )
    return per_cell, engine_chunks


def _trainer_dp_map(consumer: Any) -> tuple[int, int, dict[int, int]]:
    replicas, ranks = _consumer_shape(consumer)
    if replicas != 1 or ranks < 1:
        raise ValueError(f"trainer consumer shape must be (1, K>=1), got {(replicas, ranks)}")
    dp_coords = getattr(getattr(consumer, "_backend", None), "dp_coords", None)
    if dp_coords:
        dp_world = next(iter(dp_coords.values()))[1]
        return ranks, dp_world, {k: dp_coords[(0, k)][0] for k in range(ranks)}
    cp = int(getattr(consumer, "context_parallel", 1))
    if cp < 1 or ranks % cp:
        raise ValueError(f"context_parallel={cp} must divide trainer ranks={ranks}")
    dp_world = ranks // cp
    return ranks, dp_world, {k: k // cp for k in range(ranks)}


def plan_train_batches(
    samples: Sequence[SampleRef],
    consumer: Any,
    *,
    n_mini: int,
    n_micro: int,
    train_order: str = "canonical",
    train_token_budget: int | None = None,
    expected_rows: int | None = None,
) -> list[PerCell]:
    """Split ``samples`` into ``n_mini * n_micro`` per-cell training batches using ``partition_train_rows``."""
    from cosmos_framework.posttrain.workers.dispatch import partition_train_rows

    ranks, dp_world, dp_rank_of = _trainer_dp_map(consumer)
    slots = partition_train_rows(
        list(samples),
        dp_world=dp_world,
        n_mini=n_mini,
        n_micro=n_micro,
        train_order=train_order,  # type: ignore[arg-type]
        train_token_budget=train_token_budget,
        expected_rows=expected_rows,
    )
    steps = len(slots) // dp_world
    return [
        PerCell(cells={(0, k): [s.ref for s in slots[step * dp_world + dp_rank_of[k]]] for k in range(ranks)})
        for step in range(steps)
    ]


def plan_token_train_batches(
    samples: Sequence[SampleRef],
    consumer: Any,
    *,
    n_mini: int,
    train_token_budget: int,
    token_pack_strategy: str = "long_short",
) -> list[list[PerCell]]:
    """Split ``samples`` into ``[mini][micro]`` token-budget packs using ``token_batch_plan``."""
    from cosmos_framework.posttrain.workers.token_batching import token_batch_plan

    ranks, dp_world, dp_rank_of = _trainer_dp_map(consumer)
    plan = token_batch_plan(list(samples), n_mini, dp_world, train_token_budget, strategy=token_pack_strategy)
    return [
        [PerCell(cells={(0, k): [s.ref for s in packs[dp_rank_of[k]]] for k in range(ranks)}) for packs in steps]
        for steps in plan
    ]
