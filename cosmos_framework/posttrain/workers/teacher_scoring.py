# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Data-plane split and commit barrier for independent MOPD teacher groups."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, cast

import ray
from ray.exceptions import RayError

from cosmos_framework.posttrain.algorithm.mopd.routing import TeacherRouter
from cosmos_framework.posttrain.comm.bulk import BulkRef
from cosmos_framework.posttrain.comm.codec import collect_bulk_refs
from cosmos_framework.posttrain.roles.teacher.base import TeacherContractError, TeacherRankStatus, TeacherScoreResult
from cosmos_framework.posttrain.schema import Status, Trajectory
from cosmos_framework.posttrain.workers.dispatch import concat_batches
from cosmos_framework.posttrain.workers.worker_group import CollectiveHandle, WorkerGroup, release_result_handles


@dataclass(frozen=True)
class TeacherPlan:
    """Routing facts only. The driver never receives a trajectory or a consumable ref."""

    order: dict[str, str]
    keys: frozenset[tuple[str, int]]


def plan_rows(rows: list[Trajectory], router: TeacherRouter, version: int | None) -> TeacherPlan:
    order: dict[str, str] = {}
    refs = collect_bulk_refs(rows)
    keys = frozenset((ref.store_id, ref.key) for ref in refs)
    if len(keys) != len(refs):
        raise TeacherContractError("teacher input aliases a consumable BulkRef")
    for row in rows:
        if not row.id or row.id in order or len(row.transitions) != 1:
            raise TeacherContractError(f"invalid or duplicate teacher input trajectory {row.id!r}")
        transition = row.transitions[0]
        if transition.targets is not None:
            raise TeacherContractError(f"trajectory {row.id!r} already carries a teacher signal")
        if version is not None:
            if row.status != Status.COMPLETED:
                raise TeacherContractError(f"trajectory {row.id!r} is not a completed response")
            actual = transition.policy_info.get("weight_version")
            if type(actual) is not int or actual != version:
                raise TeacherContractError(f"trajectory {row.id!r} has weight version {actual!r}, expected {version}")
        order[row.id] = router.assign(row)
    return TeacherPlan(order, keys)


@ray.remote(num_cpus=0)
def partition_teachers(
    router: TeacherRouter, teachers: tuple[str, ...], version: int | None, ranks: int, *shards: list[Trajectory]
) -> tuple[TeacherPlan | list[Trajectory], ...]:
    """One metadata object per teacher, plus the original ordered row-to-owner mapping."""
    if any(shard for i, shard in enumerate(shards) if i % ranks):
        raise TeacherContractError("a non-leader rollout lane returned teacher rows")
    rows = concat_batches(list(shards[::ranks]))
    plan = plan_rows(rows, router, version)
    parts: dict[str, list[Trajectory]] = {name: [] for name in teachers}
    for row in rows:
        parts[plan.order[row.id]].append(row)
    return plan, *parts.values()


def checked_results(
    order: dict[str, str], widths: dict[str, int], results: Sequence[TeacherScoreResult]
) -> tuple[dict[str, tuple[int, int]], list[Trajectory]]:
    """All score refs are dependencies, including the tensor-free TP followers."""
    lanes = iter(results)
    by_id: dict[str, Trajectory] = {}
    counts: dict[str, tuple[int, int]] = {}
    for teacher, width in widths.items():
        rows = next(lanes)
        if not isinstance(rows, list):
            raise TeacherContractError(f"teacher {teacher!r} leader did not return trajectories")
        for row in rows:
            if order.get(row.id) != teacher or row.id in by_id:
                raise TeacherContractError(f"teacher {teacher!r} returned unexpected or duplicate row {row.id!r}")
            by_id[row.id] = row
        signed = sum(row.transitions[0].targets is not None for row in rows)
        counts[teacher] = len(rows), signed
        for rank in range(1, width):
            status = next(lanes)
            if not isinstance(status, TeacherRankStatus) or (
                status.rank,
                status.world_size,
                status.scored_sequences,
            ) != (rank, width, signed):
                raise TeacherContractError(f"teacher {teacher!r} has an invalid TP status on lane {rank}")
    if len(by_id) != len(order):
        raise TeacherContractError(f"missing teacher results for {sorted(order.keys() - by_id.keys())}")
    return counts, [by_id[key] for key in order]


@ray.remote(num_cpus=0, num_returns=2)
def _join(
    plan: TeacherPlan, widths: dict[str, int], *results: TeacherScoreResult
) -> tuple[dict[str, tuple[int, int]], list[Trajectory]]:
    return checked_results(plan.order, widths, results)


def discard_refs(owners: dict[str, Any], refs: set[BulkRef]) -> None:
    pending: dict[str, list[BulkRef]] = defaultdict(list)
    for ref in refs:
        pending[ref.store_id].append(ref)
    ray.get([owners[owner].discard_bulk.remote(group) for owner, group in pending.items()])


@ray.remote(num_cpus=0)
def abort_scoring(owners: dict[str, Any], refs: list[ray.ObjectRef]) -> None:
    """Drain *all* submitted lanes before retiring this round's unconsumed inputs and outputs.

    Nested refs prevent one failed dependency from cancelling the cleanup task. The caller
    propagates the original error. NIXL pages remain owned by the normal step barrier.
    """
    pending: set[BulkRef] = set()
    for ref in refs:
        try:
            result = ray.get(ref)
        except RayError:
            continue  # This lane published no result.
        pending.update(collect_bulk_refs(result))
    discard_refs(owners, pending)


@contextmanager
def routed_teacher_scores(
    source: CollectiveHandle, teachers: Sequence[tuple[str, WorkerGroup]], router: TeacherRouter
) -> Iterator[tuple[CollectiveHandle, dict[str, tuple[int, int]]]]:
    """Yield a provisional batch. Ownership transfers only after the caller checks every report."""
    if source.shape[1] != 1:
        raise ValueError(f"expected single-lane reward or episode shards, got {source.shape}")
    widths = {name: group.ranks for name, group in teachers}
    inputs = [source.ref_at(r, 0) for r in range(source.shape[0])]
    outputs: list[CollectiveHandle] = []
    score_refs: list[ray.ObjectRef] = []
    parts: list[ray.ObjectRef] = []
    joined: list[ray.ObjectRef] = []
    batch = None
    try:
        parts = cast(
            list[ray.ObjectRef],
            partition_teachers.options(num_returns=len(teachers) + 1).remote(router, tuple(widths), None, 1, *inputs),
        )
        for index, (_, group) in enumerate(teachers, start=1):
            # Ordinary Sharded dispatch gives this part exactly the group's TP reader count.
            shard = CollectiveHandle({(0, 0): parts[index]}, (1, 1), getter=ray.get)
            try:
                result = group.score(shard)
            finally:
                shard.release()
            if not isinstance(result, CollectiveHandle):
                raise TypeError(f"teacher {group.name!r} did not return a mesh result")
            outputs.append(result)
            score_refs.extend(result.ref_at(0, k) for k in range(group.ranks))
        # Ray's static ObjectRef return type does not describe multi-return tasks.
        joined = cast(list[ray.ObjectRef], _join.remote(parts[0], widths, *score_refs))
        batch = CollectiveHandle({(0, 0): joined[1]}, (1, 1), getter=ray.get)
        yield batch, ray.get(joined[0])
    except BaseException as error:
        release_result_handles(batch)
        owners = {sid: host for _, group in teachers for sid, host in group.connection_registry().items()}
        try:
            # A failed multi-return task publishes an error on *each* ref, not just its receipt.
            ray.get(abort_scoring.remote(owners, [*inputs, *parts, *score_refs, *joined]))
        except RayError as cleanup_error:
            raise error from cleanup_error
        raise
    finally:
        release_result_handles(*outputs)
        # A retained exception must not keep the split and provisional Ray results alive.
        joined.clear()
        score_refs.clear()
        parts.clear()
        inputs.clear()
