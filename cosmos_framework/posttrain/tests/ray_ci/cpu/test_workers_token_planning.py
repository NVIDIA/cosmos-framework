# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Token-plan delivery across producer ownership, layout fallback, and async rollout."""

import threading
from collections.abc import Iterator
from typing import Any

import pytest
import ray

from cosmos_framework.posttrain.comm.transfer.movers import LocalStoreMover
from cosmos_framework.posttrain.schema import ObsBundle, Trajectory, Transition
from cosmos_framework.posttrain.workers.grid import GridBackend
from cosmos_framework.posttrain.workers.ray import _HostImpl, _resolve_dispatched
from cosmos_framework.posttrain.workers.worker_group import CollectiveHandle

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


class _PlanningHost(_HostImpl):
    def __init__(self) -> None:
        super().__init__(())
        self.projected_rows: int = 0
        self.entered: threading.Event = threading.Event()
        self.release: threading.Event = threading.Event()

    def describe_token_metadata(self, rows: list[Any]) -> list[Any]:
        self.projected_rows += len(rows)
        return super().describe_token_metadata(rows)

    def projection_count(self) -> int:
        return self.projected_rows

    def hold_rollout(self) -> None:
        self.entered.set()
        if not self.release.wait(30):
            raise TimeoutError("test rollout was not released")

    @ray.method(concurrency_group="bulk")
    def rollout_started(self) -> bool:
        return self.entered.wait(10)

    @ray.method(concurrency_group="bulk")
    def release_rollout(self) -> None:
        self.release.set()


@pytest.fixture(scope="module")
def ray_runtime() -> Iterator[None]:
    ray.init(address="local", num_cpus=3, include_dashboard=False)
    yield
    ray.shutdown()


@pytest.fixture
def planning_hosts(ray_runtime: None) -> Iterator[tuple[Any, Any, Any]]:
    actor = ray.remote(concurrency_groups={"bulk": 2}, max_concurrency=1)(_PlanningHost)
    hosts = tuple(actor.remote() for _ in range(3))
    try:
        yield hosts
    finally:
        for host in hosts:
            ray.kill(host)


def _rows() -> list[Trajectory]:
    return [
        Trajectory(
            id=str(i),
            group_id="g",
            transitions=[
                Transition(obs=ObsBundle(), policy_info={"completion_boundary": {"full_sequence_token_count": 2}})
            ],
        )
        for i in range(4)
    ]


@pytest.mark.parametrize("actor_owned,world,layout_matches", [(True, 1, True), (False, 2, True), (True, 2, False)])
def test_token_plan_consumes_cached_rows_or_avoids_unused_publications(
    planning_hosts: tuple[Any, Any, Any], actor_owned: bool, world: int, layout_matches: bool
) -> None:
    leader, first, second = planning_hosts
    producers = {(0, 0): first, (1, 0): second} if actor_owned else {}
    rows = _rows()
    handle = CollectiveHandle(
        {(i, 0): ray.put(rows[i::2]) for i in range(2)}, (2, 1), getter=ray.get, source_actors=producers
    )
    grid = GridBackend({(0, 0): ("leader", leader)}, shape=(1, world), train_layout_matches=layout_matches)
    try:
        counts = grid.plan_token_batches("policy", handle, 1, 32, dispatch_profile="grpo_token_packing")
        assert counts == (1,)
        consumed: list[str] = []
        for rank in range(world):
            args, _ = grid._actor_args(
                0,
                rank,
                (1, world),
                (handle,),
                dict(mini=0, micro=0, n_mini=1, n_micro=1, train_token_budget=32, packing_micro_counts=counts),
                kind="trainer",
                method="train",
                dispatch_profile="grpo_token_packing",
            )
            dispatched = args[0]
            assert (dispatched.rank_slice is not None) == layout_matches
            if layout_matches:
                # Any fallback fetch of original producer batches now fails. Cached descriptors
                # retain their independently published rows, including the single-slot case.
                dispatched.refs = [ray.put(ValueError("original batch must not be read"))]
            selected = _resolve_dispatched(dispatched, LocalStoreMover(), True, dp_rank=rank, dp_world=world)
            consumed.extend(row.id for row in selected)
        assert sorted(consumed) == sorted(row.id for row in rows)
        projected = sum(ray.get([host.projection_count.remote() for host in planning_hosts]))
        assert projected == (len(rows) if layout_matches else 0)
        assert bool(handle.partition_slices) == layout_matches
    finally:
        handle.release()


def test_cached_counts_return_while_next_rollout_holds_producer(
    planning_hosts: tuple[Any, Any, Any],
) -> None:
    leader, producer, _ = planning_hosts
    handle = CollectiveHandle({(0, 0): ray.put(_rows())}, (1, 1), source_actors={(0, 0): producer})
    grid = GridBackend({(0, 0): ("leader", leader)}, shape=(1, 1))
    try:
        counts = grid.plan_token_batches("policy", handle, 1, 32, dispatch_profile="grpo_token_packing")
        generation = producer.hold_rollout.remote()
        assert ray.get(producer.rollout_started.remote(), timeout=15)
        assert grid.plan_token_batches("policy", handle, 1, 32, dispatch_profile="grpo_token_packing") == counts
        assert not ray.wait([generation], timeout=0)[0]
    finally:
        ray.get(producer.release_rollout.remote(), timeout=15)
        handle.release()


def test_strategy_separates_same_count_cached_slices(planning_hosts: tuple[Any, Any, Any]) -> None:
    leader, _, _ = planning_hosts
    rows = _rows()
    handle = CollectiveHandle({(0, 0): ray.put(rows)}, (1, 1), getter=ray.get)
    grid = GridBackend({(0, 0): ("leader", leader)}, shape=(1, 2))
    try:
        layouts = []
        for strategy in ("long_short", "ffd", "long_short"):
            counts = grid.plan_token_batches(
                "policy", handle, 1, 32, dispatch_profile="grpo_token_packing", token_pack_strategy=strategy
            )
            assert counts == (1,)
            by_pass = []
            for method in ("compute_reference_logprobs", "train"):
                lanes = []
                for rank in range(2):
                    args, _ = grid._actor_args(
                        0,
                        rank,
                        (1, 2),
                        (handle,),
                        dict(
                            mini=0,
                            micro=0,
                            n_mini=1,
                            n_micro=1,
                            train_token_budget=32,
                            token_pack_strategy=strategy,
                            packing_micro_counts=counts,
                            ahead_pass=True,
                        ),
                        kind="trainer",
                        method=method,
                        dispatch_profile="grpo_token_packing",
                    )
                    selected = _resolve_dispatched(args[0], LocalStoreMover(), True, dp_rank=rank, dp_world=2)
                    lanes.append([row.id for row in selected])
                by_pass.append(lanes)
            assert by_pass[0] == by_pass[1]
            layouts.append(by_pass[0])
        assert layouts[0] == layouts[2] and layouts[0] != layouts[1]
        assert len(handle.train_micro_counts) == len(handle.partition_slices) == 2
    finally:
        handle.release()


def test_packed_agent_joins_distinct_scored_teacher_shards(planning_hosts: tuple[Any, Any, Any]) -> None:
    from cosmos_framework.posttrain.schema.trajectory import RecordedSegment
    from cosmos_framework.posttrain.workers.token_batching import agent_slots, token_batch_plan

    leader, _, _ = planning_hosts
    grid = GridBackend({(0, 0): ("leader", leader)}, shape=(1, 2))
    rows = _rows()
    for row in rows:
        transition = row.transitions[0]
        transition.recorded = RecordedSegment(
            directory="/unused",
            index=0,
            sha256=row.id,
            last_request_id=row.id,
            session_id=row.id,
            segment_id=row.id,
            tokens=2,
            trained_tokens=1,
            weight_version=0,
        )
        transition.policy_info = {"weight_version": 0}
    # Teacher ranks return disjoint shards whose concatenation differs from the source order.
    handle = CollectiveHandle({(0, 0): ray.put(rows[1::2]), (0, 1): ray.put(rows[::2])}, (1, 2), getter=ray.get)
    try:
        for strategy in ("long_short", "ffd"):
            (steps,) = token_batch_plan(rows, 1, 2, 8, strategy=strategy)
            slots = agent_slots(steps, signed=True)
            for rank in range(2):
                args, _ = grid._actor_args(
                    0,
                    rank,
                    (1, 2),
                    (handle,),
                    dict(
                        mini=0,
                        micro=0,
                        n_mini=1,
                        n_micro=1,
                        train_token_budget=8,
                        token_pack_strategy=strategy,
                        packing_micro_counts=(1,),
                        recorded_slots=slots,
                    ),
                    kind="trainer",
                    method="train",
                    dispatch_profile="agent_mopd_token_packing",
                )
                assert args[0].rank_slice is not None
                selected = _resolve_dispatched(args[0], LocalStoreMover(), True, dp_rank=rank, dp_world=2)
                assert [r.id for r in selected] == [r.id for r in steps[0][rank]]
    finally:
        handle.release()
