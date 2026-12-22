# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Changing weights, delayed reads, and failure drains through the real publication loop."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from cosmos_framework.posttrain.comm.gather_into import SendScratch
from cosmos_framework.posttrain.comm.transfer.flat import (
    carve,
    flat_nbytes,
    flat_nbytes_for_manifest,
    flat_plan,
    flat_plan_for_manifest,
    pack,
)
from cosmos_framework.posttrain.comm.transfer.mover import STAGED, MoveHandle
from cosmos_framework.posttrain.comm.weight_transfer import (
    WeightMapper,
    WeightSync,
    WeightTargetSet,
    bucket_full_tensors,
    push_stream_to_peer,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


class _ReusableMover:
    """Real packing into a single CPU buffer; delayed reads expose early overwrite."""

    lifetime: str = STAGED
    tensors_only: bool = True
    buffer: torch.Tensor | None
    busy: bool
    stages: int

    def __init__(self) -> None:
        self.buffer = None
        self.busy = False
        self.stages = 0

    def reserve(self, buckets: list) -> None:
        assert not self.busy
        self.buffer = torch.empty(max(map(flat_nbytes_for_manifest, buckets)), dtype=torch.uint8)  # [bucket_bytes]

    def release_staged(self) -> None:
        assert not self.busy
        self.buffer = None

    def close(self) -> None:
        self.release_staged()

    def stage(self, state: dict[str, torch.Tensor]) -> MoveHandle:  # values: [*wire_shape]
        assert not self.busy, "producer overwrote an unconsumed bucket"
        plan = flat_plan(state)
        if self.buffer is None:
            self.buffer = torch.empty(flat_nbytes(plan), dtype=torch.uint8)  # [bucket_bytes]
        pack(state, plan, self.buffer)
        self.busy = True
        self.stages += 1
        return MoveHandle(kind="copy", payload=plan)

    def fetch(self, handle: MoveHandle) -> dict[str, torch.Tensor]:  # returns values: [*wire_shape]
        assert self.buffer is not None and self.busy
        return carve(self.buffer, handle.payload)  # values: [*wire_shape]

    def consumer_done(self) -> None:
        self.busy = False


class _LookaheadMapper(WeightMapper):
    gathered: list[str]
    next_gather: Event

    def __init__(self) -> None:
        self.gathered = []
        self.next_gather = Event()

    def export_bucket(self, model: Any, bucket: list) -> dict[str, torch.Tensor]:  # values: [*wire_shape]
        self.gathered.append(bucket[0][0])
        if len(self.gathered) == 2:
            self.next_gather.set()
        return super().export_bucket(model, bucket)


class _Receiver:
    model: torch.nn.Module
    backend: WeightSync
    gate: Event | None
    fail_load: bool
    fail_bucket: int = 0
    applied: list[int]
    ready: list[int]

    def __init__(self, model: torch.nn.Module, mover: _ReusableMover, gate: Event | None, fail_load: bool) -> None:
        self.model, self.gate, self.fail_load = model, gate, fail_load
        self.backend = WeightSync(mover)
        self.applied, self.ready = [], []

    def set_bucket_plan(self, plan: list, *, version: int | None = None) -> None:
        self.backend.set_bucket_plan(plan)

    def set_weight_destination_names(self, names: tuple[str, ...]) -> None:
        assert set(names) == set(self.model.state_dict())

    def check_plan_coverage(self) -> None:
        assert {name for bucket in self.backend.plan() for name, _, _ in bucket} == set(self.model.state_dict())

    def apply_bucket(self, payload: Any, index: int) -> None:
        if index == 0 and self.gate is not None:
            assert self.gate.wait(5), "receiver did not overlap the next gather"
        try:
            if self.fail_load and index == self.fail_bucket:
                raise ValueError("injected receiver failure")
            self.backend.apply_bucket(self.model, index, payload)
            self.applied.append(index)
        finally:
            self.backend.mover.consumer_done()

    def mark_weight_version_ready(self, version: int) -> None:
        assert self.applied == list(range(self.backend.bucket_count()))
        self.ready.append(version)


class _AsyncPeer:
    receiver: _Receiver
    executor: ThreadPoolExecutor
    futures: list[Future]

    def __init__(self, receiver: _Receiver, executor: ThreadPoolExecutor) -> None:
        self.receiver, self.executor = receiver, executor
        self.futures = []

    def call_async(self, method: str, *args: Any) -> Future:
        future = self.executor.submit(getattr(self.receiver, method), *args)
        self.futures.append(future)
        return future

    def __getattr__(self, name: str) -> Any:
        return getattr(self.receiver, name)


@pytest.mark.parametrize("overlap", [False, True])
def test_repeated_updates_preserve_every_weight_and_reusable_buffer(overlap: bool) -> None:
    source = torch.nn.Sequential(*(torch.nn.Linear(8, 8, bias=False) for _ in range(4)))
    target = torch.nn.Sequential(*(torch.nn.Linear(8, 8, bias=False) for _ in range(4)))
    mover = _ReusableMover()
    mapper = _LookaheadMapper()
    backend = WeightSync(mover, mapper=mapper, bucket_bytes=256, overlap=overlap)
    receiver = _Receiver(target, mover, mapper.next_gather if overlap else None, False)
    with ThreadPoolExecutor(max_workers=1) as executor:
        peer = _AsyncPeer(receiver, executor)
        for version in range(3):
            mapper.gathered.clear()
            mapper.next_gather.clear()
            receiver.applied.clear()
            with torch.no_grad():
                for index, parameter in enumerate(source.parameters()):
                    parameter.fill_((version + 1) * (index + 1) / 10)  # [H,H]
            producer = SimpleNamespace(model=source, publication_version=lambda: version)
            push_stream_to_peer(producer, peer, backend)
            for name, expected in source.state_dict().items():
                torch.testing.assert_close(target.state_dict()[name], expected, rtol=0, atol=0)
            assert receiver.ready == list(range(version + 1))
            assert all(future.done() for future in peer.futures)
            assert not mover.busy
            assert backend.last_push_timing is not None
            assert backend.last_push_timing.overlap is overlap
            assert len(backend.last_push_timing.delivery_wait_s) == (4 if overlap else 0)


def test_submission_failure_never_marks_ready() -> None:
    source = torch.nn.Sequential(*(torch.nn.Linear(8, 8, bias=False) for _ in range(3)))
    target = torch.nn.Sequential(*(torch.nn.Linear(8, 8, bias=False) for _ in range(3)))
    mapper, mover = _LookaheadMapper(), _ReusableMover()
    backend = WeightSync(mover, mapper=mapper, bucket_bytes=256, overlap=True)
    receiver = _Receiver(target, mover, mapper.next_gather, False)

    class RejectingPeer(_AsyncPeer):
        def call_async(self, method: str, *args: Any) -> Future:
            raise ValueError("injected submit failure")

    with ThreadPoolExecutor(max_workers=1) as executor:
        peer = RejectingPeer(receiver, executor)
        with pytest.raises(ValueError, match="injected"):
            push_stream_to_peer(SimpleNamespace(model=source, publication_version=lambda: 7), peer, backend)
        assert all(future.done() for future in peer.futures)
        assert receiver.ready == []
        assert mover.stages == 1
        assert len(mapper.gathered) == 1


def test_idle_producer_still_materializes_every_bucket() -> None:
    source = torch.nn.Sequential(*(torch.nn.Linear(8, 8, bias=False) for _ in range(3)))
    mapper, mover = _LookaheadMapper(), _ReusableMover()
    backend = WeightSync(mover, mapper=mapper, bucket_bytes=256, overlap=True)
    push_stream_to_peer(SimpleNamespace(model=source, publication_version=lambda: 3), WeightTargetSet(()), backend)
    assert mapper.gathered == list(source.state_dict())
    assert mover.stages == 0
    timing = backend.last_push_timing
    assert timing is not None and len(timing.deliver_s) == len(timing.delivery_wait_s) == len(mapper.gathered)


def _distributed_failure_worker(rank: int, rendezvous: str, failure: str) -> None:
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Shard, distribute_tensor

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=20))
    try:
        mesh = init_device_mesh("cpu", (2,))
        source = torch.nn.Sequential(*(torch.nn.Linear(8, 8, bias=False) for _ in range(3)))
        for layer in source:
            layer.weight = torch.nn.Parameter(distribute_tensor(layer.weight, mesh, [Shard(0)]))  # global: [H,H]
        target = torch.nn.Sequential(*(torch.nn.Linear(8, 8, bias=False) for _ in range(3)))

        class FailingMapper(_LookaheadMapper):
            def export_bucket(self, model: Any, bucket: list) -> dict:  # values: [*wire_shape]
                state = super().export_bucket(model, bucket)  # values: [*wire_shape]
                # Fail after the actual all-gather, so all ranks can reach the error reduction.
                if rank == 0 and failure == "gather" and len(self.gathered) == 2:
                    raise ValueError("injected post-gather failure")
                return state

        mapper, mover = FailingMapper(), _ReusableMover()
        backend = WeightSync(mover, mapper=mapper, bucket_bytes=256, overlap=True)
        receiver = _Receiver(target, mover, mapper.next_gather, rank == 0 and failure.endswith("receiver"))
        receiver.fail_bucket = 2 if failure == "final_receiver" else 0
        with ThreadPoolExecutor(max_workers=1) as executor:
            peer = _AsyncPeer(receiver, executor)
            with pytest.raises(RuntimeError, match="failed on one or more ranks"):
                push_stream_to_peer(SimpleNamespace(model=source, publication_version=lambda: 9), peer, backend)
            assert receiver.ready == []
            expected_stages = 3 if failure == "final_receiver" else 1 + int(rank == 1 and failure == "receiver")
            assert mover.stages == expected_stages
            assert len(mapper.gathered) == (3 if failure == "final_receiver" else 2)
            assert all(future.done() for future in peer.futures)
            assert not mover.busy
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("failure", ["gather", "receiver", "final_receiver"])
def test_one_rank_failure_converges_and_drains_every_rank(tmp_path: Path, failure: str) -> None:
    torch.multiprocessing.spawn(
        _distributed_failure_worker,
        args=((tmp_path / "rendezvous").as_uri(), failure),
        nprocs=2,
        join=True,
    )


def test_mover_session_keeps_generic_coverage_readiness_and_timing() -> None:
    from collections.abc import Iterator
    from contextlib import contextmanager

    source = torch.nn.Linear(4, 4, bias=False)
    target = torch.nn.Linear(4, 4, bias=False)
    events: list[str] = []

    class TransactionalMover(_ReusableMover):
        @contextmanager
        def publication_session(self, peers: tuple[Any, ...]) -> Iterator[None]:
            assert peers == (receiver,)
            assert receiver.backend.has_plan()
            assert receiver.ready == []
            events.append("start")
            yield
            assert receiver.applied == [0]
            assert receiver.ready == []
            events.append("finish")

    mover = TransactionalMover()
    receiver = _Receiver(target, mover, None, False)
    backend = WeightSync(mover)
    producer = SimpleNamespace(model=source, publication_version=lambda: 7)
    push_stream_to_peer(producer, receiver, backend)
    assert events == ["start", "finish"]
    assert receiver.ready == [7]
    assert backend.last_push_timing is not None
    assert len(backend.last_push_timing.materialize_s) == 1
    torch.testing.assert_close(target.weight, source.weight, rtol=0, atol=0)


class _RingMover:
    """Slot ring on the CPU; a published slot stays busy until its receiver is done reading it."""

    lifetime: str = STAGED
    tensors_only: bool = True
    gathers_into_slots: bool = True

    def __init__(self, depth_goal: int = 1) -> None:
        self.ring: torch.Tensor | None = None
        self.stride = 0
        self.plans: dict[int, list] = {}
        self.unacked: set[int] = set()
        self.fetched: int | None = None
        self.published = 0
        self.max_unacked = 0
        self.depth_reached = Event()
        self.depth_goal = depth_goal

    def reserve(self, buckets: list) -> None:
        self.stride = max(map(flat_nbytes_for_manifest, buckets))

    def release_staged(self) -> None:
        pass

    def close(self) -> None:
        pass

    def stage_target(self, entries: list, slot: int, slots: int, device: Any) -> dict[str, torch.Tensor]:
        assert slot not in self.unacked, "producer overwrote an unconsumed slot"
        if self.ring is None:
            self.ring = torch.empty(slots * self.stride, dtype=torch.uint8)  # [slots*bucket_bytes]
        self.plans[slot] = flat_plan_for_manifest(entries)
        return carve(self.ring[slot * self.stride : (slot + 1) * self.stride], self.plans[slot])

    def publish_slot(self, slot: int) -> MoveHandle:
        self.unacked.add(slot)
        self.published += 1
        self.max_unacked = max(self.max_unacked, len(self.unacked))
        if self.published >= self.depth_goal:
            self.depth_reached.set()
        return MoveHandle(kind="copy", payload=(slot, self.plans.pop(slot)))

    def fetch(self, handle: MoveHandle) -> dict[str, torch.Tensor]:
        slot, plan = handle.payload
        self.fetched = slot
        return carve(self.ring[slot * self.stride : (slot + 1) * self.stride], plan)

    def consumer_done(self) -> None:
        self.unacked.discard(self.fetched)


def test_slotted_publication_queues_ring_depth_ahead_and_reuses_slots() -> None:
    layers = 5
    source = torch.nn.Sequential(*(torch.nn.Linear(8, 8, bias=False) for _ in range(layers)))
    target = torch.nn.Sequential(*(torch.nn.Linear(8, 8, bias=False) for _ in range(layers)))
    backend = WeightSync(mover := _RingMover(depth_goal=WeightSync.slots), bucket_bytes=256, overlap=True)
    receiver = _Receiver(target, mover, mover.depth_reached, False)
    with ThreadPoolExecutor(max_workers=1) as executor:
        peer = _AsyncPeer(receiver, executor)
        for version in range(2):
            mover.depth_reached.clear()
            receiver.applied.clear()
            with torch.no_grad():
                for index, parameter in enumerate(source.parameters()):
                    parameter.fill_((version + 1) * (index + 1) / 10)  # [H,H]
            producer = SimpleNamespace(model=source, publication_version=lambda: version)
            push_stream_to_peer(producer, peer, backend)
            for name, expected in source.state_dict().items():
                torch.testing.assert_close(target.state_dict()[name], expected, rtol=0, atol=0)
    assert mover.published == 2 * layers
    assert mover.max_unacked == WeightSync.slots
    assert not mover.unacked
    assert backend.last_push_timing.slots == WeightSync.slots


def test_slotted_receiver_failure_drains_every_queued_delivery() -> None:
    source = torch.nn.Sequential(*(torch.nn.Linear(8, 8, bias=False) for _ in range(5)))
    target = torch.nn.Sequential(*(torch.nn.Linear(8, 8, bias=False) for _ in range(5)))
    mover = _RingMover(depth_goal=WeightSync.slots)
    backend = WeightSync(mover, bucket_bytes=256, overlap=True)
    receiver = _Receiver(target, mover, mover.depth_reached, True)
    receiver.fail_bucket = 1
    with ThreadPoolExecutor(max_workers=1) as executor:
        peer = _AsyncPeer(receiver, executor)
        with pytest.raises(ValueError, match="injected"):
            push_stream_to_peer(SimpleNamespace(model=source, publication_version=lambda: 5), peer, backend)
        assert all(future.done() for future in peer.futures)
        assert receiver.ready == []


def test_sharded_ring_preserves_delayed_reads() -> None:
    pytest.importorskip("vllm")
    from cosmos_framework.posttrain.comm.weight_shards import WeightShardPlan, encode

    source = torch.nn.Sequential(*(torch.nn.Linear(8, 8, bias=False) for _ in range(5)))
    mover = _RingMover(depth_goal=WeightSync.slots)
    backend = WeightSync(mover, bucket_bytes=256, overlap=True, tp_shards=True)
    shard = WeightShardPlan(
        {
            name: dict(
                shape=[8, 8], dtype="torch.float32", parts=[dict(ops=encode([("narrow", (0, 4, 4), ())]), shape=[4, 8])]
            )
            for name in source.state_dict()
        }
    )
    received: dict[str, torch.Tensor] = {}  # values: [4,8]

    class Receiver(_Receiver):
        def negotiate_weight_shards(self, plan: list, full_sources: tuple[str, ...] = ()) -> WeightShardPlan:
            return shard

        def apply_bucket(self, payload: Any, index: int) -> None:
            assert payload.sharded
            if index == 0:
                assert mover.depth_reached.wait(5)
            try:
                state = mover.fetch(payload.handle)  # values: [shard_numel]
                received.update({name: tensor.view(4, 8).clone() for name, tensor in state.items()})  # values: [4,8]
                self.applied.append(index)
            finally:
                mover.consumer_done()

    receiver = Receiver(source, mover, None, False)
    with ThreadPoolExecutor(max_workers=1) as executor:
        peer = _AsyncPeer(receiver, executor)
        for version in range(2):
            mover.depth_reached.clear()
            receiver.applied.clear()
            with torch.no_grad():
                for parameter in source.parameters():
                    parameter.add_(1)  # [8,8]
            producer = SimpleNamespace(model=source, publication_version=lambda: version)
            push_stream_to_peer(producer, peer, backend)
            for name, full in source.state_dict().items():
                torch.testing.assert_close(received[name], full[4:], rtol=0, atol=0)
            assert backend._gather_buffer is None and backend._gather_views is None
        assert all(future.done() for future in peer.futures)
    assert not mover.unacked
    assert mover.max_unacked == WeightSync.slots


def test_slotted_idle_producer_gathers_every_bucket_and_records_every_delivery() -> None:
    source = torch.nn.Sequential(*(torch.nn.Linear(8, 8, bias=False) for _ in range(3)))
    mover = _RingMover()
    backend = WeightSync(mover, bucket_bytes=256, overlap=True)
    push_stream_to_peer(SimpleNamespace(model=source, publication_version=lambda: 3), WeightTargetSet(()), backend)
    assert mover.published == 0
    timing = backend.last_push_timing
    assert timing is not None and timing.slots == 2
    assert len(timing.materialize_s) == len(timing.deliver_s) == len(timing.delivery_wait_s) == 3


def _slotted_failure_worker(rank: int, rendezvous: str, failure: str) -> None:
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Shard, distribute_tensor

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=20))
    try:
        mesh = init_device_mesh("cpu", (2,))
        source = torch.nn.Sequential(*(torch.nn.Linear(8, 8, bias=False) for _ in range(3)))
        for layer in source:
            layer.weight = torch.nn.Parameter(distribute_tensor(layer.weight, mesh, [Shard(0)]))  # global: [H,H]
        target = torch.nn.Sequential(*(torch.nn.Linear(8, 8, bias=False) for _ in range(3)))
        mover = _RingMover(depth_goal=WeightSync.slots)
        backend = WeightSync(mover, bucket_bytes=256, overlap=True)
        method = "stage_bucket_target" if failure == "setup" else "publish_bucket_slot"
        original, calls = getattr(backend, method), []

        def failing(*args: Any, **kwargs: Any) -> Any:
            calls.append(args)
            if rank == 0 and len(calls) == 3:  # the third bucket, with two deliveries already queued
                raise ValueError(f"injected {failure} failure")
            return original(*args, **kwargs)

        setattr(backend, method, failing)
        receiver = _Receiver(target, mover, mover.depth_reached, False)
        with ThreadPoolExecutor(max_workers=1) as executor:
            peer = _AsyncPeer(receiver, executor)
            with pytest.raises((RuntimeError, ValueError), match=f"failed on one or more ranks|injected {failure}"):
                push_stream_to_peer(SimpleNamespace(model=source, publication_version=lambda: 9), peer, backend)
            assert all(future.done() for future in peer.futures)
            assert receiver.ready == []
            assert not mover.unacked
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("failure", ["setup", "submit"])
def test_slotted_one_rank_failure_converges_and_drains_every_rank(tmp_path: Path, failure: str) -> None:
    torch.multiprocessing.spawn(
        _slotted_failure_worker,
        args=((tmp_path / "rendezvous").as_uri(), failure),
        nprocs=2,
        join=True,
    )


def _direct_gather_worker(rank: int, rendezvous: str) -> None:
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor, Shard, distribute_tensor

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=20))
    try:
        mesh = init_device_mesh("cpu", (2,))
        torch.manual_seed(0)
        model = torch.nn.Module()
        model.even = torch.nn.Parameter(distribute_tensor(torch.randn(8, 6), mesh, [Shard(0)]))  # global: [8,6]
        model.uneven = torch.nn.Parameter(distribute_tensor(torch.randn(5, 3), mesh, [Shard(0)]))  # global: [5,3]
        model.plain = torch.nn.Parameter(torch.randn(4))  # [4]
        mover = _RingMover()
        backend = WeightSync(mover, bucket_bytes=1 << 20, transfer_dtype="bfloat16", overlap=True)
        plan = backend.ensure_plan(model)

        full_tensor_calls = 0
        original = DTensor.full_tensor

        def counting(self: DTensor, *args: Any, **kwargs: Any) -> torch.Tensor:
            nonlocal full_tensor_calls
            full_tensor_calls += 1
            return original(self, *args, **kwargs)

        for index, bucket in enumerate(plan):
            expected = bucket_full_tensors(model, bucket)  # values: [*wire_shape], bf16
            views = backend.stage_bucket_target(model, index, 0, True)  # values: [*wire_shape], bf16
            DTensor.full_tensor = counting
            try:
                backend.gather_bucket_into(model, index, views, SendScratch())
            finally:
                DTensor.full_tensor = original
            assert views.keys() == expected.keys()
            for name, value in expected.items():
                assert value.dtype == torch.bfloat16
                torch.testing.assert_close(views[name], value, rtol=0, atol=0)
        assert full_tensor_calls == 1  # only the uneven entry falls back to full_tensor()
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_direct_gather_matches_full_tensor_export_bitwise(tmp_path: Path) -> None:
    torch.multiprocessing.spawn(_direct_gather_worker, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2, join=True)


def _serial_projection_failure_worker(rank: int, world: int, rendezvous: str, output: Any) -> None:
    from unittest.mock import patch

    import torch.distributed as dist

    from cosmos_framework.posttrain.comm.weight_pipeline import push_serial_buckets
    from cosmos_framework.posttrain.comm.weight_shards import WeightShardPlan
    from cosmos_framework.posttrain.tests.helpers.distributed import init_gloo_process_group

    init_gloo_process_group(rank, world, rendezvous, timeout_seconds=10)
    try:
        source = torch.nn.Linear(8, 8, bias=False)
        backend = WeightSync(_ReusableMover(), overlap=False)
        backend.ensure_plan(source)
        backend.shard_plan = WeightShardPlan(
            {
                "weight": dict(
                    shape=[8, 8],
                    dtype="torch.float32",
                    parts=[dict(ops=[["narrow", [0, (rank % 2) * 4, 4], []]], shape=[4, 8])],
                )
            }
        )
        receiver_group = dist.new_group([0, 1])
        calls: list[int] = []

        class Receiver:
            def apply_bucket(self, payload: Any, index: int) -> None:
                calls.append(index)
                dist.barrier(group=receiver_group)

        project = backend.shard_plan.project

        def fail_projection(state: dict) -> dict:
            if rank == 0:
                raise RuntimeError("injected projection allocation failure")
            return project(state)

        with patch.object(WeightShardPlan, "project", side_effect=fail_projection):
            with pytest.raises(RuntimeError, match="failed on one or more ranks"):
                push_serial_buckets(source, backend, (Receiver(),) if rank < 2 else (), 1)
        assert calls == []
        output.put((rank, {"receiver_calls": len(calls)}))
    except BaseException as error:
        output.put((rank, {"worker_error": str(error)}))
    finally:
        dist.destroy_process_group()


def test_serial_projection_failure_converges_before_receiver_including_idle_rank(tmp_path: Path) -> None:
    from cosmos_framework.posttrain.tests.helpers.distributed import run_spawned_ranks

    run_spawned_ranks(
        _serial_projection_failure_worker,
        world_size=3,
        rendezvous_path=tmp_path / "serial-projection",
        timeout_seconds=45,
        context="serial projection failure",
    )
