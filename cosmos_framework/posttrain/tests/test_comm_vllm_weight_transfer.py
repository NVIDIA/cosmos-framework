# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""CPU protocol checks; CUDA IPC itself requires the GPU publication comparison."""

import gc
import json
import multiprocessing
import sys
from builtins import BaseExceptionGroup
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pytest
import torch

from cosmos_framework.posttrain.algorithm.primitives.objective import Objective, Reduction
from cosmos_framework.posttrain.comm import vllm_weight_transfer as native
from cosmos_framework.posttrain.comm import weight_pipeline, weight_transfer
from cosmos_framework.posttrain.comm.transfer.mover import MoveHandle
from cosmos_framework.posttrain.comm.vllm_weight_transfer import NativeIpcMover
from cosmos_framework.posttrain.comm.weight_pipeline import push_pipelined_buckets, push_serial_buckets
from cosmos_framework.posttrain.comm.weight_shards import WeightShardPlan, encode
from cosmos_framework.posttrain.comm.weight_transfer import WeightSync, push_stream_to_peer
from cosmos_framework.posttrain.control.loop import weight_sync
from cosmos_framework.posttrain.roles.rollout import agent
from cosmos_framework.posttrain.roles.rollout.serving.weights import PackedBucket
from cosmos_framework.posttrain.roles.trainer.llm import LLMTrainer
from cosmos_framework.posttrain.tests.helpers.agent_service import service_config
from cosmos_framework.posttrain.tests.helpers.distributed import init_gloo_process_group, run_spawned_ranks
from cosmos_framework.posttrain.utils.log import logger
from cosmos_framework.posttrain.workers.worker_group import LocalPeerClient

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_tp_projection_validates_allowed_operations_before_writing() -> None:
    source = torch.arange(12).view(3, 4)  # [3,4]
    output = torch.full((6,), -1, dtype=source.dtype)  # [6]
    part = {"shape": [3, 2], "ops": encode([("narrow", (1, 1, 2), ())])}
    entry = {"shape": list(source.shape), "dtype": str(source.dtype), "parts": [part]}
    with patch.dict(sys.modules, {"vllm.distributed.weight_transfer.sharded_rdt_common": None}):
        WeightShardPlan({"w": entry}).project_into({"w": source}, {"w": output})
        torch.testing.assert_close(output, source[:, 1:3].reshape(-1), rtol=0, atol=0)
        for op in ("to", "zero_", "unknown"):
            invalid = {**part, "ops": encode([(op, (), ())])}
            plan = WeightShardPlan({"w": {**entry, "parts": [invalid]}})
            with pytest.raises(ValueError, match="unsupported weight slice operation"):
                plan.project_into({"w": source}, {"w": output})
            torch.testing.assert_close(output, torch.tensor([1, 2, 5, 6, 9, 10]), rtol=0, atol=0)


def _publish(producer: Any, peers: tuple[Any, ...], backend: WeightSync) -> None:
    for peer in peers:
        peer.native_abort_weight_update = Mock()
        if hasattr(peer, "native_update_weights"):
            peer.apply_bucket = lambda payload, index: peer.native_update_weights(backend.mover.fetch(payload.handle))
    with backend.mover.publication_session(peers):
        publish = push_pipelined_buckets if backend.overlap else push_serial_buckets
        publish(producer.model, backend, peers, 0)


@pytest.fixture(autouse=True)
def cpu_ipc(monkeypatch: pytest.MonkeyPatch) -> None:
    _cpu_ipc(monkeypatch)


def _cpu_ipc(monkeypatch: pytest.MonkeyPatch) -> None:
    empty = torch.empty

    def allocate(*args: Any, **kwargs: Any) -> torch.Tensor:
        if str(kwargs.get("device")) == "cuda":
            kwargs["device"] = "cpu"
        return empty(*args, **kwargs)  # [capacity]

    monkeypatch.setattr(torch, "empty", allocate)
    monkeypatch.setattr(native, "reduce_tensor", lambda buffer: (None, (buffer,)))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(uuid="local-gpu"))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: SimpleNamespace(synchronize=lambda: None))
    monkeypatch.setattr(torch.cuda, "ipc_collect", Mock())
    monkeypatch.delenv("TMS_INIT_ENABLE", raising=False)


@pytest.mark.parametrize("sharded", [False, True], ids=["full", "tp-shards"])
@pytest.mark.parametrize("overlap", [False, True], ids=["serial", "lookahead"])
def test_native_ipc_measures_packed_buckets_through_agent_ack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sharded: bool, overlap: bool
) -> None:
    model = torch.nn.Module()
    model.register_buffer("a", torch.arange(3, dtype=torch.bfloat16))  # [3]
    model.register_parameter("w", torch.nn.Parameter(torch.arange(12, dtype=torch.float32).view(4, 3)))  # [4,3]
    model.register_buffer("z", torch.arange(2, dtype=torch.float32))  # [2]
    objective = Objective(lambda net, batch: (net.w.square().mean(), {}), Reduction.MEAN)
    trainer = LLMTrainer(model, objective, torch.optim.SGD(model.parameters(), lr=0.1))
    sender = WeightSync(NativeIpcMover(), bucket_bytes=54, overlap=overlap, tp_shards=sharded)
    monkeypatch.setattr(trainer, "_weight_backend", sender, raising=False)

    # Exercise one lane of a served pair. The proxy supplies a real narrow program and ACKs the descriptor.
    config = service_config(tmp_path)
    settings = json.loads(config.read_text())
    settings["runtime"].update(weight_updates=True, tensor_parallel_size=2)
    config.write_text(json.dumps(settings))
    monkeypatch.setattr(agent, "_replica_rank", lambda tp: 0)
    role = agent.AgentRolloutRole(str(config))
    client = Mock()
    entries = {name: dict(shape=list(t.shape), dtype=str(t.dtype), parts=[]) for name, t in model.state_dict().items()}
    entries["w"]["parts"] = [dict(ops=[["narrow", [0, 0, 2], []]], shape=[2, 3])]
    client.command.return_value = [entries, entries]
    monkeypatch.setattr(role, "is_ready", lambda: True)
    monkeypatch.setattr(role, "_weights", lambda: client)
    clock = SimpleNamespace(now=0.0)
    clock.perf_counter = lambda: clock.now
    for module in (native, weight_pipeline, weight_transfer, weight_sync):
        monkeypatch.setattr(module, "time", clock)
    fences = iter((1, 2, 3))

    def fence() -> None:
        clock.now += next(fences)

    class Reader(NativeIpcMover):
        def fetch(self, handle: MoveHandle) -> dict[str, Any]:
            clock.now += 4
            return super().fetch(handle)

    accepted: list[list[int]] = []
    state = model.state_dict()
    capacity = state["a"].nbytes + (state["w"][:2] if sharded else state["w"]).nbytes

    def accept(index: int, bucket: PackedBucket, handles: dict, **kwargs: Any) -> None:
        assert index == len(accepted) and kwargs.get("sharded", False) is sharded
        assert handles["local-gpu"][0].numel() == capacity  # Capacity is not the received size.
        accepted.append(bucket.tensor_sizes)
        clock.now += 8

    client.update.side_effect = accept
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: SimpleNamespace(synchronize=fence))
    monkeypatch.setenv(weight_sync.WEIGHT_SYNC_TIMING_ENV, "1")
    reports: list[dict] = []
    monkeypatch.setattr(logger, "info", lambda message, body: reports.append(json.loads(body)))
    receiver = WeightSync(Reader(), tp_shards=sharded)
    role.bind_weight_backend(receiver)
    peer: Any = LocalPeerClient(lambda method, args, kwargs: getattr(role, method)(*args, **kwargs))
    weight_sync.weight_sync(peer, trainer)
    detail = reports.pop()
    producer, consumer = detail["producer"][0], detail["receiver"]
    lane = consumer["lane"][0]
    assert detail["transport"] == "ipc" and producer["sharded"] is sharded
    assert accepted == [[24 if sharded else 48, 6], [8]]
    assert producer["published_bytes"] == lane["received_bytes"] == list(map(sum, accepted))
    assert detail["planned_bytes"] == sum(t.nbytes for t in model.state_dict().values())
    assert detail["wire_bytes"] == detail["published_bytes"] == (38 if sharded else 62)
    assert producer["ipc_pack_s"] == [1, 2]
    assert detail["ipc_pack_total"]["max_s"] == 3 and detail["ipc_pack_total"]["n"] == 1
    assert lane["fetch_s"] == [4, 4] and consumer["fetch_total"]["max_s"] == 8
    assert lane["sink_s"] == [8, 8] and consumer["sink_total"]["max_s"] == 16
    assert "nixl_fetch_total" not in consumer and "nixl_fetch_s" not in lane

    client.update.side_effect = RuntimeError("descriptor rejected")
    with pytest.raises(RuntimeError, match="descriptor rejected"):
        weight_sync.weight_sync(peer, trainer)
    assert not receiver.apply_timings and not reports


def _native_shard_worker(rank: int, world: int, rendezvous: str, results: Any) -> None:
    from torch.distributed import all_gather_into_tensor
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor, Shard, distribute_tensor

    init_gloo_process_group(rank, world, rendezvous, timeout_seconds=15)
    try:
        mesh = init_device_mesh("cpu", (world,))
        model = torch.nn.Module()
        # A replicated head, a noncontiguous expert slice, an uneven FSDP shard and a real FP32 buffer.
        head = torch.arange(20, dtype=torch.float32).reshape(4, 5) / 3  # [4,5]
        expert = torch.arange(48, dtype=torch.float32).reshape(8, 6) / 7  # [8,6]
        uneven = torch.arange(15, dtype=torch.float32).reshape(5, 3) / 11  # [5,3]
        bias = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32)  # [3]
        for name, value in (("a_head", head), ("experts", expert), ("uneven", uneven)):
            model.register_parameter(name, torch.nn.Parameter(distribute_tensor(value, mesh, [Shard(0)])))
        model.register_buffer("expert_bias", bias)
        mover = NativeIpcMover()
        backend = WeightSync(
            mover, transfer_dtype="bfloat16", bucket_bytes=head.bfloat16().nbytes + bias.nbytes, tp_shards=True
        )
        start, width = ((0, 2), (2, 4))[rank]
        peer = Mock()

        def negotiate(plan: list, full_sources: tuple) -> WeightShardPlan:
            entries = {
                name: dict(shape=list(shape), dtype=dtype, parts=[]) for bucket in plan for name, shape, dtype in bucket
            }
            entries["experts"]["parts"] = [dict(ops=[["narrow", [1, start, width], []]], shape=[expert.size(0), width])]
            return WeightShardPlan(entries)

        peer.negotiate_weight_shards.side_effect = negotiate
        full_calls: list[tuple[int, ...]] = []
        gathers: list[tuple[str, int, bool]] = []
        projected: list[bool] = []
        capacities: list[int] = []
        full_tensor = DTensor.full_tensor
        project_into = WeightShardPlan.project_into

        def full(value: DTensor, *args: Any, **kwargs: Any) -> torch.Tensor:
            full_calls.append(tuple(value.shape))
            return full_tensor(value, *args, **kwargs)

        def gather(out: torch.Tensor, local: torch.Tensor, **kwargs: Any) -> Any:
            assert mover._buffer is not None
            in_export = out.untyped_storage().data_ptr() == mover._buffer.data_ptr()
            gathers.append((str(local.dtype), local.numel(), in_export))
            return all_gather_into_tensor(out, local, **kwargs)

        def project(plan: WeightShardPlan, state: dict, outputs: dict) -> None:
            if "experts" in outputs:
                assert mover._buffer is not None
                projected.append(outputs["experts"].untyped_storage().data_ptr() == mover._buffer.data_ptr())
            project_into(plan, state, outputs)

        received: dict[str, torch.Tensor] = {}

        def receive(payload: Any, index: int) -> None:
            assert payload.sharded
            message = mover.fetch(payload.handle)
            buffer = message["ipc_handles"]["local-gpu"][0]  # [capacity]
            capacities.append(buffer.numel())
            offset = 0
            for name, dtype, size in zip(
                message["names"], message["dtype_names"], message["tensor_sizes"], strict=True
            ):
                received[name] = buffer[offset : offset + size].view(getattr(torch, dtype)).clone()  # [wire_numel]
                offset += size

        peer.apply_bucket.side_effect = receive
        with pytest.MonkeyPatch.context() as mp:
            _cpu_ipc(mp)
            mp.setattr(DTensor, "full_tensor", full)
            mp.setattr(torch.distributed, "all_gather_into_tensor", gather)
            mp.setattr(WeightShardPlan, "project_into", project)
            producer = SimpleNamespace(model=model, publication_version=lambda: 1)
            push_stream_to_peer(producer, peer, backend)
            # A bad *later* entry on one rank must fail everywhere before gathering the head.
            if rank:
                model.register_buffer("expert_bias", bias[:-1])
            previous = list(gathers)
            with pytest.raises(RuntimeError, match="expert_bias.*shape"):
                push_stream_to_peer(producer, peer, backend)
            assert gathers == previous
            peer.native_abort_weight_update.assert_called_once()
            peer.mark_weight_version_ready.assert_called_once()
            peer.negotiate_weight_shards.assert_called_once()
        expected = {
            "a_head": head.bfloat16(),
            "expert_bias": bias,
            "experts": expert[:, start : start + width].bfloat16(),
            "uneven": uneven.bfloat16(),
        }
        for name, tensor in expected.items():
            torch.testing.assert_close(received[name], tensor.flatten(), rtol=0, atol=0)
        assert (
            peer.negotiate_weight_shards.call_args.args[0] == peer.set_bucket_plan.call_args.args[0] == backend.plan()
        )
        assert mover._buffer is None and not mover._handles
        assert backend._gather_buffer is None and backend._send_scratch is None
        expected_capacity = max(
            expected["a_head"].nbytes + bias.nbytes, expected["experts"].nbytes, expected["uneven"].nbytes
        )
        results.put(
            (
                rank,
                dict(
                    capacities=capacities,
                    expected_capacity=expected_capacity,
                    full_calls=full_calls,
                    fallback=tuple(uneven.shape),
                    projected=projected,
                    gathers=gathers,
                    expected_gathers=[
                        (str(torch.bfloat16), head.numel() // world, True),
                        (str(torch.bfloat16), expert.numel() // world, False),
                    ],
                ),
            )
        )
    finally:
        torch.distributed.destroy_process_group()


def test_native_ipc_projects_local_wire_gathers_into_the_export(tmp_path: Path) -> None:
    results = run_spawned_ranks(
        _native_shard_worker, world_size=2, rendezvous_path=tmp_path / "gloo", context="native IPC shard gather"
    )
    for result in results.values():
        assert result["full_calls"] == [result["fallback"]]
        assert result["gathers"] == result["expected_gathers"]
        assert result["projected"] == [True]
        assert set(result["capacities"]) == {result["expected_capacity"]}


@pytest.mark.parametrize("overlap", [False, True])
def test_native_shard_failure_drops_borrowed_storage_with_retained_exception(
    monkeypatch: pytest.MonkeyPatch, overlap: bool
) -> None:
    from torch.multiprocessing.reductions import StorageWeakRef

    model = torch.nn.Linear(4, 8, bias=False)
    mover = NativeIpcMover()
    backend = WeightSync(mover, transfer_dtype="bfloat16", tp_shards=True, overlap=overlap)
    producer = SimpleNamespace(model=model, publication_version=lambda: 1)
    peer = Mock()
    # A plausible declared wire size, but a corrupt view program returns a different extent.
    part = dict(ops=[["narrow", [0, 0, 3], []]], shape=[4, 4])
    peer.negotiate_weight_shards.return_value = WeightShardPlan(
        {"weight": dict(shape=list(model.weight.shape), dtype="torch.bfloat16", parts=[part])}
    )
    buffers: list[StorageWeakRef] = []
    empty = torch.empty

    def track(*args: Any, **kwargs: Any) -> torch.Tensor:
        t = empty(*args, **kwargs)  # [capacity]
        if t.dtype == torch.uint8 and t.numel():
            buffers.append(StorageWeakRef(t.untyped_storage()))
        return t

    monkeypatch.setattr(torch, "empty", track)
    target = LocalPeerClient(lambda method, args, kwargs: getattr(peer, method)(*args, **kwargs))
    with pytest.raises(ValueError, match="weight slice metadata mismatch") as retained:
        push_stream_to_peer(producer, target, backend)
    peer.native_abort_weight_update.assert_called_once()
    peer.apply_bucket.assert_not_called()
    peer.mark_weight_version_ready.assert_not_called()
    gc.collect()
    assert retained.value.__traceback__ is not None
    assert [b.expired() for b in buffers] == [True, True]  # Export and private projection scratch.


def test_native_shards_delay_export_writes_until_ack_and_reuse_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    model = torch.nn.Module()
    model.register_buffer("a", torch.arange(8).float())  # [8]
    model.register_buffer("b", -torch.arange(4).float())  # [4], replicated
    mover = NativeIpcMover()
    backend = WeightSync(mover, bucket_bytes=16, tp_shards=True, overlap=True)
    plan = WeightShardPlan(
        {
            "a": dict(shape=[8], dtype="torch.float32", parts=[dict(ops=[["narrow", [0, 4, 4], []]], shape=[4])]),
            "b": dict(shape=[4], dtype="torch.float32", parts=[]),
        }
    )
    gather = backend.materialize_bucket
    gathered = Event()

    def observe(model: Any, index: int) -> dict:
        values = gather(model, index)
        if index == 1:
            gathered.set()
        return values

    monkeypatch.setattr(backend, "materialize_bucket", observe)
    received: list[torch.Tensor] = []  # each [4]
    remote = Mock()
    remote.negotiate_weight_shards.return_value = plan

    with ThreadPoolExecutor(max_workers=1) as executor:

        class Peer:
            def __getattr__(self, name: str) -> Any:
                return getattr(remote, name)

            def call_async(self, method: str, payload: Any, index: int) -> Future:
                assert method == "apply_bucket" and payload.sharded
                descriptor = mover.fetch(payload.handle)

                def read() -> None:
                    if index == 0:
                        assert gathered.wait(5), "the next gather did not overlap this read"
                    received.append(descriptor["ipc_handles"]["local-gpu"][0].view(torch.float32).clone())  # [4]

                return executor.submit(read)

        peer = Peer()
        for version in (1, 2):
            gathered.clear()
            received.clear()
            model.get_buffer("a").add_(1)
            model.get_buffer("b").sub_(1)
            push_stream_to_peer(SimpleNamespace(model=model, publication_version=lambda: version), peer, backend)
            torch.testing.assert_close(received, [model.get_buffer("a")[4:], model.get_buffer("b")], rtol=0, atol=0)
            assert mover._buffer is None and backend._gather_buffer is None
    remote.negotiate_weight_shards.assert_called_once()
    assert remote.native_finish_weight_update.call_count == 2


@pytest.mark.parametrize("receiver_fails", [False, True])
def test_native_ipc_routes_locally_and_waits_before_buffer_reuse(
    monkeypatch: pytest.MonkeyPatch, receiver_fails: bool
) -> None:
    weights = torch.arange(12, dtype=torch.float32).reshape(3, 4)  # [3,4]
    buffer = torch.empty_like(weights[0])  # [4]
    received: list[torch.Tensor] = []  # each [4]
    events: list[str] = []
    backend = WeightSync(NativeIpcMover(), bucket_bytes=buffer.numel() * buffer.element_size())
    backend.set_bucket_plan([[(f"weight{i}", (4,), "torch.float32")] for i in range(len(weights))])
    materialize = Mock(side_effect=[{f"weight{i}": weight} for i, weight in enumerate(weights)])
    monkeypatch.setattr(backend, "materialize_bucket", materialize)

    def receive(update: dict) -> None:
        assert set(update["ipc_handles"]) == {"local-gpu"}
        assert update["names"] == [f"weight{len(received)}"]
        received.append(update["ipc_handles"]["local-gpu"][0].view(torch.float32).clone())  # [4]
        events.append("update")
        if receiver_fails and len(received) == len(weights) - 1:
            raise RuntimeError("receiver failed")

    peer = SimpleNamespace(
        native_init_weight_transfer=Mock(return_value=None),
        native_start_weight_update=Mock(side_effect=lambda: events.append("start")),
        native_update_weights=Mock(side_effect=receive),
        native_finish_weight_update=Mock(side_effect=lambda: events.append("finish")),
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(uuid="local-gpu"))
    monkeypatch.setattr(torch.cuda, "ipc_collect", lambda: events.append("collect"))
    monkeypatch.delenv("TMS_INIT_ENABLE", raising=False)
    for operation in ("all_gather_object", "barrier"):
        monkeypatch.setattr(
            torch.distributed, operation, Mock(side_effect=AssertionError("unexpected global exchange"))
        )

    if receiver_fails:
        with pytest.raises(RuntimeError, match="receiver failed"):
            _publish(SimpleNamespace(model=None), (peer,), backend)
        assert events == ["start", "update", "update", "collect"]
        peer.native_abort_weight_update.assert_called_once()
    else:
        _publish(SimpleNamespace(model=None), (peer,), backend)
        assert events == ["start", "update", "update", "update", "finish", "collect"]
    peer.native_init_weight_transfer.assert_called_once_with({"packed": True})
    expected_count = len(weights) - int(receiver_fails)
    assert materialize.call_count == expected_count
    torch.testing.assert_close(torch.stack(received), weights[:expected_count], rtol=0, atol=0)


def test_unconfirmed_abort_keeps_export_alive_through_close_and_rejects_reuse(monkeypatch: pytest.MonkeyPatch) -> None:
    mover = NativeIpcMover()
    mover.reserve([[("weight", (4,), "torch.float32")]])
    monkeypatch.setattr(NativeIpcMover, "_unconfirmed_exports", [])
    peer = Mock()
    peer.native_abort_weight_update.side_effect = RuntimeError("shutdown unconfirmed")
    with pytest.raises(BaseExceptionGroup, match="shutdown unconfirmed"):
        with mover.publication_session((peer,)):
            buffer = mover._buffer  # [capacity]
            raise RuntimeError("update reply lost")
    mover.close()
    assert buffer is not None and mover._unconfirmed_exports[0] is buffer
    with pytest.raises(RuntimeError, match="quarantined"):
        mover.allocate()


@pytest.mark.parametrize("failure", [None, "gather", "receiver", "submit"])
def test_native_ipc_overlap_drains_before_reuse_or_failure(
    monkeypatch: pytest.MonkeyPatch, failure: str | None
) -> None:
    weights = torch.arange(20, dtype=torch.float32).reshape(5, 4)  # [5,4]
    next_gather = Event()
    received: list[torch.Tensor] = []  # each [4]
    futures: list[Future] = []
    backend = WeightSync(NativeIpcMover(), bucket_bytes=16, overlap=True)
    backend.set_bucket_plan([[(f"weight{i}", (4,), "torch.float32")] for i in range(len(weights))])

    def materialize(model: Any, index: int) -> dict[str, torch.Tensor]:  # values: [4]
        if index == 1:
            # Bucket 1 must be gathered while the receiver reads bucket 0.
            assert futures, "lookahead must follow asynchronous submission"
            next_gather.set()
            if failure == "gather":
                raise RuntimeError("gather failed")
        return {f"weight{index}": weights[index]}  # values: [4]

    monkeypatch.setattr(backend, "materialize_bucket", materialize)

    def receive(update: dict) -> None:
        if not received:
            assert next_gather.wait(5), "next gather did not overlap receiver load"
        received.append(update["ipc_handles"]["local-gpu"][0].view(torch.float32).clone())  # [4]
        if failure == "receiver":
            raise RuntimeError("receiver failed")

    with ThreadPoolExecutor(max_workers=1) as executor:

        class Peer:
            native_init_weight_transfer: Mock = Mock(return_value=None)
            native_start_weight_update: Mock = Mock(return_value=None)
            native_finish_weight_update: Mock = Mock(return_value=None)

            def call_async(self, method: str, payload: Any, index: int) -> Future:
                assert method == "apply_bucket"
                update = backend.mover.fetch(payload.handle)
                if failure == "submit":
                    raise RuntimeError("submit failed")
                future = executor.submit(receive, update)
                futures.append(future)
                return future

        peer = Peer()
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(uuid="local-gpu"))
        monkeypatch.setattr(torch.cuda, "ipc_collect", Mock())
        monkeypatch.delenv("TMS_INIT_ENABLE", raising=False)
        if failure is None:
            _publish(SimpleNamespace(model=None), (peer,), backend)
            assert len(received) == len(weights)
            peer.native_finish_weight_update.assert_called_once()
        else:
            with pytest.raises(RuntimeError, match=f"{failure} failed"):
                _publish(SimpleNamespace(model=None), (peer,), backend)
            peer.native_finish_weight_update.assert_not_called()
        assert all(future.done() for future in futures), "pending reads outlived the packer"
    if received:
        torch.testing.assert_close(torch.stack(received), weights[: len(received)], rtol=0, atol=0)


def test_default_native_ipc_plan_fills_the_existing_wire_allocation(monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmos_framework.posttrain.comm.vllm_weight_transfer import plan_for_reserved_ipc_capacity

    monkeypatch.setattr(weight_transfer, "BUCKET_BYTES", 16)
    model = torch.nn.Module()
    for name, count in (("a", 6), ("b", 6), ("d", 16), ("e", 16)):
        model.register_parameter(name, torch.nn.Parameter(torch.ones(count)))  # [count], fp32 source
    model.register_buffer("c", torch.zeros(8, dtype=torch.uint8))  # [8], preserves wire dtype
    for configured, planner, expected in (
        (None, None, [["a"], ["b"], ["c"], ["d"], ["e"]]),
        (None, plan_for_reserved_ipc_capacity, [["a", "b", "c"], ["d"], ["e"]]),
        (16, plan_for_reserved_ipc_capacity, [["a"], ["b"], ["c"], ["d"], ["e"]]),
    ):
        mover = NativeIpcMover()
        backend = WeightSync(mover, transfer_dtype="bfloat16", bucket_bytes=configured, default_bucket_plan=planner)
        plan = backend.ensure_plan(model)
        assert [[name for name, _, _ in bucket] for bucket in plan] == expected
        assert mover._capacity == 32  # the 16-element BF16 tensor already set this allocation


@pytest.mark.parametrize(
    "manifest",
    [
        [("a", (3,), "torch.complex128"), ("b", (1,), "torch.complex128")],  # old size estimate groups 64 actual bytes
        [(str(i), (n,), "torch.float32") for i, n in enumerate((8, 4, 4, 4, 4))],  # adjacent peak 48 -> 64
        [
            ("a", (8,), "torch.uint8"),
            ("b", (2,), "torch.float32"),
            ("c", (8,), "torch.float32"),
            ("d", (8,), "torch.float32"),
        ],  # repacking would load b before a
    ],
)
def test_native_ipc_keeps_previous_plan_when_repacking_changes_bounds_or_load_order(manifest: list) -> None:
    from cosmos_framework.posttrain.comm.vllm_weight_transfer import plan_for_reserved_ipc_capacity
    from cosmos_framework.posttrain.comm.weight_transfer import bucket_plan

    assert plan_for_reserved_ipc_capacity(manifest, 16) == bucket_plan(manifest, 16)


def test_native_ipc_oversized_singleton_uses_plan_capacity(monkeypatch: pytest.MonkeyPatch) -> None:
    weights = {"a": torch.arange(4, dtype=torch.float32), "b": torch.arange(12, dtype=torch.float32)}  # [4], [12]
    backend = WeightSync(NativeIpcMover(), bucket_bytes=16)
    backend.set_bucket_plan([[(name, tuple(tensor.shape), str(tensor.dtype))] for name, tensor in weights.items()])
    monkeypatch.setattr(
        backend, "materialize_bucket", lambda model, index: {list(weights)[index]: list(weights.values())[index]}
    )
    received: dict[str, torch.Tensor] = {}
    handles: list[int] = []

    def receive(update: dict[str, Any]) -> None:
        buffer = update["ipc_handles"]["local-gpu"][0]  # [48], uint8
        assert buffer.numel() == 48
        handles.append(buffer.data_ptr())
        name = update["names"][0]
        size = update["tensor_sizes"][0]
        received[name] = buffer[:size].view(torch.float32).clone()  # [4] or [12]

    peer = SimpleNamespace(
        native_init_weight_transfer=Mock(),
        native_start_weight_update=Mock(),
        native_update_weights=receive,
        native_finish_weight_update=Mock(),
    )
    _publish(SimpleNamespace(model=None), (peer,), backend)
    assert handles[0] == handles[1]
    torch.testing.assert_close(received, weights, rtol=0, atol=0)


def _rank_failure(rank: int, rendezvous: str, failure: str, results: Any) -> None:
    torch.distributed.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=10)
    )
    backend = WeightSync(NativeIpcMover(), bucket_bytes=16)
    backend.set_bucket_plan([[(name, (4,), "torch.float32")] for name in ("a", "b")])
    gathered: list[int] = []
    peer = SimpleNamespace(
        native_init_weight_transfer=Mock(),
        native_start_weight_update=Mock(),
        native_update_weights=Mock(),
        native_finish_weight_update=Mock(),
    )
    allocate = NativeIpcMover.allocate
    pack = native._pack_bucket

    def allocation(mover: NativeIpcMover) -> None:
        if rank == 1 and failure == "allocation":
            raise RuntimeError("injected allocation failure")
        return allocate(mover)

    def packing(*args: Any) -> dict[str, Any]:
        if rank == 1 and failure == "packing":
            raise RuntimeError("injected packing failure")
        return pack(*args)

    def gather(model: Any, index: int) -> dict[str, torch.Tensor]:
        gathered.append(index)
        value = torch.ones(4)  # [4]
        torch.distributed.all_reduce(value)
        return {("a", "b")[index]: value}

    try:
        with (
            patch.object(NativeIpcMover, "allocate", allocation),
            patch.object(native, "_pack_bucket", packing),
            patch.object(backend, "materialize_bucket", gather),
        ):
            _publish(SimpleNamespace(model=None), () if failure == "targets" and rank == 1 else (peer,), backend)
    except RuntimeError as error:
        results.put(
            (
                rank,
                str(error),
                gathered,
                peer.native_start_weight_update.call_count,
                peer.native_update_weights.call_count,
                peer.native_finish_weight_update.call_count,
            )
        )
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.parametrize("failure", ["allocation", "packing", "targets"])
def test_native_ipc_rank_local_failure_converges_before_next_gather(tmp_path: Any, failure: str) -> None:
    # Fork preserves the CPU IPC seam; the Gloo collectives and failure convergence are real.
    context = multiprocessing.get_context("fork")
    results = context.Queue()
    processes = [
        context.Process(target=_rank_failure, args=(rank, (tmp_path / "rendezvous").as_uri(), failure, results))
        for rank in range(2)
    ]
    for process in processes:
        process.start()
    try:
        observed = [results.get(timeout=20) for _ in processes]
        for _, error, gathered, started, updates, finished in observed:
            assert ("exactly one colocated" if failure == "targets" else f"injected {failure} failure") in error
            assert gathered == ([0] if failure == "packing" else [])
            assert started == int(failure == "packing")
            assert updates == finished == 0
        for process in processes:
            process.join(timeout=5)
            assert process.exitcode == 0
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join()
        results.close()


@pytest.mark.parametrize("had_override", [False, True])
def test_native_receiver_fences_failed_load_and_restores_loader(
    monkeypatch: pytest.MonkeyPatch, had_override: bool
) -> None:
    from cosmos_framework.posttrain.roles.rollout.vllm_native_weights import update_with_coverage

    events: list[str] = []

    class Model:
        def load_weights(self, weights: Any) -> None:
            events.append("copy queued")
            raise RuntimeError("loader failed")

    model = Model()
    if had_override:
        model.load_weights = Mock(side_effect=model.load_weights)
    original = model.load_weights
    worker = SimpleNamespace(get_model=lambda: model, update_weights=lambda info: model.load_weights([]))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: events.append("fence"))
    with pytest.raises(RuntimeError, match="loader failed"):
        update_with_coverage(worker, {}, None)
    assert events == ["copy queued", "fence"]
    assert model.load_weights == original
    assert ("load_weights" in vars(model)) == had_override


def test_native_packing_mixed_dtypes_and_scalar_preflight() -> None:
    mover = NativeIpcMover()
    values = {"a": torch.arange(3, dtype=torch.bfloat16), "b": torch.arange(2, dtype=torch.float32)}  # [3], [2]
    mover.reserve([[(name, tuple(value.shape), str(value.dtype)) for name, value in values.items()]])
    mover.allocate()
    try:
        info = mover.fetch(mover.stage(values))
        buffer = info["ipc_handles"]["local-gpu"][0]  # [14], uint8
        offset = 0
        for name, size in zip(info["names"], info["tensor_sizes"], strict=True):
            decoded = buffer[offset : offset + size].view(values[name].dtype)  # [N]
            torch.testing.assert_close(decoded, values[name], rtol=0, atol=0)
            offset += size
    finally:
        mover.close()
    with pytest.raises(ValueError, match="bucket 0.*scalar"):
        mover.reserve([[("scalar", (), "torch.float32")]])
    with pytest.raises(RuntimeError, match="active publication session"):
        mover.stage(values)


def test_native_receiver_transaction_coverage_witness_and_terminal_abort(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import ModuleType

    from cosmos_framework.posttrain.comm.weight_digest import tensor_digest_metadata
    from cosmos_framework.posttrain.comm.weight_transfer import WeightWitnessSpec
    from cosmos_framework.posttrain.roles.rollout.vllm import VLLMRollout

    tp = ModuleType("vllm.distributed")
    tp.get_tensor_model_parallel_rank = lambda: 1
    tp.get_tensor_model_parallel_world_size = lambda: 2
    monkeypatch.setitem(sys.modules, "vllm.distributed", tp)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

    class EngineModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.qkv = torch.nn.Linear(4, 6, bias=False)

        def load_weights(self, weights: Any) -> set[str]:
            with torch.no_grad():
                for name, value in weights:  # value: [4,4]
                    assert name == "q.weight"
                    self.qkv.weight[:2].copy_(value[2:])  # [2,4]
            return {"qkv.weight"}

    model = EngineModel()
    q = torch.arange(16, dtype=torch.float32).reshape(4, 4)  # [4,4]
    worker = SimpleNamespace(get_model=lambda: model, update_weights=lambda info: model.load_weights(info["weights"]))
    shutdown = Mock()
    llm = SimpleNamespace(
        init_weight_transfer_engine=Mock(),
        start_weight_update=Mock(),
        finish_weight_update=Mock(),
        collective_rpc=lambda fn, kwargs: [fn(worker, **kwargs)],
        apply_model=lambda fn: [fn(model)],
        llm_engine=SimpleNamespace(engine_core=SimpleNamespace(shutdown=shutdown)),
    )
    rollout = VLLMRollout.__new__(VLLMRollout)
    rollout.model = llm
    rollout._weight_version = 0
    rollout._engine_names = {"qkv.weight"}
    rollout._weight_backend = WeightSync(NativeIpcMover())
    rollout._weight_backend.set_bucket_plan([[("q.weight", (4, 4), "torch.float32")]])
    witness = WeightWitnessSpec("q.weight", "qkv.weight", (4, 4), "torch.float32", "packed_qkv", "q")
    rollout.set_weight_witness_spec(witness)
    rollout.native_init_weight_transfer({"packed": True})
    rollout.native_start_weight_update()
    rollout.native_update_weights({"weights": [("q.weight", q)]})
    rollout.native_finish_weight_update()
    assert rollout._loaded_names == {"qkv.weight"}
    assert rollout._weight_witness_expected == (tensor_digest_metadata(q[2:]),)
    rollout.mark_weight_version_ready(1)
    assert rollout._pending_weight_version == 1
    # A subsequent failed transaction must invalidate old readiness and reject all future use.
    rollout.native_start_weight_update()
    rollout.native_abort_weight_update()
    rollout.native_abort_weight_update()
    shutdown.assert_called_once()
    assert rollout.model is None
    assert rollout._pending_weight_version is None
    assert rollout.weight_version() == 0
    for operation in (
        lambda: rollout.mark_weight_version_ready(1),
        lambda: rollout.prepare_weight_version(1, None),
        lambda: rollout.commit_weight_version(1),
        lambda: rollout.native_start_weight_update(),
        lambda: rollout.generate([]),
    ):
        with pytest.raises(RuntimeError, match="unusable"):
            operation()
