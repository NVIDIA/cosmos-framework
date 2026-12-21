# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Weight stream measurements through the production pipelines with CPU-backed RDT and event clocks."""

from __future__ import annotations

import json
import sys
from contextlib import closing
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from cosmos_framework.posttrain.algorithm.primitives.objective import Objective, Reduction
from cosmos_framework.posttrain.comm import weight_pipeline, weight_transfer
from cosmos_framework.posttrain.comm.weight_shards import WeightShardPlan
from cosmos_framework.posttrain.comm.weight_transfer import WeightMapper, WeightSync
from cosmos_framework.posttrain.control.loop import weight_sync
from cosmos_framework.posttrain.roles.rollout.base import WeightReceiverBase
from cosmos_framework.posttrain.roles.rollout.serving import weights
from cosmos_framework.posttrain.roles.trainer.llm import LLMTrainer
from cosmos_framework.posttrain.utils.log import logger
from cosmos_framework.posttrain.workers import nixl
from cosmos_framework.posttrain.workers.worker_group import LocalPeerClient

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.mark.parametrize("mode,sharded", [("serial", False), ("serial", True), ("lookahead", True), ("slot", True)])
def test_projected_nixl_payloads_and_phase_boundaries(
    monkeypatch: pytest.MonkeyPatch, mode: str, sharded: bool
) -> None:
    model = torch.nn.Module()
    model.register_parameter("a", torch.nn.Parameter(torch.arange(15, dtype=torch.float32).view(3, 5)))  # [3,5]
    model.register_buffer("b", torch.arange(2, dtype=torch.float32))  # [2]
    model.register_buffer("c", torch.arange(6, dtype=torch.float32))  # [6]
    objective = Objective(lambda net, batch: (net.a.square().mean(), {}), Reduction.MEAN)
    trainer = LLMTrainer(model, objective, torch.optim.SGD(model.parameters(), lr=0.1))
    clock = SimpleNamespace(now=0.0)
    clock.perf_counter = lambda: clock.now
    for module in (nixl, weight_transfer, weight_pipeline, weight_sync):
        monkeypatch.setattr(module, "time", clock)

    class Event:
        def __init__(self, *, enable_timing: bool) -> None:
            assert enable_timing
            self.at: float | None = None

        def record(self) -> None:
            self.at = clock.now

        def query(self) -> bool:
            return self.at is not None

        def elapsed_time(self, end: Event) -> float:
            assert self.at is not None and end.at is not None
            return 1000 * (end.at - self.at)

    class Mapper(WeightMapper):
        def export_bucket(self, model: Any, bucket: list) -> dict:
            clock.now += 1
            return super().export_bucket(model, bucket)

    class Projection(WeightShardPlan):
        def project_into(self, state: dict, outputs: dict) -> None:
            clock.now += 2
            super().project_into(state, outputs)

    received: dict[str, torch.Tensor] = {}  # values: [*wire_shape]

    class Receiver(WeightReceiverBase):
        model: None = None

        def negotiate_weight_shards(self, plan: Any, full_sources: tuple[str, ...] = ()) -> Any:
            clock.now += 64
            entries = {
                name: dict(shape=list(shape), dtype=dtype, parts=[]) for batch in plan for name, shape, dtype in batch
            }
            entries["a"]["parts"] = [dict(ops=[["narrow", [0, 1, 1], []]], shape=[1, 5])]
            return Projection(entries)

        def _engine_sink(self, state: dict) -> None:
            clock.now += 32
            received.update({name: tensor.clone() for name, tensor in state.items()})

    published: list[int] = []
    synced: list[float] = []
    messages: list[dict] = []
    committed: list[float] = []

    def put(tensors: list[torch.Tensor], *, _tensor_transport: str) -> dict:
        assert _tensor_transport == "nixl"
        clock.now += 4
        published.append(tensors[0].nbytes)
        return {"source": tensors[0].clone()}  # [payload_bytes]

    def set_target(ref: dict, targets: list[torch.Tensor]) -> None:
        clock.now += 16
        ref["target"] = targets[0]

    def get(ref: dict) -> list[torch.Tensor]:
        clock.now += 8
        return [ref["target"].copy_(ref["source"])]  # [payload_bytes]

    def wait_freed(view: torch.Tensor, timeout: float) -> None:
        assert len(synced) == len(published), "the eager peer must have consumed the previous publication"

    def invoke(method: str, args: tuple, kwargs: dict) -> Any:
        reply = getattr(receiver, method)(*args, **kwargs)
        if method == "prepare_weight_version":
            clock.now += 0.123456789
        elif method == "commit_weight_version":
            clock.now += 0.25
            committed.append(clock.now)
        elif method == "weight_apply_timing":
            clock.now += 1000  # Must be outside controller_wall_s.
        return reply

    transport = nixl.NixlTransport()
    transport.reserve(1024)
    monkeypatch.setattr(transport, "new_buffer", lambda size: (torch.empty(size, dtype=torch.uint8), None))
    monkeypatch.setattr(nixl.NixlTransport, "get", classmethod(lambda cls: transport))
    experimental = SimpleNamespace(wait_tensor_freed=wait_freed, set_target_for_ref=set_target)
    ray = SimpleNamespace(put=put, get=get, experimental=experimental)
    monkeypatch.setitem(sys.modules, "ray", ray)
    monkeypatch.setitem(sys.modules, "ray.experimental", experimental)
    monkeypatch.setitem(
        sys.modules, "vllm.distributed.weight_transfer.sharded_rdt_common", SimpleNamespace(ALLOWED_OPS={"narrow"})
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: synced.append(clock.now))
    monkeypatch.setenv(weight_sync.WEIGHT_SYNC_TIMING_ENV, "1")
    monkeypatch.setattr(logger, "info", lambda message, body: messages.append(json.loads(body)))
    sender, landing = nixl.NixlWeightMover(), nixl.NixlWeightMover()
    sender.gathers_into_slots = mode == "slot"
    landing._recv = torch.empty(1024, dtype=torch.uint8)  # [capacity], CPU instead of the usual CUDA allocation
    backend = WeightSync(sender, Mapper(), bucket_bytes=68, overlap=mode != "serial", tp_shards=sharded)
    monkeypatch.setattr(trainer, "_weight_backend", backend, raising=False)
    receiver = Receiver()
    receiver.bind_weight_backend(WeightSync(landing))
    # LocalPeerClient resolves the receiver protocol dynamically, as the Ray peer does.
    peer: Any = LocalPeerClient(invoke)
    weight_sync.weight_sync(peer, trainer)
    detail = messages.pop()
    assert detail["controller_wall_s"] == committed[0] != round(committed[0], 6)
    assert detail["transport"] == "nixl" and "ipc_pack_total" not in detail
    assert detail["version"] == receiver._weight_version == trainer.iteration()
    if sharded:
        assert detail["tp_negotiation"]["max_s"] == 64
    else:
        assert "tp_negotiation" not in detail
    assert len(synced) == 2  # Only the existing one consumer_done fence per received bucket.
    # First bucket: 60 B (or projected 20 B) and 8 B, independently padded to 16 B. Second: 24 B.
    assert [row["meta"]["staged_bytes"] for row in detail["bucket"]] == [80, 32]
    assert detail["planned_bytes"] == 112
    assert detail["producer"][0]["published_bytes"] == published == ([48, 32] if sharded else [80, 32])
    assert detail["receiver"]["lane"][0]["received_bytes"] == published
    assert detail["wire_bytes"] == detail["published_bytes"] == sum(published)
    assert detail["fsdp_gather_gpu_total"]["max_s"] == 2
    assert detail["producer"][0]["tp_projection_gpu_s"] == ([2, 2] if sharded else [None, None])
    assert detail["bucket"][0]["gather_gpu"]["max_s"] == (3 if mode == "slot" else 1)
    assert detail["receiver"]["nixl_fetch_total"]["max_s"] == 16
    assert detail["receiver"]["fetch_total"]["max_s"] == 48
    assert detail["receiver"]["sink_total"]["max_s"] == 64
    for name, source in model.state_dict().items():
        expected = source[1:2] if sharded and name == "a" else source
        torch.testing.assert_close(received[name].view_as(expected), expected)

    # A larger-than-declared RDT result still carves successfully. Measuring the plan instead would hide it.
    ray.get = lambda ref: [torch.cat([get(ref)[0], torch.zeros(16, dtype=torch.uint8)])]
    weight_sync.weight_sync(peer, trainer)
    mismatch = messages.pop()
    assert "tp_negotiation" not in mismatch  # the negotiated plan is reused
    assert mismatch["receiver"]["lane"][0]["received_bytes"] == [size + 16 for size in published[-2:]]
    assert "wire_bytes" not in mismatch

    def failed_get(ref: dict) -> None:
        raise OSError("RDT read failed")

    ray.get = failed_get
    with pytest.raises(OSError, match="RDT read failed"):
        weight_sync.weight_sync(peer, trainer)
    assert receiver.weight_apply_timing() is None and not messages


def test_native_profile_excludes_control_and_between_bucket_gaps(monkeypatch: pytest.MonkeyPatch) -> None:
    elapsed = 0.0
    reports: list[dict] = []
    sources = [weights.weight_names_digest([name]) for name in ("a", "b")]
    receipt = dict(fence="f", buckets=[(digest, digest) for digest in sources], live=sources, missing=[])

    def spend(seconds: float) -> None:
        nonlocal elapsed
        elapsed += seconds

    def rpc(method: str, **kwargs: Any) -> list[Any]:
        spend(3 if method == "posttrain_load_shard_bucket" else 100)
        if method == "posttrain_load_shard_bucket":
            return [0, 1]
        return [dict(receipt, rank=i) for i in range(2)] if method == "posttrain_weight_receipt" else [True, True]

    monkeypatch.setattr(weights, "time", SimpleNamespace(perf_counter=lambda: elapsed))
    monkeypatch.setattr(logger, "info", lambda message, body: reports.append(json.loads(body)))
    with closing(weights.EngineControl("http://local", tensor_parallel_size=2)) as engine:
        engine._native = SimpleNamespace(
            init_weight_transfer_engine=lambda info: spend(100),
            start_weight_update=lambda: spend(1),
            update_weights=lambda info: spend(2),
            finish_weight_update=lambda version: spend(4),
        )
        monkeypatch.setattr(engine, "rpc", rpc)
        monkeypatch.setattr(engine, "reset_prefix_cache", lambda: spend(100))
        for version, enabled in enumerate(("true", "1", "1")):
            monkeypatch.setenv(weight_sync.WEIGHT_SYNC_TIMING_ENV, enabled)
            engine.start(True, "f", None)
            for _ in sources:
                spend(100)
                engine.load_bucket([{}, {}] if version == 2 else {}, sharded=version == 2)
            engine.finish(version, "f", sources, None)
    assert [row["version"] for row in reports] == [1, 2]
    for row, load in zip(reports, (2, 3), strict=True):
        assert row["engine"] == "http://local" and row["tp_size"] == 2
        assert row["start_s"] == 1 and row["finish_s"] == 4
        assert row["bucket_load_s"] == [load, load] and row["load_s"] == 2 * load
