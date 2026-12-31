# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Scale, concurrency, caching, and fail-closed tests for proxy-0 TP shard negotiation."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import httpx
import pytest
from fastapi import FastAPI

from cosmos_framework.posttrain.comm.weight_shards import (
    SHARD_PLAN_DIGEST_KEY,
    WeightShardPlan,
    shard_plan_digest,
)
from cosmos_framework.posttrain.comm.weight_transfer import WEIGHT_SYNC_TIMING_ENV
from cosmos_framework.posttrain.roles.rollout.serving import publication as publication_mod
from cosmos_framework.posttrain.roles.rollout.serving.config import ServingConfig
from cosmos_framework.posttrain.roles.rollout.serving.publication import (
    WeightPublication,
    _accepts_gzip,
    install_weight_routes,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _make_publication(num_replicas: int, tp_size: int = 8, *, layout: Any = None) -> WeightPublication:
    admission: dict[str, Any] = {"open": False, "weight_version": None, "failed": False}
    proxy = SimpleNamespace(
        admin_token="admin",
        config=SimpleNamespace(
            tokenizer_path="model",
            tensor_parallel_size=tp_size,
            weight_update_mode="session_drain",
            control_timeout=ServingConfig.control_timeout,
            update_timeout=ServingConfig.update_timeout,
            speculative_draft=ServingConfig.speculative_draft,
            speculative_draft_unloaded=ServingConfig.speculative_draft_unloaded,
        ),
        pool=SimpleNamespace(urls=[f"http://engine-{i}" for i in range(num_replicas)]),
        admission=admission,
        family=SimpleNamespace(
            unserved_checkpoint_prefixes=(),
            fp32_buffer_suffixes=(),
            tp_weight_layout=layout,
        ),
        publication_failure_of=lambda _state: None,
        fail_session_gate=Mock(),
    )
    pub = WeightPublication(proxy, "private")  # type: ignore[arg-type]
    pub.phase = "suspended"
    pub.fence = "fence-0"
    return pub


def _make_plan_and_entries(
    tp_size: int = 8, num_layers: int = 2, num_experts: int = 8
) -> tuple[list[list[tuple[str, tuple[int, ...], str]]], list[dict[str, dict[str, Any]]]]:
    full_plan: list[list[tuple[str, tuple[int, ...], str]]] = []
    for layer in range(num_layers):
        prefix = f"model.language_model.layers.{layer}"
        full_plan.append(
            [
                (f"{prefix}.self_attn.qkv_proj.weight", (tp_size * 4, 16), "torch.bfloat16"),
                (f"{prefix}.mlp.experts.down_proj", (num_experts, 16, tp_size * 4), "torch.bfloat16"),
            ]
        )
    entries_by_rank: list[dict[str, dict[str, Any]]] = []
    for rank in range(tp_size):
        entries: dict[str, dict[str, Any]] = {}
        for layer in range(num_layers):
            prefix = f"model.language_model.layers.{layer}"
            entries[f"{prefix}.self_attn.qkv_proj.weight"] = {
                "shape": [tp_size * 4, 16],
                "dtype": "torch.bfloat16",
                "parts": [{"ops": [["narrow", [0, rank * 4, 4], []]], "shape": [4, 16]}],
            }
            entries[f"{prefix}.mlp.experts.down_proj"] = {
                "shape": [num_experts, 16, tp_size * 4],
                "dtype": "torch.bfloat16",
                "parts": [
                    {
                        "ops": [["unbind", [0], []], ["__getitem__", [e], []], ["narrow", [1, rank * 4, 4], []]],
                        "shape": [16, 4],
                    }
                    for e in range(num_experts)
                ],
            }
        entries_by_rank.append(entries)
    return full_plan, entries_by_rank


def test_accepts_gzip_header_parsing() -> None:
    assert _accepts_gzip("gzip, deflate, br")
    assert _accepts_gzip("br;q=1.0, gzip;q=0.5")
    assert not _accepts_gzip("gzip;q=0, identity")
    assert not _accepts_gzip("identity")
    assert not _accepts_gzip("")


def test_negotiate_uses_control_executor_deduplicates_work_and_runs_followers_concurrently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    num_replicas = 96
    tp_size = 8
    full_plan, plans = _make_plan_and_entries(tp_size=tp_size, num_layers=2, num_experts=8)
    expected_digests = [shard_plan_digest(p) for p in plans]
    monkeypatch.setenv(WEIGHT_SYNC_TIMING_ENV, "1")

    wire_calls = 0
    real_wire_plan = WeightShardPlan.wire_plan

    def counting_wire_plan(self: WeightShardPlan, plan: list[Any]) -> list[Any]:
        nonlocal wire_calls
        wire_calls += 1
        return real_wire_plan(self, plan)

    coverage_calls = 0
    real_tp_coverage = publication_mod.tp_coverage

    def counting_tp_coverage(*args: Any, **kwargs: Any) -> dict[str, Any]:
        nonlocal coverage_calls
        coverage_calls += 1
        return real_tp_coverage(*args, **kwargs)

    monkeypatch.setattr(WeightShardPlan, "wire_plan", counting_wire_plan)
    monkeypatch.setattr(publication_mod, "tp_coverage", counting_tp_coverage)

    def layout(name: str) -> tuple[str, bool]:
        return ("routed_experts.down_proj" if "experts" in name else "attn.qkv_proj", True)

    with closing(_make_publication(num_replicas, tp_size=tp_size, layout=layout)) as pub:
        pub.plan = full_plan
        pub.mode = "retract"
        trace_barrier = threading.Barrier(num_replicas, timeout=10.0)
        seen_uuids: dict[int, list[str]] = {}
        seen_args_len: dict[int, int] = {}
        lock = threading.Lock()

        def make_rpc(replica_idx: int) -> Any:
            def rpc(method: str, timeout: float | None = None, *, args: tuple[Any, ...] = ()) -> list[Any]:
                del timeout
                assert method == "posttrain_plan_weight_shards"
                with lock:
                    seen_uuids[replica_idx] = list(args[1])
                    seen_args_len[replica_idx] = len(args)
                # All 95 followers must trace alongside the leader on _control_executor (not capped at 32).
                trace_barrier.wait()
                if len(args) == 4:
                    assert args[3] is True
                    return [{SHARD_PLAN_DIGEST_KEY: d} for d in expected_digests]
                return plans

            return rpc

        for idx, replica in enumerate(pub.replicas):
            monkeypatch.setattr(replica.engine, "rpc", make_rpc(idx))

        async def exercise() -> list[Any]:
            # Cap default executor to 1 worker: negotiation must use _control_executor exclusively.
            default_pool = ThreadPoolExecutor(max_workers=1)
            asyncio.get_running_loop().set_default_executor(default_pool)
            try:
                tasks = [
                    asyncio.create_task(
                        pub.apply(
                            idx,
                            "negotiate",
                            {
                                "fence": pub.fence,
                                "plan": full_plan,
                                "gpu_uuids": [f"gpu-{idx}-{rank}" for rank in range(tp_size)],
                            },
                        )
                    )
                    for idx in range(num_replicas)
                ]
                return list(await asyncio.gather(*tasks))
            finally:
                default_pool.shutdown(wait=True)

        results = asyncio.run(exercise())

        assert len(seen_uuids) == num_replicas
        for idx in range(num_replicas):
            assert seen_uuids[idx] == [f"gpu-{idx}-{rank}" for rank in range(tp_size)]
            assert results[idx] == plans
            assert pub.replicas[idx].shard_buckets is not None
            assert pub.replicas[idx].coverage is not None
        assert list(seen_args_len.values()).count(3) == 1
        assert list(seen_args_len.values()).count(4) == num_replicas - 1
        # wire_plan and tp_coverage ran once per TP rank (leader only), never repeated across replicas.
        assert wire_calls == tp_size
        assert coverage_calls == tp_size
        # Large cached payload released after the final replica completed.
        assert pub._shard_cache is not None
        assert pub._shard_cache.plans is None
        assert pub._shard_cache.response_bytes is None
        assert pub._shard_cache.gzip_bytes is None


def test_negotiate_http_route_serves_cached_raw_and_gzip_bytes_at_96_replicas(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    num_replicas = 96
    tp_size = 8
    full_plan, plans = _make_plan_and_entries(tp_size=tp_size, num_layers=6, num_experts=32)
    json_plan = [[[name, list(shape), dtype] for name, shape, dtype in bucket] for bucket in full_plan]
    expected_digests = [shard_plan_digest(p) for p in plans]

    wire_calls = 0
    real_wire_plan = WeightShardPlan.wire_plan

    def counting_wire_plan(self: WeightShardPlan, plan: list[Any]) -> list[Any]:
        nonlocal wire_calls
        wire_calls += 1
        return real_wire_plan(self, plan)

    monkeypatch.setattr(WeightShardPlan, "wire_plan", counting_wire_plan)

    with closing(_make_publication(num_replicas, tp_size=tp_size)) as pub:
        pub.plan = json_plan

        def make_rpc() -> Any:
            def rpc(method: str, timeout: float | None = None, *, args: tuple[Any, ...] = ()) -> list[Any]:
                del method, timeout
                if len(args) == 4 and args[3] is True:
                    return [{SHARD_PLAN_DIGEST_KEY: d} for d in expected_digests]
                return plans

            return rpc

        for replica in pub.replicas:
            monkeypatch.setattr(replica.engine, "rpc", make_rpc())

        app = FastAPI()
        pub.proxy.weights = pub
        app.state.proxy = pub.proxy
        install_weight_routes(app)

        async def exercise() -> tuple[float, list[httpx.Response]]:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://proxy-0",
                headers={"Authorization": "Bearer private"},
            ) as client:
                started = time.perf_counter()
                tasks = [
                    client.post(
                        f"/admin/weights/replicas/{idx}/negotiate",
                        json={
                            "fence": pub.fence,
                            "plan": json_plan,
                            "gpu_uuids": [f"gpu-{idx}-{r}" for r in range(tp_size)],
                        },
                        headers={"Accept-Encoding": "gzip" if idx % 2 == 0 else "identity"},
                    )
                    for idx in range(num_replicas)
                ]
                responses = list(await asyncio.gather(*tasks))
                return time.perf_counter() - started, responses

        elapsed_s, responses = asyncio.run(exercise())

        assert len(responses) == num_replicas
        for idx, resp in enumerate(responses):
            assert resp.status_code == 200, f"replica {idx} returned {resp.status_code}: {resp.text}"
            if idx % 2 == 0:
                assert resp.headers.get("content-encoding") == "gzip"
            else:
                assert "content-encoding" not in resp.headers
            assert resp.json() == plans
        assert wire_calls == tp_size
        assert elapsed_s < 10.0, f"96-replica HTTP negotiation took {elapsed_s:.2f}s"


@pytest.mark.parametrize(
    ("mode", "error_match"),
    [
        ("identical_full_reordered", None),
        ("divergent_full", "differs across rollout replicas"),
        ("wrong_digest_receipt", "digest mismatch"),
        ("corrupt_full_dtype", "source metadata differs"),
    ],
    ids=["identical_full_reordered", "divergent_full", "wrong_digest_receipt", "corrupt_full_dtype"],
)
def test_negotiate_follower_compatibility_and_mismatch_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    error_match: str | None,
) -> None:
    tp_size = 2
    full_plan, plans = _make_plan_and_entries(tp_size=tp_size, num_layers=1, num_experts=2)
    with closing(_make_publication(2, tp_size=tp_size)) as pub:
        pub.plan = full_plan
        monkeypatch.setattr(pub.replicas[0].engine, "rpc", Mock(return_value=plans))

        if mode == "identical_full_reordered":
            # Same semantic entries with reversed key order must produce the identical canonical digest.
            follower_reply: list[Any] = [dict(reversed(list(p.items()))) for p in plans]
        elif mode == "divergent_full":
            alt = json.loads(json.dumps(plans))
            first_key = next(iter(alt[1]))
            alt[1][first_key]["parts"] = []
            follower_reply = alt
        elif mode == "wrong_digest_receipt":
            follower_reply = [{SHARD_PLAN_DIGEST_KEY: shard_plan_digest(plans[0])}, {SHARD_PLAN_DIGEST_KEY: "0" * 64}]
        else:
            corrupt = json.loads(json.dumps(plans))
            first_key = next(iter(corrupt[1]))
            corrupt[1][first_key]["dtype"] = "torch.float16"
            follower_reply = corrupt

        monkeypatch.setattr(pub.replicas[1].engine, "rpc", Mock(return_value=follower_reply))

        async def exercise() -> list[Any]:
            leader_res = await pub.apply(
                0, "negotiate", {"fence": pub.fence, "plan": full_plan, "gpu_uuids": ["a", "b"]}
            )
            follower_res = await pub.apply(
                1, "negotiate", {"fence": pub.fence, "plan": full_plan, "gpu_uuids": ["c", "d"]}
            )
            return [leader_res, follower_res]

        if error_match is None:
            res0, res1 = asyncio.run(exercise())
            assert res0 == plans and res1 == plans
            assert pub.phase == "suspended"
            assert pub.replicas[1].shard_buckets == pub.replicas[0].shard_buckets
        else:
            with pytest.raises(ValueError, match=error_match):
                asyncio.run(exercise())
            assert pub.phase == "failed"
            assert pub.replicas[1].phase == "failed"


@pytest.mark.parametrize("decliner", ["leader", "follower"])
def test_negotiate_decline_fails_closed_for_all_replicas(monkeypatch: pytest.MonkeyPatch, decliner: str) -> None:
    tp_size = 2
    full_plan, plans = _make_plan_and_entries(tp_size=tp_size, num_layers=1, num_experts=2)
    with closing(_make_publication(2, tp_size=tp_size)) as pub:
        pub.plan = full_plan
        r0_rpc = Mock(return_value=[None, None] if decliner == "leader" else plans)
        receipts = [{SHARD_PLAN_DIGEST_KEY: shard_plan_digest(p)} for p in plans]
        r1_rpc = Mock(return_value=[None, receipts[1]] if decliner == "follower" else receipts)
        monkeypatch.setattr(pub.replicas[0].engine, "rpc", r0_rpc)
        monkeypatch.setattr(pub.replicas[1].engine, "rpc", r1_rpc)

        async def exercise() -> tuple[Any, Any]:
            res0 = await pub.apply(0, "negotiate", {"fence": pub.fence, "plan": full_plan, "gpu_uuids": ["a", "b"]})
            res1 = await pub.apply(1, "negotiate", {"fence": pub.fence, "plan": full_plan, "gpu_uuids": ["c", "d"]})
            return res0, res1

        res0, res1 = asyncio.run(exercise())
        # Every replica still ran its engine-side planning RPC.
        assert r0_rpc.call_count == 1
        assert r1_rpc.call_count == 1
        assert pub._shard_declined is True
        if decliner == "leader":
            assert res0 is None and res1 is None
        else:
            assert res0 == plans and res1 is None

        # Even replica 0 cannot load a sharded bucket once any replica declined.
        pub.replicas[0].phase = "loading"
        pub.replicas[0].expected = len(full_plan)
        with pytest.raises(ValueError, match="no TP shard plan was negotiated"):
            asyncio.run(
                pub.apply(
                    0,
                    "bucket",
                    {"fence": pub.fence, "index": 0, "sharded": True, "update_info": [{}, {}]},
                )
            )
        assert pub.phase == "failed"


def test_negotiate_leader_rpc_failure_unblocks_and_fails_waiting_followers(monkeypatch: pytest.MonkeyPatch) -> None:
    tp_size = 2
    full_plan, _ = _make_plan_and_entries(tp_size=tp_size, num_layers=1, num_experts=2)
    with closing(_make_publication(3, tp_size=tp_size)) as pub:
        pub.plan = full_plan
        entered = threading.Event()
        release = threading.Event()

        def failing_leader(*args: Any, **kwargs: Any) -> list[Any]:
            del args, kwargs
            entered.set()
            assert release.wait(5.0)
            raise RuntimeError("GPU UUID mismatch on replica 0")

        follower_rpc = Mock(return_value=[{SHARD_PLAN_DIGEST_KEY: "0" * 64}] * tp_size)
        monkeypatch.setattr(pub.replicas[0].engine, "rpc", failing_leader)
        monkeypatch.setattr(pub.replicas[1].engine, "rpc", follower_rpc)
        monkeypatch.setattr(pub.replicas[2].engine, "rpc", follower_rpc)

        async def exercise() -> list[Any]:
            t0 = asyncio.create_task(
                pub.apply(0, "negotiate", {"fence": pub.fence, "plan": full_plan, "gpu_uuids": ["a", "b"]})
            )
            await asyncio.to_thread(entered.wait, 5.0)
            t1 = asyncio.create_task(
                pub.apply(1, "negotiate", {"fence": pub.fence, "plan": full_plan, "gpu_uuids": ["c", "d"]})
            )
            t2 = asyncio.create_task(
                pub.apply(2, "negotiate", {"fence": pub.fence, "plan": full_plan, "gpu_uuids": ["e", "f"]})
            )
            await asyncio.sleep(0)
            release.set()
            return list(await asyncio.gather(t0, t1, t2, return_exceptions=True))

        outcomes = asyncio.run(exercise())
        assert isinstance(outcomes[0], RuntimeError)
        assert isinstance(outcomes[1], Exception)
        assert isinstance(outcomes[2], Exception)
        assert pub.phase == "failed"
        assert follower_rpc.call_count == 2
        assert all(r.shard_buckets is None and not r.busy for r in pub.replicas)


def test_worker_extension_digest_mode_still_verifies_uuid_and_installs_local_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types

    from cosmos_framework.posttrain.comm import weight_shards
    from cosmos_framework.posttrain.roles.rollout.serving.weight_extension import PosttrainWeightExtension

    class Qwen3VLForConditionalGeneration:
        pass

    traced_entries = {"w": {"shape": [4, 2], "dtype": "torch.bfloat16", "parts": [{"ops": [], "shape": [2, 2]}]}}
    traced_plan = WeightShardPlan(traced_entries)
    expected_digest = shard_plan_digest(traced_entries)

    fake_vllm = types.ModuleType("vllm")
    fake_dist = types.ModuleType("vllm.distributed")
    fake_dist.get_tensor_model_parallel_rank = lambda: 1  # type: ignore[attr-defined]
    fake_dist.get_tensor_model_parallel_world_size = lambda: 2  # type: ignore[attr-defined]
    fake_logger = types.ModuleType("vllm.logger")
    fake_logger.init_logger = lambda _name: Mock()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm.distributed", fake_dist)
    monkeypatch.setitem(sys.modules, "vllm.logger", fake_logger)

    import torch

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _dev: SimpleNamespace(uuid="gpu-1"))

    trace_calls = 0

    def fake_trace(model: Any, plan: list[Any], *, reload: Any) -> WeightShardPlan:
        nonlocal trace_calls
        del model, plan, reload
        trace_calls += 1
        return traced_plan

    monkeypatch.setattr(weight_shards, "trace_weight_shards", fake_trace)

    def make_worker() -> PosttrainWeightExtension:
        worker = PosttrainWeightExtension()
        worker.vllm_config = SimpleNamespace(
            parallel_config=SimpleNamespace(
                enable_eplb=False, enable_expert_parallel=False, pipeline_parallel_size=1, nnodes=1
            ),
            quant_config=None,
        )
        worker.model_runner = SimpleNamespace(get_model=lambda: Qwen3VLForConditionalGeneration())
        return worker

    plan = [[("w", (4, 2), "torch.bfloat16")]]

    # 1. The default leader call returns full entries.
    w1 = make_worker()
    assert json.loads(w1.posttrain_plan_weight_shards(plan, ["gpu-0", "gpu-1"])) == traced_entries
    assert w1._posttrain_shard_plan is traced_plan
    assert w1._posttrain_shard_reload is not None

    # 2. A follower traces and installs local state before returning its independently computed digest.
    w2 = make_worker()
    reply = json.loads(w2.posttrain_plan_weight_shards(plan, ["gpu-0", "gpu-1"], digest_only=True))
    assert reply == {SHARD_PLAN_DIGEST_KEY: expected_digest}
    assert w2._posttrain_shard_plan is traced_plan
    assert w2._posttrain_shard_reload is not None

    # 3. A wrong GPU UUID still declines (returns None) even in digest-only mode.
    w3 = make_worker()
    assert json.loads(w3.posttrain_plan_weight_shards(plan, ["gpu-1", "gpu-0"], digest_only=True)) is None
    assert w3._posttrain_shard_plan is None

    assert trace_calls == 2


def test_concurrent_gzip_followers_compress_once_when_leader_is_uncompressed(monkeypatch: pytest.MonkeyPatch) -> None:
    """When the leader asks for plain JSON, concurrent gzip followers share one compression pass."""
    num_replicas = 8
    tp_size = 2
    pub = _make_publication(num_replicas, tp_size=tp_size)
    plan, rank_plans = _make_plan_and_entries(tp_size=tp_size, num_layers=1, num_experts=4)
    pub.plan = plan
    digests = [shard_plan_digest(p) for p in rank_plans]

    for replica in pub.replicas:

        def make_rpc() -> Any:
            def fake_rpc(method: str, *, timeout: float | None = None, args: tuple[Any, ...] = ()) -> list[Any]:
                del timeout
                assert method == "posttrain_plan_weight_shards"
                if len(args) == 4 and args[3] is True:
                    return [{SHARD_PLAN_DIGEST_KEY: d} for d in digests]
                return rank_plans

            return fake_rpc

        monkeypatch.setattr(replica.engine, "rpc", make_rpc())

    compress_calls = 0
    compress_entered = threading.Event()
    allow_compress_finish = threading.Event()
    real_compress = publication_mod.gzip.compress

    def counting_compress(data: bytes, compresslevel: int = 9, **kwargs: Any) -> bytes:
        nonlocal compress_calls
        compress_calls += 1
        compress_entered.set()
        assert allow_compress_finish.wait(timeout=5.0)
        return real_compress(data, compresslevel=compresslevel, **kwargs)

    monkeypatch.setattr(publication_mod.gzip, "compress", counting_compress)

    async def run() -> None:
        fence = pub.fence
        # Leader negotiates without gzip (accepts_gzip=False)
        r0 = await pub.apply(
            0,
            "negotiate",
            {"fence": fence, "plan": plan, "gpu_uuids": ["g0", "g1"]},
            raw_response=True,
            accepts_gzip=False,
        )
        assert isinstance(r0, publication_mod.Response)
        assert r0.headers.get("Content-Encoding") is None
        # All 7 followers negotiate concurrently with accepts_gzip=True
        tasks = [
            asyncio.create_task(
                pub.apply(
                    idx,
                    "negotiate",
                    {"fence": fence, "plan": plan, "gpu_uuids": [f"g{idx}-0", f"g{idx}-1"]},
                    raw_response=True,
                    accepts_gzip=True,
                )
            )
            for idx in range(1, num_replicas)
        ]
        # Wait until the first follower holds encode_lock inside gzip.compress and the others queue on it.
        await asyncio.to_thread(compress_entered.wait, 5.0)
        allow_compress_finish.set()
        replies = await asyncio.gather(*tasks)
        for rep in replies:
            assert isinstance(rep, publication_mod.Response)
            assert rep.headers.get("Content-Encoding") == "gzip"
            assert json.loads(publication_mod.gzip.decompress(bytes(rep.body))) == rank_plans

    with closing(pub):
        asyncio.run(run())

    assert compress_calls == 1
