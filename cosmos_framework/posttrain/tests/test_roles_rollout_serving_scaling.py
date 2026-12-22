# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Tests for single-turn GRPO serving scaling (frontend sizing, SharedEngineLoad, UDS/SO_REUSEPORT, stateless SSE)."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import struct
import tempfile
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import pytest
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

from cosmos_framework.posttrain.data.packer.decoder_only_llm import DecoderOnlyLLMDataPacker
from cosmos_framework.posttrain.roles.rollout.serving.config import (
    ServiceHandle,
    single_turn_frontend_sizing,
)
from cosmos_framework.posttrain.roles.rollout.serving.engines import EnginePool
from cosmos_framework.posttrain.roles.rollout.serving.families import SingleTurn
from cosmos_framework.posttrain.roles.rollout.serving.forwarder import Forwarder
from cosmos_framework.posttrain.roles.rollout.serving.prepared_prompt import (
    PreparedPromptMiddleware,
    PreparedPromptPool,
)
from cosmos_framework.posttrain.roles.rollout.serving.processes import proxy_listener
from cosmos_framework.posttrain.roles.rollout.serving.sessions import Session
from cosmos_framework.posttrain.roles.rollout.serving.sharding import SharedAdmission, SharedEngineLoad, session_owner
from cosmos_framework.posttrain.roles.rollout.serving.single_turn import (
    _is_media_free_obs,
    _plan_draw,
    generate_single_turn,
)
from cosmos_framework.posttrain.roles.rollout.serving.types import (
    SINGLE_TURN_ENDPOINT,
    SINGLE_TURN_STREAM_HEADER,
)
from cosmos_framework.posttrain.schema import ObsBundle
from cosmos_framework.posttrain.tests.helpers.agent_proxy import (
    AgentModel,
    load_agent_model,
    proxy_harness,
)
from cosmos_framework.posttrain.tests.helpers.agent_proxy import (
    agent_model as agent_model,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@asynccontextmanager
async def _serve_app(app: FastAPI, *, uds: str | None = None) -> AsyncIterator[int | str]:
    """Run ``app`` on a loopback TCP port or UDS socket for the duration of a test block."""
    if uds is not None:
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        listener.bind(uds)
        listener.listen(128)
        endpoint: int | str = uds
    else:
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.bind(("127.0.0.1", 0))
        endpoint = listener.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning", access_log=False, lifespan="off"))
    task = asyncio.create_task(server.serve(sockets=[listener]))
    while not server.started:
        await asyncio.sleep(0.01)
    try:
        yield endpoint
    finally:
        server.should_exit = True
        await task


@pytest.mark.parametrize(
    ("replicas", "total_concurrent", "cores", "proxy", "expected"),
    [
        (2, 256, 144, {}, (1, 1)),
        (16, 2048, 144, {}, (4, 2)),
        (64, 8192, 144, {}, (16, 8)),
        (64, 8192, 8, {}, (1, 1)),
        (64, 8192, 7, {}, (1, 1)),
        (64, 8192, 144, {"processes": 1}, (1, 1)),
        (64, 8192, 144, {"processes": 12, "forwarder_processes": 4}, (12, 4)),
    ],
)
def test_single_turn_frontend_sizing(
    replicas: int, total_concurrent: int, cores: int, proxy: dict[str, object], expected: tuple[int, int]
) -> None:
    assert (
        single_turn_frontend_sizing(proxy, replicas=replicas, total_concurrent=total_concurrent, cores=cores)
        == expected
    )


def test_shared_engine_load_balance_kv_penalty_and_staleness() -> None:
    with tempfile.TemporaryFile(dir="/dev/shm") as shm:
        fd = shm.fileno()
        SharedEngineLoad.initialize(fd, num_engines=4, max_num_seqs=128)
        worker_a = SharedEngineLoad(fd, num_engines=4, max_num_seqs=128)
        worker_b = SharedEngineLoad(fd, num_engines=4, max_num_seqs=128)

        chosen = [worker_a.acquire(1) if i % 2 == 0 else worker_b.acquire(1) for i in range(16)]
        in_flight, _, kv_fresh = worker_a.snapshot()
        assert in_flight == [4, 4, 4, 4] and not kv_fresh
        for idx in chosen:
            worker_b.release(idx, 1)
        assert worker_a.snapshot()[0] == [0, 0, 0, 0]

        # KV pressure >0.70 diverts new work while staying strictly monotonic across high-KV engines.
        worker_a.acquire(16, replica=0)
        worker_a.acquire(16, replica=1)
        worker_a.update_kv([0.88, 0.15, 0.90, 0.95])
        assert worker_b.snapshot()[2] is True
        assert worker_b.acquire(16, healthy=[0, 1]) == 1
        assert worker_b.acquire(32, healthy=[2, 3]) == 2
        assert worker_b.acquire(32, healthy=[2, 3]) == 3

        # Partial /metrics scrape failure (None) clears that slot's KV penalty instead of pinning stale KV.
        worker_a.update_kv([None, 0.95, 0.90, 0.95])
        _, kv_ratios, fresh = worker_b.snapshot()
        assert fresh and kv_ratios[0] == 0.0 and kv_ratios[1] == pytest.approx(0.95, abs=1e-3)
        assert worker_b.acquire(1, healthy=[0, 1]) == 0

        # Global KV staleness (> KV_STALE_MS) degrades cleanly back to pure in-flight count.
        stale_ms = max(1, int(time.monotonic() * 1000) - SharedEngineLoad.KV_STALE_MS - 1000)
        os.pwrite(fd, struct.pack("!q", stale_ms), 8)
        assert worker_b.snapshot()[2] is False
        assert worker_b.acquire(1, healthy=[0, 3]) == 0


def test_prepared_prompt_pool_reserves_siblings_and_never_leaks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_API_KEY", "secret")

    async def run() -> None:
        fail_upload = False

        async def fake_prepare(request: Request, *_: object) -> dict:
            await request.body()
            if fail_upload:
                raise RuntimeError("simulated renderer crash")
            return {"features": None, "prompt_token_ids": [1, 2, 3]}

        monkeypatch.setattr(PreparedPromptMiddleware, "_prepare", staticmethod(fake_prepare))
        app = FastAPI()
        app.add_middleware(PreparedPromptMiddleware)
        load = SharedEngineLoad(None, num_engines=3, max_num_seqs=64)
        urls = ("http://e0", "http://e1", "http://e2")

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app, raise_app_exceptions=False),
            headers={"Authorization": "Bearer secret"},
        ) as client:
            pool = EnginePool(client, urls, "main", 30.0, single_turn=True)
            pool.workers = {f"w{i}": u for i, u in enumerate(urls)}
            pool.url_to_worker_id = {u: f"w{i}" for i, u in enumerate(urls)}
            prompts = PreparedPromptPool(pool, load_tracker=load)

            keys = [f"{i:032x}" for i in range(3)]
            owners = [(await prompts.register(key, b"msgpack", siblings=16)).worker for key in keys]
            assert set(owners) == set(urls) and load.snapshot()[0] == [16, 16, 16]

            for _ in range(5):
                prompts.consume_one(keys[0])
            idx0 = urls.index(owners[0])
            assert load.snapshot()[0][idx0] == 11
            await prompts.release(keys[0])
            assert load.snapshot()[0][idx0] == 0

            fail_upload = True
            with pytest.raises(httpx.HTTPStatusError):
                await prompts.register("f" * 32, b"msgpack", siblings=8)
            assert load.snapshot()[0][idx0] == 0

            # A failed worker DELETE must keep ownership for retry while releasing load once.
            real_delete = client.delete
            idx1 = urls.index(owners[1])
            fail_delete = True

            async def flaky_delete(*args: object, **kwargs: object) -> httpx.Response:
                if fail_delete:
                    raise httpx.ConnectError("transient disconnect during DELETE")
                return await real_delete(*args, **kwargs)

            monkeypatch.setattr(client, "delete", flaky_delete)
            with pytest.raises(httpx.ConnectError):
                await prompts.release(keys[1])
            assert keys[1] in prompts._registrations
            assert load.snapshot()[0][idx1] == 0

            fail_delete = False
            await prompts.close()
            assert not prompts._registrations
            assert load.snapshot()[0] == [0, 0, 0]

    asyncio.run(run())


def test_forwarder_uds_and_reuse_port_routing(tmp_path: Path) -> None:
    async def run() -> None:
        hits: dict[int, int] = {0: 0, 1: 0}

        def make_worker_app(idx: int) -> FastAPI:
            app = FastAPI()

            @app.get("/health")
            async def _health() -> dict[str, str]:
                return {"status": "ok"}

            @app.post(SINGLE_TURN_ENDPOINT)
            async def _st(request: Request) -> StreamingResponse:
                hits[idx] += 1
                pid = request.headers.get("x-posttrain-prompt-id", "")

                async def gen() -> AsyncIterator[bytes]:
                    yield f"data: {idx}:{pid}\n\n".encode()

                return StreamingResponse(gen(), media_type="text/event-stream")

            return app

        with tempfile.TemporaryDirectory(dir="/tmp", prefix="pt-uds-") as sock_dir:
            s0, s1 = str(Path(sock_dir) / "w0.sock"), str(Path(sock_dir) / "w1.sock")
            async with _serve_app(make_worker_app(0), uds=s0), _serve_app(make_worker_app(1), uds=s1):
                sockets = [s0, s1]
                l1 = proxy_listener("127.0.0.1", 0, reuse_port=True)
                port = l1.getsockname()[1]
                # Supervisor bind (allow_existing=False) must reject an occupied explicit port.
                with pytest.raises(OSError):
                    proxy_listener("127.0.0.1", port, reuse_port=True)
                l2 = proxy_listener("127.0.0.1", port, reuse_port=True, allow_existing=True)
                f1, f2 = await Forwarder(sockets).start(l1), await Forwarder(sockets).start(l2)
                try:
                    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}") as client:
                        assert (await client.get("/health")).status_code == 200
                        for _ in range(12):
                            r = await client.post(
                                SINGLE_TURN_ENDPOINT,
                                headers={
                                    "Authorization": "Bearer admin",
                                    SINGLE_TURN_STREAM_HEADER: "stream",
                                    "Connection": "close",
                                },
                                json={},
                            )
                            assert r.status_code == 200
                        assert hits[0] > 0 and hits[1] > 0

                        prompt_id = "0" * 31 + "1"
                        expected_owner = session_owner(prompt_id, 2)
                        for _ in range(4):
                            r = await client.post(
                                SINGLE_TURN_ENDPOINT,
                                headers={
                                    "Authorization": "Bearer admin",
                                    SINGLE_TURN_STREAM_HEADER: "stream",
                                    "X-Posttrain-Prompt-Id": prompt_id,
                                    "Connection": "close",
                                },
                                json={},
                            )
                            assert r.text.strip() == f"data: {expected_owner}:{prompt_id}"
                finally:
                    for front in (f1, f2):
                        front.close()
                        await front.wait_closed()

    asyncio.run(run())


def test_shared_admission_uds_endpoints_roundtrip() -> None:
    with tempfile.TemporaryFile(dir="/dev/shm") as f1, tempfile.TemporaryFile(dir="/dev/shm") as f2:
        g_ports = SharedAdmission(f1.fileno())
        g_ports.write(True, 7)
        g_ports.set_ports([10001, 10002])
        assert g_ports.endpoints(2) == (10001, 10002)

        g_uds = SharedAdmission(f2.fileno())
        g_uds.write(True, 7)
        g_uds.set_sockets(["/tmp/p0.sock", "/tmp/p1.sock"])
        assert g_uds.endpoints(2) == ("/tmp/p0.sock", "/tmp/p1.sock")


@pytest.mark.parametrize("routed", [False, True])
def test_stateless_single_turn_stream_e2e(agent_model: AgentModel, tmp_path: Path, routed: bool) -> None:
    async def run() -> None:
        packer = DecoderOnlyLLMDataPacker()
        packer.tokenizer = agent_model.tokenizer
        prompts = [
            ObsBundle(id=f"p{i}", representations={"prompt": f"Question {i}:", "images": [], "reference": "a"})
            for i in range(4)
        ]
        sampling = {"temperature": 0.85, "top_p": 0.9, "stop": ["</answer>"], "include_stop_str_in_output": True}

        async with (
            proxy_harness(
                agent_model,
                tmp_path,
                model_family=f"{SingleTurn.__module__}:SingleTurn",
                engines=2,
                weight_updates=True,
                sampling=sampling,
                routed_experts=routed,
            ) as harness,
            _serve_app(harness.app) as port,
        ):
            await harness.publish(4)
            proxy = harness.app.state.proxy
            handle = ServiceHandle(
                proxy_url=f"http://127.0.0.1:{port}",
                admin_token_file=proxy.config.admin_token_file,
                model="fixture",
                ready_file=str(tmp_path / "ready.json"),
                max_num_seqs=16,
            )
            trajectories = await asyncio.to_thread(
                generate_single_turn,
                handle,
                prompts,
                group=2,
                output=tmp_path / "out",
                sampling=sampling,
                weight_version=4,
                watch=None,
                max_concurrent=8,
                max_model_len=65536,
                rollout_packer=packer,
                expected_logprobs_mode="raw_logprobs",
            )
            assert len(trajectories) == len(harness.requests) == 8
            for request in harness.requests:
                params = request["sampling_params"]
                assert isinstance(params, dict)
                assert params["stop"] == ["</answer>"]
                assert params["include_stop_str_in_output"] is True
            assert not proxy.sessions and not proxy._inflight_single_turn
            assert proxy.load_tracker is not None and proxy.load_tracker.snapshot()[0] == [0, 0]
            for row in trajectories:
                (step,) = row.transitions
                assert step.policy_info["completion_text"] == harness.text
                assert step.policy_info["weight_version"] == 4
                if routed:
                    assert step.policy_info["rollout_routed_experts"].tolist() == harness.routing[0].tolist()

            # None-valued optional sampling/budget fields must fall back cleanly to proxy defaults.
            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}") as http:
                reply = await http.post(
                    SINGLE_TURN_ENDPOINT,
                    headers={"Authorization": f"Bearer {proxy.admin_token}", SINGLE_TURN_STREAM_HEADER: "stream"},
                    json={
                        "model": "fixture",
                        "prompt_token_ids": packer.tokenizer.encode("Defaults", add_special_tokens=True),
                        "purpose": "training",
                        "weight_version": 4,
                        "max_tokens": None,
                        "top_k": None,
                        "seed": None,
                        **sampling,
                    },
                )
                assert reply.status_code == 200

    asyncio.run(run())


def test_stateless_single_turn_weight_gate_and_client_cancel(agent_model: AgentModel, tmp_path: Path) -> None:
    async def run() -> None:
        sampling = {"temperature": 0.85, "top_p": 0.9}
        token_ids = agent_model.tokenizer.encode("Hold me", add_special_tokens=True)

        async with (
            proxy_harness(
                agent_model,
                tmp_path,
                model_family=f"{SingleTurn.__module__}:SingleTurn",
                engines=2,
                weight_updates=True,
                sampling=sampling,
            ) as harness,
            _serve_app(harness.app) as port,
        ):
            await harness.publish(4)
            proxy = harness.app.state.proxy
            headers = {"Authorization": f"Bearer {proxy.admin_token}", SINGLE_TURN_STREAM_HEADER: "stream"}
            body = {"model": "fixture", "prompt_token_ids": token_ids, "purpose": "training", **sampling}

            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}") as http:
                # 1. In-flight stateless request must block suspend() with 409 until drained.
                harness.hold = asyncio.Event()
                inflight = asyncio.create_task(
                    http.post(SINGLE_TURN_ENDPOINT, headers=headers, json={**body, "weight_version": 4})
                )
                for _ in range(200):
                    if proxy._inflight_single_turn:
                        break
                    await asyncio.sleep(0.01)
                assert len(proxy._inflight_single_turn) == 1
                assert (await harness.weight("suspend")).status_code == 409
                harness.hold.set()
                assert (await asyncio.wait_for(inflight, 15)).status_code == 200
                assert not proxy._inflight_single_turn

                # 2. Client cancel mid-stream must drain _inflight_single_turn and SharedEngineLoad.
                await harness.publish(5)
                harness.hold = asyncio.Event()
                cancelled = asyncio.create_task(
                    http.post(SINGLE_TURN_ENDPOINT, headers=headers, json={**body, "weight_version": 5})
                )
                for _ in range(200):
                    if proxy._inflight_single_turn:
                        break
                    await asyncio.sleep(0.01)
                assert len(proxy._inflight_single_turn) == 1
                cancelled.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await cancelled
                harness.hold.set()
                for _ in range(200):
                    if not proxy._inflight_single_turn and proxy.load_tracker.snapshot()[0] == [0, 0]:
                        break
                    await asyncio.sleep(0.01)
                assert not proxy._inflight_single_turn and proxy.load_tracker.snapshot()[0] == [0, 0]
                await harness.publish(6)

                # 3. Retry only pre-send connect failures; propagate uncertain post-send failures after one abort.
                aborted: list[tuple[str, str]] = []
                submissions = 0
                real_abort = proxy.abort_engine_request
                real_stream = proxy.engines.stream

                async def record_abort(target_url: str, request_id: str) -> bool:
                    aborted.append((target_url, request_id))
                    return await real_abort(target_url, request_id)

                stream_mode = {"kind": "connect_once"}

                @asynccontextmanager
                async def flaky_stream(*args: object, **kwargs: object) -> AsyncIterator[httpx.Response]:
                    nonlocal submissions
                    submissions += 1
                    if stream_mode["kind"] == "connect_once" and submissions == 1:
                        raise httpx.ConnectError("transient pre-send connect failure")
                    if stream_mode["kind"] == "read_error":
                        raise httpx.ReadError("connection dropped after POST before response headers")
                    async with real_stream(*args, **kwargs) as resp:  # type: ignore[arg-type]
                        yield resp

                proxy.abort_engine_request = record_abort
                proxy.engines.stream = flaky_stream
                try:
                    # 3a. Pre-send ConnectError retries cleanly without aborting and records the retry count.
                    retries_before = proxy.single_turn_stats["retries"]
                    recovered = await http.post(
                        SINGLE_TURN_ENDPOINT, headers=headers, json={**body, "weight_version": 6}
                    )
                    assert recovered.status_code == 200
                    assert submissions == 2 and proxy.single_turn_stats["retries"] == retries_before + 1
                    assert aborted == []
                    assert not proxy.pool.suspended

                    # 3b. Uncertain ReadError must NOT resubmit (submissions == 1), run one abort, and suspend engine.
                    submissions = 0
                    aborted.clear()
                    stream_mode["kind"] = "read_error"
                    failed = await http.post(SINGLE_TURN_ENDPOINT, headers=headers, json={**body, "weight_version": 6})
                    assert failed.status_code == 500
                finally:
                    proxy.abort_engine_request = real_abort
                    proxy.engines.stream = real_stream
                assert submissions == 1
                assert len(aborted) == 1
                failed_url = aborted[0][0]
                assert failed_url in proxy.pool.suspended
                healthy_after = await proxy.pool.healthy_indices()
                assert len(healthy_after) == 1 and proxy.pool.urls[healthy_after[0]] != failed_url
                assert not proxy._inflight_single_turn and proxy.load_tracker.snapshot()[0] == [0, 0]

                # 3c. Periodic recovery rechecks suspended engine once cooldown elapses even while peers are healthy,
                # and renews the cooldown before awaiting so concurrent callers do not stampede identity probes.
                probe_gate = asyncio.Event()
                probe_count = 0
                real_checked_identity = proxy.pool._checked_identity

                async def slow_checked_identity(url: str) -> dict[str, object]:
                    nonlocal probe_count
                    probe_count += 1
                    await probe_gate.wait()
                    return await real_checked_identity(url)

                proxy.pool._checked_identity = slow_checked_identity
                proxy.pool._suspended_at[failed_url] = time.monotonic() - (proxy.pool.SUSPEND_RECHECK_SECONDS + 1.0)
                try:
                    rechecker = asyncio.create_task(proxy.pool.healthy_indices())
                    await asyncio.sleep(0.01)
                    # Concurrent caller proceeds immediately with healthy peers without sending a second probe.
                    concurrent_healthy = await proxy.pool.healthy_indices()
                    assert len(concurrent_healthy) == 1 and proxy.pool.urls[concurrent_healthy[0]] != failed_url
                    assert probe_count == 1
                    probe_gate.set()
                    assert sorted(await rechecker) == [0, 1]
                finally:
                    proxy.pool._checked_identity = real_checked_identity
                assert not proxy.pool.suspended

                # 3d. Engine 5xx suspends the failing engine, whereas client 4xx does not.
                class _StatusResp:
                    is_error = True

                    def __init__(self, status_code: int) -> None:
                        self.status_code = status_code

                    async def aread(self) -> bytes:
                        return b"simulated status"

                status_to_return = {"code": 400}

                @asynccontextmanager
                async def status_stream(*args: object, **kwargs: object) -> AsyncIterator[object]:
                    yield _StatusResp(status_to_return["code"])

                proxy.engines.stream = status_stream
                try:
                    resp_400 = await http.post(
                        SINGLE_TURN_ENDPOINT, headers=headers, json={**body, "weight_version": 6}
                    )
                    assert resp_400.status_code == 400
                    assert not proxy.pool.suspended

                    status_to_return["code"] = 503
                    resp_503 = await http.post(
                        SINGLE_TURN_ENDPOINT, headers=headers, json={**body, "weight_version": 6}
                    )
                    assert resp_503.status_code == 503
                    assert len(proxy.pool.suspended) == 1
                finally:
                    proxy.engines.stream = real_stream
                assert not proxy._inflight_single_turn and proxy.load_tracker.snapshot()[0] == [0, 0]

                # 3e. Client socket disconnect while engine holds response headers must abort and unblock suspend().
                proxy.pool.suspended.clear()
                proxy.pool._suspended_at.clear()
                aborted.clear()
                headers_entered = asyncio.Event()
                release_headers = asyncio.Event()

                @asynccontextmanager
                async def held_headers_stream(*args: object, **kwargs: object) -> AsyncIterator[httpx.Response]:
                    headers_entered.set()
                    await release_headers.wait()
                    raise AssertionError("held headers should be cancelled on disconnect")
                    yield  # pragma: no cover

                proxy.abort_engine_request = record_abort
                proxy.engines.stream = held_headers_stream
                try:
                    raw_body = json.dumps({**body, "weight_version": 6}).encode("utf-8")
                    reader, writer = await asyncio.open_connection("127.0.0.1", port)
                    writer.write(
                        (
                            f"POST {SINGLE_TURN_ENDPOINT} HTTP/1.1\r\n"
                            f"Host: 127.0.0.1:{port}\r\n"
                            f"Authorization: Bearer {proxy.admin_token}\r\n"
                            f"{SINGLE_TURN_STREAM_HEADER}: stream\r\n"
                            f"Content-Type: application/json\r\n"
                            f"Content-Length: {len(raw_body)}\r\n"
                            "Connection: close\r\n\r\n"
                        ).encode("utf-8")
                        + raw_body
                    )
                    await writer.drain()
                    await asyncio.wait_for(headers_entered.wait(), 5)
                    assert len(proxy._inflight_single_turn) == 1
                    writer.close()
                    await writer.wait_closed()
                    for _ in range(200):
                        if not proxy._inflight_single_turn and aborted:
                            break
                        await asyncio.sleep(0.01)
                    assert not proxy._inflight_single_turn
                    assert len(aborted) == 1
                    assert proxy.load_tracker.snapshot()[0] == [0, 0]
                    assert not proxy.pool.suspended
                    assert (await harness.weight("suspend")).status_code == 200
                    assert reader is not None
                finally:
                    release_headers.set()
                    proxy.abort_engine_request = real_abort
                    proxy.engines.stream = real_stream

    asyncio.run(run())


def test_proxy_shutdown_concurrent_discard_race(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = load_agent_model("POSTTRAIN_AGENT_TEST_MODEL")

    async def run() -> None:
        async with proxy_harness(model, tmp_path) as harness:
            first_id, _ = await harness.open()
            second_id, _ = await harness.open()
            proxy = harness.app.state.proxy
            releasing, proceed = asyncio.Event(), asyncio.Event()
            original_release = Session.release

            async def gated_release(session: Session) -> None:
                if session.id == first_id and asyncio.current_task() is shutdown:
                    releasing.set()
                    await proceed.wait()
                await original_release(session)

            monkeypatch.setattr(Session, "release", gated_release)
            shutdown = asyncio.create_task(proxy.close())
            await asyncio.wait_for(releasing.wait(), 5)
            try:
                await proxy.discard_session(proxy.sessions[second_id])
            finally:
                proceed.set()
            await asyncio.wait_for(shutdown, 5)
            assert second_id not in proxy.sessions

    asyncio.run(run())


def test_text_only_vlm_packer_tokenizes_inline_while_media_uses_prepared_prompt() -> None:
    class FakeTokenizer:
        def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
            return [100 + ord(c) for c in text[:4]]

    class FakeVLMPacker:
        tokenizer = FakeTokenizer()

        def __init__(self) -> None:
            self.calls = 0

        def get_rollout_input(self, obs: ObsBundle) -> dict[str, object]:
            self.calls += 1
            if obs.representations.get("images") or obs.representations.get("image"):
                return {"prompt": "with image", "multi_modal_data": {"image": ["img"]}}
            return {"prompt": "hello"}

    text_obs = ObsBundle(
        id="t1",
        representations={"messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]},
    )
    img_obs = ObsBundle(
        id="v1",
        representations={
            "messages": [{"role": "user", "content": [{"type": "image", "image": "/a.jpg"}]}],
            "images": ["/a.jpg"],
        },
    )
    singular_img = ObsBundle(id="s1", representations={"image": "/a.jpg", "prompt": "describe"})
    prompt_video = ObsBundle(
        id="pv1",
        representations={"prompt": [{"role": "user", "content": [{"type": "input_video", "video": ["/f.jpg"]}]}]},
    )
    dict_content = ObsBundle(
        id="dc1",
        representations={"prompt": {"messages": [{"role": "user", "content": {"type": "input_image"}}]}},
    )
    assert _is_media_free_obs(text_obs) is True
    assert not any(_is_media_free_obs(obs) for obs in (img_obs, singular_img, prompt_video, dict_content))

    packer = FakeVLMPacker()
    attempts, native_prompts, remaining = _plan_draw(
        "m",
        [text_obs, img_obs, singular_img],
        group=2,
        sampling={"temperature": 1.0},
        weight_version=0,
        chunks=None,
        rollout_packer=packer,  # type: ignore[arg-type]
    )
    # Only the media-free row calls get_rollout_input synchronously in _plan_draw (no double decode).
    assert len(attempts) == 6 and packer.calls == 1
    assert "prompt_token_ids" in attempts[0][2] and attempts[0][2].get("prepared_prompt_id") is None
    assert "prepared_prompt_id" in attempts[2][2] and "prompt_token_ids" not in attempts[2][2]
    assert len(native_prompts) == 2 and list(remaining.values()) == [2, 2]

    # Multiple chunks of the same obs.id on one actor must reuse cached inline token IDs (1x tokenize).
    from cosmos_framework.posttrain.roles.rollout.chunks import SampleChunk

    packer_chunks = FakeVLMPacker()
    chunk_attempts, _, _ = _plan_draw(
        "m",
        [text_obs, text_obs],
        group=4,
        sampling={"temperature": 1.0},
        weight_version=1,
        chunks=[SampleChunk("t1", 0, 2, 1), SampleChunk("t1", 2, 2, 1)],
        rollout_packer=packer_chunks,  # type: ignore[arg-type]
    )
    assert len(chunk_attempts) == 4 and packer_chunks.calls == 1
    assert len({tuple(a[2]["prompt_token_ids"]) for a in chunk_attempts}) == 1


def test_inline_tokenize_matches_vllm_engine_render_for_real_qwen3_vl(agent_model: AgentModel) -> None:
    """Verify _try_inline_tokenize matches vLLM's prepared-prompt render_cmpl_async bit-for-bit on Qwen3-VL."""
    from vllm.config import DeviceConfig, VllmConfig
    from vllm.renderers import renderer_from_config
    from vllm.renderers.inputs.preprocess import parse_model_prompt

    from cosmos_framework.posttrain.data.packer.qwen3_vl import Qwen3VLDataPacker
    from cosmos_framework.posttrain.roles.rollout.serving.packed_prompt import (
        decode_packed_prompt,
        encode_packed_prompt,
    )
    from cosmos_framework.posttrain.roles.rollout.serving.single_turn import _try_inline_tokenize

    packer = Qwen3VLDataPacker()
    try:
        packer.setup(str(agent_model.path))
    except (TypeError, ValueError) as exc:
        pytest.skip(f"POSTTRAIN_AGENT_TEST_MODEL is not a Qwen3-VL multimodal checkpoint: {exc}")

    renderer = renderer_from_config(VllmConfig(model_config=agent_model.config, device_config=DeviceConfig("cpu")))
    cases = [
        ObsBundle(id="str_prompt", representations={"prompt": "Solve 2 + 2 step by step."}),
        ObsBundle(
            id="text_block",
            representations={
                "messages": [{"role": "user", "content": [{"type": "text", "text": "Follow all 3 constraints."}]}]
            },
        ),
        ObsBundle(
            id="sys_and_unicode",
            representations={
                "messages": [
                    {"role": "system", "content": "Be concise."},
                    {"role": "user", "content": "Line1\nLine2 — αβγ <|endoftext|>"},
                ]
            },
        ),
    ]

    async def verify() -> None:
        for obs in cases:
            local_ids = _try_inline_tokenize(obs, packer, validation=None)
            assert local_ids is not None
            decoded = decode_packed_prompt(encode_packed_prompt(packer.get_rollout_input(obs)))
            (engine_input,) = await renderer.render_cmpl_async(
                [parse_model_prompt(agent_model.config, decoded)],
                skip_mm_cache=True,
            )
            assert engine_input["type"] == "token"
            assert local_ids == list(engine_input["prompt_token_ids"]), f"token mismatch on {obs.id}"

    asyncio.run(verify())
