# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1
"""REST session transport tests using the real Dynamo runtime (no GPU needed)."""

import asyncio
import base64
from contextlib import asynccontextmanager
from uuid import uuid4

import httpx
import pytest

pytest.importorskip("dynamo.runtime")
from cosmos3_serving.streaming.dynamo.bridge import (  # noqa: E402
    CONFIG_PATH,
    PREFIX,
    RestWorker,
    SessionBridge,
    attach_proxy_routes,
    get_request_timeout,
)
from cosmos3_serving.streaming.dynamo.frontend import make_app  # noqa: E402
from fastapi import FastAPI, Request  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402


def test_streaming_request_timeout_configuration(monkeypatch):
    monkeypatch.delenv("COSMOS3_DYNAMO_STREAMING_REQUEST_TIMEOUT_S", raising=False)
    assert get_request_timeout() == 180

    monkeypatch.setenv("COSMOS3_DYNAMO_STREAMING_REQUEST_TIMEOUT_S", "42.5")
    assert get_request_timeout() == 42.5

    for invalid in ("0", "-1", "inf", "not-a-number"):
        monkeypatch.setenv("COSMOS3_DYNAMO_STREAMING_REQUEST_TIMEOUT_S", invalid)
        with pytest.raises(ValueError, match="positive finite number"):
            get_request_timeout()


def test_bridge_times_out_slow_request_body():
    class Client:
        def instance_ids(self):
            return [1]

    async def run():
        app = FastAPI()
        attach_proxy_routes(app, SessionBridge(Client(), timeout=0.01).forward)

        async def slow_body():
            await asyncio.sleep(0.05)
            yield b"frame"

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url="http://test"
        ) as http:
            response = await http.post(
                PREFIX,
                content=slow_body(),
                headers={"content-type": "application/json"},
            )
        assert response.status_code == 504
        assert response.json()["error"]["message"] == (
            "streaming worker request timed out"
        )

    asyncio.run(run())


def backend_app(*, fixed_session_id=None):
    """HTTP boundary fake; the RPC clients, discovery and transport are real."""
    app = FastAPI()
    sessions = {}

    @app.post(PREFIX)
    async def create(request: Request):
        if not (await request.json()).get("system_prompt"):
            return JSONResponse(
                {"error": {"message": "missing prompt", "code": 400}}, 400
            )
        sid = fixed_session_id or uuid4().hex
        sessions[sid] = []
        return JSONResponse({"session_id": sid}, 201)

    @app.post(PREFIX + "/{sid}/frame")
    async def frame(sid: str, request: Request):
        if sid not in sessions:
            return JSONResponse(
                {"error": {"message": "unknown session", "code": 404}}, 404
            )
        text = ""
        if request.headers.get("content-type") == "application/json":
            payload = await request.json()
            data = base64.b64decode(payload["image_b64"])
            text = payload.get("text", "")
        else:
            data = await request.body()
        sessions[sid].append(data)
        return {"session_id": sid, "frame_index": len(sessions[sid]) - 1, "text": text}

    @app.delete(PREFIX + "/{sid}")
    async def delete(sid: str):
        if sid not in sessions:
            return JSONResponse(
                {"error": {"message": "unknown session", "code": 404}}, 404
            )
        return {"session_id": sid, "frames": len(sessions.pop(sid))}

    return app, sessions


@asynccontextmanager
async def cluster(tmp_path, monkeypatch, apps):
    from dynamo.runtime import DistributedRuntime

    monkeypatch.setenv("DYN_FILE_KV", str(tmp_path / "discovery"))
    monkeypatch.setenv("DYN_SYSTEM_ENABLED", "false")
    monkeypatch.setenv("DYN_SYSTEM_PORT", "-1")
    runtimes, tasks, adapters = [], [], []
    path = f"test{uuid4().hex}.backend.streaming"
    try:
        for app in apps:
            runtime = DistributedRuntime(asyncio.get_running_loop(), "file", "tcp")
            runtimes.append(runtime)
            endpoint = runtime.endpoint(path)
            adapter = RestWorker(app, endpoint.connection_id())
            adapters.append(adapter)
            tasks.append(asyncio.ensure_future(endpoint.serve_endpoint(adapter.handle)))
        frontend = DistributedRuntime(asyncio.get_running_loop(), "file", "tcp")
        runtimes.append(frontend)
        clients = [await frontend.endpoint(path).client() for _ in range(2)]
        async with asyncio.timeout(15):
            while any(len(client.instance_ids()) != len(apps) for client in clients):
                for task in tasks:
                    if task.done():
                        await task
                await asyncio.sleep(0.05)
        yield clients, adapters
    finally:
        for adapter in adapters:
            await adapter.close()
        for runtime in runtimes:
            runtime.shutdown()
        # Wait for Rust endpoint cleanup before another test registers on the
        # process-wide TCP server. Cancelling the Python futures immediately
        # lets unregister operations race with the next cluster's startup.
        await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), 5)


def test_sessions_cross_frontends_and_stay_on_owning_worker(tmp_path, monkeypatch):
    async def run():
        backends = [backend_app(), backend_app()]
        async with cluster(tmp_path, monkeypatch, [app for app, _ in backends]) as (
            clients,
            adapters,
        ):
            frontends = []
            for client in clients:
                app = FastAPI()
                attach_proxy_routes(app, SessionBridge(client).forward)
                frontends.append(
                    httpx.AsyncClient(
                        transport=httpx.ASGITransport(app), base_url="http://test"
                    )
                )
            try:
                a, b = frontends
                created = [
                    await a.post(PREFIX, json={"system_prompt": "describe"})
                    for _ in range(2)
                ]
                assert [response.status_code for response in created] == [201, 201]
                ids = [response.json()["session_id"] for response in created]
                assert len({sid.split(".")[0] for sid in ids}) == 2
                raw = b"\x89PNG\r\n\x00\xff"
                for sid in ids:
                    path = f"{PREFIX}/{sid}"
                    for frontend, content, headers in [
                        (b, raw, {"content-type": "image/png"}),
                        (
                            a,
                            b'{"image_b64":"' + base64.b64encode(raw) + b'"}',
                            {"content-type": "application/json"},
                        ),
                    ]:
                        response = await frontend.post(
                            path + "/frame", content=content, headers=headers
                        )
                        assert response.status_code == 200, response.text
                        assert response.json()["session_id"] == sid
                    owner = next(
                        i
                        for i, adapter in enumerate(adapters)
                        if str(adapter.instance_id) == sid.split(".")[0]
                    )
                    assert backends[owner][1][sid.split(".")[1]] == [raw, raw]
                    for text in ["Describe cars", "歩行者は？", ""]:
                        response = await b.post(path + "/frame", json={
                            "image_b64": base64.b64encode(raw).decode(), "text": text,
                        })
                        assert response.status_code == 200, response.text
                        assert response.json()["text"] == text
                        assert response.json()["session_id"] == sid
                    assert backends[owner][1][sid.split(".")[1]] == [raw] * 5
                    closed = await b.delete(path)
                    assert closed.status_code == 200
                    assert closed.json() == {"session_id": sid, "frames": 5}
                    assert (
                        await a.post(path + "/frame", content=raw)
                    ).status_code == 404
                invalid = await a.post(PREFIX, json={})
                assert invalid.status_code == 400
                assert invalid.json()["error"]["message"] == "missing prompt"
                assert (await a.delete(PREFIX + "/invalid")).status_code == 404
                unavailable = await a.delete(PREFIX + "/18446744073709551615.missing")
                assert unavailable.status_code == 503
                assert (await a.get("/v1/streaming/ws")).status_code == 404
                target = str(adapters[1].instance_id)
                explicit = await b.post(
                    PREFIX,
                    json={"system_prompt": "describe"},
                    headers={"x-worker-instance-id": target},
                )
                assert explicit.status_code == 201
                sid = explicit.json()["session_id"]
                assert sid.startswith(target + ".")
                conflict = await a.delete(
                    f"{PREFIX}/{sid}",
                    headers={
                        "x-dynamo-worker-instance-id": str(adapters[0].instance_id)
                    },
                )
                assert conflict.status_code == 400
                assert (await b.delete(f"{PREFIX}/{sid}")).status_code == 200
            finally:
                for frontend in frontends:
                    await frontend.aclose()

    asyncio.run(run())


def test_bridge_resolves_owner_after_frontend_recreation_with_identical_local_ids(
    tmp_path, monkeypatch
):
    """The public ID must distinguish workers even when their local IDs collide."""
    async def run():
        local_id = "same-local-session"
        backends = [backend_app(fixed_session_id=local_id) for _ in range(2)]
        async with cluster(tmp_path, monkeypatch, [app for app, _ in backends]) as (
            clients, adapters
        ):
            original = FastAPI()
            attach_proxy_routes(original, SessionBridge(clients[0]).forward)
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(original), base_url="http://original"
            ) as http:
                created = [
                    await http.post(PREFIX, json={"system_prompt": "describe"})
                    for _ in range(2)
                ]
                assert [response.status_code for response in created] == [201, 201]
                public_ids = {response.json()["session_id"] for response in created}
                assert public_ids == {
                    f"{adapter.instance_id}.{local_id}" for adapter in adapters
                }

            # Construct the replacement only after creation. It has never
            # observed these sessions and can resolve ownership only from IDs.
            replacement = FastAPI()
            attach_proxy_routes(replacement, SessionBridge(clients[1]).forward)
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(replacement), base_url="http://replacement"
            ) as http:
                for index, adapter in enumerate(adapters):
                    public_id = f"{adapter.instance_id}.{local_id}"
                    frame = f"frame-for-worker-{index}".encode()
                    response = await http.post(
                        f"{PREFIX}/{public_id}/frame",
                        content=frame,
                        headers={
                            "content-type": "image/jpeg",
                            # This header must not override the URL's owner.
                            "x-dynamo-session-id": "same-header-for-both-workers",
                        },
                    )
                    assert response.status_code == 200, response.text
                    assert response.json() == {
                        "session_id": public_id, "frame_index": 0, "text": ""
                    }
                    assert backends[index][1][local_id] == [frame]
                assert backends[0][1][local_id] == [b"frame-for-worker-0"]
                assert backends[1][1][local_id] == [b"frame-for-worker-1"]

                first_id = f"{adapters[0].instance_id}.{local_id}"
                closed = await http.delete(f"{PREFIX}/{first_id}")
                assert closed.status_code == 200
                assert closed.json() == {"session_id": first_id, "frames": 1}
                assert backends[0][1] == {}
                # The other worker still has an identically named local
                # session. A deleted owner must never fall back to that one.
                response = await http.post(
                    f"{PREFIX}/{first_id}/frame", content=b"must-not-migrate"
                )
                assert response.status_code == 404
                assert backends[1][1][local_id] == [b"frame-for-worker-1"]
                second_id = f"{adapters[1].instance_id}.{local_id}"
                assert (await http.delete(f"{PREFIX}/{second_id}")).status_code == 200
                assert backends[1][1] == {}

    asyncio.run(run())


def test_bridge_rejects_invalid_routing_without_contacting_workers(tmp_path, monkeypatch):
    async def run():
        backends = [backend_app(), backend_app()]
        received = []

        async def record_request(request, call_next):
            received.append((request.method, request.url.path))
            return await call_next(request)

        for app, _ in backends:
            app.middleware("http")(record_request)
        async with cluster(tmp_path, monkeypatch, [app for app, _ in backends]) as (
            clients, adapters
        ):
            frontend = FastAPI()
            attach_proxy_routes(frontend, SessionBridge(clients[0]).forward)
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(frontend), base_url="http://frontend"
            ) as http:
                owner, other = [adapter.instance_id for adapter in adapters]
                created = await http.post(
                    PREFIX, json={"system_prompt": "describe"},
                    headers={"x-dynamo-worker-instance-id": str(owner)},
                )
                assert created.status_code == 201
                public_id = created.json()["session_id"]
                assert public_id.startswith(f"{owner}.")
                missing_worker = next(i for i in range(3) if i not in {owner, other})
                cases = [
                    ("invalid", {}, 404),
                    ("18446744073709551616.local", {}, 404),  # u64 overflow
                    (f"{owner}.", {}, 404),
                    (f"{owner}.local.extra", {}, 404),
                    (public_id, {"x-worker-instance-id": "not-a-number"}, 400),
                    (public_id, {"x-worker-instance-id": "18446744073709551616"}, 400),
                    (public_id, {"x-dynamo-worker-instance-id": str(other)}, 400),
                    (public_id, {"x-worker-instance-id": str(owner),
                                 "x-dynamo-worker-instance-id": str(other)}, 400),
                    (f"{missing_worker}.{public_id.split('.', 1)[1]}", {}, 503),
                ]
                received.clear()
                for session_id, headers, expected_status in cases:
                    response = await http.post(
                        f"{PREFIX}/{session_id}/frame", content=b"must-not-arrive",
                        headers={"content-type": "image/jpeg", **headers},
                    )
                    assert response.status_code == expected_status, (session_id, response.text)
                    assert response.json()["error"]["code"] == expected_status
                assert received == []
                assert list(backends[0][1].values()) == [[]]
                assert backends[1][1] == {}
                assert (await http.delete(f"{PREFIX}/{public_id}")).status_code == 200

    asyncio.run(run())


def test_http_adapter_preserves_generation_bytes_headers_and_status():
    async def run():
        seen = []

        class Body(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b"event: delta\ndata: x\n\ndata: [DONE]\n\n"

        async def upstream(request):
            seen.append((request.method, request.url.raw_path, await request.aread()))
            return httpx.Response(
                429,
                headers={"content-type": "text/event-stream", "retry-after": "7"},
                stream=Body(),
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as http:
            app = make_app(None, "http://upstream", http)
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app), base_url="http://test"
            ) as client:
                response = await client.post(
                    "/v1/chat/completions?key=a%2Fb", content=b'{"stream":true}'
                )
                assert response.status_code == 429
                assert response.headers["retry-after"] == "7"
                assert response.content == b"event: delta\ndata: x\n\ndata: [DONE]\n\n"
                assert seen == [
                    ("POST", b"/v1/chat/completions?key=a%2Fb", b'{"stream":true}')
                ]

    asyncio.run(run())


def test_real_rest_router_over_dynamo(vllm_streaming, tmp_path, monkeypatch):
    from .test_transports import _FakeServing, _png_bytes

    protocol = vllm_streaming.protocol
    attach_rest_router = vllm_streaming.rest_router.attach_rest_router

    async def run():
        app = FastAPI()
        serving = _FakeServing(protocol)
        app.state.openai_serving_streaming = serving
        app.state.streaming_rest_idle_timeout_s = 17
        attach_rest_router(app)
        async with cluster(tmp_path, monkeypatch, [app]) as (clients, _adapters):
            frontend = FastAPI()
            attach_proxy_routes(frontend, SessionBridge(clients[0]).forward)
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(frontend), base_url="http://test"
            ) as http:
                response = await http.post(PREFIX, json={"system_prompt": "describe"})
                assert response.status_code == 201, response.text
                sid = response.json()["session_id"]
                frame = _png_bytes()
                response = await http.post(
                    f"{PREFIX}/{sid}/frame",
                    content=frame,
                    headers={"content-type": "image/png"},
                )
                assert response.status_code == 200, response.text
                assert serving.frames == [frame]
                response = await http.delete(f"{PREFIX}/{sid}")
                assert response.status_code == 200
                assert response.json()["frames"] == 1
                assert (await http.post(PREFIX, content=b"bad json")).status_code == 400
                assert (await http.post(PREFIX, json={})).status_code == 400
            # This HTTP fake has no persistent engine task to close.
            app.state.openai_serving_streaming = None

    asyncio.run(run())


def test_worker_lifecycle_owns_registry_and_closes_sessions(vllm_streaming, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from dynamo.common.constants import DisaggregationMode
    from dynamo.runtime import DistributedRuntime
    from cosmos3_serving.streaming.dynamo.worker import run_worker

    from .test_admission import _engine_client

    async def run():
        monkeypatch.setenv("DYN_FILE_KV", str(tmp_path / "discovery"))
        monkeypatch.setenv("DYN_SYSTEM_PORT", "-1")
        namespace = "test" + uuid4().hex
        monkeypatch.setenv(
            "COSMOS3_DYNAMO__STREAMING_ENDPOINT", f"{namespace}.backend.streaming"
        )
        runtime = DistributedRuntime(asyncio.get_running_loop(), "file", "tcp")
        engine = _engine_client()
        aborted = []

        async def generate(prompt, **kwargs):
            async for chunk in prompt:
                yield chunk

        async def abort(request_id):
            aborted.append(request_id)

        engine.generate = generate
        engine.abort = abort
        config = SimpleNamespace(
            namespace=namespace,
            component="backend",
            disaggregation_mode=DisaggregationMode.AGGREGATED,
            route_to_encoder=False,
        )
        registered = asyncio.Event()

        async def register(config, engine_client):
            registered.set()

        main = SimpleNamespace(
            create_runtime=lambda: (runtime, asyncio.get_running_loop()),
            register_vllm_model=register,
            shutdown_endpoints=[],
        )

        async def worker():
            main.create_runtime()
            await main.register_vllm_model(config, engine)
            await asyncio.Event().wait()

        main.worker = worker
        options = SimpleNamespace(
            max_sessions=1,
            max_video_segments=8,
            idle_timeout_s=900,
            rest_idle_timeout_s=17,
        )
        task = asyncio.create_task(run_worker(main, options))
        try:
            async with asyncio.timeout(15):
                await registered.wait()
                client = await runtime.endpoint(
                    f"{namespace}.backend.streaming"
                ).client()
                await client.wait_for_instances()
            app = FastAPI()
            attach_proxy_routes(app, SessionBridge(client).forward)
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app), base_url="http://test"
            ) as http:
                config = await http.get(CONFIG_PATH)
                assert config.status_code == 200, config.text
                assert config.json()["model"] == engine.model_config.model
                assert config.json()["retention"]["max_video_segments"] == 8
                assert config.json()["sampling"]["max_tokens"] == 24
                first = await http.post(PREFIX, json={"system_prompt": "describe"})
                assert first.status_code == 201, first.text
                assert first.json()["retention"]["max_video_segments"] == 8
                second = await http.post(PREFIX, json={"system_prompt": "describe"})
                assert (
                    second.status_code == 503
                )  # registry belongs to the worker and enforces its cap
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            assert len(aborted) == 1  # shutdown released the outstanding engine session
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            runtime.shutdown()

    asyncio.run(run())
