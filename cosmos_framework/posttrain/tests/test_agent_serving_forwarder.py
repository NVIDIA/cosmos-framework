# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""The forwarder keeps one proxy URL in front of several proxy workers: each request reaches the worker owning its
session, a streamed reply reaches the client as the worker sends it, a client's disconnect reaches the worker, and the
service-wide routes answer for every worker together."""

from __future__ import annotations

import asyncio
import contextlib
import socket
import tempfile
from collections.abc import AsyncIterator
from dataclasses import replace
from pathlib import Path

import httpx
import pytest
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse

from cosmos_framework.posttrain.roles.rollout.serving.client import SessionClient
from cosmos_framework.posttrain.roles.rollout.serving.forwarder import Forwarder, _Collect, _Stream
from cosmos_framework.posttrain.roles.rollout.serving.processes import proxy_listener
from cosmos_framework.posttrain.roles.rollout.serving.sharding import (
    SharedAdmission,
    admission_state,
    issue,
    session_owner,
)
from cosmos_framework.posttrain.roles.rollout.serving.types import DIRECT_GROUPS

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

ADMIN = {"Authorization": "Bearer admin"}


class Worker:
    """A stand-in proxy worker: it names itself in responses and exposes its local admission snapshot."""

    def __init__(self, index: int) -> None:
        self.index = index
        self.admission = {"open": False, "weight_version": None}
        self.hold = asyncio.Event()
        self.hold.set()
        self.disconnected = asyncio.Event()
        self.bodies: list[bytes] = []
        self.prompts: set[str] = set()
        app = FastAPI()

        def admin(request: Request) -> None:
            if request.headers.get("authorization") != ADMIN["Authorization"]:
                raise HTTPException(401, "invalid administration credential")

        @app.get("/health")
        async def health() -> dict:
            return {"status": "ok", "identity": {"model": "m"}, "admission": self.admission}

        @app.get("/admin/admission")
        async def get_admission(request: Request) -> dict:
            admin(request)
            return self.admission

        @app.post("/admin/single_turn/prompts")
        async def register_prompt(request: Request) -> dict:
            admin(request)
            prompt = request.headers["x-posttrain-prompt-id"]
            self.prompts.add(prompt)
            return {"prompt_id": prompt, "prompt_token_ids": [self.index]}

        @app.delete("/admin/single_turn/prompts/{prompt}")
        @app.delete(DIRECT_GROUPS + "/{prompt}")
        async def release_prompt(prompt: str, request: Request) -> dict:
            admin(request)
            self.prompts.remove(prompt)
            return {}

        @app.post(DIRECT_GROUPS)
        async def register_group(request: Request) -> dict:
            admin(request)
            gid = request.headers["x-posttrain-prompt-id"]
            self.prompts.add(gid)
            return {"group_id": gid, "replica": self.index}

        @app.post("/admin/sessions")
        async def create(request: Request) -> dict:
            admin(request)
            return {"worker": self.index}

        @app.get("/admin/sessions/{session_id}")
        async def summary(session_id: str) -> dict:
            return {"worker": self.index, "session_id": session_id}

        @app.post("/v1/messages")
        async def messages(request: Request) -> StreamingResponse:
            self.bodies.append(await request.body())
            key = request.headers.get("authorization", "").removeprefix("Bearer ") or request.headers.get("x-api-key")

            async def events() -> AsyncIterator[bytes]:
                yield f"data: {self.index} first {key}\n\n".encode()
                await self.hold.wait()
                for i in range(3):
                    yield f"data: {self.index} {i}\n\n".encode()

            async def watch() -> None:
                while not await request.is_disconnected():
                    await asyncio.sleep(0.05)
                self.disconnected.set()

            asyncio.get_running_loop().create_task(watch())
            return StreamingResponse(events(), media_type="text/event-stream")

        @app.get("/v1/models")
        async def models() -> dict:
            return {"worker": self.index}

        self.app = app


@contextlib.asynccontextmanager
async def forwarded(apps: list[FastAPI]) -> AsyncIterator[tuple[list[int], str]]:
    servers, tasks, ports = [], [], []
    for app in apps:
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        ports.append(listener.getsockname()[1])
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning", lifespan="off"))
        servers.append(server)
        tasks.append(asyncio.create_task(server.serve(sockets=[listener])))
    for server in servers:
        while not server.started:
            await asyncio.sleep(0.01)
    front = await Forwarder(ports).start(proxy_listener("127.0.0.1", 0))
    url = f"http://127.0.0.1:{front.sockets[0].getsockname()[1]}"
    try:
        yield ports, url
    finally:
        front.close()
        await front.wait_closed()
        for server in servers:
            server.should_exit = True
        await asyncio.gather(*tasks)


@contextlib.asynccontextmanager
async def service(count: int) -> AsyncIterator[tuple[list[Worker], str]]:
    workers = [Worker(k) for k in range(count)]
    async with forwarded([worker.app for worker in workers]) as (_, url):
        yield workers, url


def run(coroutine) -> None:
    asyncio.run(asyncio.wait_for(coroutine, 60))


def test_requests_reach_the_worker_that_owns_their_session_over_one_connection(tmp_path: Path) -> None:
    async def body() -> None:
        async with service(3) as (workers, url), httpx.AsyncClient(base_url=url) as client:
            for index in (2, 0, 1, 2):
                session_id, token = issue(index, 3)
                answer = await client.post("/v1/messages", headers={"Authorization": "Bearer " + token}, json={})
                assert answer.text.startswith(f"data: {index} first {token}")
                answer = await client.post("/v1/messages", headers={"x-api-key": token}, json={})
                assert answer.text.startswith(f"data: {index} first {token}")
                assert (await client.get(f"/admin/sessions/{session_id}", headers=ADMIN)).json()["worker"] == index
                assert (await client.get("/v1/models", headers={"Authorization": "Bearer " + token})).json() == {
                    "worker": index
                }
            # Without a credential a request goes to worker 0, which refuses or answers it as a single proxy would.
            assert (await client.get("/v1/models")).json() == {"worker": 0}
            created = [(await client.post("/admin/sessions", headers=ADMIN)).json()["worker"] for _ in range(6)]
            assert created == [0, 1, 2, 0, 1, 2]

            admin_token = tmp_path / "admin.token"
            admin_token.write_text("admin")
            sampler = SessionClient(url, str(admin_token))
            prompt = "0" * 31 + "2"  # This prepared input and its siblings belong to worker 2.
            assert await asyncio.to_thread(sampler.prepare_prompt, prompt, b"media") == [2]
            for _ in range(2):
                opened = await asyncio.to_thread(sampler.request, "", {"prepared_prompt_id": prompt})
                assert opened["worker"] == 2
            await asyncio.to_thread(sampler.discard_prompt, prompt)
            assert not workers[2].prompts

    run(body())


def test_direct_reservations_follow_generation_and_cleanup(tmp_path: Path) -> None:
    async def body() -> None:
        async with service(2) as (workers, url), httpx.AsyncClient(base_url=url) as http:
            token_file = tmp_path / "admin.token"
            token_file.write_text("admin")
            client = SessionClient(url, str(token_file))
            # Both IDs hash to worker 1. The first registration rotates to 0 and reserves four slots.
            a, b = f"{1:032x}", f"{3:032x}"
            assert await asyncio.to_thread(client.acquire_direct_group, a, siblings=4) == 0
            assert await asyncio.to_thread(client.acquire_direct_group, b, siblings=2) == 1
            assert (await http.delete(f"{DIRECT_GROUPS}/{a}")).status_code == 401
            assert (await asyncio.to_thread(client.request, "", {"direct_group_id": a}))["worker"] == 0
            assert (await http.post("/admin/sessions", headers=ADMIN)).json()["worker"] == 1

            for _ in range(3):
                _, token = issue(0, 2)
                response = await http.post("/v1/messages", headers={"x-api-key": token, "X-Posttrain-Prompt-Id": a})
                assert response.text.startswith("data: 0 first")
            # Load is now [1, 2]. Deleting b returns both unstarted slots and changes the next pick.
            assert (await http.post("/admin/sessions", headers=ADMIN)).json()["worker"] == 0
            await asyncio.to_thread(client.release_direct_group, b)
            assert (await http.post("/admin/sessions", headers=ADMIN)).json()["worker"] == 1
            await asyncio.to_thread(client.release_direct_group, a)
            assert all(not worker.prompts for worker in workers)
            assert [(await http.post("/admin/sessions", headers=ADMIN)).json()["worker"] for _ in range(2)] == [0, 1]

    run(body())


def test_a_streamed_reply_reaches_the_client_before_it_ends() -> None:
    async def body() -> None:
        async with service(2) as (workers, url), httpx.AsyncClient(base_url=url) as client:
            _, token = issue(1, 2)
            workers[1].hold.clear()
            headers = {"Authorization": "Bearer " + token}
            async with client.stream("POST", "/v1/messages", headers=headers, json={}) as reply:
                lines = reply.aiter_lines()
                assert await asyncio.wait_for(anext(lines), 5) == f"data: 1 first {token}"
                workers[1].hold.set()
                rest = [line async for line in lines if line]
            assert rest == ["data: 1 0", "data: 1 1", "data: 1 2"]

    run(body())


def test_a_client_that_disconnects_mid_stream_disconnects_its_worker() -> None:
    async def body() -> None:
        async with service(2) as (workers, url):
            _, token = issue(0, 2)
            workers[0].hold.clear()
            async with httpx.AsyncClient(base_url=url) as client:
                async with client.stream(
                    "POST", "/v1/messages", headers={"Authorization": "Bearer " + token}, json={}
                ) as reply:
                    lines = reply.aiter_lines()
                    await asyncio.wait_for(anext(lines), 5)
                    assert (await client.post("/admin/sessions", headers=ADMIN)).json()["worker"] == 1
                await asyncio.wait_for(workers[0].disconnected.wait(), 10)
                assert (await client.post("/admin/sessions", headers=ADMIN)).json()["worker"] == 0

    run(body())


def test_a_cancelled_forwarder_stops_with_idle_and_streaming_clients_still_connected() -> None:
    async def body() -> None:
        worker = Worker(0)
        worker.hold.clear()
        async with forwarded([worker.app]) as (ports, _):
            listener = proxy_listener("127.0.0.1", 0)
            front = asyncio.create_task(Forwarder(ports).serve(listener))
            url = f"http://127.0.0.1:{listener.getsockname()[1]}"
            _, token = issue(0, 1)
            async with httpx.AsyncClient(base_url=url) as idle, httpx.AsyncClient(base_url=url) as streaming:
                assert (await idle.get("/health")).status_code == 200  # stays open as a keep-alive connection
                async with streaming.stream(
                    "POST", "/v1/messages", headers={"Authorization": "Bearer " + token}, json={}
                ) as reply:
                    lines = reply.aiter_lines()
                    await asyncio.wait_for(anext(lines), 5)
                    front.cancel()
                    await asyncio.wait({front}, timeout=5)
                    assert front.cancelled()
                    with pytest.raises(httpx.RemoteProtocolError):
                        async for _ in lines:
                            pass
            await asyncio.wait_for(worker.disconnected.wait(), 10)

    run(body())


def test_request_bodies_cross_whole_with_a_length_or_chunked() -> None:
    async def body() -> None:
        async with service(2) as (workers, url), httpx.AsyncClient(base_url=url) as client:
            _, token = issue(1, 2)
            headers = {"Authorization": "Bearer " + token}
            large = bytes(range(256)) * 4096
            await client.post("/v1/messages", headers=headers, content=large)

            async def pieces() -> AsyncIterator[bytes]:
                for i in range(5):
                    yield f"piece-{i};".encode() * 1000

            await client.post("/v1/messages", headers=headers, content=pieces())
            await client.post("/v1/messages", headers=headers, content=b"")
            assert workers[1].bodies == [large, b"".join(f"piece-{i};".encode() * 1000 for i in range(5)), b""]
            assert workers[0].bodies == []

    run(body())


def test_health_and_admission_answer_for_every_worker() -> None:
    async def body() -> None:
        async with service(3) as (workers, url), httpx.AsyncClient(base_url=url) as client:
            health = await client.get("/health")
            assert health.status_code == 200 and health.json()["admission"] == {"open": False, "weight_version": None}
            assert (await client.get("/admin/admission", headers=ADMIN)).json() == health.json()["admission"]
            assert (await client.get("/admin/admission")).status_code == 401
            # Only the weight publication owner can reopen admission.
            assert (await client.post("/admin/admission", headers=ADMIN, json={"open": True})).status_code == 405
            # Workers that disagree make the service unhealthy until they agree again.
            workers[2].admission = {"open": True, "weight_version": 4}
            assert (await client.get("/health")).status_code == 503
            assert (await client.get("/admin/admission", headers=ADMIN)).status_code == 503

    run(body())


def test_weight_publication_waits_for_sessions_on_every_proxy_worker(tmp_path: Path) -> None:
    from cosmos_framework.posttrain.roles.rollout.serving.proxy import create_app
    from cosmos_framework.posttrain.tests.helpers.agent_proxy import load_agent_model, proxy_harness

    model = load_agent_model("POSTTRAIN_AGENT_TEST_MODEL")

    async def body() -> None:
        async with proxy_harness(model, tmp_path, weight_updates=True) as engines, contextlib.AsyncExitStack() as stack:
            fd = stack.enter_context(tempfile.TemporaryFile(dir="/dev/shm")).fileno()
            gate = SharedAdmission(fd)
            gate.write(False, None)
            config = replace(engines.app.state.proxy.config, processes=2)
            apps = [create_app(config, i, shared_admission=SharedAdmission(fd)) for i in range(2)]
            for app in apps:
                await stack.enter_async_context(app.router.lifespan_context(app))
            owner = apps[0].state.proxy.weights
            assert owner is not None and apps[1].state.proxy.weights is None
            native = engines.app.state.proxy.weights.replicas[0].engine
            owner.model_path = str(tmp_path)
            owner.replicas[0].engine.close()
            owner.replicas[0].engine = native
            async with forwarded(apps) as (ports, url), httpx.AsyncClient(base_url=url) as client:
                gate.set_ports(ports)
                service = replace(engines, app=apps[0], client=client)
                await service.publish(3)
                first, _ = await service.open("training")
                second, _ = await service.open("training")
                assert (session_owner(first, 2), session_owner(second, 2)) == (0, 1)
                await service.action(first, "release")

                native.pause.reset_mock()
                refused = await service.weight("suspend")
                assert refused.status_code == 409 and second in refused.text
                native.pause.assert_not_called()
                assert (await client.get("/health")).json()["admission"] == admission_state(False, 3)
                await service.action(second, "release")
                await service.publish(4)
                native.pause.assert_called_once()
                assert (await client.get("/admin/admission", headers=service.admin)).json() == admission_state(True, 4)

    run(body())


def test_a_head_request_and_an_unknown_route_answer_without_hanging() -> None:
    async def body() -> None:
        async with service(2) as (workers, url), httpx.AsyncClient(base_url=url) as client:
            assert (await client.head("/")).status_code == 404
            assert (await client.get("/nowhere")).status_code == 404
            assert (await client.put("/health")).status_code == 405

    run(body())


def test_a_request_read_as_the_response_completes_stays_for_the_next_head() -> None:
    """The response copy and the client watch can end in the same loop turn; what the watch read is the client's next
    request, kept for the connection's next head rather than dropped."""
    follow_up = b"GET /health HTTP/1.1\r\nhost: proxy\r\n\r\n"

    async def body() -> None:
        worker = asyncio.StreamReader()
        reply = b"HTTP/1.1 200 OK\r\ncontent-length: 5\r\n\r\nhello"
        worker.feed_data(reply)
        reader = asyncio.StreamReader()
        reader.feed_data(follow_up)
        reader.feed_eof()
        client, delivered = _Stream(reader), bytearray()
        kept, status = await Forwarder([1])._stream(_Stream(worker), _Collect(delivered), "GET", client)
        assert (kept, status, await client.head(), bytes(delivered)) == (True, 200, follow_up, reply)

    run(body())


def test_registration_worker_observes_abandoned_client_before_sending_credentials() -> None:
    async def body() -> None:
        app = FastAPI()
        started, disconnected = asyncio.Event(), asyncio.Event()

        @app.post("/admin/sessions")
        async def register(request: Request) -> dict:
            await request.body()
            started.set()
            while not await request.is_disconnected():
                await asyncio.sleep(0.01)
            disconnected.set()
            return {}

        async with forwarded([app, app]) as (_, url):
            reader, writer = await asyncio.open_connection("127.0.0.1", httpx.URL(url).port)
            writer.write(b"POST /admin/sessions HTTP/1.1\r\nhost: proxy\r\ncontent-length: 2\r\n\r\n{}")
            await writer.drain()
            await asyncio.wait_for(started.wait(), 3)
            writer.close()
            await writer.wait_closed()
            await asyncio.wait_for(disconnected.wait(), 3)

    run(body())
