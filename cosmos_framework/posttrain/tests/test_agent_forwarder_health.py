# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Health probes share in-flight work and reusable connections, never a previous admission decision."""

from __future__ import annotations

import asyncio
import ssl
import tempfile
import threading
from collections import Counter
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path

import httpx
import pytest
from aiohttp import web

from cosmos_framework.posttrain.roles.rollout.serving.forwarder import Forwarder, _Head
from cosmos_framework.posttrain.roles.rollout.serving.processes import proxy_listener

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


class _Worker:
    def __init__(self) -> None:
        self.version = 1
        self.calls: Counter[tuple[str, str | None]] = Counter()
        self.transports: set[asyncio.Transport] = set()
        self.cookies: list[str] = []
        self.entered = asyncio.Event()
        self.disconnected = asyncio.Event()
        self.reply = asyncio.Event()
        self.reply.set()

    async def handle(self, request: web.Request) -> web.Response:
        auth = request.headers.get("Authorization")
        self.calls[request.path, auth] += 1
        if request.transport is not None:
            self.transports.add(request.transport)
        if cookie := request.headers.get("Cookie"):
            self.cookies.append(cookie)
        version = self.version
        self.entered.set()
        try:
            await self.reply.wait()
        except asyncio.CancelledError:
            self.disconnected.set()
            raise
        if request.path == "/admin/admission" and auth != "Bearer admin":
            raise web.HTTPUnauthorized()
        response = web.json_response({"version": version, "caller": auth})
        response.set_cookie("private", "do-not-replay")
        return response

    async def publish(self, request: web.Request) -> web.Response:
        self.version += 1
        return web.json_response({"version": self.version})


@asynccontextmanager
async def _workers(*workers: _Worker) -> AsyncIterator[list[int | Path]]:
    # Use a short local path even if pytest's workspace exceeds the UDS path limit.
    with tempfile.TemporaryDirectory(dir="/tmp") as directory:
        async with asyncio.timeout(5), AsyncExitStack() as stack:
            targets: list[int | Path] = []
            for i, worker in enumerate(workers):
                app = web.Application()
                app.router.add_get("/health", worker.handle)
                app.router.add_get("/admin/admission", worker.handle)
                app.router.add_post("/admin/weights/publish", worker.publish)
                runner = web.AppRunner(app, handler_cancellation=True, shutdown_timeout=0.2)
                await runner.setup()
                stack.push_async_callback(runner.cleanup)
                if i:
                    path = Path(directory) / f"worker-{i}.sock"
                    await web.UnixSite(runner, path).start()
                    targets.append(path)
                else:
                    await web.TCPSite(runner, "127.0.0.1", 0).start()
                    targets.append(runner.addresses[0][1])
            yield targets


def test_service_wide_probes_reuse_tcp_and_uds_connections_without_retaining_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clients: list[httpx.AsyncClient] = []
    contexts: list[tuple[int, ssl.SSLContext]] = []
    create_context = ssl.create_default_context

    def make_context(*args, **kwargs) -> ssl.SSLContext:
        context = create_context(*args, **kwargs)
        contexts.append((threading.get_ident(), context))
        return context

    class Client(httpx.AsyncClient):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            clients.append(self)

    async def body() -> None:
        tcp, uds = _Worker(), _Worker()
        async with _workers(tcp, uds) as targets, httpx.AsyncClient(trust_env=False) as caller:
            monkeypatch.setattr(httpx, "AsyncClient", Client)
            monkeypatch.setattr(ssl, "create_default_context", make_context)
            front = Forwarder(targets)
            server = await front.start(proxy_listener("127.0.0.1", 0))
            url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
            try:
                assert (await caller.get(url + "/health")).json()["version"] == tcp.version
                initial = list(clients)
                uds.version += 1
                mismatch = await caller.get(url + "/health")
                assert mismatch.status_code == 503
                assert [w["answer"]["version"] for w in mismatch.json()["workers"]] == [tcp.version, uds.version]
                tcp.version = uds.version
                assert (await caller.get(url + "/health")).json()["version"] == uds.version
                admission = url + "/admin/admission"
                assert (await caller.get(admission, headers={"Authorization": "Bearer admin"})).status_code == 200
                assert (await caller.get(admission)).status_code == 401
                assert len(initial) == 2 and clients == initial
                assert len(contexts) == 1 and contexts[0][0] != threading.get_ident()
                assert front.diagnostics()["health_errors"] == 1 and front.diagnostics()["admission_errors"] == 1
                for worker in (tcp, uds):
                    assert len(worker.transports) == 1 and not worker.cookies
                    assert worker.calls["/health", None] == 3
            finally:
                await front.close(server)
            assert all(client.is_closed for client in clients)

    asyncio.run(body())


def test_overlapping_health_probes_share_only_identical_credentials_and_survive_one_cancellation() -> None:
    async def body() -> None:
        worker = _Worker()
        worker.reply.clear()
        async with _workers(worker) as targets:
            front = Forwarder(targets)
            server = await front.start(proxy_listener("127.0.0.1", 0))

            async def get(headers: str, path: str = "/health") -> tuple[int, object]:
                head = _Head(f"GET {path} HTTP/1.1\r\n{headers}\r\n\r\n".encode())
                return await front._service_wide("GET", path, head)

            try:
                admin = "Authorization: Bearer admin"
                owner = asyncio.create_task(get(admin))
                await worker.entered.wait()
                calls = [
                    asyncio.create_task(get(headers))
                    for headers in (
                        admin,
                        "Authorization: Bearer other",
                        "",
                        "Authorization:",
                        admin + "\r\nX-API-Key: key",
                    )
                ]
                admission = [asyncio.create_task(get(admin, "/admin/admission")) for _ in range(2)]
                await asyncio.sleep(0)  # Let the overlapping readers join before the first reader leaves.
                owner.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await owner
                worker.reply.set()
                replies = await asyncio.gather(*calls)
                assert replies == [
                    (200, {"version": worker.version, "caller": auth})
                    for auth in ("Bearer admin", "Bearer other", None, "", "Bearer admin")
                ]
                assert all(status == 200 for status, _ in await asyncio.gather(*admission))
                assert worker.calls["/health", "Bearer admin"] == 2
                assert worker.calls["/admin/admission", "Bearer admin"] == 2
                assert not worker.disconnected.is_set()
            finally:
                await front.close(server)
            stats = front.diagnostics()
            assert stats["health_requests"] == len(calls) + 1
            assert stats["health_fanouts"] == len(calls) and stats["health_joined"] == 1
            assert stats["admission_requests"] == len(admission)
            assert stats["health_elapsed_s"] > 0 and stats["admission_elapsed_s"] > 0
            assert stats["loop_lag_max_s"] >= 0
            assert stats["pending"] == 0 and all(isinstance(value, (int, float)) for value in stats.values())

    asyncio.run(body())


def test_health_after_publication_does_not_join_an_older_read() -> None:
    async def body() -> None:
        worker = _Worker()
        worker.reply.clear()
        async with _workers(worker) as targets, httpx.AsyncClient(trust_env=False) as caller:
            front = Forwarder(targets)
            server = await front.start(proxy_listener("127.0.0.1", 0))
            url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
            try:
                before = asyncio.create_task(caller.get(url + "/health"))
                await worker.entered.wait()
                assert (await caller.post(url + "/admin/weights/publish")).json()["version"] == 2
                worker.entered.clear()
                after = asyncio.create_task(caller.get(url + "/health"))
                await worker.entered.wait()
                worker.reply.set()
                assert (await before).json()["version"] == 1
                assert (await after).json()["version"] == 2
                assert front.diagnostics()["health_fanouts"] == 2
            finally:
                worker.reply.set()
                await front.close(server)

    asyncio.run(body())


def test_timed_out_disconnected_and_shutdown_health_probes_release_the_worker() -> None:
    async def body() -> None:
        worker = _Worker()
        worker.reply.clear()
        async with _workers(worker) as targets, httpx.AsyncClient(trust_env=False) as caller:
            front = Forwarder(targets, timeout=0.2)
            server = await front.start(proxy_listener("127.0.0.1", 0))
            try:
                timeout = await caller.get(f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/health")
                assert timeout.status_code == 502 and "Timeout" in timeout.json()["error"]
                await worker.disconnected.wait()
            finally:
                await front.close(server)

            # A dropped client and shutdown must both stop the upstream before its own timeout.
            front = Forwarder(targets, timeout=30)
            server = await front.start(proxy_listener("127.0.0.1", 0))
            port = server.sockets[0].getsockname()[1]
            url = f"http://127.0.0.1:{port}/health"
            try:
                worker.entered.clear()
                worker.disconnected.clear()
                _, writer = await asyncio.open_connection("127.0.0.1", port)
                writer.write(b"GET /health HTTP/1.1\r\nHost: local\r\n\r\n")
                await writer.drain()
                await worker.entered.wait()
                writer.close()
                await writer.wait_closed()
                await worker.disconnected.wait()
                worker.reply.set()
                assert (await caller.get(url)).status_code == 200

                worker.entered.clear()
                worker.disconnected.clear()
                worker.reply.clear()
                pending = asyncio.create_task(caller.get(url))
                await worker.entered.wait()
                assert front.diagnostics()["pending"] == 1
            finally:
                await front.close(server)
            await worker.disconnected.wait()
            with pytest.raises(httpx.TransportError):
                await pending
            assert front.diagnostics()["pending"] == 0

    asyncio.run(body())
