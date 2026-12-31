# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""The proxy's front (``processes.run_node``): one process on the service's address in front of the proxy worker
processes (``proxy_worker``), so a service keeps one proxy URL however many workers hold its sessions.

A session's requests go to the worker that owns it (``sharding``): an ``/admin/sessions/{id}...`` request by its
path's session id, any other by its session credential (``Authorization: Bearer``, else ``x-api-key``), a request
without one to worker 0, which refuses it as before. A single forwarder balances new sessions and Direct groups
by active requests and outstanding siblings. Multiple forwarders retain stateless prompt-ID routing.
Prepared input registration, sibling session creation and release route to the same worker by prompt id.
Worker zero owns all weight operations. Health and admission snapshots must agree across workers.
Only overlapping health reads with identical authorization can share a snapshot.

Requests and responses are HTTP/1.1 relayed as received. Only their heads are parsed: a body is copied in the blocks
it arrives in, its length or chunked framing tracked to find where the message ends, so a streamed reply reaches the
client as the worker sends it. Each relayed request opens its own worker connection and closes it after the response;
a client that disconnects while its response streams closes that connection, which the worker sees as its client's
disconnect. ``Expect: 100-continue`` is not supported.
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import os
import signal
import socket
import ssl
import time
from collections.abc import Coroutine, Sequence
from contextlib import suppress
from dataclasses import dataclass
from http import HTTPStatus
from http.cookiejar import CookieJar, DefaultCookiePolicy
from pathlib import Path
from typing import Any, TypeVar

import httpx

from cosmos_framework.posttrain.roles.rollout.serving.sharding import session_owner, token_owner
from cosmos_framework.posttrain.roles.rollout.serving.types import (
    DIRECT_GROUPS,
    SINGLE_TURN_ENDPOINT,
    SINGLE_TURN_PROMPTS,
    SINGLE_TURN_SIBLINGS_HEADER,
    SINGLE_TURN_STREAM_HEADER,
)

HEAD_LIMIT = 1 << 20
BLOCK = 1 << 16
LINE_LIMIT = 1 << 13
_T = TypeVar("_T")


class _Stream:
    """A connection's reader with bytes read past one message kept for the next."""

    def __init__(self, reader: asyncio.StreamReader) -> None:
        self.reader = reader
        self.buffer = bytearray()

    async def head(self) -> bytes | None:
        """The next message head through its blank line; None at end of stream before any of its bytes."""
        while True:
            end = self.buffer.find(b"\r\n\r\n")
            if end >= 0:
                head = bytes(self.buffer[: end + 4])
                del self.buffer[: end + 4]
                return head
            if len(self.buffer) > HEAD_LIMIT:
                raise ValueError("message head too large")
            block = await self.reader.read(BLOCK)
            if not block:
                if self.buffer:
                    raise ConnectionError("connection closed inside a message head")
                return None
            self.buffer += block

    async def read(self) -> bytes:
        if self.buffer:
            block = bytes(self.buffer)
            self.buffer.clear()
            return block
        return await self.reader.read(BLOCK)

    def unread(self, block: bytes) -> None:
        self.buffer[:0] = block


class _Head:
    def __init__(self, raw: bytes) -> None:
        lines = raw.decode("latin-1").split("\r\n")
        self.raw = raw
        self.start = lines[0].split(" ", 2)
        if len(self.start) < 2:
            raise ValueError(f"malformed message start line {lines[0]!r}")
        self.headers: dict[str, str] = {}
        for line in lines[1:]:
            if not line:
                continue
            name, separator, value = line.partition(":")
            if not separator:
                raise ValueError(f"malformed header line {line!r}")
            name = name.strip().lower()
            # A repeated header (only these framing and routing ones are read) joins as one list.
            self.headers[name] = f"{self.headers[name]}, {value.strip()}" if name in self.headers else value.strip()

    def framing(self) -> tuple[str, int]:
        """("chunked", 0), ("length", n), or ("close", 0) for a response read until its connection closes."""
        if "chunked" in self.headers.get("transfer-encoding", "").lower():
            return "chunked", 0
        if "content-length" in self.headers:
            return "length", int(self.headers["content-length"])
        return "close", 0

    def keeps_alive(self) -> bool:
        version = self.start[0] if self.start[0].startswith("HTTP/") else self.start[2]
        tokens = {token.strip().lower() for token in self.headers.get("connection", "").split(",")}
        return "close" not in tokens and (version == "HTTP/1.1" or "keep-alive" in tokens)


class _Chunked:
    """Where a chunked body ends, found in the blocks it arrives in without copying them."""

    def __init__(self) -> None:
        self.state, self.line, self.left, self.done = "size", bytearray(), 0, False

    def feed(self, block: bytes) -> int:
        """How many leading bytes of ``block`` belong to this body."""
        at = 0
        while at < len(block) and not self.done:
            if self.state == "data":
                take = min(self.left, len(block) - at)
                at, self.left = at + take, self.left - take
                if not self.left:
                    self.state = "size"
                continue
            newline = block.find(b"\n", at)
            if newline < 0:
                self.line += block[at:]
                if len(self.line) > LINE_LIMIT:
                    raise ValueError("chunk line too long")
                return len(block)
            self.line += block[at : newline + 1]
            at = newline + 1
            line = bytes(self.line).rstrip(b"\r\n")
            self.line.clear()
            if self.state == "trailer":
                self.done = not line
            else:
                size = int(line.split(b";", 1)[0].strip(), 16)
                # A chunk's data is followed by CRLF; the zero-size chunk by the trailer and a blank line.
                self.state, self.left = ("trailer", 0) if size == 0 else ("data", size + 2)
        return at


async def _copy(source: _Stream, target: asyncio.StreamWriter | _Collect, framing: tuple[str, int]) -> None:
    """One body from ``source`` to ``target``; bytes past its end stay in ``source``."""
    kind, left = framing
    tracker = _Chunked() if kind == "chunked" else None
    while (kind == "length" and left) or (tracker is not None and not tracker.done) or kind == "close":
        block = await source.read()
        if not block:
            if kind == "close":
                return
            raise ConnectionError("connection closed inside a message body")
        if kind == "length":
            used = min(left, len(block))
            left -= used
        elif tracker is not None:
            used = tracker.feed(block)
        else:
            used = len(block)
        if used < len(block):
            source.unread(block[used:])
        target.write(block[:used])
        await target.drain()


def _response(status: int, payload: object, keep: bool) -> bytes:
    body = json.dumps(payload).encode()
    head = [
        f"HTTP/1.1 {status} {HTTPStatus(status).phrase}",
        "content-type: application/json",
        f"content-length: {len(body)}",
    ]
    if not keep:
        head.append("connection: close")
    return ("\r\n".join(head) + "\r\n\r\n").encode("latin-1") + body


@dataclass
class _Group:
    owner: int
    pending: int  # Siblings that have not started their generation request.


@dataclass
class _Probe:
    task: asyncio.Task[tuple[int, object]]
    waiters: int = 0


class Forwarder:
    """Forwards the service's requests to its proxy workers at ``ports`` (TCP ports or UDS paths); worker ``k`` is
    ``ports[k]``."""

    def __init__(self, ports: Sequence[int | str | Path], *, timeout: float = 120.0, reuse_port: bool = False) -> None:
        if not ports:
            raise ValueError("the forwarder needs at least one proxy worker")
        self.ports: tuple[int | str, ...] = tuple(p if isinstance(p, int) else str(p) for p in ports)
        self.turn = itertools.cycle(range(len(self.ports)))
        # SO_REUSEPORT may send a group's later connections to a different forwarder.
        self._balance = not reuse_port and len(ports) > 1
        self._load = [0] * len(ports)
        self._groups: dict[str, _Group] = {}
        self.timeout = timeout
        self._clients: set[asyncio.StreamWriter] = set()
        self._closing = False
        self._workers: list[httpx.AsyncClient] = []
        self._health: dict[tuple[str, str | None, str | None], _Probe] = {}
        self._pending: set[asyncio.Task[tuple[int, object]]] = set()
        self._stop = asyncio.Event()
        self._monitor: asyncio.Task[None] | None = None
        self._stats: dict[str, float | int] = {
            "health_requests": 0,
            "health_fanouts": 0,
            "health_joined": 0,
            "health_elapsed_s": 0.0,
            "health_max_s": 0.0,
            "health_errors": 0,
            "admission_requests": 0,
            "admission_elapsed_s": 0.0,
            "admission_max_s": 0.0,
            "admission_errors": 0,
            "loop_lag_max_s": 0.0,
        }

    def diagnostics(self) -> dict[str, float | int]:
        """Cumulative request counts and caller wall times. Never include headers or worker replies."""
        return dict(self._stats, pid=os.getpid(), workers=len(self.ports), pending=len(self._pending))

    def _control_clients(self) -> list[httpx.AsyncClient]:
        # HTTPX otherwise reads the trust store for every probe, even for Unix sockets.
        context = ssl.create_default_context()
        clients = []
        for target in self.ports:
            uds = target if isinstance(target, str) else None
            transport = httpx.AsyncHTTPTransport(uds=uds, verify=context, trust_env=False)
            clients.append(
                httpx.AsyncClient(
                    base_url="http://localhost" if uds is not None else f"http://127.0.0.1:{target}",
                    transport=transport,
                    timeout=self.timeout,
                    trust_env=False,
                    # Share connections, never authentication state, between unrelated callers.
                    cookies=CookieJar(policy=DefaultCookiePolicy(allowed_domains=[])),
                )
            )
        return clients

    async def start(self, listener: socket.socket) -> asyncio.Server:
        """Serve on ``listener``, the service's bound public socket (``processes.proxy_listener``)."""
        self._workers = await asyncio.to_thread(self._control_clients)
        try:
            server = await asyncio.start_server(self._connection, sock=listener, backlog=8192, limit=BLOCK)
        except BaseException:
            await asyncio.gather(*(client.aclose() for client in self._workers))
            raise
        self._monitor = asyncio.create_task(self._monitor_control(server))
        return server

    async def _monitor_control(self, server: asyncio.Server) -> None:
        # Also release pooled connections if the caller closes the returned server directly.
        report_at = time.monotonic() + 60
        window_lag = 0.0
        try:
            while server.is_serving() and not self._stop.is_set():
                wake = time.monotonic() + 0.25
                try:
                    async with asyncio.timeout(0.25):
                        await self._stop.wait()
                except TimeoutError:
                    now = time.monotonic()
                    window_lag = max(window_lag, now - wake)
                    self._stats["loop_lag_max_s"] = max(self._stats["loop_lag_max_s"], window_lag)
                    if now >= report_at:
                        sample = dict(self.diagnostics(), window_lag_max_s=window_lag, utc_ns=time.time_ns())
                        with suppress(OSError, ValueError):  # A logging failure must not stop forwarding.
                            await asyncio.to_thread(print, "FORWARDER_TIMING", json.dumps(sample), flush=True)
                        report_at = now + 60
                        window_lag = 0.0
        finally:
            self._closing = True
            pending = tuple(self._pending)
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            await asyncio.gather(*(client.aclose() for client in self._workers))

    async def serve(self, listener: socket.socket) -> None:
        """Serve on ``listener`` until cancelled, then ``close``."""
        server = await self.start(listener)
        try:
            await asyncio.Event().wait()
        finally:
            await self.close(server)

    async def close(self, server: asyncio.Server) -> None:
        """Stop accepting, drop every client connection and wait until ``server`` has closed.

        On the default event loop an ``asyncio.Server`` closes (``wait_closed``, also inside ``serve_forever`` and
        ``async with``) only once every client connection has (Python 3.12), so one idle keep-alive client would
        hold the service's shutdown.
        """
        self._closing = True
        server.close()
        for writer in tuple(self._clients):
            writer.transport.abort()
        self._stop.set()
        if self._monitor is not None:
            await asyncio.shield(self._monitor)
        await server.wait_closed()

    def _owner(self, method: str, path: str, head: _Head) -> int:
        n = len(self.ports)
        if path == "/admin/weights" or path.startswith("/admin/weights/"):
            return 0
        if (
            method == "POST"
            and path == SINGLE_TURN_ENDPOINT
            and head.headers.get(SINGLE_TURN_STREAM_HEADER.lower()) == "stream"
        ):
            if prompt_id := head.headers.get("x-posttrain-prompt-id"):
                return session_owner(prompt_id, n)
            return next(self.turn)
        if path.startswith(SINGLE_TURN_PROMPTS + "/") or path.startswith(DIRECT_GROUPS + "/"):
            return session_owner(path.rsplit("/", 1)[1], n)
        if path in {SINGLE_TURN_PROMPTS, DIRECT_GROUPS} or (method == "POST" and path == "/admin/sessions"):
            if prompt_id := head.headers.get("x-posttrain-prompt-id"):
                return session_owner(prompt_id, n)
            return next(self.turn)
        if path.startswith("/admin/sessions/"):
            return session_owner(path.split("/")[3], n)
        authorization = head.headers.get("authorization", "")
        token = authorization.removeprefix("Bearer ") if authorization else head.headers.get("x-api-key", "")
        return token_owner(token, n) if token else 0

    def _least_loaded(self) -> int:
        minimum = min(self._load)
        return next(i for i in self.turn if self._load[i] == minimum)

    async def _forward(
        self, method: str, path: str, head: _Head, client: _Stream, writer: asyncio.StreamWriter
    ) -> bool:
        if method == "POST" and path.startswith("/admin/weights/"):
            # Keep existing readers alive, but a new reader must not join a probe
            # started before the gate changed or before publication completed.
            self._health.clear()
            try:
                keep, _ = await self._relay(self._owner(method, path, head), method, head, client, writer)
                return keep
            finally:
                self._health.clear()
        if not self._balance:
            keep, _ = await self._relay(self._owner(method, path, head), method, head, client, writer)
            return keep

        # Choose and charge before the first await so simultaneous registrations see each other.
        deleting = method == "DELETE" and path.startswith(DIRECT_GROUPS + "/")
        gid = path.rsplit("/", 1)[1] if deleting else head.headers.get("x-posttrain-prompt-id", "")
        group = self._groups.get(gid)
        opening = method == "POST" and path == "/admin/sessions"
        registering = method == "POST" and path == DIRECT_GROUPS
        # Clients without a size hint keep the original prompt-ID routing.
        created = False
        if registering and gid and group is None:
            size = head.headers.get(SINGLE_TURN_SIBLINGS_HEADER.lower(), "")
            if 0 < len(size) <= 9 and size.isdecimal() and (siblings := int(size)) > 0:
                group = self._groups[gid] = _Group(self._least_loaded(), siblings)
                self._load[group.owner] += siblings
                created = True

        if group is not None and (opening or registering or deleting):
            owner = group.owner
        elif opening and not gid:
            owner = self._least_loaded()
        else:
            owner = self._owner(method, path, head)

        generation = method == "POST" and path in ("/v1/chat/completions", "/v1/responses", "/v1/messages")
        charged = generation or (opening and not gid)
        # Credentials always determine the generation owner. Only transfer a matching reservation.
        if generation and group is not None and group.owner == owner and group.pending:
            group.pending -= 1
        elif charged:
            self._load[owner] += 1
        status = 0
        try:
            keep, status = await self._relay(owner, method, head, client, writer)
            return keep
        finally:
            if charged:
                self._load[owner] -= 1
            accepted = 200 <= status < 300
            forget = (created and not accepted) or (deleting and accepted)
            if forget and group is not None and self._groups.get(gid) is group:
                self._load[group.owner] -= group.pending
                del self._groups[gid]

    async def _connection(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        if self._closing:
            # Accepted before ``close`` but handled after it took its snapshot of the clients.
            writer.transport.abort()
            return
        self._clients.add(writer)
        sock = writer.get_extra_info("socket")
        if sock is not None and sock.family in (socket.AF_INET, socket.AF_INET6):
            try:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
        client = _Stream(reader)
        try:
            while True:
                try:
                    raw = await client.head()
                    if raw is None:
                        return
                    head = _Head(raw)
                except (ValueError, ConnectionError):
                    return
                if len(head.start) != 3:
                    return
                method, target = head.start[0], head.start[1]
                path = target.split("?", 1)[0]
                keep = head.keeps_alive()
                if path in ("/health", "/admin/admission"):
                    body = bytearray()
                    sink = _Collect(body)
                    await _copy(client, sink, head.framing() if head.framing()[0] != "close" else ("length", 0))
                    result = await self._while_connected(client, self._service_wide(method, path, head))
                    if result is None:
                        return
                    status, payload = result
                    writer.write(_response(status, payload, keep))
                    await writer.drain()
                elif not await self._forward(method, path, head, client, writer):
                    return
                if not keep:
                    return
        except (ConnectionError, ValueError):
            # A peer that closed or sent a malformed message ends the connection; the worker sees its own side close.
            return
        finally:
            self._clients.discard(writer)
            writer.close()

    async def _open_upstream(self, owner: int) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        target = self.ports[owner]
        if isinstance(target, int):
            reader, writer = await asyncio.open_connection("127.0.0.1", target, limit=BLOCK)
            sock = writer.get_extra_info("socket")
            if sock is not None:
                try:
                    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                except OSError:
                    pass
            return reader, writer
        return await asyncio.open_unix_connection(target, limit=BLOCK)

    async def _relay(
        self, owner: int, method: str, head: _Head, client: _Stream, writer: asyncio.StreamWriter
    ) -> tuple[bool, int]:
        """Return whether to keep the client connection and the final response status."""
        try:
            upstream_reader, upstream = await self._open_upstream(owner)
        except OSError as error:
            writer.write(_response(502, {"error": f"proxy worker {owner} is unreachable: {error}"}, False))
            await writer.drain()
            return False, 502
        worker = _Stream(upstream_reader)
        try:
            upstream.write(head.raw)
            request = head.framing()
            await _copy(client, upstream, request if request[0] != "close" else ("length", 0))
            return await self._stream(worker, writer, method, client)
        finally:
            upstream.close()

    async def _stream(
        self, worker: _Stream, writer: asyncio.StreamWriter | _Collect, method: str, client: _Stream
    ) -> tuple[bool, int]:
        """Watch the client from request submission through the final response byte. A worker assigning or rendering
        a session also needs the disconnect signal while it is still preparing its response headers."""

        async def respond() -> tuple[bool, int]:
            while True:
                raw = await worker.head()
                if raw is None:
                    raise ConnectionError("proxy worker closed before answering")
                response = _Head(raw)
                status = int(response.start[1])
                writer.write(raw)
                if 100 <= status < 200:
                    await writer.drain()
                    continue
                framing = ("length", 0) if method == "HEAD" or status in (204, 304) else response.framing()
                await _copy(worker, writer, framing)
                return response.keeps_alive() and framing[0] != "close", status

        return await self._while_connected(client, respond()) or (False, 0)

    @staticmethod
    async def _while_connected(client: _Stream, operation: Coroutine[Any, Any, _T]) -> _T | None:
        copying = asyncio.create_task(operation)
        watching = asyncio.create_task(client.reader.read(BLOCK))
        try:
            done, _ = await asyncio.wait({copying, watching}, return_when=asyncio.FIRST_COMPLETED)
            if copying in done:
                if watching in done:  # the client's next request arrived in the same turn
                    client.buffer.extend(watching.result())
                return copying.result()
            # Bytes past the submitted body belong to the next pipelined request, after any buffered bytes.
            early = watching.result()
            if not early:
                return None
            client.buffer.extend(early)
            return await copying
        finally:
            for task in (copying, watching):
                task.cancel()
            await asyncio.gather(copying, watching, return_exceptions=True)

    async def _service_wide(self, method: str, path: str, head: _Head) -> tuple[int, object]:
        if method != "GET":
            return 405, {"error": f"{method} {path} is not served"}
        if self._closing:
            raise asyncio.CancelledError
        started = time.monotonic()
        health = path == "/health"
        label = "health" if health else "admission"
        self._stats[label + "_requests"] += 1
        auth = head.headers.get("authorization")
        key = (head.start[1], auth, head.headers.get("x-api-key"))
        probe = self._health.get(key) if health else None
        if probe is None or probe.task.done():
            probe = _Probe(asyncio.create_task(self._snapshot(path, auth)))
            self._pending.add(probe.task)
            probe.task.add_done_callback(self._pending.discard)
            if health:
                self._health[key] = probe
                self._stats["health_fanouts"] += 1
        else:
            self._stats["health_joined"] += 1
        probe.waiters += 1
        try:
            result = await asyncio.shield(probe.task)
            if result[0] >= 400:
                self._stats[label + "_errors"] += 1
            return result
        finally:
            elapsed = time.monotonic() - started
            self._stats[label + "_elapsed_s"] += elapsed
            self._stats[label + "_max_s"] = max(self._stats[label + "_max_s"], elapsed)
            probe.waiters -= 1
            if not probe.waiters:
                if self._health.get(key) is probe:
                    del self._health[key]
                if not probe.task.done():
                    probe.task.cancel()
                    await asyncio.gather(probe.task, return_exceptions=True)

    async def _snapshot(self, path: str, auth: str | None) -> tuple[int, object]:
        headers = {"authorization": auth} if auth is not None else {}

        async def ask(client: httpx.AsyncClient) -> tuple[int, object]:
            try:
                answer = await client.get(path, headers=headers)
            except httpx.HTTPError as error:
                return 502, {"error": f"{type(error).__name__}: {error}"}
            try:
                return answer.status_code, answer.json()
            except ValueError:
                return answer.status_code, {"error": answer.text}

        answers = await asyncio.gather(*(ask(client) for client in self._workers))
        if all(answer == answers[0] for answer in answers):
            return answers[0]
        workers = [{"worker": k, "status": status, "answer": payload} for k, (status, payload) in enumerate(answers)]
        return 503, {"error": "proxy workers disagree", "workers": workers}


class _Collect:
    """A writer that keeps what it is given (a service-wide request's body)."""

    def __init__(self, sink: bytearray) -> None:
        self.sink = sink

    def write(self, data: bytes) -> None:
        self.sink += data

    async def drain(self) -> None:
        return None


def main() -> None:
    """Run one dedicated forwarder process (with optional ``SO_REUSEPORT``) for ``processes.run_node``."""
    from cosmos_framework.posttrain.checkpoint.io import atomic_write_json
    from cosmos_framework.posttrain.roles.rollout.serving.processes import proxy_listener

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--targets", required=True, help="JSON file listing proxy worker ports or UDS paths")
    parser.add_argument("--ready", required=True, help="Where this forwarder records readiness")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--reuse-port", action="store_true")
    args = parser.parse_args()
    targets: list[int | str] = json.loads(Path(args.targets).read_text())
    try:
        import uvloop

        uvloop.install()
    except ImportError:
        pass

    async def serve_forever() -> None:
        listener = proxy_listener(args.host, args.port, reuse_port=args.reuse_port, allow_existing=args.reuse_port)
        current = asyncio.current_task()
        assert current is not None
        for sig in (signal.SIGTERM, signal.SIGINT):
            asyncio.get_running_loop().add_signal_handler(sig, current.cancel)
        forwarder = Forwarder(targets, reuse_port=args.reuse_port)
        # Stagger each child forwarder's initial round-robin cursor across workers.
        for _ in range(args.index % len(targets)):
            next(forwarder.turn)
        server = await forwarder.start(listener)
        atomic_write_json(args.ready, {"index": args.index, "port": args.port, "pid": os.getpid()})
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            pass
        finally:
            await forwarder.close(server)

    asyncio.run(serve_forever())


if __name__ == "__main__":
    main()
