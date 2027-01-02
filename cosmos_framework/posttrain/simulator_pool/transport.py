# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Handle HTTP communication between clients, the pool, and workers, and check each request's signature."""

import hmac
import http.client
import json
import threading
import time
import urllib.error
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from cosmos_framework.posttrain.simulator_pool import client
from cosmos_framework.posttrain.simulator_pool.client import say
from cosmos_framework.posttrain.simulator_pool.pool import WORKER_TIMEOUT, Pool
from cosmos_framework.posttrain.simulator_pool.worker import Worker

# What a server is made of: the answer to a request (its method, its path's parts, its JSON body), or None if
# it has no such path. KeyError: no such simulator (404). ValueError: the request cannot be met (400).
Api = Callable[[str, list[str], dict], dict | None]
# Seconds a signed request stays valid, which is also how far apart the machines' clocks may be.
SIGNATURE_S = 300
# What a server reads before it knows the sender: this many bytes, each part of them arriving within this many seconds.
MAX_BODY = 64 * 2**20
READ_S = 60


def pool_api(pool: Pool, token: str | None = None) -> Api:
    """Route client requests and worker registrations to the pool.

    The pool uses `token` for outgoing requests to remote workers.
    """

    def answer(method: str, parts: list[str], body: dict) -> dict | None:
        match method, parts:
            case "GET", ["status"]:
                return pool.status()
            case "POST", ["simulators"]:
                return pool.acquire(body)
            case "GET", ["simulators", simulator_id]:
                return pool.simulator(simulator_id)
            case "DELETE", ["simulators", simulator_id]:
                return pool.release(simulator_id)
            case "POST", ["workers"]:
                return pool.register(
                    body["url"],
                    RemoteWorker(body["url"], token),
                    {int(gpu): total for gpu, total in body["gpus"].items()},
                    worker_group=str(body.get("worker_group") or ""),
                    held=body.get("held"),
                    readings=body.get("readings"),
                    cpu_memory_mib=body.get("cpu_memory_mib"),
                    held_cpu_memory_mib=body.get("held_cpu_memory_mib"),
                )
        return None

    return answer


def worker_api(worker: Worker) -> Api:
    """Route the pool's start, status, and release requests to a worker."""

    def answer(method: str, parts: list[str], body: dict) -> dict | None:
        match method, parts:
            case "GET", ["status"]:
                return worker.status()
            case "POST", ["simulators"]:
                return worker.start(
                    body["id"], int(body["gpu"]), body.get("gpu_memory_mib"), body["launch"], body.get("cpu_memory_mib")
                )
            case "GET", ["simulators", simulator_id]:
                return worker.view(simulator_id)
            case "DELETE", ["simulators", simulator_id]:
                return worker.release(simulator_id)
        return None

    return answer


def registration(worker: Worker, url: str) -> dict:
    """Build a worker registration with GPU capacities, CPU memory, reservations, and usage metrics."""
    return {
        "url": url,
        "worker_group": worker.worker_group,
        "gpus": worker.total_mib,
        "cpu_memory_mib": worker.cpu_memory_mib,
        "held": worker.held(),
        "held_cpu_memory_mib": worker.held_cpu_memory_mib(),
        "readings": worker.readings(),
    }


class RemoteWorker:
    """Implement `WorkerHandle` over HTTP for a worker on another machine."""

    def __init__(self, url: str, token: str | None = None) -> None:
        self.url, self.token = url, token

    def start(
        self, simulator_id: str, gpu: int, gpu_memory_mib: int | None, launch: dict, cpu_memory_mib: int | None = None
    ) -> dict:
        body = {
            "id": simulator_id,
            "gpu": gpu,
            "gpu_memory_mib": gpu_memory_mib,
            "cpu_memory_mib": cpu_memory_mib,
            "launch": launch,
        }
        return self._call("POST", "/simulators", body)

    def view(self, simulator_id: str) -> dict:
        return self._call("GET", f"/simulators/{simulator_id}")

    def release(self, simulator_id: str, timeout: float | None = None) -> dict:
        return self._call("DELETE", f"/simulators/{simulator_id}", timeout=timeout or 60)

    def _call(self, method: str, path: str, body: dict | None = None, timeout: float = 60) -> dict:
        try:
            return client.call(method, self.url + path, self.token, body, timeout=timeout)
        except urllib.error.HTTPError as failure:  # the worker answered: what it said is not "out of reach"
            if failure.code == 404 and method != "POST":
                raise KeyError(path) from failure
            if failure.code == 400 and method == "POST":
                try:
                    message = failure.read(300).decode(errors="replace")
                except (http.client.HTTPException, OSError):
                    message = "worker rejected the start request"
                raise ValueError(message) from failure
            raise
        except (http.client.HTTPException, ValueError) as failure:
            # An incomplete or invalid response is not an explicit rejection of the start.
            raise OSError(f"invalid worker response: {failure}") from failure


def keep_registered(register: Callable[[], Any], *, every: float = 15, give_up_after: float = WORKER_TIMEOUT) -> None:
    """Periodically register the worker and report the simulators it holds.

    Wait `every` seconds between attempts. Return after `give_up_after` seconds without success.
    """
    last_answer = time.monotonic()
    while time.monotonic() - last_answer < give_up_after:
        try:
            register()
            last_answer = time.monotonic()
        except (OSError, ValueError, http.client.HTTPException):
            pass
        time.sleep(every)


def serve(api: Api, port: int, token: str | None = None) -> ThreadingHTTPServer:
    """Create an HTTP server for the pool or worker. Call `serve_forever()` to start it.

    Without a token, the server accepts only local connections on `127.0.0.1`. With one, it accepts
    requests signed with it (`client.signature`), each signature once.
    """
    accepted: dict[str, float] = {}  # the signatures of the last SIGNATURE_S, oldest first
    lock = threading.Lock()

    def signed(header: str | None, method: str, path: str, data: bytes) -> bool:
        kind, _, value = (header or "").partition(" ")
        stamp = value.rpartition("-")[0]
        try:
            age = abs(time.time() - float(stamp.partition("-")[0]))
        except ValueError:
            return False
        expected = client.signature(token or "", method, path, data, stamp)
        if kind != "Signature" or age > SIGNATURE_S or not hmac.compare_digest(value.encode(), expected.encode()):
            return False
        with lock:
            now = time.monotonic()
            while accepted and now - next(iter(accepted.values())) > 2 * SIGNATURE_S:
                del accepted[next(iter(accepted))]
            if value in accepted:  # a copy of a request already made
                return False
            accepted[value] = now
            return True

    class Handler(BaseHTTPRequestHandler):
        timeout = READ_S  # of each read from the connection, so that a silent peer does not keep its thread

        def _answer(self, code: int, body: dict) -> None:
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _handle(self) -> None:
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                return self._answer(400, {"error": "the Content-Length is not a number"})
            if not 0 <= length <= MAX_BODY:
                return self._answer(413, {"error": f"a request carries at most {MAX_BODY} bytes"})
            try:
                data = self.rfile.read(length)
            except OSError:  # the peer did not send what it announced in time
                self.close_connection = True
                return None
            if token is not None and not signed(self.headers.get("Authorization"), self.command, self.path, data):
                wrong = f"not signed with this server's token, or signed more than {SIGNATURE_S} s ago"
                return self._answer(401, {"error": wrong})
            parts = [part for part in self.path.split("/") if part]
            try:
                body = json.loads(data or b"{}")
                answer = api(self.command, parts, body)
            except KeyError:
                return self._answer(404, {"error": "no such simulator"})
            except ValueError as failure:
                return self._answer(400, {"error": str(failure)})
            if answer is None:
                return self._answer(404, {"error": "no such path"})
            self._answer(200, answer)

        do_GET = do_POST = do_DELETE = _handle

        def log_message(self, format: str, *args: Any) -> None:
            if self.command != "GET":  # the trials' polls would bury everything else
                say(f"{self.address_string()} {format % args}")

    class Server(ThreadingHTTPServer):
        request_queue_size = 512  # a run's trials all ask at once; the default of 5 refuses most of them

    return Server(("0.0.0.0" if token else "127.0.0.1", port), Handler)  # without a token, this machine only
