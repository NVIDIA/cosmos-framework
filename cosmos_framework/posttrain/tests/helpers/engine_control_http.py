# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Loopback engine endpoints with controllable residency latency and HTTP failures."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlsplit


@dataclass
class EngineRequests:
    count: int
    delay_s: float = 0.0
    fail_replica: int | None = None
    release: threading.Event = field(default_factory=threading.Event)
    all_entered: threading.Event = field(default_factory=threading.Event)
    failed: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)
    entered: set[int] = field(default_factory=set)
    completed: set[int] = field(default_factory=set)
    urls: list[str] = field(default_factory=list)


@contextmanager
def engine_control_http(state: EngineRequests) -> Iterator[None]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True

        def do_POST(self) -> None:
            replica_text, operation = urlsplit(self.path).path.strip("/").split("/", 1)
            replica = int(replica_text)
            request = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            status, result = 200, {}
            if self.headers.get("Authorization") != "Bearer private":
                status = 401
            elif operation == "collective_rpc":
                body = json.loads(request)
                assert body["method"] == "posttrain_capture_sleep"
                result = {"results": [True] * 4}
            else:
                assert operation in {"sleep", "wake_up"}
                with state.lock:
                    state.entered.add(replica)
                    if len(state.entered) == state.count:
                        state.all_entered.set()
                if replica == state.fail_replica:
                    status = 503
                    state.failed.set()
                elif not state.release.wait(timeout=20):
                    status = 504
                else:
                    time.sleep(state.delay_s)
                with state.lock:
                    state.completed.add(replica)
            payload = json.dumps(result).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    class Server(ThreadingHTTPServer):
        request_queue_size = 128
        daemon_threads = True

    server = Server(("127.0.0.1", 0), Handler)
    state.urls = [f"http://127.0.0.1:{server.server_port}/{i}" for i in range(state.count)]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield
    finally:
        state.release.set()
        server.shutdown()
        server.server_close()
        thread.join()
