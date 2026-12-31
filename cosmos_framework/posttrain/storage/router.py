# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Node-0 `StorageRouter` service owning sharded `TransferQueue` topology discovery and partition lifecycle."""

from __future__ import annotations

import hmac
import json
from concurrent.futures import ThreadPoolExecutor
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import unquote, urlparse

from cosmos_framework.posttrain.storage.sft import SFTBudget
from cosmos_framework.posttrain.storage.simple_storage import connect_shards


class StorageRouter:
    """Thread-safe HTTP control-plane coordinator running on Node 0 over `K` real `TransferQueue` shards."""

    def __init__(
        self,
        *,
        bind_host: str,
        port: int,
        advertise_host: str,
        launch_id: str,
        backend_name: str,
        token: str,
        shards: list[dict[str, Any]],
        sft_max_bytes: int = 0,
    ) -> None:
        self.launch_id = launch_id
        self.backend_name = backend_name
        self.token = token
        self.shards = sorted(shards, key=lambda s: int(s["shard_id"]))
        self._pool = ThreadPoolExecutor(max_workers=min(32, max(4, len(self.shards))))
        self._tq_clients = connect_shards(self.shards, "admin")
        self.sft = SFTBudget(sft_max_bytes)

        router_self = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def _authorized(self) -> bool:
                if not router_self.token:
                    return True
                auth = self.headers.get("Authorization", "")
                if auth.startswith("Bearer "):
                    return hmac.compare_digest(auth[7:].strip(), router_self.token)
                return False

            def _send_json(self, status: int, body_obj: Any) -> None:
                raw = json.dumps(body_obj).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                path = urlparse(self.path).path.rstrip("/") or "/"
                if path == "/health":
                    try:
                        router_self.check_cluster_health()
                    except Exception as exc:
                        self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"status": "degraded", "error": str(exc)})
                        return
                    self._send_json(HTTPStatus.OK, {"status": "ok", "launch_id": router_self.launch_id})
                    return

                if not self._authorized():
                    self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "unauthorized"})
                    return

                if path == "/describe":
                    self._send_json(HTTPStatus.OK, router_self.describe())
                    return
                if path == "/sft/stats":
                    self._send_json(HTTPStatus.OK, router_self.sft.stats())
                    return

                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"unknown route {path!r}"})

            def do_POST(self) -> None:
                if not self._authorized():
                    self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "unauthorized"})
                    return
                parts = urlparse(self.path).path.strip("/").split("/")
                if len(parts) == 7 and parts[0] == "namespaces" and parts[2] == "sft":
                    try:
                        namespace = unquote(parts[1])
                        status = router_self.sft.update(namespace, unquote(parts[3]), parts[4], int(parts[5]), parts[6])
                        if status == "retired" and parts[6] in ("commit", "uncertain"):
                            # A producer outlived the retirement grace. Sweep its late PUT again.
                            router_self.clear_namespace(namespace)
                    except ValueError as exc:
                        self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
                        return
                    except Exception as exc:
                        self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
                        return
                    self._send_json(HTTPStatus.OK, {"status": status})
                    return
                if len(parts) != 3 or parts[0] != "namespaces" or not parts[1] or parts[2] != "clear":
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "unknown POST route"})
                    return
                namespace = unquote(parts[1])
                try:
                    router_self.clear_namespace(namespace)
                except Exception as exc:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
                    return
                self._send_json(HTTPStatus.OK, {"namespace": namespace})

        self._httpd = ThreadingHTTPServer((bind_host, port), Handler)
        self.bound_port = self._httpd.server_address[1]
        self.router_url = f"http://{advertise_host}:{self.bound_port}"

    def describe(self) -> dict[str, Any]:
        return {
            "launch_id": self.launch_id,
            "backend": self.backend_name,
            "shards": self.shards,
        }

    def check_cluster_health(self) -> None:
        # An existence probe reaches the controller without reading its key inventory.
        def ping(client: Any) -> None:
            client._run_coroutine(client.async_kv_exists(keys=["ping"], partition_id="__health"))

        list(self._pool.map(ping, self._tq_clients))

    def clear_namespace(self, namespace: str) -> None:
        """Clear just the requested partition, including on shards that received no rows."""
        if namespace.startswith("sft-"):
            self.sft.retire(namespace)
        list(self._pool.map(lambda client: client.clear_partition(namespace), self._tq_clients))
        if namespace.startswith("sft-"):
            self.sft.cleared(namespace)

    def serve_forever(self) -> None:
        self._httpd.serve_forever()

    def shutdown(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._pool.shutdown(wait=True)
        for c in self._tq_clients:
            c.close()
