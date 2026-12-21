# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Loopback vLLM token-in server shared by external teacher and Ray scoring tests."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

SERVED_MODEL = "teacher-a"


class TeacherServer:
    """A local OpenAI-compatible model listing and token-in scoring endpoint."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def _send(self, status: int, body: Any) -> None:
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:
                self._send(200, {"data": [{"id": SERVED_MODEL, "root": "/models/a", "max_model_len": 1024}]})

            def do_POST(self) -> None:
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                server.requests.append({"path": self.path, **payload})
                if self.path != "/inference/v1/generate":
                    self._send(404, {"detail": "Not Found"})
                else:
                    ids, width = payload["token_ids"], payload["sampling_params"]["prompt_logprobs"]
                    entries: list[Any] = [None]
                    for token in ids[1:]:
                        # A proper distribution: each candidate ~0.08, the realized token ~0.05.
                        entry = {
                            str(candidate): {"logprob": -2.5 - 0.01 * rank}
                            for rank, candidate in enumerate(range(width))
                        }
                        entry[str(token)] = {"logprob": -3.0}
                        entries.append(entry)
                    self._send(
                        200,
                        {
                            "choices": [{"index": 0, "text": "x", "token_ids": [0]}],
                            "prompt_logprobs": entries,
                            "prompt_token_ids": ids,
                        },
                    )

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self) -> TeacherServer:
        self.thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
