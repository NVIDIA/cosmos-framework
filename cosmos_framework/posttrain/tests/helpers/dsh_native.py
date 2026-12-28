# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""A loopback SSE model for the real DSH runtime; it never substitutes the SDK."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import TracebackType


class ScriptedModel:
    def __init__(self, respond: Callable[[dict, int], dict]) -> None:
        self.requests: list[dict] = []
        self.errors: list[str] = []
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: object) -> None:
                pass

            def do_POST(self) -> None:
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                owner.requests.append(request)
                try:
                    if len(owner.requests) > 32:
                        raise ValueError("scripted model request limit exceeded")
                    message = respond(request, len(owner.requests))
                except Exception as error:  # noqa: BLE001
                    owner.errors.append(str(error))
                    self.send_error(500, str(error))
                    return
                delta = {"role": "assistant", **message}
                finish = "tool_calls" if message.get("tool_calls") else "stop"
                chunks = []
                for part, ending in ((delta, None), ({}, finish)):
                    chunks.append(
                        "data: "
                        + json.dumps(
                            {
                                "id": "scripted",
                                "object": "chat.completion.chunk",
                                "created": 1,
                                "model": request["model"],
                                "choices": [{"index": 0, "delta": part, "finish_reason": ending}],
                                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                            }
                        )
                        + "\n\n"
                    )
                data = ("".join(chunks) + "data: [DONE]\n\n").encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> ScriptedModel:
        self.thread.start()
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self.server.shutdown()
        self.thread.join()
        self.server.server_close()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_port}/v1"


def tool_call(name: str, arguments: dict, *, identity: str = "scripted-call") -> dict:
    return {
        "tool_calls": [
            {
                "index": 0,
                "id": identity,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(arguments),
                },
            }
        ]
    }
