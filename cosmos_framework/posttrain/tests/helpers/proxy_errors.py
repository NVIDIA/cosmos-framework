# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""A real Proxy app whose every inference exceeds the context, served on a local port.

Shared by the Proxy error-schema tests and the Harbor client classification tests. It imports
neither Harbor's execution stack nor LiteLLM, so serving-only test environments can use it.
"""

from __future__ import annotations

import socket
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager

import uvicorn

from cosmos_framework.posttrain.roles.rollout.serving.config import ServingConfig
from cosmos_framework.posttrain.roles.rollout.serving.proxy import _context_length_error, _request_failure, create_app

# vLLM 0.30.0 vllm/renderers/params.py:_token_len_check for these sizes.
VLLM_MESSAGE = (
    "This model's maximum context length is 262144 tokens. However, you requested 81920 output tokens "
    "and your prompt contains 190000 input tokens, for a total of 271920 tokens. Please reduce the length "
    "of the input prompt or the number of requested output tokens."
)


class _OverflowingProxy:
    """Fault injection at the protocol boundary: every inference exceeds the context."""

    async def infer(self, protocol: str, body: dict, request: object) -> None:
        raise _request_failure(_context_length_error(262144, 81920, 190000))


@contextmanager
def overflowing_proxy() -> Iterator[str]:
    """Serve the overflowing Proxy app and yield its base URL."""
    config = ServingConfig(
        model="served-model",
        revision="r",
        router_url="http://router.invalid",
        worker_urls=("http://engine.invalid",),
        output_dir="/nonexistent/proxy-output",
        admin_token_file="/nonexistent/admin.token",
    )
    app = create_app(config)
    app.state.proxy = _OverflowingProxy()
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, lifespan="off", log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 20
    while not server.started:
        if time.monotonic() > deadline:
            raise TimeoutError("test proxy did not start")
        time.sleep(0.05)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=20)
