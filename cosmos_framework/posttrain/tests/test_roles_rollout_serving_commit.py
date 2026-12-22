# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""A generation commits its client to 200 only after vLLM's 2xx headers; failures before that keep real statuses."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from cosmos_framework.posttrain.tests.helpers.agent_proxy import AgentModel, proxy_harness, request_body
from cosmos_framework.posttrain.tests.helpers.agent_proxy import agent_model as agent_model

pytestmark = [pytest.mark.L1, pytest.mark.CPU]

VLLM_ERROR = {"message": "engine refused", "type": "BadRequestError", "param": None, "code": 400}
# Failure, client streaming → client status (200: an SSE error event), reason, upstream_status. Before vLLM's headers
# the client keeps vLLM's status; after them, the stream's error event. test_rollout_proxy_context_error maps the rest.
CASES = [
    ("rejected", True, 400, "upstream_rejected", 400),
    # vLLM 0.30 refuses most of a streaming generation only after its own 200, inside the stream.
    ("in_stream", True, 200, "upstream_rejected", 400),
]


@pytest.mark.parametrize(("failure", "streaming", "status", "reason", "upstream_status"), CASES)
def test_generation_failure_status_and_fields(
    agent_model: AgentModel,
    tmp_path: Path,
    failure: str,
    streaming: bool,
    status: int,
    reason: str,
    upstream_status: int | None,
) -> None:
    async def run() -> None:
        async with proxy_harness(agent_model, tmp_path) as harness:
            if failure == "rejected":
                harness.reject = (400, {"error": VLLM_ERROR})
            else:
                harness.stream_error = VLLM_ERROR
            session_id, headers = await harness.open()
            response = await harness.client.post(
                "/v1/chat/completions", json=request_body("chat", stream=streaming), headers=headers
            )
            assert response.status_code == status, response.text
            committed = status == 200
            if committed:
                (error,) = [
                    json.loads(line[6:])["error"]
                    for line in response.text.splitlines()
                    if line.startswith("data: ") and '"error"' in line
                ]
            else:
                error = response.json()["error"]
                assert error["code"] == status
            assert VLLM_ERROR["message"] in error["message"]
            fields = (reason, upstream_status, committed)
            assert (error["reason"], error["upstream_status"], error["committed"]) == fields
            await harness.action(session_id, "seal")
            record = (await harness.trajectory(session_id))["trace.json"]["requests"][0]
            assert (record["status"], record["reason"], record["upstream_status"], record["committed"]) == (
                "failed",
                *fields,
            )
            # The proxy also aborts the failed generation on every engine.
            assert harness.aborts

    asyncio.run(run())


def test_a_client_gone_while_vllm_holds_its_headers_ends_the_call(agent_model: AgentModel, tmp_path: Path) -> None:
    """Before vLLM's headers no streaming response exists to notice the client leave, so the proxy watches for it."""

    async def run() -> None:
        async with proxy_harness(agent_model, tmp_path) as harness:
            harness.accept = asyncio.Event()
            session_id, headers = await harness.open()
            body = json.dumps(request_body("chat", stream=True)).encode()
            supplied, sent = False, []

            async def receive() -> dict:
                nonlocal supplied
                if not supplied:
                    supplied = True
                    return {"type": "http.request", "body": body, "more_body": False}
                if not harness.requests:
                    await asyncio.Event().wait()  # connected until the engine holds the generation
                return {"type": "http.disconnect"}

            async def send(message: dict) -> None:
                sent.append(message)

            scope = {
                "type": "http",
                "asgi": {"version": "3.0", "spec_version": "2.4"},
                "http_version": "1.1",
                "method": "POST",
                "scheme": "http",
                "path": "/v1/chat/completions",
                "raw_path": b"/v1/chat/completions",
                "query_string": b"",
                "root_path": "",
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"authorization", headers["Authorization"].encode()),
                ],
                "client": ("127.0.0.1", 1),
                "server": ("proxy", 80),
            }
            try:
                # Without the watcher this waits for the engine's headers, which never come.
                await asyncio.wait_for(harness.app(scope, receive, send), 10)
            finally:
                harness.accept.set()
            assert sent[0]["status"] == 499
            assert (await harness.summary(session_id))["inflight"] == []
            await harness.action(session_id, "seal")
            record = (await harness.trajectory(session_id))["trace.json"]["requests"][0]
            assert (record["status"], record["reason"], record["committed"]) == ("failed", "client_disconnected", False)
            assert harness.aborts

    asyncio.run(run())
