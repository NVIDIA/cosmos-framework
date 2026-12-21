# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Disconnects at the real ASGI response boundary cannot orphan a Session reservation."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from starlette.requests import ClientDisconnect

from cosmos_framework.posttrain.tests.helpers.agent_proxy import AgentModel, proxy_harness, request_body
from cosmos_framework.posttrain.tests.helpers.agent_proxy import agent_model as agent_model

pytestmark = [pytest.mark.L1, pytest.mark.CPU]


@pytest.mark.parametrize("protocol", ["chat", "responses", "anthropic"])
@pytest.mark.parametrize("spec_version", ["2.3", "2.4"])
@pytest.mark.parametrize("point", ["headers", "first_body", "generated_body"])
def test_disconnect_releases_the_public_request_and_allows_retry(
    agent_model: AgentModel, tmp_path: Path, protocol: str, spec_version: str, point: str
) -> None:
    async def run() -> None:
        async with proxy_harness(agent_model, tmp_path) as harness:
            session_id, headers = await harness.open()
            route = {"chat": "/v1/chat/completions", "responses": "/v1/responses", "anthropic": "/v1/messages"}[
                protocol
            ]
            data = json.dumps(request_body(protocol, stream=True)).encode()
            supplied, disconnected = False, asyncio.Event()
            retained: Exception | None = None

            async def receive() -> dict:
                nonlocal supplied
                if not supplied:
                    supplied = True
                    return {"type": "http.request", "body": data, "more_body": False}
                await disconnected.wait()
                return {"type": "http.disconnect"}

            async def send(message: dict) -> None:
                selected = (
                    message["type"] == "http.response.start"
                    if point == "headers"
                    else message["type"] == "http.response.body"
                )
                if point == "generated_body":
                    selected = selected and (await harness.summary(session_id))["received_output_tokens"] > 0
                if selected:
                    disconnected.set()
                    if spec_version == "2.4":
                        raise OSError("controlled disconnect")
                    await asyncio.Event().wait()

            scope = {
                "type": "http",
                "asgi": {"version": "3.0", "spec_version": spec_version},
                "http_version": "1.1",
                "method": "POST",
                "scheme": "http",
                "path": route,
                "raw_path": route.encode(),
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
                await asyncio.wait_for(harness.app(scope, receive, send), 15)
            except ClientDisconnect as error:
                retained = error
            state = await harness.summary(session_id)
            # State was established by POST /admin/sessions and the production infer/ASGI path.
            try:
                assert state["inflight"] == [] and state["state"] == "OPEN"
                assert state["request_outcomes"][0]["status"] == "failed"
                if point == "headers":
                    # The proxy answers only after vLLM's headers, so the generation reached the engine;
                    # the response it never sent closes that generation and aborts it there.
                    assert len(harness.requests) == 1 and harness.aborts
                    assert state["received_output_tokens"] == 0
                response = await harness.client.post(route, json=request_body(protocol, stream=False), headers=headers)
                response.raise_for_status()
                assert (await harness.summary(session_id))["request_outcomes"][-1]["status"] == "completed"
                await harness.action(session_id, "seal")
                trace = await harness.trajectory(session_id)
                # The completed identical retry superseded the failed attempt, which keeps only its mark.
                failed, retried = trace["trace.json"]["requests"]
                assert (failed["status"], failed["superseded_by"]) == ("superseded", retried["request_id"])
                assert (await harness.action(session_id, "release"))["state"] == "RELEASED"
                assert retained is None or isinstance(retained, ClientDisconnect)
            finally:
                # Let a failing old implementation tear down after the regression has already failed.
                session = harness.app.state.proxy.sessions[session_id]
                for request_id in tuple(session.tasks):
                    session.release_request(request_id)

    asyncio.run(run())
