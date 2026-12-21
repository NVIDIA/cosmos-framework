# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Training serving admits sessions only under committed weights, and stamps the version they serve."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import pytest

from cosmos_framework.posttrain.roles.rollout.serving.sessions import TRACE_PROTOCOL
from cosmos_framework.posttrain.roles.rollout.serving.sharding import admission_state
from cosmos_framework.posttrain.tests.helpers.agent_proxy import AgentModel, proxy_harness, request_body
from cosmos_framework.posttrain.tests.helpers.agent_proxy import agent_model as agent_model

pytestmark = [pytest.mark.L1, pytest.mark.CPU]


def test_training_admission_gates_sessions_on_committed_weights(agent_model: AgentModel, tmp_path: Path) -> None:
    async def run() -> None:
        async with proxy_harness(agent_model, tmp_path, weight_updates=True, engines=2) as harness:
            client, admin = harness.client, harness.admin
            health = (await client.get("/health")).json()
            assert health["admission"] == admission_state(False, None)
            # Before the first committed weights, no session opens.
            with pytest.raises(httpx.HTTPStatusError, match="503"):
                await harness.open()
            assert (
                await client.post("/admin/admission", json={"open": True, "weight_version": 3}, headers=admin)
            ).status_code == 405
            assert (await client.get("/admin/weights")).status_code == 401
            assert (await client.post("/admin/weights/suspend", json={}, headers=admin)).status_code == 401
            await harness.publish(3)
            assert (await client.get("/health")).json()["admission"] == admission_state(True, 3)

            session_id, headers = await harness.open("training")
            (
                await client.post("/v1/chat/completions", json=request_body("chat", stream=False), headers=headers)
            ).raise_for_status()
            # A session that can still generate blocks an update; closing still refuses new sessions.
            closed = await harness.weight("suspend")
            assert closed.status_code == 409 and session_id in closed.text
            with pytest.raises(httpx.HTTPStatusError, match="503"):
                await harness.open()
            await harness.action(session_id, "seal")

            old_fence = harness.fence
            await harness.suspend()
            await harness.load_replica(0, 4)
            assert (await harness.weight("publish", weight_version=4)).status_code == 409
            await harness.load_replica(1, 4)
            assert (await harness.weight("publish", weight_version=4, fence=old_fence)).status_code == 409
            assert (await client.get("/health")).json()["admission"] == admission_state(False, 3)
            (await harness.weight("publish", weight_version=4)).raise_for_status()

            trace = (await harness.trajectory(session_id, parts=("segments",)))["trace.json"]
            assert trace["protocol"] == TRACE_PROTOCOL
            assert trace["metadata"]["weight_version"] == 3 and trace["metadata"]["purpose"] == "training"
            assert trace["metadata"]["resource_identity"]["logprobs_mode"] == "processed_logprobs"

    asyncio.run(run())


def test_fixed_weight_serving_has_no_weight_admission(agent_model: AgentModel, tmp_path: Path) -> None:
    async def run() -> None:
        async with proxy_harness(agent_model, tmp_path) as harness:
            assert (await harness.client.get("/health")).json()["admission"] == admission_state(True, None)
            response = await harness.client.post("/admin/weights/suspend", headers=harness.admin, json={})
            assert response.status_code == 400
            session_id, _ = await harness.open()
            assert (await harness.summary(session_id))["metadata"]["weight_version"] is None

    asyncio.run(run())


def test_disconnected_registration_drops_session_and_renderer(
    agent_model: AgentModel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import AsyncMock

    from starlette.requests import Request

    async def run() -> None:
        async with proxy_harness(agent_model, tmp_path) as harness:
            monkeypatch.setattr(Request, "is_disconnected", AsyncMock(return_value=True))
            with pytest.raises(httpx.HTTPStatusError, match="499"):
                await harness.open()
            proxy = harness.app.state.proxy
            assert not proxy.sessions and not proxy.credentials and not proxy.pool.renderers

    asyncio.run(run())
