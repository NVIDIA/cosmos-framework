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


@pytest.fixture
def registration_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Run the real session endpoints with one prequalified renderer and no model downloads."""
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock

    from transformers import AutoTokenizer

    from cosmos_framework.posttrain.roles.rollout.serving.config import ServingConfig
    from cosmos_framework.posttrain.roles.rollout.serving.families import Qwen36
    from cosmos_framework.posttrain.roles.rollout.serving.proxy import AgentProxy, create_app

    tokenizer = SimpleNamespace(encode=lambda *_a, **_kw: [1, 2], convert_tokens_to_ids=lambda _: 1)
    monkeypatch.setitem(sys.modules, "vllm.tokenizers.hf", SimpleNamespace(get_cached_tokenizer=lambda t: t))
    monkeypatch.setattr(Qwen36, "load_parsers", Mock())
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", Mock(return_value=tokenizer))
    token = tmp_path / "admin"
    token.write_text("local")
    config = ServingConfig(
        model="fixture",
        revision="test",
        router_url="http://router.invalid",
        worker_urls=("http://renderer.invalid",),
        output_dir="/work/registration-test",
        admin_token_file=str(token),
    )
    app = create_app(config)
    proxy = app.state.proxy = AgentProxy(config)
    proxy.pool.workers["local"] = proxy.pool.urls[0]
    return app


async def _register(client: httpx.AsyncClient, pending: bool = True) -> dict:
    response = await client.post(
        "/admin/sessions",
        headers={"X-Posttrain-Registration": "pending"} if pending else {},
        json={"attempt_id": "draw", "agent": "test", "task_id": "local", "purpose": "training"},
    )
    response.raise_for_status()
    return response.json()


def test_static_identity_follows_the_issuing_proxy_across_publication_and_restart(registration_app) -> None:
    from cosmos_framework.posttrain.roles.rollout.serving.client import SessionClient
    from cosmos_framework.posttrain.roles.rollout.serving.proxy import AgentProxy

    async def run() -> None:
        proxy = registration_app.state.proxy
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=registration_app),
            base_url="http://proxy",
            headers={"Authorization": "Bearer local"},
        ) as http:
            snapshots = []
            credentials = set()
            for index, window in enumerate((8192, 32768)):
                if index:
                    proxy = registration_app.state.proxy = AgentProxy(proxy.config)
                    proxy.pool.workers["local"] = proxy.pool.urls[0]
                try:
                    proxy.identity = {
                        "max_model_len": window,
                        "proxy_configuration": {"max_model_len": window // 2, "max_tokens": 2048},
                        "tokenizer": f"/model/{index}",
                    }
                    for pending in (True, False):
                        entry = await _register(http, pending)
                        sid = entry["session_id"]
                        if pending:
                            (await http.post(f"/admin/sessions/{sid}/confirm")).raise_for_status()
                        live = (await http.get("/health")).json()
                        assert entry["backend_identity"] == live["identity"] == proxy.identity
                        assert entry["weight_version"] == live["admission"]["weight_version"]
                        assert entry["access_token"] not in credentials
                        credentials.add(entry["access_token"])
                        client = SessionClient("http://proxy", proxy.config.admin_token_file)
                        client.bind_trial_identity(entry["backend_identity"])
                        snapshots.append(client)
                        client.backend_identity()["proxy_configuration"]["max_tokens"] = 1
                        assert client.backend_identity() == live["identity"]
                        (await http.post(f"/admin/sessions/{sid}/release")).raise_for_status()
                        if pending:
                            assert await proxy.close_session_gate() == []
                            assert not (await http.get("/health")).json()["admission"]["open"]
                            proxy.open_session_gate(3)
                        else:
                            assert entry["weight_version"] == 3
                finally:
                    await proxy.close()
            assert [client.backend_identity()["max_model_len"] for client in snapshots] == [8192, 8192, 32768, 32768]

    asyncio.run(run())


def test_pending_registration_confirms_once_and_remains_visible_to_weight_drain(registration_app) -> None:
    async def run() -> None:
        proxy = registration_app.state.proxy
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=registration_app),
            base_url="http://proxy",
            headers={"Authorization": "Bearer local"},
        ) as client:
            try:
                opened = await _register(client)
                assert opened["pending_registration"] is True
                sid = opened["session_id"]
                auth = {"Authorization": "Bearer " + opened["access_token"]}
                assert (await client.get("/v1/models", headers=auth)).status_code == 401
                assert "pending_registration" not in (await client.get(f"/admin/sessions/{sid}")).json()["metadata"]
                assert await proxy.close_session_gate() == [sid]
                session = proxy.sessions[sid]
                for _ in range(2):
                    reply = await client.post(f"/admin/sessions/{sid}/confirm")
                    assert reply.json() == {"state": "OPEN", "session_id": sid}
                # A disconnect callback racing a successful confirmation no longer owns the session.
                await proxy.abandon_registration(session)
                assert (await client.get("/v1/models", headers=auth)).status_code == 200
                await client.post(f"/admin/sessions/{sid}/release")
                assert (await client.post(f"/admin/sessions/{sid}/confirm")).status_code == 409
                proxy.open_session_gate(2)
                ordinary = await _register(client, pending=False)
                assert "pending_registration" not in ordinary
                assert (
                    await client.get("/v1/models", headers={"Authorization": "Bearer " + ordinary["access_token"]})
                ).status_code == 200
            finally:
                await proxy.close()

    asyncio.run(run())


def test_pending_registration_expires_or_is_reclaimed_on_abandonment(
    registration_app, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import AsyncMock

    from starlette.requests import Request

    from cosmos_framework.posttrain.roles.rollout.serving import proxy as serving

    async def run() -> None:
        proxy = registration_app.state.proxy
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=registration_app),
            base_url="http://proxy",
            headers={"Authorization": "Bearer local"},
        ) as client:
            try:
                sid = (await _register(client))["session_id"]
                proxy.sessions[sid].abort_by_publication("publication_failed")
                assert (await client.post(f"/admin/sessions/{sid}/confirm")).status_code == 409
                (await client.post(f"/admin/sessions/{sid}/release")).raise_for_status()
                for action, state in (("abort", "ABORTED"), ("release", "RELEASED")):
                    sid = (await _register(client))["session_id"]
                    result = await client.post(f"/admin/sessions/{sid}/{action}")
                    assert result.json()["state"] == state
                    assert (await client.post(f"/admin/sessions/{sid}/confirm")).status_code == 404
                with monkeypatch.context() as patch:
                    patch.setattr(Request, "is_disconnected", AsyncMock(return_value=True))
                    with pytest.raises(httpx.HTTPStatusError, match="499"):
                        await _register(client)
                with monkeypatch.context() as patch:
                    patch.setattr(serving, "REGISTRATION_LEASE_SECONDS", 0)
                    abandoned = (await _register(client))["session_id"]
                    late = (await _register(client))["session_id"]
                    reply = await client.post(f"/admin/sessions/{late}/confirm")
                    assert reply.status_code in (404, 409)
                    async with asyncio.timeout(1):
                        while abandoned in proxy.sessions:
                            await asyncio.sleep(0)
                assert not proxy.sessions and not proxy.pool.renderers and not proxy.credentials
                await _register(client)
            finally:
                await proxy.close()
        assert not proxy.sessions and not proxy.pool.renderers and not proxy.credentials

    asyncio.run(run())


def test_session_client_pending_registration_and_lost_success_reply(
    registration_app, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io
    import urllib.request
    from functools import partial

    from cosmos_framework.posttrain.roles.rollout.serving.client import SessionClient
    from cosmos_framework.posttrain.roles.rollout.serving.proxy import REGISTRATION_LEASE_SECONDS

    proxy = registration_app.state.proxy
    client = SessionClient("http://external.invalid", proxy.config.admin_token_file, "http://internal.invalid")
    identity = {"attempt_id": "one", "agent": "test", "task_id": "local", "purpose": "training"}
    transport = httpx.ASGITransport(app=registration_app)
    channel = httpx.AsyncClient(transport=transport)
    with asyncio.Runner() as runner:
        # Exercise both HTTP clients against the same in-process ASGI worker and lease clock.
        def send(request: urllib.request.Request, *, timeout: float) -> io.BytesIO:
            payload = request.data
            assert isinstance(payload, bytes)
            response = runner.run(
                channel.request(
                    request.get_method(),
                    request.full_url,
                    headers=dict(request.header_items()),
                    content=payload,
                    timeout=timeout,
                )
            )
            response.raise_for_status()
            return io.BytesIO(response.content)

        def register(target: httpx.AsyncBaseTransport, path: str = "") -> dict:
            with monkeypatch.context() as patch:
                patch.setattr(httpx, "AsyncClient", partial(httpx.AsyncClient, transport=target))
                return runner.run(client.registration_request(path, {} if path else identity, timeout=3))

        async def lose_reply(request: httpx.Request) -> httpx.Response:
            assert str(request.url) == "http://internal.invalid/admin/sessions"
            response = await transport.handle_async_request(request)
            await response.aread()
            assert response.status_code == 200 and response.json()["pending_registration"]
            raise httpx.ReadError("lost reply", request=request)

        monkeypatch.setattr(urllib.request, "urlopen", send)
        try:
            with pytest.raises(httpx.ReadError, match="lost reply"):
                register(httpx.MockTransport(lose_reply))
            (orphan,) = proxy.live_sessions()
            assert orphan in proxy.pool.renderers and not proxy.credentials
            with monkeypatch.context() as patch:
                loop = runner.get_loop()
                clock = loop.time
                patch.setattr(loop, "time", lambda: clock() + REGISTRATION_LEASE_SECONDS + 1)
                runner.run(asyncio.sleep(0))
            assert not proxy.sessions and not proxy.pool.renderers
            assert client.request(f"/{orphan}/cancel-registration") == {"session_id": orphan, "state": "RELEASED"}

            # A controller may stop before or after the proxy applied its confirmation.
            for confirmed in (False, True):
                interrupted = register(transport)["session_id"]
                if confirmed:
                    register(transport, f"/{interrupted}/confirm")
                for _ in range(2):
                    assert client.request(f"/{interrupted}/cancel-registration")["state"] == "RELEASED"
                assert not proxy.sessions and not proxy.pool.renderers and not proxy.credentials

            reply = register(transport)
            sid = reply["session_id"]
            assert reply["pending_registration"] is True
            assert register(transport, f"/{sid}/confirm") == {"session_id": sid, "state": "OPEN"}
            assert client.request(f"/{sid}/release")["state"] == "RELEASED"
            ordinary = client.request("", {**identity, "attempt_id": "two"})
            assert "pending_registration" not in ordinary
            assert client.request(f"/{ordinary['session_id']}/release")["state"] == "RELEASED"
        finally:
            runner.run(channel.aclose())
            runner.run(proxy.close())
