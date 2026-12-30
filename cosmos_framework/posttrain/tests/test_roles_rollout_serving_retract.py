# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""``serving.weight_update_mode=retract``: training sessions live through a weight publication, and a failed one ends
their calls and sessions as an infrastructure failure."""

from __future__ import annotations

import asyncio
import json
import tempfile
import time
from collections.abc import AsyncIterator
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from cosmos_framework.posttrain.roles.rollout.serving.config import ServingConfig
from cosmos_framework.posttrain.roles.rollout.serving.families import SingleTurn
from cosmos_framework.posttrain.roles.rollout.serving.proxy import KEEPALIVE, AgentProxy
from cosmos_framework.posttrain.roles.rollout.serving.sessions import TRACE_PROTOCOL, Session
from cosmos_framework.posttrain.roles.rollout.serving.sharding import SharedAdmission, admission_state
from cosmos_framework.posttrain.roles.rollout.serving.stateless_relay import _relayed
from cosmos_framework.posttrain.roles.rollout.serving.types import SINGLE_TURN_ENDPOINT, SINGLE_TURN_STREAM_HEADER
from cosmos_framework.posttrain.roles.rollout.serving.weights import ProxyWeightClient
from cosmos_framework.posttrain.tests.helpers.agent_proxy import (
    AgentModel,
    ProxyHarness,
    proxy_harness,
    request_body,
)
from cosmos_framework.posttrain.tests.helpers.agent_proxy import agent_model as agent_model
from cosmos_framework.posttrain.tests.helpers.byte_family import QwenBytes

pytestmark = [pytest.mark.CPU]

RETRACT = {"weight_update_mode": "retract", "keepalive_interval": 0.2, "admission_poll_interval": 0.01}


async def _call(harness: ProxyHarness, headers: dict[str, str], *, stream: bool) -> httpx.Response:
    return await harness.client.post("/v1/chat/completions", json=request_body("chat", stream=stream), headers=headers)


async def _running(harness: ProxyHarness, headers: dict[str, str]) -> asyncio.Task[httpx.Response]:
    """A streaming call that vLLM keeps after its first token (``harness.hold``)."""
    harness.hold = asyncio.Event()
    call = asyncio.create_task(_call(harness, headers, stream=True))
    async with asyncio.timeout(5):
        while not harness.requests:
            await asyncio.sleep(0.01)
    return call


def _request(trace: dict) -> dict:
    (record,) = trace["requests"]
    return record


@pytest.mark.L1
def test_a_retract_publication_holds_new_calls_and_keeps_running_ones(agent_model: AgentModel, tmp_path: Path) -> None:
    async def run() -> None:
        async with proxy_harness(agent_model, tmp_path, weight_updates=True, serving=RETRACT) as harness:
            await harness.publish(3)
            with pytest.raises(httpx.HTTPStatusError, match="400"):
                await harness.open("training", weight_update_mode="session_drain")
            running_id, running = await harness.open("training")
            held_id, held = await harness.open("training")
            tokens = len(agent_model.tokenizer.encode(harness.text, add_special_tokens=False))
            harness.token_versions = ["3"] + ["4"] * (tokens - 1)
            first = await _running(harness, running)
            # A live training session does not block the update; vLLM retracts its request instead of aborting it.
            engine = harness.app.state.proxy.weights.replicas[0].engine
            engine.pause.reset_mock()
            await harness.suspend()
            engine.pause.assert_called_once_with("retract")
            second = asyncio.create_task(_call(harness, held, stream=False))
            await asyncio.sleep(3 * RETRACT["keepalive_interval"])
            assert len(harness.requests) == 1 and not second.done()
            await harness.publish(4, suspended=True)
            harness.hold.set()
            first, second = await first, await second
            assert first.status_code == second.status_code == 200 and KEEPALIVE in first.content

            for session_id in (running_id, held_id):
                await harness.action(session_id, "seal")
            running_trace = (await harness.trajectory(running_id, parts=("segments",)))["trace.json"]
            held_trace = (await harness.trajectory(held_id, parts=("segments",)))["trace.json"]
            assert running_trace["protocol"] == TRACE_PROTOCOL and running_trace["state"] == "SEALED"
            assert running_trace["metadata"]["weight_update_mode"] == "retract"
            record = _request(running_trace)
            assert [span["weight_version"] for span in record["weight_version_spans"]] == [3, 4]
            assert record["held_interval"] is None and len(record["paused_intervals"]) == 1
            start, end = _request(held_trace)["held_interval"]
            assert end - start >= 2 * RETRACT["keepalive_interval"]

    asyncio.run(run())


@pytest.mark.L1
def test_a_failed_retract_publication_ends_its_calls_and_sessions(agent_model: AgentModel, tmp_path: Path) -> None:
    reason = "publication_failed"

    async def run() -> None:
        serving = {**RETRACT, "publication_timeout": 30.0}
        async with proxy_harness(agent_model, tmp_path, weight_updates=True, serving=serving) as harness:
            await harness.publish(3)
            running_id, running = await harness.open("training")
            held_id, held = await harness.open("training")
            rendering_id, rendering = await harness.open("training")
            first = await _running(harness, running)
            # A call past the gate still waiting for its render when the publication fails.
            harness.render_hold = asyncio.Event()
            third = asyncio.create_task(_call(harness, rendering, stream=True))
            async with asyncio.timeout(5):
                while len(harness.renders) < 2:
                    await asyncio.sleep(0.01)
            await harness.suspend()
            second = asyncio.create_task(_call(harness, held, stream=False))
            engine = harness.app.state.proxy.weights.replicas[0].engine
            engine.start.side_effect = RuntimeError("weight load failed")
            with pytest.raises(RuntimeError, match="weight load failed"):
                await harness.load_replica(0, 4)
            try:
                first, second = await asyncio.wait_for(first, 5), await asyncio.wait_for(second, 5)
                third = await asyncio.wait_for(third, 5)
                # Its trajectory is handed over at once, as Harbor fetches it for an ABORTED session.
                await asyncio.wait_for(harness.trajectory(rendering_id), 5)
            finally:
                harness.render_hold.set()

            # The committed stream ends with the SSE error; the held call gets a real 503. Both name the reason.
            (event,) = [line for line in first.content.split(b"\n") if b'"error"' in line]
            assert (
                json.loads(event.removeprefix(b"data: "))["error"] | {"reason": reason, "committed": True}
                == (json.loads(event.removeprefix(b"data: "))["error"])
            )
            for call in (second, third):
                body = call.json()["error"]
                assert call.status_code == 503 and (body["reason"], body["committed"]) == (reason, False)
            # Both sessions ended as infrastructure failures: a retry gets the same 503, never a 400.
            retry = await _call(harness, running, stream=False)
            assert retry.status_code == 503 and retry.json()["error"]["reason"] == reason
            for session_id in (running_id, held_id, rendering_id):
                summary = await harness.summary(session_id)
                assert (summary["state"], summary["abort_reason"]) == ("ABORTED", reason)
            assert harness.app.state.proxy.admission["failed"] is True
            assert (await harness.weight("publish", weight_version=4)).status_code == 409
            with pytest.raises(httpx.HTTPStatusError, match="503"):
                await harness.open("training")
            # The engine aborts run in the background: a hung replica never delays the answers above.
            async with asyncio.timeout(5):
                while not harness.aborts:
                    await asyncio.sleep(0.01)

    asyncio.run(run())


@pytest.mark.L1
def test_a_failed_retract_publication_ends_a_stateless_single_turn_call(
    agent_model: AgentModel, tmp_path: Path
) -> None:
    """A stateless training call keeps no session, so it does not block the publication either, and the publication's
    deadline ends it with the error record, as it ends a session call. A buffered one (routed experts) answers with the
    error alone, never part of the engine's JSON."""

    async def run() -> None:
        serving = {**RETRACT, "publication_timeout": 1.0}
        family = f"{SingleTurn.__module__}:SingleTurn"
        async with proxy_harness(
            agent_model, tmp_path, model_family=family, weight_updates=True, serving=serving, routed_experts=True
        ) as harness:
            await harness.publish(3)
            proxy = harness.app.state.proxy
            body = {
                "model": "fixture",
                "prompt_token_ids": agent_model.tokenizer.encode("Question:", add_special_tokens=True),
                "purpose": "training",
            }
            headers = {"Authorization": "Bearer " + proxy.admin_token, SINGLE_TURN_STREAM_HEADER: "stream"}
            harness.hold = asyncio.Event()
            call = asyncio.create_task(harness.client.post(SINGLE_TURN_ENDPOINT, json=body, headers=headers))
            async with asyncio.timeout(5):
                while not harness.requests:
                    await asyncio.sleep(0.01)
            await harness.suspend()
            reply = await asyncio.wait_for(call, 5)
            assert reply.status_code == 200 and reply.headers["x-posttrain-weight-update-mode"] == "retract"
            assert reply.headers["x-posttrain-upstream-streaming"] == "0"
            error = reply.json()["error"]
            assert (error["reason"], error["committed"]) == ("publication_timeout", True)
            # Its engine request is aborted in the background; the relay released it.
            async with asyncio.timeout(5):
                while not harness.aborts:
                    await asyncio.sleep(0.01)
            assert not proxy._inflight_single_turn

    asyncio.run(run())


@pytest.mark.L1
def test_a_failed_publication_ends_a_stateless_call_still_waiting_for_vllm_headers(
    agent_model: AgentModel, tmp_path: Path
) -> None:
    """vLLM can hold a generation's headers through a whole publication; its failure still answers at once, with a
    real 503 since nothing was sent, not after ``request_timeout``."""

    async def run() -> None:
        serving = {**RETRACT, "publication_timeout": 1.0}
        family = f"{SingleTurn.__module__}:SingleTurn"
        async with proxy_harness(
            agent_model, tmp_path, model_family=family, weight_updates=True, serving=serving
        ) as harness:
            await harness.publish(3)
            proxy = harness.app.state.proxy
            body = {
                "model": "fixture",
                "prompt_token_ids": agent_model.tokenizer.encode("Question:", add_special_tokens=True),
                "purpose": "training",
            }
            headers = {"Authorization": "Bearer " + proxy.admin_token, SINGLE_TURN_STREAM_HEADER: "stream"}
            harness.accept = asyncio.Event()
            call = asyncio.create_task(harness.client.post(SINGLE_TURN_ENDPOINT, json=body, headers=headers))
            try:
                async with asyncio.timeout(5):
                    while not harness.requests:
                        await asyncio.sleep(0.01)
                await harness.suspend()
                reply = await asyncio.wait_for(call, 5)
            finally:
                harness.accept.set()
            error = reply.json()["error"]
            assert reply.status_code == 503 and (error["reason"], error["committed"]) == ("publication_timeout", False)
            assert not proxy._inflight_single_turn

    asyncio.run(run())


@pytest.mark.L0
def test_a_retract_relay_sends_whole_engine_events() -> None:
    """The stateless relay passes vLLM's bytes through: a keepalive or the publication's error record must never land
    inside an engine event that arrives split across reads."""
    proxy = SimpleNamespace(
        config=SimpleNamespace(keepalive_interval=0.05),
        admission={"open": False},
        publication_failure=None,
        _publication_failed=asyncio.Event(),
    )
    proxy._paced = partial(AgentProxy._paced, proxy)
    proxy.publication_error = partial(AgentProxy.publication_error, proxy)

    async def engine_bytes() -> AsyncIterator[bytes]:
        await asyncio.sleep(0.2)  # paused before any event: keepalives
        yield b'data: {"a": '
        await asyncio.sleep(0.2)  # paused inside an event: none
        yield b'1}\n\ndata: {"b"'
        proxy.publication_failure = "publication_timeout"
        proxy._publication_failed.set()
        await asyncio.Event().wait()

    async def run() -> list[bytes]:
        upstream = SimpleNamespace(aiter_bytes=engine_bytes)
        return [chunk async for chunk in _relayed(proxy, upstream, retract=True, streaming=True)]

    *keepalives, event, failure = asyncio.run(run())
    assert keepalives and set(keepalives) == {KEEPALIVE}
    assert event == b'data: {"a": 1}\n\n'
    record = json.loads(failure.removeprefix(b"data: "))["error"]
    assert failure.endswith(b"\n\n") and (record["reason"], record["committed"]) == ("publication_timeout", True)


@pytest.mark.L0
def test_releasing_a_session_a_failed_publication_ended_cancels_its_stuck_calls() -> None:
    """A failed publication leaves a session's calls running to answer their clients; an explicit release must still
    end one stuck rendering or writing to a client that stopped reading, instead of waiting for it."""

    async def run() -> None:
        session = Session({"task_id": "t", "weight_version": 3}, QwenBytes((0,)), "wire-input")

        async def stuck() -> None:
            session.reserve("call")
            try:
                await asyncio.Event().wait()
            finally:
                session.release_request("call")

        call = asyncio.create_task(stuck())
        await asyncio.sleep(0)
        session.abort_by_publication("publication_timeout")
        assert session.state == "ABORTED" and not call.done()
        await asyncio.wait_for(session.release(), 5)
        assert call.cancelled() and session.state == "RELEASED"

    asyncio.run(run())


@pytest.mark.L1
def test_retract_settings_and_shared_admission() -> None:
    base = {
        "model": "m",
        "revision": "r",
        "router_url": "http://router",
        "output_dir": "/work/serving",
        "admin_token_file": "/work/admin",
        "worker_urls": ("http://engine",),
    }
    retracting = {"weight_update_mode": "retract", "weight_updates": True}
    for settings, message in (
        ({"weight_update_mode": "retract"}, "requires weight updates"),
        ({"weight_update_mode": "drain"}, "weight_update_mode must be one of"),
        ({**retracting, "publication_timeout": 900.0}, "publication_timeout must be positive and below"),
        ({**retracting, "keepalive_interval": 180.0}, "keepalive_interval must be positive and below"),
        ({"control_timeout": 0.0}, "control_timeout must be positive"),
    ):
        with pytest.raises(ValueError, match=message):
            ServingConfig(**base, **settings)
    # The publication settings bind only retract: a short request timeout stays valid in the other modes.
    ServingConfig(**base, request_timeout=60.0, render_timeout=20.0)
    # A retract trainer's publication calls fail one control timeout after the publication's deadline.
    retract = {"weight_update_mode": "retract", "publication_timeout": 100.0, "control_timeout": 20.0}
    assert ProxyWeightClient.request_timeouts(retract) == (120.0, 120.0)
    assert ProxyWeightClient.request_timeouts({}) == (2 * 900.0 + 4 * 120.0, 900.0 + 2 * 120.0)
    with tempfile.TemporaryFile() as shared:
        admission = SharedAdmission(shared.fileno())
        admission.write(False, 3, failed=True, closed_at=12.5)
        assert admission.read() == admission_state(False, 3, failed=True, closed_at=12.5)
        admission.write(True, 4)
        assert admission.read() == admission_state(True, 4)
        # Worker 0's reopen and any worker's deadline decide in one step on the shared admission: whichever comes
        # first holds for every worker, whatever stale copy another worker still reads.
        proxy = SimpleNamespace(
            config=SimpleNamespace(weight_update_mode="retract", publication_timeout=10.0), shared_admission=admission
        )
        for method in ("_update_admission", "_past_deadline", "reopen_session_gate", "publication_failure_of"):
            setattr(proxy, method, partial(getattr(AgentProxy, method), proxy))
        admission.write(False, 4, closed_at=time.monotonic())
        stale = admission.read()
        assert proxy.publication_failure_of(stale) is None and proxy.reopen_session_gate(5)
        proxy.config.publication_timeout = 0.0
        assert proxy.publication_failure_of(stale) is None and admission.read() == admission_state(True, 5)
        admission.write(False, 5, closed_at=time.monotonic())
        assert proxy.publication_failure_of(admission.read()) == "publication_timeout"
        assert not proxy.reopen_session_gate(6) and admission.read()["failed"]
