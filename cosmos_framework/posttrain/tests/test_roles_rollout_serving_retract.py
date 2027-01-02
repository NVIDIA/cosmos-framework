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
def test_a_session_whose_output_would_span_more_than_k_versions_ends_stale(
    agent_model: AgentModel, tmp_path: Path
) -> None:
    async def run() -> None:
        serving = {**RETRACT, "max_weight_version_span": 1}
        async with proxy_harness(agent_model, tmp_path, weight_updates=True, serving=serving) as harness:
            await harness.publish(3)
            stale_id, stale = await harness.open("training")
            _, quiet = await harness.open("training")
            assert (await _call(harness, stale, stream=False)).status_code == 200  # output at v3
            await harness.publish(4)
            assert (await _call(harness, stale, stream=False)).status_code == 200  # span 1 == K: allowed
            # A call held through the next publication is judged at the version it would run under.
            await harness.suspend()
            held = asyncio.create_task(_call(harness, stale, stream=False))
            await asyncio.sleep(3 * RETRACT["admission_poll_interval"])
            await harness.publish(5, suspended=True)
            for refused in (await held, await _call(harness, stale, stream=True)):
                error = refused.json()["error"]
                assert refused.status_code == 400
                assert (error["reason"], error["retryable"], error["committed"]) == ("staleness_aborted", False, False)
            summary = await harness.summary(stale_id)
            assert (summary["state"], summary["abort_reason"]) == ("ABORTED", "staleness_aborted")
            # No recorded output yet: nothing to be stale against.
            assert (await _call(harness, quiet, stream=False)).status_code == 200
            await harness.action(stale_id, "seal")
            trace = (await harness.trajectory(stale_id))["trace.json"]
            assert trace["metadata"]["max_weight_version_span"] == 1 and len(trace["requests"]) == 2
            assert harness.app.state.proxy.version_span_aborts == 1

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


@pytest.mark.L0
def test_retract_initial_suspend_and_negotiate_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """Initial v0 retract suspend leaves the deadline unarmed (no live sessions exist during TP shard
    negotiation), a failed negotiate signals shared admission via ``fail()``, and an already-expired
    live publication fails fast on the next ``apply`` call."""
    from contextlib import closing
    from unittest.mock import Mock

    from cosmos_framework.posttrain.roles.rollout.serving.publication import WeightPublication

    admission = admission_state(False, None)
    hold_calls: list[None] = []
    fail_calls: list[None] = []
    past_deadline = False

    async def close_session_gate() -> list[str]:
        admission["open"] = False
        return []

    def hold_session_gate() -> None:
        hold_calls.append(None)
        admission["closed_at"] = time.monotonic()

    def fail_session_gate() -> None:
        fail_calls.append(None)
        admission["open"] = False
        admission["failed"] = True

    proxy = SimpleNamespace(
        admin_token="admin",
        config=SimpleNamespace(
            tokenizer_path="model",
            tensor_parallel_size=2,
            weight_update_mode="retract",
            control_timeout=ServingConfig.control_timeout,
            update_timeout=ServingConfig.update_timeout,
            speculative_draft=ServingConfig.speculative_draft,
            speculative_draft_unloaded=ServingConfig.speculative_draft_unloaded,
        ),
        pool=SimpleNamespace(urls=["http://engine"]),
        admission=admission,
        close_session_gate=close_session_gate,
        hold_session_gate=hold_session_gate,
        fail_session_gate=fail_session_gate,
        publication_failure_of=lambda _state: "publication_timeout" if past_deadline else None,
    )
    plan = [[("w", (2, 2), "torch.float32")]]

    async def run() -> None:
        nonlocal past_deadline
        with closing(WeightPublication(proxy, "private")) as pub:  # type: ignore[arg-type]
            replica = pub.replicas[0]
            monkeypatch.setattr(replica.engine, "pause", Mock())
            # 1) Initial suspend (weight_version is None): no live sessions exist, so closed_at stays None.
            await pub.suspend(None)
            assert not hold_calls and admission["closed_at"] is None
            # 2) Failed negotiate under retract calls self.fail() -> fail_session_gate() immediately.
            pub.plan = plan
            monkeypatch.setattr(replica.engine, "rpc", Mock(side_effect=RuntimeError("trace crashed")))
            with pytest.raises(RuntimeError, match="trace crashed"):
                await pub.apply(0, "negotiate", {"fence": pub.fence, "plan": plan, "gpu_uuids": ["g0", "g1"]})
            assert pub.phase == replica.phase == "failed"
            assert len(fail_calls) == 1 and admission["failed"] is True

        # 3) Live suspend (weight_version is committed) arms the deadline, and apply fails fast past it.
        admission.update(admission_state(True, 3))
        hold_calls.clear()
        fail_calls.clear()
        with closing(WeightPublication(proxy, "private")) as pub:  # type: ignore[arg-type]
            monkeypatch.setattr(pub.replicas[0].engine, "pause", Mock())
            await pub.suspend(None)
            assert len(hold_calls) == 1 and admission["closed_at"] is not None
            past_deadline = True
            with pytest.raises(RuntimeError, match="publication_timeout"):
                await pub.apply(0, "plan", {"fence": pub.fence, "weight_version": 4, "plan": plan})
            assert pub.phase == "failed" and len(fail_calls) == 1 and admission["failed"] is True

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
        ({"keepalive_interval": 0.0}, "keepalive_interval must be positive"),
        ({"keepalive_interval": float("nan")}, "keepalive_interval must be positive"),
        ({"control_timeout": 0.0}, "control_timeout must be positive"),
    ):
        with pytest.raises(ValueError, match=message):
            ServingConfig(**base, **settings)
    # The publication settings bind only retract: a short request timeout stays valid in the other modes.
    ServingConfig(**base, request_timeout=60.0, render_timeout=20.0)
    # A retract trainer's publication calls fail one control timeout after the publication's deadline.
    retract = {"weight_update_mode": "retract", "publication_timeout": 100.0, "control_timeout": 20.0}
    assert ProxyWeightClient.request_timeouts(retract) == (120.0, 120.0)
    assert ProxyWeightClient.negotiate_request_timeout(retract) == 920.0
    assert ProxyWeightClient.routed_fanout_setup_timeout(retract) == 940.0
    big_retract = {**retract, "update_timeout": 1200.0}
    assert ProxyWeightClient.negotiate_request_timeout(big_retract) == 1220.0
    assert ProxyWeightClient.routed_fanout_setup_timeout(big_retract) == 1240.0
    assert ProxyWeightClient.request_timeouts({}) == (2 * 900.0 + 4 * 120.0, 900.0 + 2 * 120.0)

    # Initial v0 start/finish use negotiate_timeout; after v0 ready commits, steady-state v1+ uses publication_timeout + control_timeout.
    seen_http_timeouts: list[tuple[str, float]] = []

    class _FakeResp:
        is_error = False
        status_code = 200
        text = "{}"

        def json(self) -> dict[str, object]:
            return {}

    class _FakeHttp:
        def post(self, path: str, *, json: dict[str, object], timeout: float) -> _FakeResp:
            del json
            seen_http_timeouts.append((path, timeout))
            return _FakeResp()

    pwc = object.__new__(ProxyWeightClient)
    pwc.client = _FakeHttp()
    pwc.replica = 0
    pwc.timeout, pwc.drain_timeout = ProxyWeightClient.request_timeouts(big_retract)
    pwc.negotiate_timeout = ProxyWeightClient.negotiate_request_timeout(big_retract)
    pwc._initial_publication = True
    pwc.fence = "f0"
    pwc.plan = None
    pwc.command("negotiate")
    pwc.command("start")
    pwc.command("finish")
    pwc.command("ready", weight_version=0)
    pwc.command("start")
    pwc.command("finish")
    assert seen_http_timeouts == [
        ("replicas/0/negotiate", 1220.0),
        ("replicas/0/start", 1220.0),
        ("replicas/0/finish", 1220.0),
        ("replicas/0/ready", 120.0),
        ("replicas/0/start", 120.0),
        ("replicas/0/finish", 120.0),
    ]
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
