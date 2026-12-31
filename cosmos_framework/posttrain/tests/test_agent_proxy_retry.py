# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""The proxy absorbs an agent's own retries through its public endpoints.

A reply is recorded only once its terminal events were sent; a retry continues the segment and
supersedes the failed attempt; a retry of a reply already recorded receives that reply again, less
what the client already holds of it; a retry arriving while its abandoned attempt still generates
waits for it; and a request sent on a reply's last event waits for that reply's record.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import numpy as np
import pytest

from cosmos_framework.posttrain.roles.rollout.serving import proxy
from cosmos_framework.posttrain.roles.rollout.serving.types import ClientProtocol
from cosmos_framework.posttrain.tests.helpers.agent_proxy import AgentModel, ProxyHarness, proxy_harness, request_body
from cosmos_framework.posttrain.tests.helpers.agent_proxy import agent_model as agent_model
from cosmos_framework.posttrain.tests.helpers.agent_trace import check_retry_markers

pytestmark = [pytest.mark.L1, pytest.mark.CPU]

PROTOCOLS = ["chat", "responses", "anthropic"]
ROUTES = {"chat": "/v1/chat/completions", "responses": "/v1/responses", "anthropic": "/v1/messages"}
# Each protocol's last streamed event.
LAST_EVENT = {"chat": b"data: [DONE]", "responses": b"event: response.completed", "anthropic": b"event: message_stop"}
TOOL_CALL = "<tool_call>\n<function=run_command>\n<parameter=cmd>echo hello</parameter>\n</function>\n</tool_call>"
UNDECLARED = "<tool_call>\n<function=undeclared>\n<parameter=cmd>echo</parameter>\n</function>\n</tool_call>"


def _events(text: str) -> list[dict]:
    return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: ") and line[6:] != "[DONE]"]


def _identities(protocol: ClientProtocol, text: str, streaming: bool) -> tuple[str, list[str]]:
    """A reply's response ID and tool call IDs, as its client reads them."""
    if not streaming:
        body = json.loads(text)
        if protocol == "chat":
            return body["id"], [call["id"] for call in body["choices"][0]["message"].get("tool_calls") or []]
        if protocol == "responses":
            return body["id"], [item["call_id"] for item in body["output"] if item["type"] == "function_call"]
        return body["id"], [block["id"] for block in body["content"] if block["type"] == "tool_use"]
    values = _events(text)
    if protocol == "chat":
        calls = [
            call["id"]
            for value in values
            for choice in value.get("choices", [])
            for call in choice["delta"].get("tool_calls", [])
            if "id" in call
        ]
        return values[0]["id"], calls
    if protocol == "responses":
        calls = [
            value["item"]["call_id"]
            for value in values
            if value.get("type") == "response.output_item.done" and value["item"]["type"] == "function_call"
        ]
        return values[0]["response"]["id"], calls
    calls = [
        value["content_block"]["id"]
        for value in values
        if value.get("type") == "content_block_start" and value["content_block"]["type"] == "tool_use"
    ]
    return values[0]["message"]["id"], calls


def _follow(protocol: ClientProtocol, body: dict, reply: str, *, stream: bool) -> dict:
    """The next turn after ``reply``: the same request with the reply and a new user message."""
    key = "input" if protocol == "responses" else "messages"
    return {
        **body,
        "stream": stream,
        key: [*body[key], {"role": "assistant", "content": reply}, {"role": "user", "content": "Again."}],
    }


def _scope(protocol: ClientProtocol, headers: dict[str, str]) -> dict:
    route = ROUTES[protocol]
    return {
        "type": "http",
        # uvicorn's ASGI version: Starlette listens for the disconnect while it streams.
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": route,
        "raw_path": route.encode(),
        "query_string": b"",
        "root_path": "",
        "headers": [(b"content-type", b"application/json"), (b"authorization", headers["Authorization"].encode())],
        "client": ("127.0.0.1", 1),
        "server": ("proxy", 80),
    }


class _Client:
    """One streaming request at the ASGI boundary, whose connection the test closes."""

    def __init__(self, harness: ProxyHarness, protocol: ClientProtocol, headers: dict[str, str], body: dict) -> None:
        self.harness, self.protocol, self.headers = harness, protocol, headers
        self.data = json.dumps(body).encode()
        self.gone = asyncio.Event()
        self.received: list[bytes] = []
        self._supplied = False

    async def receive(self) -> dict:
        if not self._supplied:
            self._supplied = True
            return {"type": "http.request", "body": self.data, "more_body": False}
        await self.gone.wait()
        return {"type": "http.disconnect"}

    async def send(self, message: dict) -> None:
        if message["type"] == "http.response.body":
            self.received.append(message.get("body", b""))

    def run(self) -> asyncio.Task:
        return asyncio.create_task(self.harness.app(_scope(self.protocol, self.headers), self.receive, self.send))


def test_hidden_decode_progress_is_transport_only(agent_model: AgentModel, tmp_path: Path) -> None:
    async def run() -> None:
        for mode in ("session_drain", "retract"):
            async with proxy_harness(
                agent_model,
                tmp_path,
                weight_updates=True,
                routed_experts=True,
                serving={"weight_update_mode": mode, "keepalive_interval": 1e-9},
            ) as harness:
                await harness.publish(3)
                harness.text = TOOL_CALL
                ids = agent_model.tokenizer.encode(TOOL_CALL, add_special_tokens=False)
                sid, headers = await harness.open("training")
                body = request_body("chat", stream=True)
                harness.hold = asyncio.Event()
                client = _Client(harness, "chat", headers, body)
                call = client.run()
                try:
                    async with asyncio.timeout(5):
                        while proxy.KEEPALIVE not in client.received and not call.done():
                            await asyncio.sleep(0.01)
                    assert client.received.count(proxy.KEEPALIVE) == 1
                    (pending,) = harness.app.state.proxy.sessions[sid].requests.values()
                    assert pending["first_client_delta_at"] is None
                    # No new tokens and no publication: a stalled engine must stay silent.
                    await asyncio.sleep(0.03)
                    assert client.received.count(proxy.KEEPALIVE) == 1
                finally:
                    harness.hold.set()
                    await asyncio.wait_for(call, 5)
                wire = b"".join(client.received)
                assert wire.count(proxy.KEEPALIVE) == len(ids) - 1
                retry = await harness.client.post(ROUTES["chat"], json=body, headers=headers)
                assert wire.replace(proxy.KEEPALIVE, b"") == retry.raise_for_status().content
                assert len(harness.requests) == 1
                control_sid, control_headers = await harness.open("training")
                control = await harness.client.post(
                    ROUTES["chat"], json={**body, "stream": False}, headers=control_headers
                )
                control.raise_for_status()
                assert proxy.KEEPALIVE not in control.content
                await harness.action(control_sid, "seal")
                parts = ("segments", "requests", "routing")
                control_files = await harness.trajectory(control_sid, parts)
                await harness.action(sid, "seal")
                files = await harness.trajectory(sid, parts)
                trace, control_trace = files["trace.json"], control_files["trace.json"]
                assert isinstance(trace, dict) and isinstance(control_trace, dict)
                (baseline,) = control_trace["requests"]
                record, replay = trace["requests"]
                assert replay["replay_of"] == record["request_id"]
                assert record["output_token_ids"] == baseline["output_token_ids"] == ids
                assert record["output_logprobs"] == baseline["output_logprobs"]
                assert record["weight_version_spans"] == baseline["weight_version_spans"]
                routes = files[f"routing/{record['request_id']}.npy"]
                control_routes = control_files[f"routing/{baseline['request_id']}.npy"]
                assert isinstance(routes, np.ndarray) and isinstance(control_routes, np.ndarray)
                assert np.array_equal(routes, control_routes)

    asyncio.run(run())


def test_progress_comment_does_not_commit_a_held_tool_on_engine_error(agent_model: AgentModel, tmp_path: Path) -> None:
    async def run() -> None:
        async with proxy_harness(agent_model, tmp_path, serving={"keepalive_interval": 1e-9}) as harness:
            harness.text = TOOL_CALL
            harness.stream_error = {"type": "InternalServerError", "message": "interrupted", "code": 500}
            for protocol in ("chat", "responses", "anthropic"):
                sid, headers = await harness.open()
                response = await harness.client.post(
                    ROUTES[protocol], json=request_body(protocol, stream=True), headers=headers
                )
                response.raise_for_status()
                assert response.content.count(proxy.KEEPALIVE) == 1
                assert b"interrupted" in response.content and LAST_EVENT[protocol] not in response.content
                assert b"run_command" not in response.content
                await harness.action(sid, "seal")
                trace = (await harness.trajectory(sid))["trace.json"]
                assert isinstance(trace, dict)
                (record,) = trace["requests"]
                assert record["status"] == "failed" and record["first_client_delta_at"] is None

    asyncio.run(run())


@pytest.mark.parametrize("protocol", PROTOCOLS)
@pytest.mark.parametrize("retry_stream", [False, True])
def test_a_reply_cut_before_its_last_event_is_retried_into_its_segment(
    agent_model: AgentModel, tmp_path: Path, protocol: ClientProtocol, retry_stream: bool
) -> None:
    async def run() -> None:
        async with proxy_harness(agent_model, tmp_path) as harness:
            session_id, headers = await harness.open()
            body = request_body(protocol, stream=False)
            (await harness.client.post(ROUTES[protocol], json=body, headers=headers)).raise_for_status()
            follow = _follow(protocol, body, harness.text, stream=True)
            client = _Client(harness, protocol, headers, follow)

            async def lose_last_event(message: dict) -> None:
                if message["type"] == "http.response.body" and LAST_EVENT[protocol] in message.get("body", b""):
                    client.gone.set()
                    await asyncio.Event().wait()

            client.send = lose_last_event
            await asyncio.wait_for(client.run(), 15)
            outcomes = (await harness.summary(session_id))["request_outcomes"]
            assert [outcome["status"] for outcome in outcomes] == ["completed", "failed"]
            retry = await harness.client.post(
                ROUTES[protocol], json={**follow, "stream": retry_stream}, headers=headers
            )
            retry.raise_for_status()
            await harness.action(session_id, "seal")
            files = await harness.trajectory(session_id)
            trace = files["trace.json"]
            check_retry_markers(trace)
            first, cut, again = trace["requests"]
            assert (cut["status"], cut["superseded_by"]) == ("superseded", again["request_id"])
            assert f"requests/{cut['request_id']}/input.json" not in files
            assert (again["split_reason"], again["parent_request_id"]) == ("append", first["request_id"])
            assert trace["segments"] == [first["segment_id"]] and trace["complete"]
            assert len(harness.requests) == 3
            generated = [step.get("extra", {}).get("request_id") for step in files["atif.json"]["steps"]]
            assert [request_id for request_id in generated if request_id] == [first["request_id"], again["request_id"]]
            await harness.action(session_id, "release")

    asyncio.run(run())


@pytest.mark.parametrize("protocol", PROTOCOLS)
@pytest.mark.parametrize("first_stream", [False, True])
@pytest.mark.parametrize("retry_stream", [False, True])
def test_a_retry_of_a_recorded_reply_receives_that_reply(
    agent_model: AgentModel, tmp_path: Path, protocol: ClientProtocol, first_stream: bool, retry_stream: bool
) -> None:
    async def run() -> None:
        async with proxy_harness(agent_model, tmp_path) as harness:
            harness.text = TOOL_CALL
            session_id, headers = await harness.open()
            body = request_body(protocol, stream=first_stream)
            first = await harness.client.post(ROUTES[protocol], json=body, headers=headers)
            first.raise_for_status()
            again = await harness.client.post(ROUTES[protocol], json={**body, "stream": retry_stream}, headers=headers)
            again.raise_for_status()
            original = _identities(protocol, first.text, first_stream)
            assert original[1] and _identities(protocol, again.text, retry_stream) == original
            assert len(harness.requests) == 1
            summary = await harness.summary(session_id)
            assert summary["requests"] == 1
            await harness.action(session_id, "seal")
            trace = (await harness.trajectory(session_id))["trace.json"]
            check_retry_markers(trace)
            recorded, replay = trace["requests"]
            assert (replay["status"], replay["replay_of"]) == ("replayed", recorded["request_id"])
            assert recorded["response_id"] == original[0] and len(trace["segments"]) == 1
            await harness.action(session_id, "release")

    asyncio.run(run())


def _held_text(protocol: ClientProtocol, response: dict) -> dict:
    """The reply's text item as its client keeps it, without the tool call that followed."""
    if protocol == "responses":
        return next(item for item in response["output"] if item["type"] == "message")
    if protocol == "chat":
        return {"role": "assistant", "content": response["choices"][0]["message"]["content"]}
    return {"role": "assistant", "content": [block for block in response["content"] if block["type"] == "text"]}


@pytest.mark.parametrize("protocol", PROTOCOLS)
@pytest.mark.parametrize("retry_stream", [False, True])
def test_a_retry_holding_the_replys_text_receives_its_tool_call(
    agent_model: AgentModel, tmp_path: Path, protocol: ClientProtocol, retry_stream: bool
) -> None:
    async def run() -> None:
        async with proxy_harness(agent_model, tmp_path) as harness:
            harness.text = "I will run it.\n" + TOOL_CALL
            session_id, headers = await harness.open()
            body = request_body(protocol, stream=False)
            first = await harness.client.post(ROUTES[protocol], json=body, headers=headers)
            first.raise_for_status()
            # A client cut off after the text item re-sends the request with that item (as Codex does).
            key = "input" if protocol == "responses" else "messages"
            held = {**body, "stream": retry_stream, key: [*body[key], _held_text(protocol, first.json())]}
            again = await harness.client.post(ROUTES[protocol], json=held, headers=headers)
            again.raise_for_status()
            response_id, calls = _identities(protocol, first.text, False)
            assert _identities(protocol, again.text, retry_stream) == (response_id, calls) and calls
            # The replay holds the tool call only: no text again.
            if retry_stream:
                assert b"I will run it" not in again.content
            elif protocol == "responses":
                assert [item["type"] for item in again.json()["output"]] == ["function_call"]
            elif protocol == "chat":
                assert not again.json()["choices"][0]["message"]["content"]
            else:
                assert [block["type"] for block in again.json()["content"]] == ["tool_use"]
            assert len(harness.requests) == 1
            await harness.action(session_id, "seal")
            trace = (await harness.trajectory(session_id))["trace.json"]
            check_retry_markers(trace)
            recorded, replay = trace["requests"]
            assert (replay["status"], replay["replay_of"]) == ("replayed", recorded["request_id"])
            assert len(trace["segments"]) == 1
            await harness.action(session_id, "release")

    asyncio.run(run())


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_a_retry_waits_for_the_generation_its_client_abandoned(
    agent_model: AgentModel, tmp_path: Path, protocol: ClientProtocol
) -> None:
    async def run() -> None:
        async with proxy_harness(agent_model, tmp_path) as harness:
            session_id, headers = await harness.open()
            body = request_body(protocol, stream=False)
            (await harness.client.post(ROUTES[protocol], json=body, headers=headers)).raise_for_status()
            follow = _follow(protocol, body, harness.text, stream=True)
            harness.hold = asyncio.Event()
            abandoned = _Client(harness, protocol, headers, follow)
            first = abandoned.run()
            async with asyncio.timeout(10):
                while len(harness.requests) < 2:
                    await asyncio.sleep(0.01)
            retry = asyncio.create_task(
                harness.client.post(ROUTES[protocol], json={**follow, "stream": False}, headers=headers)
            )
            await asyncio.sleep(0.3)
            assert not retry.done()  # It waits for the live generation of the same request.
            abandoned.gone.set()
            await asyncio.wait_for(first, 10)
            harness.hold.set()
            (await asyncio.wait_for(retry, 10)).raise_for_status()
            await harness.action(session_id, "seal")
            trace = (await harness.trajectory(session_id))["trace.json"]
            check_retry_markers(trace)
            start, cut, again = trace["requests"]
            assert (cut["status"], cut["superseded_by"]) == ("superseded", again["request_id"])
            assert (again["split_reason"], again["segment_id"]) == ("append", start["segment_id"])
            assert trace["segments"] == [start["segment_id"]]
            await harness.action(session_id, "release")

    asyncio.run(run())


def test_a_concurrent_identical_request_still_branches(
    agent_model: AgentModel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(proxy, "DUPLICATE_GRACE_SECONDS", 0.2)

    async def run() -> None:
        async with proxy_harness(agent_model, tmp_path) as harness:
            session_id, headers = await harness.open()
            body = request_body("chat", stream=False)
            (await harness.client.post(ROUTES["chat"], json=body, headers=headers)).raise_for_status()
            follow = _follow("chat", body, harness.text, stream=True)
            harness.hold = asyncio.Event()
            live = _Client(harness, "chat", headers, follow)
            first = live.run()
            async with asyncio.timeout(10):
                while len(harness.requests) < 2:
                    await asyncio.sleep(0.01)
            other = asyncio.create_task(
                harness.client.post(ROUTES["chat"], json={**follow, "stream": False}, headers=headers)
            )
            async with asyncio.timeout(10):
                while len(harness.requests) < 3:
                    await asyncio.sleep(0.01)
            harness.hold.set()
            (await asyncio.wait_for(other, 10)).raise_for_status()
            await asyncio.wait_for(first, 10)
            await harness.action(session_id, "seal")
            trace = (await harness.trajectory(session_id))["trace.json"]
            assert [record["status"] for record in trace["requests"]] == ["completed"] * 3
            assert [record["split_reason"] for record in trace["requests"]] == ["initial", "append", "branch"]
            await harness.action(session_id, "release")

    asyncio.run(run())


@pytest.mark.parametrize("protocol", ["chat", "responses"])
def test_a_request_sent_on_the_last_event_finds_the_reply_recorded(
    agent_model: AgentModel, tmp_path: Path, protocol: ClientProtocol
) -> None:
    async def run() -> None:
        async with proxy_harness(agent_model, tmp_path) as harness:
            session_id, headers = await harness.open()
            body = request_body(protocol, stream=True)
            client = _Client(harness, protocol, headers, body)
            following: list[asyncio.Task] = []

            async def continue_on_last_event(message: dict) -> None:
                if message["type"] != "http.response.body":
                    return
                client.received.append(message.get("body", b""))
                if LAST_EVENT[protocol] not in message.get("body", b""):
                    return
                if protocol == "responses":
                    response_id = _events(b"".join(client.received).decode())[0]["response"]["id"]
                    nxt = {
                        **request_body(protocol, stream=False),
                        "previous_response_id": response_id,
                        "input": [{"role": "user", "content": "Again."}],
                    }
                else:
                    nxt = _follow(protocol, body, harness.text, stream=False)
                following.append(asyncio.create_task(harness.client.post(ROUTES[protocol], json=nxt, headers=headers)))
                # The client's next request runs while this last event is still being sent.
                await asyncio.sleep(0.3)

            client.send = continue_on_last_event
            await asyncio.wait_for(client.run(), 15)
            (await asyncio.wait_for(following[0], 10)).raise_for_status()
            await harness.action(session_id, "seal")
            trace = (await harness.trajectory(session_id))["trace.json"]
            first, second = trace["requests"]
            assert (second["split_reason"], second["parent_request_id"]) == ("append", first["request_id"])
            await harness.action(session_id, "release")

    asyncio.run(run())


def test_a_refused_generation_stays_a_failure_after_its_retry(agent_model: AgentModel, tmp_path: Path) -> None:
    async def run() -> None:
        async with proxy_harness(agent_model, tmp_path) as harness:
            harness.text = UNDECLARED
            session_id, headers = await harness.open()
            body = request_body("chat", stream=False)
            refused = await harness.client.post(ROUTES["chat"], json=body, headers=headers)
            assert refused.status_code == 502 and "undeclared tool" in refused.text
            harness.text = "The observation is consistent."
            (await harness.client.post(ROUTES["chat"], json=body, headers=headers)).raise_for_status()
            await harness.action(session_id, "seal")
            trace = (await harness.trajectory(session_id))["trace.json"]
            kept, done = trace["requests"]
            assert (kept["status"], kept["refused"], done["status"]) == ("failed", True, "completed")
            assert kept["output_token_ids"] and not trace["complete"]
            await harness.action(session_id, "release")

    asyncio.run(run())


def test_recover_tool_errors_returns_recoverable_calls_and_excludes_infrastructure_errors(
    agent_model: AgentModel, tmp_path: Path
) -> None:
    async def run() -> None:
        async with proxy_harness(
            agent_model, tmp_path, serving={"recover_tool_errors": True, "tool_turns_by_call_id": True}
        ) as harness:
            session_id, headers = await harness.open()
            body = request_body("chat", stream=False)

            # Turn 1: undeclared tool completes with 200 OK and commits tokens to the TITO segment.
            harness.text = UNDECLARED
            first = await harness.client.post(ROUTES["chat"], json=body, headers=headers)
            assert first.status_code == 200
            assistant_turn = first.json()["choices"][0]["message"]
            call = assistant_turn["tool_calls"][0]
            assert call["function"]["name"] == "_undeclared_undeclared"

            # Turn 2: agent returns recoverable tool error and model finishes on the same segment.
            continued = dict(body)
            continued["messages"] = [
                *body["messages"],
                assistant_turn,
                {"role": "tool", "tool_call_id": call["id"], "content": "Invalid tool 'undeclared'; use run_command."},
            ]
            harness.text = "Recovered and answered."
            second = await harness.client.post(ROUTES["chat"], json=continued, headers=headers)
            assert second.status_code == 200

            # Turn 3: infrastructure failure (503) still fails and never records into the segment.
            followup = dict(continued)
            followup["messages"] = [
                *continued["messages"],
                second.json()["choices"][0]["message"],
                {"role": "user", "content": "Next?"},
            ]
            harness.reject = (503, {"error": {"message": "engine unavailable", "code": 503}})
            infra = await harness.client.post(ROUTES["chat"], json=followup, headers=headers)
            assert infra.status_code == 503

            await harness.action(session_id, "seal")
            archived = await harness.trajectory(session_id)
            trace = archived["trace.json"]
            r1, r2, r3 = trace["requests"]
            assert (r1["status"], r1["segment_recorded"]) == ("completed", True)
            assert (r2["status"], r2["segment_recorded"], r2["split_reason"]) == ("completed", True, "append")
            assert (r3["status"], r3["segment_recorded"]) == ("failed", False) and not r3.get("refused")
            seg = archived["segments/000000.json"]
            assert seg["requests"] == [r1["request_id"], r2["request_id"]]
            offending_start = r1["output_offset"]
            offending_len = len(r1["output_token_ids"])
            assert (
                offending_len > 0
                and seg["loss_mask"][offending_start : offending_start + offending_len] == [1] * offending_len
            )
            await harness.action(session_id, "release")

    asyncio.run(run())
