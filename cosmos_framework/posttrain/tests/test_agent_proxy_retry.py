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
