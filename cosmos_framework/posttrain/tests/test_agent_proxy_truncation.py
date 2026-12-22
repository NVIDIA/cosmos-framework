# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Length terminals retain wire evidence without extending an incomplete TITO path."""

from __future__ import annotations

import asyncio
import copy
import json
from pathlib import Path

import pytest

from cosmos_framework.posttrain.roles.rollout.serving.sessions import TRACE_PROTOCOL
from cosmos_framework.posttrain.roles.rollout.serving.types import ClientProtocol
from cosmos_framework.posttrain.tests.helpers.agent_proxy import AgentModel, proxy_harness, request_body
from cosmos_framework.posttrain.tests.helpers.agent_proxy import agent_model as agent_model

pytestmark = [pytest.mark.L1, pytest.mark.CPU]

PREFIX = "<tool_call>\n<function=run_command>\n<parameter=cmd>echo"
COMPLETE = PREFIX + " hello</parameter>\n</function>\n</tool_call>"
SCENARIOS = [
    (PREFIX, "length"),
    (COMPLETE, "length"),
    (COMPLETE, "stop"),
    ("The command output is hello", "length"),
    (PREFIX, "stop"),
]
ROUTES = {"chat": "/v1/chat/completions", "responses": "/v1/responses", "anthropic": "/v1/messages"}


def events(body: str) -> list[dict]:
    return [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: ") and line[6:] != "[DONE]"]


def terminal(protocol: ClientProtocol, body: str, streaming: bool) -> str:
    if not streaming:
        payload = json.loads(body)
        if protocol == "chat":
            return payload["choices"][0]["finish_reason"]
        return payload["status"] if protocol == "responses" else payload["stop_reason"]
    values = events(body)
    if protocol == "chat":
        return next(
            choice["finish_reason"]
            for value in values
            for choice in value.get("choices", [])
            if choice.get("finish_reason")
        )
    if protocol == "responses":
        return next(value["response"]["status"] for value in reversed(values) if "response" in value)
    return next(value["delta"]["stop_reason"] for value in values if value.get("type") == "message_delta")


@pytest.mark.parametrize("protocol", ["chat", "responses", "anthropic"])
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(("text", "reason"), SCENARIOS)
def test_budget_exhaustion_preserves_protocol_and_exported_evidence(
    agent_model: AgentModel, tmp_path: Path, protocol: ClientProtocol, streaming: bool, text: str, reason: str
) -> None:
    async def run() -> None:
        async with proxy_harness(agent_model, tmp_path) as harness:
            harness.text, harness.reason = text, reason
            ids = agent_model.tokenizer.encode(text, add_special_tokens=False)
            session_id, headers = await harness.open()
            body = request_body(protocol, stream=streaming, budget=len(ids) if reason == "length" else len(ids) + 20)
            response = await harness.client.post(ROUTES[protocol], json=body, headers=headers)
            invalid = text == PREFIX and reason == "stop"
            if invalid:
                assert response.status_code == (200 if streaming else 502)
                assert '"error"' in response.text
            else:
                response.raise_for_status()
                if reason == "length":
                    assert (
                        terminal(protocol, response.text, streaming)
                        == {"chat": "length", "responses": "incomplete", "anthropic": "max_tokens"}[protocol]
                    )
            await harness.action(session_id, "seal")
            files = await harness.trajectory(session_id)
            trace = files["trace.json"]
            record = trace["requests"][0]
            assert trace["protocol"] == TRACE_PROTOCOL
            assert record["output_token_ids"] == ids
            assert record["output_logprobs"] == [-(index + 1) / len(ids) for index in range(len(ids))]
            assert record["finish_reason"] == reason
            assert record["status"] == ("failed" if invalid else "completed")
            segments = [value for name, value in files.items() if name.startswith("segments/")]
            assert len(segments) == (0 if invalid else 1)
            if segments:
                assert segments[0]["token_ids"][-len(ids) :] == ids
                assert segments[0]["loss_mask"][-len(ids) :] == [1] * len(ids)
                assert segments[0]["messages"][-1] == record["reply"]
            if text == PREFIX:
                calls = record["reply"]["tool_calls"]
                with pytest.raises(json.JSONDecodeError):
                    json.loads(calls[0]["function"]["arguments"])
                assert trace["complete"] is False
                step = next(
                    step
                    for step in files["atif.json"]["steps"]
                    if step.get("extra", {}).get("request_id") == record["request_id"]
                )
                assert step["extra"]["partial_tool_calls"] == calls
                assert step["extra"]["finish_reason"] == reason and not step.get("tool_calls")
                if not invalid and protocol == "anthropic":
                    if streaming:
                        partial = "".join(
                            value["delta"].get("partial_json", "")
                            for value in events(response.text)
                            if value.get("type") == "content_block_delta"
                        )
                        assert partial == calls[0]["function"]["arguments"]
                    else:
                        assert response.json()["content"] == [{"type": "text", "text": ""}]
                if not invalid and protocol == "responses":
                    final = (
                        response.json()
                        if not streaming
                        else next(
                            value["response"]
                            for value in reversed(events(response.text))
                            if value.get("type") == "response.incomplete"
                        )
                    )
                    assert final["output"][0]["status"] == "incomplete"
                    if streaming:
                        done = next(
                            value for value in events(response.text) if value["type"] == "response.output_item.done"
                        )
                        assert done["item"] == final["output"][0]
                        arguments_done = next(
                            value
                            for value in events(response.text)
                            if value["type"] == "response.function_call_arguments.done"
                        )
                        assert arguments_done["arguments"] == calls[0]["function"]["arguments"]
            assert (await harness.action(session_id, "release"))["state"] == "RELEASED"

    asyncio.run(run())


@pytest.mark.parametrize("streaming", [False, True])
def test_custom_tool_truncation_retains_partial_input(agent_model: AgentModel, tmp_path: Path, streaming: bool) -> None:
    async def run() -> None:
        async with proxy_harness(agent_model, tmp_path) as harness:
            harness.text = PREFIX.replace("parameter=cmd", "parameter=input")
            harness.reason = "length"
            ids = agent_model.tokenizer.encode(harness.text, add_special_tokens=False)
            session_id, headers = await harness.open()
            body = request_body("responses", stream=streaming, budget=len(ids))
            body["tools"] = [{"type": "custom", "name": "run_command"}]
            response = await harness.client.post(ROUTES["responses"], json=body, headers=headers)
            response.raise_for_status()
            final = (
                response.json()
                if not streaming
                else next(
                    value["response"]
                    for value in reversed(events(response.text))
                    if value.get("type") == "response.incomplete"
                )
            )
            item = final["output"][0]
            assert final["status"] == item["status"] == "incomplete"
            assert item["type"] == "custom_tool_call" and item["input"] == "echo"
            await harness.action(session_id, "seal")
            files = await harness.trajectory(session_id)
            assert files["trace.json"]["requests"][0]["output_token_ids"] == ids
            assert (await harness.action(session_id, "release"))["state"] == "RELEASED"

    asyncio.run(run())


@pytest.mark.parametrize("protocol", ["chat", "responses", "anthropic"])
def test_truncated_history_is_closed_but_retry_before_it_is_allowed(
    agent_model: AgentModel, tmp_path: Path, protocol: ClientProtocol
) -> None:
    async def run() -> None:
        async with proxy_harness(agent_model, tmp_path) as harness:
            harness.reason = "length"
            session_id, headers = await harness.open()
            original = request_body(
                protocol, stream=False, budget=len(agent_model.tokenizer.encode(harness.text, add_special_tokens=False))
            )
            first = await harness.client.post(ROUTES[protocol], json=original, headers=headers)
            first.raise_for_status()
            reply = {"role": "assistant", "content": harness.text}
            following = copy.deepcopy(original)
            if protocol == "responses":
                following["previous_response_id"] = first.json()["id"]
                following["input"] = [{"role": "user", "content": "Continue."}]
            else:
                following["messages"].extend([reply, {"role": "user", "content": "Continue."}])
            denied = await harness.client.post(ROUTES[protocol], json=following, headers=headers)
            assert denied.status_code == 400 and "truncated" in denied.text
            assert len(harness.requests) == 1
            assert (await harness.summary(session_id))["inflight"] == []
            harness.reason = "stop"
            retried = await harness.client.post(ROUTES[protocol], json=original, headers=headers)
            retried.raise_for_status()
            assert len(harness.requests) == 2
            assert harness.requests[1]["token_ids"] == harness.requests[0]["token_ids"]
            await harness.action(session_id, "seal")
            files = await harness.trajectory(session_id)
            assert len(files["trace.json"]["segments"]) == 2
            assert [request["finish_reason"] for request in files["trace.json"]["requests"]] == ["length", "stop"]
            await harness.action(session_id, "release")

    asyncio.run(run())


def test_anthropic_omitted_tool_tokens_are_not_inherited(agent_model: AgentModel, tmp_path: Path) -> None:
    async def run() -> None:
        async with proxy_harness(agent_model, tmp_path) as harness:
            harness.text, harness.reason = PREFIX, "length"
            session_id, headers = await harness.open()
            body = request_body(
                "anthropic", stream=False, budget=len(agent_model.tokenizer.encode(PREFIX, add_special_tokens=False))
            )
            first = await harness.client.post(ROUTES["anthropic"], json=body, headers=headers)
            first.raise_for_status()
            first_tokens = harness.requests[0]["token_ids"] + agent_model.tokenizer.encode(
                PREFIX, add_special_tokens=False
            )
            body["messages"].extend(
                [{"role": "assistant", "content": first.json()["content"]}, {"role": "user", "content": "Try again."}]
            )
            harness.text, harness.reason = "No tool call this time.", "stop"
            second = await harness.client.post(ROUTES["anthropic"], json=body, headers=headers)
            second.raise_for_status()
            assert harness.requests[1]["token_ids"][: len(first_tokens)] != first_tokens
            await harness.action(session_id, "seal")
            files = await harness.trajectory(session_id)
            records = files["trace.json"]["requests"]
            assert records[0]["reply"]["tool_calls"]
            assert records[1]["split_reason"] == "history_changed" and records[1]["parent_request_id"] is None
            assert len(files["trace.json"]["segments"]) == 2
            await harness.action(session_id, "release")

    asyncio.run(run())


@pytest.mark.parametrize("protocol", ["chat", "responses", "anthropic"])
def test_retry_from_checkpoint_branches_without_extending_truncation(
    agent_model: AgentModel, tmp_path: Path, protocol: ClientProtocol
) -> None:
    async def run() -> None:
        async with proxy_harness(agent_model, tmp_path) as harness:
            session_id, headers = await harness.open()
            body = request_body(protocol, stream=False)
            first = await harness.client.post(ROUTES[protocol], json=body, headers=headers)
            first.raise_for_status()
            history_key = "input" if protocol == "responses" else "messages"
            body[history_key].extend(
                [{"role": "assistant", "content": harness.text}, {"role": "user", "content": "Continue."}]
            )
            harness.text, harness.reason = "A deliberately unfinished answer", "length"
            budget_key = "max_output_tokens" if protocol == "responses" else "max_tokens"
            body[budget_key] = len(agent_model.tokenizer.encode(harness.text, add_special_tokens=False))
            cut = await harness.client.post(ROUTES[protocol], json=body, headers=headers)
            cut.raise_for_status()
            forbidden = copy.deepcopy(body)
            forbidden[history_key].extend(
                [{"role": "assistant", "content": harness.text}, {"role": "user", "content": "More."}]
            )
            denied = await harness.client.post(ROUTES[protocol], json=forbidden, headers=headers)
            assert denied.status_code == 400 and "truncated" in denied.text
            assert len(harness.requests) == 2
            harness.text, harness.reason = "A complete replacement answer.", "stop"
            body[budget_key] = 128
            retried = await harness.client.post(ROUTES[protocol], json=body, headers=headers)
            retried.raise_for_status()
            assert harness.requests[2]["token_ids"] == harness.requests[1]["token_ids"]
            await harness.action(session_id, "seal")
            files = await harness.trajectory(session_id)
            records = files["trace.json"]["requests"]
            assert records[1]["parent_request_id"] == records[2]["parent_request_id"] == records[0]["request_id"]
            assert records[2]["segment_id"] != records[1]["segment_id"]
            # Every protocol preserves historical thinking by default, so the retry branches.
            assert records[2]["split_reason"] == "branch"
            assert records[1]["finish_reason"] == "length"
            await harness.action(session_id, "release")

    asyncio.run(run())


@pytest.mark.parametrize("streaming", [False, True])
def test_anthropic_projection_keeps_complete_blocks_before_partial_tool(
    agent_model: AgentModel, tmp_path: Path, streaming: bool
) -> None:
    async def run() -> None:
        async with proxy_harness(agent_model, tmp_path) as harness:
            harness.text = "<think>I should check twice.</think>\nI will check.\n" + COMPLETE + "\n" + PREFIX
            harness.reason = "length"
            ids = agent_model.tokenizer.encode(harness.text, add_special_tokens=False)
            session_id, headers = await harness.open()
            body = request_body("anthropic", stream=streaming, budget=len(ids))
            body["thinking"] = {"type": "enabled", "budget_tokens": 1024}
            response = await harness.client.post(ROUTES["anthropic"], json=body, headers=headers)
            response.raise_for_status()
            assert terminal("anthropic", response.text, streaming) == "max_tokens"
            await harness.action(session_id, "seal")
            files = await harness.trajectory(session_id)
            record = files["trace.json"]["requests"][0]
            assert record["output_token_ids"] == ids
            assert len(record["reply"]["tool_calls"]) == 2
            assert record["reply"]["reasoning"] == "I should check twice."
            if not streaming:
                blocks = response.json()["content"]
                assert {block["type"] for block in blocks} == {"thinking", "text", "tool_use"}
                complete = [block for block in blocks if block["type"] == "tool_use"]
                assert len(complete) == 1 and complete[0]["input"] == {"cmd": "echo hello"}
            step = next(step for step in files["atif.json"]["steps"] if step.get("tool_calls"))
            assert len(step["tool_calls"]) == len(step["extra"]["partial_tool_calls"]) == 1
            await harness.action(session_id, "release")

    asyncio.run(run())


def test_edited_truncated_reply_does_not_fall_back_to_shorter_ancestor(agent_model: AgentModel, tmp_path: Path) -> None:
    async def run() -> None:
        async with proxy_harness(agent_model, tmp_path) as harness:
            session_id, headers = await harness.open()
            body = request_body("chat", stream=False)
            body["chat_template_kwargs"]["preserve_thinking"] = True
            first = await harness.client.post(ROUTES["chat"], json=body, headers=headers)
            first.raise_for_status()
            body["messages"].extend(
                [{"role": "assistant", "content": harness.text}, {"role": "user", "content": "Use the tool now."}]
            )
            harness.text, harness.reason = PREFIX, "length"
            body["max_tokens"] = len(agent_model.tokenizer.encode(PREFIX, add_special_tokens=False))
            cut = await harness.client.post(ROUTES["chat"], json=body, headers=headers)
            cut.raise_for_status()
            # The client omits the unfinished tool call; the safe earlier ancestor still matches.
            body["messages"].extend(
                [{"role": "assistant", "content": ""}, {"role": "user", "content": "Try a text answer."}]
            )
            body["max_tokens"] = 128
            harness.text, harness.reason = "A complete answer.", "stop"
            edited = await harness.client.post(ROUTES["chat"], json=body, headers=headers)
            edited.raise_for_status()
            body["messages"].extend(
                [{"role": "assistant", "content": harness.text}, {"role": "user", "content": "Continue safely."}]
            )
            follow = await harness.client.post(ROUTES["chat"], json=body, headers=headers)
            follow.raise_for_status()
            await harness.action(session_id, "seal")
            files = await harness.trajectory(session_id)
            records = files["trace.json"]["requests"]
            assert records[2]["parent_request_id"] is None and records[2]["split_reason"] == "history_changed"
            assert records[2]["segment_id"] != records[1]["segment_id"]
            assert records[1]["reply"]["tool_calls"]
            assert records[3]["parent_request_id"] == records[2]["request_id"]
            assert records[3]["segment_id"] == records[2]["segment_id"]
            await harness.action(session_id, "release")

    asyncio.run(run())


@pytest.mark.parametrize("protocol", ["chat", "responses", "anthropic"])
@pytest.mark.parametrize("same_conditions", [False, True])
def test_complete_retry_with_identical_visible_history_remains_extendable(
    agent_model: AgentModel, tmp_path: Path, protocol: ClientProtocol, same_conditions: bool
) -> None:
    async def run() -> None:
        async with proxy_harness(agent_model, tmp_path) as harness:
            session_id, headers = await harness.open()
            harness.reason = "length"
            body = request_body(
                protocol, stream=False, budget=len(agent_model.tokenizer.encode(harness.text, add_special_tokens=False))
            )
            truncated = await harness.client.post(ROUTES[protocol], json=body, headers=headers)
            truncated.raise_for_status()
            if not same_conditions:
                another = copy.deepcopy(body["tools"][0])
                (another["function"] if protocol == "chat" else another)["name"] = "another_command"
                body["tools"].append(another)
            body["max_output_tokens" if protocol == "responses" else "max_tokens"] = 128
            harness.reason = "stop"
            complete = await harness.client.post(ROUTES[protocol], json=body, headers=headers)
            complete.raise_for_status()
            if protocol == "responses":
                explicit = {**body, "previous_response_id": truncated.json()["id"], "input": "Continue."}
                rejected = await harness.client.post(ROUTES[protocol], json=explicit, headers=headers)
                assert rejected.status_code == 400 and "truncated" in rejected.text
            body["input" if protocol == "responses" else "messages"].extend(
                [{"role": "assistant", "content": harness.text}, {"role": "user", "content": "Continue."}]
            )
            following = await harness.client.post(ROUTES[protocol], json=body, headers=headers)
            following.raise_for_status()
            await harness.action(session_id, "seal")
            files = await harness.trajectory(session_id)
            records = files["trace.json"]["requests"]
            assert [record["finish_reason"] for record in records] == ["length", "stop", "stop"]
            assert records[0]["reply"] == records[1]["reply"]
            assert records[2]["parent_request_id"] == records[1]["request_id"]
            await harness.action(session_id, "release")

    asyncio.run(run())
