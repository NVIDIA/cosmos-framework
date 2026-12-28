# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""tool_choice "none" renders no tool definitions, as SGLang and verl do.

Chats come from normalize_request and evidence from the production Session/TITO entry points; only
the official renderer is replaced by a byte-level template that renders the tools it is given.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import pytest

from cosmos_framework.posttrain.roles.rollout.serving.media import RenderedPrompt
from cosmos_framework.posttrain.roles.rollout.serving.protocols import NormalizedRequest, normalize_request
from cosmos_framework.posttrain.roles.rollout.serving.sessions import Session
from cosmos_framework.posttrain.roles.rollout.serving.tito import PreparedPrompt
from cosmos_framework.posttrain.tests.helpers.agent_session import admitted_spans
from cosmos_framework.posttrain.tests.helpers.agent_trace import ALL_PARTS, store_trajectory, validate_trace
from cosmos_framework.posttrain.tests.helpers.byte_family import QwenBytes

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

RENDER = "cosmos_framework.posttrain.roles.rollout.serving.tito.render"
END = tuple(b"<|im_end|>\n")
TOOL = {
    "name": "open_media",
    "description": "Return the next image.",
    "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
}


def _chat(messages: list[dict], choice: object) -> dict:
    # Preserved thinking, as the byte-level template below always renders it.
    payload = {
        "model": "served",
        "messages": messages,
        "tools": [{"type": "function", "function": TOOL}],
        "chat_template_kwargs": {"preserve_thinking": True},
    }
    return normalize_request("chat", {**payload, "tool_choice": choice}).chat


@pytest.mark.parametrize(
    ("protocol", "payload"),
    [
        ("chat", {"messages": [{"role": "user", "content": "q"}], "tools": [{"type": "function", "function": TOOL}]}),
        ("responses", {"input": "q", "tools": [{"type": "function", **TOOL}]}),
        (
            "anthropic",
            {
                "max_tokens": 16,
                "messages": [{"role": "user", "content": "q"}],
                "tools": [
                    {"name": TOOL["name"], "description": TOOL["description"], "input_schema": TOOL["parameters"]}
                ],
            },
        ),
    ],
)
def test_tool_choice_none_renders_no_tools(protocol: str, payload: dict) -> None:
    choice = {"type": "none"} if protocol == "anthropic" else "none"
    chat = normalize_request(protocol, {"model": "served", **payload, "tool_choice": choice}).chat
    assert chat["tool_choice"] == "none" and "tools" not in chat


@pytest.mark.parametrize("choice", ["auto", "required", {"type": "function", "function": {"name": "open_media"}}])
def test_other_tool_choices_keep_the_tools(choice: object) -> None:
    chat = _chat([{"role": "user", "content": "q"}], choice)
    assert [tool["function"]["name"] for tool in chat["tools"]] == ["open_media"]


def test_requests_without_tools_default_to_none() -> None:
    chat = normalize_request("chat", {"model": "served", "messages": [{"role": "user", "content": "q"}]}).chat
    assert chat["tool_choice"] == "none" and "tools" not in chat


async def _render(client: object, chat: dict) -> RenderedPrompt:
    """Byte-level template that renders the given tools first, as the Qwen template does."""
    text = f"<tools>{json.dumps(chat['tools'])}</tools>" if chat.get("tools") else ""
    for message in chat["messages"]:
        body = message.get("content") or ""
        if message["role"] == "assistant":
            body = f"<think>{message.get('reasoning') or ''}</think>{body}"
        text += f"<|im_start|>{message['role']}\n{body}<|im_end|>\n"
    if chat.get("add_generation_prompt", True):
        text += "<|im_start|>assistant\n"
    return RenderedPrompt(tuple(text.encode()), None, {}, ())


async def _turn(session: Session, chat: dict, reply: dict) -> PreparedPrompt:
    """The proxy's prepare/reserve/begin/chunk/finish sequence for one generation."""
    prepared = await session.tito.prepare(None, chat)
    output = tuple(f"<think>{reply['reasoning']}</think>{reply['content']}<|im_end|>".encode())
    session.reserve("task")
    try:
        session.begin(prepared, prepared.chat, NormalizedRequest("chat", prepared.chat, False, ()))
        chunk = {
            "request_id": "generate-tokens-" + prepared.request_id,
            "worker_id": "engine-0",
            "prompt_token_ids": list(prepared.token_ids),
            "choices": [
                {
                    "index": 0,
                    "text": bytes(output).decode(),
                    "token_ids": list(output),
                    "logprobs": {"content": [{"token": f"token_id:{token}", "logprob": -0.5} for token in output]},
                    "finish_reason": "stop",
                }
            ],
        }
        session.chunk(prepared.request_id, chunk)
        session.finish(
            prepared,
            list(output),
            [-0.5] * len(output),
            reply,
            uuid4().hex,
            "stop",
            weight_version_spans=admitted_spans(session, len(output)),
        )
    finally:
        session.release_request("task")
    return prepared


def test_switching_to_and_from_none_starts_conditioning_segments(tmp_path: Path) -> None:
    question = {"role": "user", "content": "Look, then answer."}
    looked = {"role": "assistant", "content": "Looked.", "reasoning": "look"}
    # Under "none" a call the model still writes stays visible text in the reply.
    markup = {
        "role": "assistant",
        "content": "<tool_call>\n<function=open_media>\n</function>\n</tool_call>",
        "reasoning": "call",
    }
    text = {"role": "assistant", "content": "Only text.", "reasoning": "answer"}
    final = {"role": "assistant", "content": "Done.", "reasoning": "done"}
    first = [question]
    second = [*first, looked, {"role": "user", "content": "Answer in text."}]
    third = [*second, markup, {"role": "user", "content": "Once more."}]
    fourth = [*third, text, {"role": "user", "content": "Use the tool if needed."}]

    async def run() -> None:
        session = Session({"task_id": "tool-choice-none"}, QwenBytes(END), "served")
        prepared = [
            await _turn(session, _chat(first, "auto"), looked),
            await _turn(session, _chat(second, "none"), markup),
            await _turn(session, _chat(third, "none"), text),
            await _turn(session, _chat(fourth, "auto"), final),
        ]
        # The rendered tools disappear and return: both changes start a segment; none -> none appends.
        assert [p.reason for p in prepared] == ["initial", "conditioning_changed", "append", "conditioning_changed"]
        assert [p.parent_request_id for p in prepared[1:]] == [p.request_id for p in prepared[:3]]
        assert not any(b"<tools>" in bytes(p.token_ids) for p in prepared[1:3])
        await session.seal()
        _, segments = validate_trace(await store_trajectory(session, ALL_PARTS, tmp_path / "trajectory"))
        none_segment = segments[prepared[1].segment_id]
        assert none_segment["requests"] == [prepared[1].request_id, prepared[2].request_id]
        assert none_segment["tools"] == [] and markup in none_segment["messages"]
        assert segments[prepared[0].segment_id]["tools"] == segments[prepared[3].segment_id]["tools"] != []

    with patch(RENDER, _render):
        asyncio.run(run())
