# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Tool text boundaries must survive protocol conversion and ancestry comparison."""

from __future__ import annotations

import copy

import pytest

from cosmos_framework.posttrain.roles.rollout.serving.protocols import normalize_request
from cosmos_framework.posttrain.roles.rollout.serving.tito import history_matches
from cosmos_framework.posttrain.roles.rollout.serving.types import ClientProtocol, JsonValue
from cosmos_framework.posttrain.tests.helpers.agent_proxy import AgentModel
from cosmos_framework.posttrain.tests.helpers.agent_proxy import agent_model as agent_model
from cosmos_framework.posttrain.tests.helpers.byte_family import QwenBytes

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

FAMILY = QwenBytes(tuple(b"<|im_end|>\n"))


def tool_request(protocol: ClientProtocol, content: JsonValue) -> dict:
    user = {"role": "user", "content": "Read two rows."}
    call = {"id": "read-rows", "type": "function", "function": {"name": "read_rows", "arguments": "{}"}}
    if protocol == "chat":
        return {
            "model": "fixture",
            "messages": [
                user,
                {"role": "assistant", "tool_calls": [call]},
                {"role": "tool", "tool_call_id": call["id"], "content": content},
            ],
        }
    if protocol == "responses":
        return {
            "model": "fixture",
            "input": [
                user,
                {"type": "function_call", "call_id": call["id"], **call["function"]},
                {"type": "function_call_output", "call_id": call["id"], "output": content},
            ],
        }
    return {
        "model": "fixture",
        "messages": [
            user,
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": call["id"], "name": "read_rows", "input": {}}],
            },
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": call["id"], "content": content}]},
        ],
    }


@pytest.mark.parametrize("protocol", ["chat", "responses", "anthropic"])
@pytest.mark.parametrize("texts", [("1", "2"), ("1\n2",), ("", "2"), ("1", ""), ()])
def test_tool_text_blocks_reach_the_renderer_unchanged(protocol: ClientProtocol, texts: tuple[str, ...]) -> None:
    blocks = [{"type": "text", "text": text} for text in texts]
    payload = tool_request(protocol, blocks)
    before = copy.deepcopy(payload)
    messages = normalize_request(protocol, payload).chat["messages"]
    assert messages[-1]["content"] == blocks
    assert payload == before
    joined = copy.deepcopy(messages)
    joined[-1]["content"] = "\n".join(texts)
    assert history_matches(messages, joined, FAMILY)
    if len(texts) > 1:
        collapsed = copy.deepcopy(joined)
        collapsed[-1]["content"] = "".join(texts)
        assert not history_matches(messages, collapsed, FAMILY)


@pytest.mark.parametrize("protocol", ["chat", "responses", "anthropic"])
def test_mixed_tool_media_keeps_text_boundaries_and_order(protocol: ClientProtocol) -> None:
    blocks = [
        {"type": "text", "text": "first"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,eA=="}},
        {"type": "text", "text": "second"},
    ]
    payload = tool_request(protocol, blocks)
    assert normalize_request(protocol, payload).chat["messages"][-1]["content"] == blocks


@pytest.mark.parametrize("role", ["user", "assistant"])
def test_tool_boundary_rule_does_not_change_other_roles(role: str) -> None:
    blocks = [{"type": "text", "text": "1"}, {"type": "text", "text": "2"}]
    messages = [{"role": role, "content": blocks}]
    assert normalize_request("chat", {"model": "fixture", "messages": messages}).chat["messages"][0]["content"] == "12"
    assert history_matches(messages, [{"role": role, "content": "12"}], FAMILY)


@pytest.mark.parametrize("protocol", ["chat", "responses", "anthropic"])
@pytest.mark.parametrize("thinking", [True, False])
@pytest.mark.parametrize("texts", [("1", "2"), ("1\n2",), ("", "2"), ("1", ""), ()])
def test_tool_block_prompt_tokens_match_pinned_official_renderer(
    agent_model: AgentModel, protocol: ClientProtocol, thinking: bool, texts: tuple[str, ...]
) -> None:
    from vllm.entrypoints.chat_utils import parse_chat_messages
    from vllm.renderers.hf import safe_apply_chat_template

    blocks = [{"type": "text", "text": text} for text in texts]
    actual = normalize_request(protocol, tool_request(protocol, blocks)).chat["messages"]
    expected = tool_request("chat", "\n".join(texts))["messages"]
    tokens = []
    for messages in (actual, expected):
        conversation, media, _ = parse_chat_messages(
            copy.deepcopy(messages), agent_model.config, content_format="string"
        )
        assert media is None
        tokens.append(
            safe_apply_chat_template(
                agent_model.config,
                agent_model.tokenizer,
                conversation,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=thinking,
            )
        )
    assert tokens[0] == tokens[1]
