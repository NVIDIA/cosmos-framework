# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""A generated turn that called tools is identified by its call ids: a client's rewrite of the rest of it keeps the
model's own tokens as its context. Other turns, other ids and truncated replies keep the exact contract."""

from __future__ import annotations

import asyncio
import copy
import json
from unittest.mock import patch

import pytest

from cosmos_framework.posttrain.roles.rollout.serving.media import RenderedPrompt
from cosmos_framework.posttrain.roles.rollout.serving.tito import Tito, history_matches
from cosmos_framework.posttrain.tests.helpers.byte_family import QwenBytes

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

RENDER = "cosmos_framework.posttrain.roles.rollout.serving.tito.render"
END = tuple(b"<|im_end|>\n")
KWARGS = {"enable_thinking": True, "preserve_thinking": True}
TASK = [{"role": "system", "content": "You fix bugs."}, {"role": "user", "content": "Fix the bug."}]


def _call(call_id: str, name: str, arguments: dict) -> dict:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


BASH = {
    "role": "assistant",
    "content": "\n\nLet me look first:\n\n\n",
    "reasoning": "Inspect the repository.\n",
    "tool_calls": [_call("call-1", "Bash", {"command": "cd /testbed && ls"})],
}
EDIT = {
    "role": "assistant",
    "content": None,
    "reasoning": "Apply the fix.\n",
    "tool_calls": [_call("call-1", "Edit", {"file_path": "/testbed/a.py", "old_string": "a", "new_string": "b"})],
}


async def _render(client: object, chat: dict) -> RenderedPrompt:
    """Byte-level stand-in for the Qwen3.6 template: thinking kept, tool calls as JSON, tool results in user turns."""
    text = ""
    for message in chat["messages"]:
        if message["role"] == "assistant":
            reasoning, content = (message.get("reasoning") or "").strip(), (message.get("content") or "").strip()
            body = f"<think>\n{reasoning}\n</think>\n\n{content}"
            for call in message.get("tool_calls") or []:
                body += "<tool_call>" + json.dumps(call["function"], sort_keys=True) + "</tool_call>"
            text += f"<|im_start|>assistant\n{body}<|im_end|>\n"
        elif message["role"] == "tool":
            text += f"<|im_start|>user\n<tool_response>\n{message['content']}\n</tool_response><|im_end|>\n"
        else:
            text += f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n"
    if chat.get("add_generation_prompt", True):
        text += "<|im_start|>assistant\n<think>\n"
    return RenderedPrompt(tuple(text.encode()), None, {}, ())


def _generated(reply: dict) -> tuple[int, ...]:
    """What the model sampled for ``reply``: unlike any render of it (raw JSON spacing), ending at its stop token."""
    calls = "".join(f"<tool_call>{call['function']}</tool_call>" for call in reply.get("tool_calls") or [])
    return tuple(f"{reply['reasoning']}</think>\n\n{reply['content'] or ''}{calls}<|im_end|>".encode())


def _second(reply: dict, echo: dict, *, finish_reason: str = "stop", call_ids: bool = True) -> tuple:
    """Generate ``reply``, then submit Claude Code's next request echoing it as ``echo`` with the tool's result, under
    a service that matches tool-call turns by their call ids (``serving.tool_turns_by_call_id``) unless ``call_ids``
    is off."""

    async def run() -> tuple:
        tito = Tito(QwenBytes(END), call_ids=call_ids)
        first = await tito.prepare(None, {"messages": TASK, "chat_template_kwargs": KWARGS})
        generated = _generated(reply)
        tito.complete(first, reply, generated, "response-1", finish_reason=finish_reason)
        result = {"role": "tool", "tool_call_id": "call-1", "content": "a.py"}
        chat = {"messages": [*TASK, echo, result], "chat_template_kwargs": KWARGS}
        return first.token_ids + generated, await tito.prepare(None, chat)

    with patch(RENDER, _render):
        return asyncio.run(run())


def _arguments(reply: dict, **changes: object) -> dict:
    echo = copy.deepcopy(reply)
    function = echo["tool_calls"][0]["function"]
    function["arguments"] = json.dumps({**json.loads(function["arguments"]), **changes})
    return echo


EDIT_ARGS = EDIT["tool_calls"][0]["function"]["arguments"]
# Rewrites Claude Code 2.1.118 applies to a generated turn when echoing it (LEGO-RL evaluation traces, 2026-11-16).
EDIT_DEFAULT = {**EDIT, "tool_calls": [_call("call-1", "Edit", {"replace_all": False, **json.loads(EDIT_ARGS)})]}
RENAMED_CALL = {**EDIT["tool_calls"][0], "function": {"name": "MultiEdit", "arguments": EDIT_ARGS}}
EDIT_RENAMED = {**EDIT, "tool_calls": [RENAMED_CALL]}
REWRITES = {
    "bash-cd-removed": (BASH, _arguments(BASH, command="ls")),
    "edit-default-added": (EDIT, EDIT_DEFAULT),
    "trailing-newlines-trimmed": (BASH, {**BASH, "content": "\n\nLet me look first:\n\n"}),
    "reasoning-dropped": (BASH, {**BASH, "reasoning": None}),
    "tool-renamed": (EDIT, EDIT_RENAMED),
}


@pytest.mark.parametrize("reply, echo", list(REWRITES.values()), ids=list(REWRITES))
def test_a_rewritten_echo_of_a_tool_call_turn_continues_the_generated_tokens(reply: dict, echo: dict) -> None:
    assert history_matches([echo], [reply], QwenBytes(END), call_ids=True)
    parent, second = _second(reply, echo)
    assert second.reason == "append" and second.parent_request_id is not None
    # The model's own sampled tokens stay its context; only the tool result is rendered after them.
    assert second.token_ids[: len(parent)] == parent
    assert bytes(second.token_ids[len(parent) :]).startswith(b"\n<|im_start|>user\n<tool_response>\na.py")


@pytest.mark.parametrize("reply, echo", list(REWRITES.values()), ids=list(REWRITES))
def test_without_the_option_a_rewritten_tool_call_turn_is_changed_history(reply: dict, echo: dict) -> None:
    assert not history_matches([echo], [reply], QwenBytes(END))
    _, second = _second(reply, echo, call_ids=False)
    # Rendered in full, never a continuation of the generated tokens.
    assert second.reason == "history_changed"


@pytest.mark.parametrize(
    "echo",
    [
        {**BASH, "tool_calls": [{**BASH["tool_calls"][0], "id": "call-2"}]},
        {**BASH, "tool_calls": [*BASH["tool_calls"], _call("call-2", "Bash", {"command": "pwd"})]},
        {**BASH, "tool_calls": [{key: value for key, value in BASH["tool_calls"][0].items() if key != "id"}]},
    ],
    ids=["other-id", "extra-call", "no-id"],
)
def test_other_call_ids_are_another_turn(echo: dict) -> None:
    assert not history_matches([echo], [BASH], QwenBytes(END), call_ids=True)
    _, second = _second(BASH, echo)
    assert second.reason == "history_changed" and second.parent_request_id is None


def test_a_turn_without_tool_calls_is_still_matched_exactly() -> None:
    reply = {"role": "assistant", "content": "Done.\n\n", "reasoning": "Finished.\n"}
    echo = {**reply, "content": "Done."}
    assert not history_matches([echo], [reply], QwenBytes(END), call_ids=True)
    _, second = _second(reply, echo)
    assert second.reason == "history_changed"


def test_a_rewritten_truncated_call_renders_the_submitted_history() -> None:
    """Claude Code echoes a call cut off by the output limit with empty arguments: edited history, rendered in full
    (as before), never a continuation of the truncated reply nor a refused request."""
    cut = {**BASH["tool_calls"][0], "function": {"name": "Bash", "arguments": '{"comm'}}
    truncated = {**BASH, "tool_calls": [cut]}
    echo = {**BASH, "tool_calls": [{**cut, "function": {"name": "Bash", "arguments": "{}"}}]}
    _, second = _second(truncated, echo, finish_reason="length")
    assert second.reason == "history_changed" and second.parent_request_id is None
    with pytest.raises(ValueError, match="length-truncated response cannot be continued"):
        _second(truncated, truncated, finish_reason="length")
