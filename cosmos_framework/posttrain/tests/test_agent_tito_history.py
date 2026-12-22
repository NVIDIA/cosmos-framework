# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Client reasoning representations must not silently authorize cached history."""

from __future__ import annotations

import asyncio
import copy
from unittest.mock import patch

import pytest

from cosmos_framework.posttrain.roles.rollout.serving import tito as tito_module
from cosmos_framework.posttrain.roles.rollout.serving.families import (
    EndBoundary,
    Qwen3,
    Qwen3VLEmptyThinking,
    Qwen3VLThinking,
    Qwen36,
)
from cosmos_framework.posttrain.roles.rollout.serving.media import RenderedPrompt
from cosmos_framework.posttrain.roles.rollout.serving.protocols import normalize_request
from cosmos_framework.posttrain.roles.rollout.serving.tito import Tito, condition_key, history_matches
from cosmos_framework.posttrain.tests.helpers.byte_family import QwenBytes

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

END = tuple(b"<|im_end|>\n")


@pytest.mark.parametrize("content", ["answer", "\nanswer\n", "answer\n\n"])
def test_sft_template_newlines_keep_the_original_token_segment(content: str) -> None:
    from pathlib import Path

    from jinja2.sandbox import ImmutableSandboxedEnvironment

    family = object.__new__(Qwen3VLEmptyThinking)
    family.boundary = EndBoundary(END)
    template = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(
        Path(family.chat_template).read_text()
    )

    async def render(client, chat):
        messages = [{**m, "reasoning_content": m.get("reasoning", "")} for m in chat["messages"]]
        text = template.render(
            messages=messages, add_generation_prompt=chat.get("add_generation_prompt", True), enable_thinking=True
        )
        return RenderedPrompt(tuple(text.encode()), None, {}, ())

    async def run():
        tito = Tito(family)
        user = {"role": "user", "content": "Question."}
        first = await tito.prepare(None, {"messages": [user]})
        reply = {"role": "assistant", "content": "answer\n", "reasoning": "Thought."}
        output = tuple(b"Thought.\n</think>\n\nanswer\n<|im_end|>")
        tito.complete(first, reply, output, "first-response", finish_reason="stop")
        sent_back = {**reply, "content": content}
        assert (await render(None, {"messages": [user, reply], "add_generation_prompt": False})).token_ids == (
            await render(None, {"messages": [user, sent_back], "add_generation_prompt": False})
        ).token_ids
        assert history_matches([sent_back], [reply], family)
        assert not history_matches([{**sent_back, "content": "answer "}], [reply], family)
        assert not history_matches([{**sent_back, "reasoning": "Different thought."}], [reply], family)
        second = await tito.prepare(None, {"messages": [user, sent_back, {"role": "user", "content": "Next."}]})
        assert second.continued and second.segment_id == first.segment_id
        assert second.token_ids[: len(first.token_ids) + len(output)] == first.token_ids + output

    with patch("cosmos_framework.posttrain.roles.rollout.serving.tito.render", render):
        asyncio.run(run())


@pytest.mark.parametrize("field", ["reasoning", "reasoning_content"])
@pytest.mark.parametrize(
    "incoming",
    [
        {},
        {"reasoning": None},
        {"reasoning": ""},
        {"reasoning_content": None},
        {"reasoning_content": ""},
        {"reasoning": "A revised deduction."},
    ],
)
def test_changed_reasoning_is_not_matching_history(field: str, incoming: dict) -> None:
    visible = {"role": "assistant", "content": "The answer is ready."}
    recorded = [{**visible, field: "The original deduction."}]
    request = [{**visible, **incoming}]
    assert not history_matches(request, recorded, QwenBytes(END))
    assert not history_matches(recorded, request, QwenBytes(END))


@pytest.mark.parametrize("left", ["reasoning", "reasoning_content"])
@pytest.mark.parametrize("right", ["reasoning", "reasoning_content"])
def test_equal_reasoning_aliases_match(left: str, right: str) -> None:
    message = {"role": "assistant", "content": "Answer."}
    reasoning = "  Preserve the original whitespace.\n"
    assert history_matches([{**message, left: reasoning}], [{**message, right: reasoning}], QwenBytes(END))


@pytest.mark.parametrize(
    "fields", [{}, {"reasoning": None}, {"reasoning_content": ""}, {"reasoning": None, "reasoning_content": ""}]
)
def test_empty_reasoning_representations_match(fields: dict) -> None:
    message = {"role": "assistant", "content": "Answer."}
    assert history_matches([{**message, **fields}], [message], QwenBytes(END))


def test_the_qwen3_family_matches_a_turn_sent_back_without_the_separator_after_thinking() -> None:
    """vLLM's hermes parser returns the template's separator after </think> as a tool call's content; a client
    that drops whitespace-only text (dsh) sends that turn back as null. The Qwen3 templates strip an assistant
    turn's leading newlines, so the Qwen3 families match the two; Qwen3.6 keeps comparing content exactly."""
    call = {"id": "call-1", "type": "function", "function": {"name": "run_command", "arguments": '{"cmd": "ls"}'}}
    recorded = [{"role": "assistant", "content": "\n\n", "reasoning": "List the files.\n", "tool_calls": [call]}]
    sent_back = [{**recorded[0], "content": None}]
    text = {**recorded[0], "content": "Listing."}
    for family in (object.__new__(Qwen3), object.__new__(Qwen3VLThinking)):
        assert history_matches(sent_back, recorded, family)
        assert history_matches([{**text, "content": "\n\nListing."}], [text], family)
        # Only the leading newlines: any other content still has to match.
        assert not history_matches([text], recorded, family)
        assert not history_matches([{**text, "content": " "}], recorded, family)
    assert not history_matches(sent_back, recorded, QwenBytes(END))


def test_the_qwen3_families_match_a_turn_without_a_thought_sent_back_without_its_reasoning() -> None:
    """vLLM's qwen3 reasoning parser keeps every newline inside <think>...</think>, so a turn with no thought has
    newline-only reasoning, which dsh drops (it sends no whitespace-only thinking). Both Qwen3 templates render
    it as none: Qwen3's strips newlines from the reasoning, the Qwen3-VL Thinking one reads blank reasoning as
    none. Visible reasoning still has to match."""
    call = {"id": "call-1", "type": "function", "function": {"name": "run_command", "arguments": '{"cmd": "ls"}'}}
    sent_back = [{"role": "assistant", "content": None, "tool_calls": [call]}]
    qwen3, vision = object.__new__(Qwen3), object.__new__(Qwen3VLThinking)
    for reasoning in ("\n", "\n\n"):
        recorded = [{**sent_back[0], "content": "\n\n", "reasoning": reasoning}]
        for family in (qwen3, vision):
            assert history_matches(sent_back, recorded, family)
        assert not history_matches(sent_back, recorded, QwenBytes(END))
    # Blank but not only newlines: Qwen3's template renders it, the Qwen3-VL Thinking one does not.
    spaced = [{**sent_back[0], "reasoning": "\n \n"}]
    assert not history_matches(sent_back, spaced, qwen3)
    assert history_matches(sent_back, spaced, vision)
    thought = [{**sent_back[0], "reasoning": "\nList the files.\n"}]
    for family in (qwen3, vision):
        assert history_matches([{**thought[0], "reasoning": "List the files."}], thought, family)
        assert not history_matches(sent_back, thought, family)
        assert not history_matches([{**thought[0], "reasoning": "List the dirs.\n"}], thought, family)


@pytest.mark.parametrize(
    "fields",
    [
        {"reasoning_content": "Deduction."},
        {"reasoning": "Deduction."},
        {"reasoning": "Deduction.", "reasoning_content": "Deduction."},
    ],
)
def test_alias_normalization_preserves_raw_request(fields: dict) -> None:
    payload = {"model": "qwen", "messages": [{"role": "assistant", "content": "Answer.", **fields}]}
    original = copy.deepcopy(payload)
    normalized = normalize_request("chat", payload, template_defaults=Qwen36.template_defaults)
    message = normalized.chat["messages"][0]
    assert message["reasoning"] == "Deduction."
    assert "reasoning_content" not in message
    # The Qwen family defaults an unset preserve_thinking on, so later user turns keep the returned reasoning.
    assert normalized.chat["chat_template_kwargs"]["preserve_thinking"] is True
    assert payload == original


@pytest.mark.parametrize("value", [True, False])
def test_explicit_preserve_thinking_is_kept(value: bool) -> None:
    payload = {
        "model": "qwen",
        "messages": [{"role": "user", "content": "Question."}],
        "chat_template_kwargs": {"preserve_thinking": value},
    }
    normalized = normalize_request("chat", payload, template_defaults=Qwen36.template_defaults)
    assert normalized.chat["chat_template_kwargs"]["preserve_thinking"] is value


def test_template_defaults_come_only_from_the_family() -> None:
    payload = {"model": "qwen", "messages": [{"role": "user", "content": "Question."}]}
    assert "preserve_thinking" not in normalize_request("chat", payload).chat["chat_template_kwargs"]
    custom = normalize_request("chat", payload, template_defaults={"clear_thinking": False}).chat
    assert custom["chat_template_kwargs"]["clear_thinking"] is False


@pytest.mark.parametrize("value", [None, 1, "true"])
def test_non_boolean_preserve_thinking_is_rejected(value: object) -> None:
    payload = {
        "model": "qwen",
        "messages": [{"role": "user", "content": "Question."}],
        "chat_template_kwargs": {"preserve_thinking": value},
    }
    with pytest.raises(ValueError, match=r"chat_template_kwargs\.preserve_thinking must be a boolean"):
        normalize_request("chat", payload)


def _thinking(value: object) -> dict:
    kwargs = {} if value is None else {"enable_thinking": value}
    payload = {"model": "qwen", "messages": [{"role": "user", "content": "Question."}], "chat_template_kwargs": kwargs}
    return normalize_request("chat", payload).chat


@pytest.mark.parametrize(("value", "expected"), [(None, True), (True, True), (False, False)])
def test_enable_thinking_follows_the_client_and_defaults_on(value: object, expected: bool) -> None:
    assert _thinking(value)["chat_template_kwargs"]["enable_thinking"] is expected


def test_thinking_modes_never_share_a_segment_condition() -> None:
    assert condition_key(_thinking(True)) != condition_key(_thinking(False))


@pytest.mark.parametrize("value", [0, "false", [False]])
def test_non_boolean_enable_thinking_is_rejected(value: object) -> None:
    with pytest.raises(ValueError, match=r"chat_template_kwargs\.enable_thinking must be a boolean"):
        _thinking(value)


@pytest.mark.parametrize("edits", [[], [{"type": "clear_thinking_20251015", "keep": "all"}]])
def test_anthropic_keep_all_thinking_requests_preservation(edits: list) -> None:
    payload = {
        "model": "qwen",
        "max_tokens": 16,
        "messages": [{"role": "user", "content": "Question."}],
        "context_management": {"edits": edits},
    }
    kwargs = normalize_request("anthropic", payload, template_defaults=Qwen36.template_defaults).chat[
        "chat_template_kwargs"
    ]
    # Anthropic requests cannot carry template kwargs; the family default preserves with or without the edit.
    assert kwargs["preserve_thinking"] is True


async def _qwen_render(client: object, chat: dict) -> RenderedPrompt:
    """Byte-level stand-in for the official Qwen3.6 template's historical-thinking rule.

    An assistant turn keeps its think block when preserve_thinking is true or when it follows
    the last user query (the last message when there is none); tool results do not start a new query.
    """
    messages = chat["messages"]
    kwargs = chat.get("chat_template_kwargs") or {}
    last_query = max(
        (index for index, message in enumerate(messages) if message["role"] == "user"), default=len(messages) - 1
    )
    text = ""
    for index, message in enumerate(messages):
        if message["role"] == "assistant":
            reasoning = (message.get("reasoning") or "").strip()
            thinking = kwargs.get("preserve_thinking") is True or index > last_query
            opener = f"<think>\n{reasoning}\n</think>\n\n" if thinking else ""
            text += f"<|im_start|>assistant\n{opener}{message['content']}<|im_end|>\n"
        elif message["role"] == "tool":
            text += f"<|im_start|>user\n<tool_response>\n{message['content']}\n</tool_response><|im_end|>\n"
        else:
            text += f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n"
    if chat.get("add_generation_prompt", True):
        text += "<|im_start|>assistant\n<think>\n"
    return RenderedPrompt(tuple(text.encode()), None, {}, ())


def _continue(kwargs: dict, follow: dict) -> tuple:
    """Complete one generation with empty thinking, then submit the next Terminus-2 style request."""

    async def run() -> tuple:
        tito = Tito(QwenBytes(END))
        first_chat = {"messages": [{"role": "user", "content": "Task."}], "chat_template_kwargs": kwargs}
        first = await tito.prepare(None, first_chat)
        reply = {"role": "assistant", "content": '{"commands": []}'}
        tito.complete(
            first, reply, tuple(b'</think>\n\n{"commands": []}<|im_end|>'), "response-1", finish_reason="stop"
        )
        second_chat = {"messages": [*first_chat["messages"], reply, follow], "chat_template_kwargs": kwargs}
        second = await tito.prepare(None, second_chat)
        return first, second, (await _qwen_render(None, second_chat)).token_ids

    with patch("cosmos_framework.posttrain.roles.rollout.serving.tito.render", _qwen_render):
        return asyncio.run(run())


def test_new_user_query_without_preserve_thinking_keeps_the_generated_thinking() -> None:
    """The template drops the generated turn's thinking once a user query follows it, but Miles' dummy holds no
    user query and renders the same either way: the user turn appends to the generated tokens, thinking
    included, where a full render (the previous algorithm's new segment) drops it."""
    first, second, native = _continue({"enable_thinking": True}, {"role": "user", "content": "Next screen."})
    assert second.reason == "append" and second.segment_id == first.segment_id
    assert second.token_ids[: len(first.token_ids)] == first.token_ids
    assert b"</think>" in bytes(second.token_ids) and b"</think>" not in bytes(native)


def test_tool_results_without_preserve_thinking_continue_raw_tokens() -> None:
    first, second, native = _continue({"enable_thinking": True}, {"role": "tool", "content": "done"})
    assert second.reason == "append" and second.segment_id == first.segment_id
    assert second.token_ids[: len(first.token_ids)] == first.token_ids


def test_preserved_thinking_keeps_raw_token_continuation() -> None:
    kwargs = {"enable_thinking": True, "preserve_thinking": True}
    first, second, _ = _continue(kwargs, {"role": "user", "content": "Next screen."})
    assert second.reason == "append" and second.segment_id == first.segment_id
    assert second.token_ids[: len(first.token_ids)] == first.token_ids


def test_a_request_keys_its_own_history_once_whatever_the_snapshot_count() -> None:
    """Ancestry is found by the snapshots' stored keys: preparing a request keys each of its messages once,
    however many snapshots the session holds (one per earlier task here)."""
    kwargs = {"enable_thinking": True, "preserve_thinking": True}
    reply = {"role": "assistant", "content": "Done."}

    async def keyed(snapshots: int) -> tuple[str, int]:
        tito = Tito(QwenBytes(END))
        for index in range(snapshots):
            chat = {"messages": [{"role": "user", "content": f"Task {index}."}], "chat_template_kwargs": kwargs}
            prepared = await tito.prepare(None, chat)
            tito.complete(prepared, reply, tuple(b"Done.<|im_end|>"), f"response-{index}", finish_reason="stop")
        messages = [{"role": "user", "content": "Task 0."}, reply, {"role": "user", "content": "Next."}]
        with patch.object(tito_module, "_visible", wraps=tito_module._visible) as visible:
            prepared = await tito.prepare(None, {"messages": messages, "chat_template_kwargs": kwargs})
        return prepared.reason, visible.call_count

    with patch("cosmos_framework.posttrain.roles.rollout.serving.tito.render", _qwen_render):
        assert asyncio.run(keyed(1)) == asyncio.run(keyed(40)) == ("append", 3)


@pytest.mark.parametrize(
    "fields",
    [
        {"reasoning": "First.", "reasoning_content": "Second."},
        {"reasoning": None, "reasoning_content": "Second."},
        {"reasoning": "First.", "reasoning_content": ""},
        {"reasoning": []},
        {"reasoning_content": 1},
        {"reasoning": False},
    ],
)
def test_invalid_reasoning_is_rejected_at_input_boundary(fields: dict) -> None:
    payload = {
        "model": "qwen",
        "messages": [{"role": "user", "content": "Question."}, {"role": "assistant", "content": "Answer.", **fields}],
    }
    original = copy.deepcopy(payload)
    with pytest.raises(ValueError, match=r"messages\[1\]\.reasoning"):
        normalize_request("chat", payload)
    assert payload == original
