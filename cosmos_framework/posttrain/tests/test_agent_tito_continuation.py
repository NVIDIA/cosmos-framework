# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Dummy-conversation continuation: the same model input as the previous full/base algorithm, from renders of
only the new messages; refusals leave no state; engine contradictions are server errors.

The template here is a token-level stand-in for the Qwen3.6 rules the dummy depends on: a tools header, turns
closed by ``<|im_end|>\\n``, consecutive tool results in one user turn, thinking kept by ``preserve_thinking`` or
after the last user query (the last message when there is none), image placeholders, and ``add_vision_id``
numbering.
The text scripts also run on the real Qwen3.6 and Qwen3 tokenizers and templates through vLLM's chat pipeline
(``POSTTRAIN_AGENT_TEST_MODEL``/``POSTTRAIN_QWEN3_TEST_MODEL``); real processors are compared by the replay.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Awaitable, Callable
from dataclasses import replace
from typing import cast
from unittest.mock import Mock, patch

import pytest

from cosmos_framework.posttrain.roles.rollout.serving.families import (
    DEFAULT_FAMILY,
    FAMILIES,
    ModelFamily,
    Qwen3,
    Qwen36,
    Qwen3VLThinking,
)
from cosmos_framework.posttrain.roles.rollout.serving.media import MediaOccurrence, RenderedPrompt, RenderTransport
from cosmos_framework.posttrain.roles.rollout.serving.tito import ContinuationError, ContinuationFamily, Tito
from cosmos_framework.posttrain.roles.rollout.serving.types import JsonValue
from cosmos_framework.posttrain.roles.rollout.serving.vision import VisionValidator
from cosmos_framework.posttrain.tests.helpers.agent_proxy import agent_model as agent_model
from cosmos_framework.posttrain.tests.helpers.agent_proxy import family_template, render_text
from cosmos_framework.posttrain.tests.helpers.agent_proxy import qwen3_model as qwen3_model
from cosmos_framework.posttrain.tests.helpers.byte_family import QwenBytes
from cosmos_framework.posttrain.tests.helpers.tito_reference import reference_continuation

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

RENDER = "cosmos_framework.posttrain.roles.rollout.serving.tito.render"

IM_START, IM_END, VISION_START, PAD, VISION_END = 100_000, 100_001, 100_002, 100_003, 100_004
END = (IM_END, ord("\n"))
TOOLS = [{"type": "function", "function": {"name": "read_image", "parameters": {"type": "object"}}}]


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class Template:
    """Renders chats as the stand-in template and records every render request.

    ``rewrite`` makes it a template that renders a turn differently once another message follows it: an assistant
    turn shows its thinking only while it is the last message.
    """

    def __init__(self, rewrite: bool = False) -> None:
        self.requests: list[dict] = []
        self.rewrite = rewrite

    async def __call__(self, client: object, chat: dict) -> RenderedPrompt:
        self.requests.append(json.loads(json.dumps(chat)))
        return self.rendered(chat)

    def rendered(self, chat: dict) -> RenderedPrompt:
        ids: list[int] = []
        spans, hashes, references, media = [], [], [], []
        kwargs = chat.get("chat_template_kwargs") or {}
        messages = chat["messages"]
        users = [index for index, message in enumerate(messages) if message["role"] == "user"]
        last_query = users[-1] if users else len(messages) - 1
        images = 0

        def text(value: str) -> None:
            ids.extend(value.encode())

        def content(message: dict, index: int) -> None:
            nonlocal images
            value = message.get("content")
            if isinstance(value, str) or value is None:
                text(value or "")
                return
            for part_index, part in enumerate(value):
                if part["type"] == "text":
                    text(part["text"])
                    continue
                url = part["image_url"]["url"]
                images += 1
                if kwargs.get("add_vision_id"):
                    text(f"Picture {images}: ")
                digest = _digest(url)
                length = 2 + int(digest, 16) % 3
                ids.append(VISION_START)
                spans.append({"offset": len(ids), "length": length, "is_embed": None})
                ids.extend([PAD] * length)
                ids.append(VISION_END)
                hashes.append(digest[:16])
                references.append({"path": f"/media/{digest}.mm", "sha256": digest, "size": length})
                media.append(
                    MediaOccurrence(
                        index,
                        part_index,
                        "image",
                        digest,
                        "semantic-" + digest,
                        {"processed": {"image_grid_thw": [1, 1, length]}},
                    )
                )

        if chat.get("tools"):
            ids.append(IM_START)
            text("system\n<tools>" + json.dumps(chat["tools"]) + "</tools>")
            ids.append(IM_END)
            text("\n")
        for index, message in enumerate(messages):
            role = message["role"]
            if role == "tool":
                if index == 0 or messages[index - 1]["role"] != "tool":
                    ids.append(IM_START)
                    text("user")
                text("\n<tool_response>\n")
                content(message, index)
                text("\n</tool_response>")
                if index == len(messages) - 1 or messages[index + 1]["role"] != "tool":
                    ids.append(IM_END)
                    text("\n")
                continue
            ids.append(IM_START)
            text(role + "\n")
            if role == "assistant":
                thinking = kwargs.get("preserve_thinking") is True or index > last_query
                if self.rewrite:
                    thinking = index == len(messages) - 1
                if thinking:
                    text("<think>\n" + (message.get("reasoning") or "").strip() + "\n</think>\n\n")
                text(message.get("content") or "")
                for call in message.get("tool_calls") or []:
                    text("<tool_call>" + json.dumps(call["function"], sort_keys=True) + "</tool_call>")
            else:
                content(message, index)
            ids.append(IM_END)
            text("\n")
        if chat.get("add_generation_prompt", True):
            ids.append(IM_START)
            text("assistant\n<think>\n")
        features = None
        if hashes:
            features = {
                "mm_hashes": {"image": hashes},
                "mm_placeholders": {"image": spans},
                "kwargs_refs": {"image": references},
                "mm_metadata": {"image": ["metadata-" + h for h in hashes]},
            }
        return RenderedPrompt(tuple(ids), features, {"temperature": 1.0}, tuple(media))


def _image(name: str) -> dict:
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + name * 8}}


def _reply(content: str, reasoning: str = "Look.", calls: tuple[str, ...] = ()) -> dict:
    reply = {"role": "assistant", "content": content, "reasoning": reasoning}
    if calls:
        reply["tool_calls"] = [
            {"id": call, "type": "function", "function": {"name": "read_image", "arguments": {"path": call}}}
            for call in calls
        ]
    return reply


def _generated_text(reply: dict) -> str:
    body = "<think>\n" + reply["reasoning"] + "\n</think>\n\n" + reply["content"]
    for call in reply.get("tool_calls") or []:
        body += "<tool_call>" + json.dumps(call["function"], sort_keys=True) + "</tool_call>"
    return body


def _generated(reply: dict) -> tuple[int, ...]:
    """The tokens a model generating ``reply`` emits, ending with its stop token (no newline after it)."""
    return (*_generated_text(reply).encode(), IM_END)


TASK = [{"role": "system", "content": "You inspect images."}, {"role": "user", "content": "Compare the images."}]
TOOL_IMAGE = [{"role": "tool", "tool_call_id": "a", "content": [{"type": "text", "text": "a.png"}, _image("A")]}]
# Each step: the messages appended after the previous reply, then the reply the model gives.
SCRIPTS = {
    "text": [
        ([], _reply("First.")),
        ([{"role": "user", "content": "And?"}], _reply("Second.")),
        ([], _reply("Third.")),
    ],
    "consecutive-tools": [
        ([], _reply("", calls=("a", "b"))),
        (
            [
                {"role": "tool", "tool_call_id": "a", "content": "one"},
                {"role": "tool", "tool_call_id": "b", "content": "two"},
            ],
            _reply("Both read.", calls=("c",)),
        ),
        ([{"role": "tool", "tool_call_id": "c", "content": "three"}], _reply("Done.")),
    ],
    "tool-and-user-images": [
        ([], _reply("", calls=("a",))),
        (TOOL_IMAGE, _reply("", calls=("b",))),
        (
            [{"role": "tool", "tool_call_id": "b", "content": "b.png"}, {"role": "user", "content": [_image("B")]}],
            _reply("Seen."),
        ),
        ([{"role": "user", "content": [{"type": "text", "text": "Again:"}, _image("A")]}], _reply("Same as before.")),
    ],
    "empty-reasoning-and-appended-assistant": [
        ([], _reply("Plan.", reasoning="")),
        ([{"role": "assistant", "content": "Injected note."}, {"role": "user", "content": "Go on."}], _reply("Ok.")),
        ([], _reply("Again.")),
    ],
}


Render = Callable[[object, dict], Awaitable[RenderedPrompt]]
Generated = Callable[[dict], tuple[int, ...]]


def _run_patched(
    script: list,
    kwargs: dict,
    render: Render | None = None,
    family: ModelFamily | None = None,
    generated: Generated = _generated,
) -> list[tuple]:
    """Every continuation's prepared input next to the previous algorithm's for the same parent; by default on
    the stand-in template."""
    render = render or Template()
    family = family or QwenBytes(END)

    async def run() -> list[tuple]:
        tito = Tito(family)
        messages = list(TASK)
        compared = []
        for new, reply in script:
            chat = {"messages": [*messages, *new], "chat_template_kwargs": kwargs, "tools": TOOLS}
            parent = tito.snapshots[-1] if tito.snapshots else None
            prepared = await tito.prepare(None, chat)
            if parent is not None:
                reference = await reference_continuation(lambda c: render(None, c), family, parent, chat)
                compared.append((prepared, reference))
            tito.complete(prepared, reply, generated(reply), "response-" + prepared.request_id, finish_reason="stop")
            messages = [*chat["messages"], reply]
        return compared

    with patch(RENDER, render):
        return asyncio.run(run())


# Each real model's fixture and the family that serves it. The Qwen3-VL Thinking template runs on the Qwen3
# tokenizer: the same Qwen special tokens, and these scripts hold no image.
REAL_MODELS = {
    "qwen3.6": ("agent_model", DEFAULT_FAMILY),
    "qwen3": ("qwen3_model", f"{Qwen3.__module__}:Qwen3"),
    "qwen3-vl-thinking": ("qwen3_model", f"{Qwen3VLThinking.__module__}:Qwen3VLThinking"),
}


def _real(request: pytest.FixtureRequest, name: str) -> tuple[Render, ModelFamily, Generated]:
    """The render, family and generated tokens of a real model: its tokenizer and the template engines load."""
    fixture, family_name = REAL_MODELS[name]
    model = request.getfixturevalue(fixture)
    template = family_template(family_name)
    end = model.tokenizer.convert_tokens_to_ids("<|im_end|>")

    async def render(client: object, chat: dict) -> RenderedPrompt:
        return RenderedPrompt(tuple(render_text(model, template, chat)), None, {}, ())

    def generated(reply: dict) -> tuple[int, ...]:
        return (*model.tokenizer.encode(_generated_text(reply), add_special_tokens=False), end)

    return render, FAMILIES[family_name](model.tokenizer), generated


def _identity(media: tuple[MediaOccurrence, ...]) -> list[tuple]:
    return [(m.message_index, m.part_index, m.modality, m.source_digest, m.semantic_sha256) for m in media]


@pytest.mark.parametrize("name", sorted(SCRIPTS))
@pytest.mark.parametrize(
    "kwargs",
    [
        {"enable_thinking": True, "preserve_thinking": True},
        {"enable_thinking": False, "preserve_thinking": True},
        {"enable_thinking": True, "preserve_thinking": True, "add_vision_id": True},
    ],
    ids=["thinking", "no-thinking", "vision-ids"],
)
def test_continuations_give_the_model_the_previous_algorithms_input(name: str, kwargs: dict) -> None:
    if kwargs.get("add_vision_id") and "images" in name:
        pytest.skip("with images in the history, add_vision_id numbering is the known difference (tested below)")
    compared = _run_patched(SCRIPTS[name], kwargs)
    assert compared
    for prepared, (ids, features, media) in compared:
        assert prepared.reason == "append"
        assert prepared.token_ids == ids
        assert prepared.features == features
        assert _identity(prepared.rendered.media) == _identity(media)


def test_tool_results_without_preserve_thinking_give_the_previous_input() -> None:
    compared = _run_patched(SCRIPTS["consecutive-tools"], {"enable_thinking": True})
    assert all(prepared.token_ids == ids for prepared, (ids, _, _) in compared)


TEXT_KWARGS = {
    "thinking": {"enable_thinking": True, "preserve_thinking": True},
    "no-thinking": {"enable_thinking": False, "preserve_thinking": True},
    "vision-ids": {"enable_thinking": True, "preserve_thinking": True, "add_vision_id": True},
}


@pytest.mark.parametrize("model", ["qwen3.6", "qwen3", "qwen3-vl-thinking"])
@pytest.mark.parametrize("name", ["text", "consecutive-tools", "empty-reasoning-and-appended-assistant"])
@pytest.mark.parametrize("kwargs", list(TEXT_KWARGS.values()), ids=list(TEXT_KWARGS))
def test_real_templates_give_the_previous_algorithms_input(
    request: pytest.FixtureRequest, model: str, name: str, kwargs: dict
) -> None:
    render, family, generated = _real(request, model)
    compared = _run_patched(SCRIPTS[name], kwargs, render, family, generated)
    assert compared and all(prepared.reason == "append" for prepared, _ in compared)
    assert [prepared.token_ids for prepared, _ in compared] == [ids for _, (ids, _, _) in compared]


# A system message after the first, which Qwen3.6 refuses to append (``append_roles``).
MID_SYSTEM = [
    ([], _reply("", calls=("a",))),
    (
        [{"role": "tool", "tool_call_id": "a", "content": "one"}, {"role": "system", "content": "Be brief."}],
        _reply("Read.", calls=("b",)),
    ),
    ([{"role": "system", "content": "Stop now."}, {"role": "user", "content": "Done?"}], _reply("Yes.")),
]


@pytest.mark.parametrize("model", ["qwen3", "qwen3-vl-thinking"])
@pytest.mark.parametrize(
    "kwargs", [TEXT_KWARGS["thinking"], TEXT_KWARGS["no-thinking"]], ids=["thinking", "no-thinking"]
)
def test_real_templates_continue_a_system_message_after_the_first_as_a_full_render_does(
    request: pytest.FixtureRequest, model: str, kwargs: dict
) -> None:
    """Qwen3 renders a later system message as its own turn; the Qwen3-VL Thinking template renders it as nothing.
    Behind the dummy, whose own system message is first, a continuation renders it the same way."""
    render, family, generated = _real(request, model)
    compared = _run_patched(MID_SYSTEM, kwargs, render, family, generated)
    assert len(compared) == 2 and all(prepared.reason == "append" for prepared, _ in compared)
    assert [prepared.token_ids for prepared, _ in compared] == [ids for _, (ids, _, _) in compared]
    rule = request.getfixturevalue(REAL_MODELS[model][0]).tokenizer.encode("Be brief.", add_special_tokens=False)
    rendered = compared[0][0].token_ids
    held = any(tuple(rendered[i : i + len(rule)]) == tuple(rule) for i in range(len(rendered)))
    assert held is (model == "qwen3")


@pytest.mark.parametrize("model", ["qwen3.6", "qwen3"])
def test_real_templates_give_tool_results_without_preserve_thinking_the_previous_input(
    request: pytest.FixtureRequest, model: str
) -> None:
    render, family, generated = _real(request, model)
    compared = _run_patched(SCRIPTS["consecutive-tools"], {"enable_thinking": True}, render, family, generated)
    assert [prepared.token_ids for prepared, _ in compared] == [ids for _, (ids, _, _) in compared]


@pytest.mark.parametrize("model", ["qwen3.6", "qwen3"])
def test_real_templates_keep_generated_thinking_their_full_render_drops_at_a_new_user_turn(
    request: pytest.FixtureRequest, model: str
) -> None:
    """Known difference from the previous algorithm: without preserve_thinking the template drops a generated
    turn's thinking once a user query follows it, but Miles' dummy has no user query and renders the same either
    way. The user turn appends to the generated tokens, thinking included, where a full render drops it."""
    render, family, generated = _real(request, model)
    tokenizer = request.getfixturevalue(REAL_MODELS[model][0]).tokenizer
    chat = {"messages": list(TASK), "chat_template_kwargs": {"enable_thinking": True}, "tools": TOOLS}
    reply = _reply("First.", reasoning="Counted the images.")
    follow = {**chat, "messages": [*TASK, reply, {"role": "user", "content": "And?"}]}

    async def run() -> tuple:
        tito = Tito(family)
        first = await tito.prepare(None, chat)
        tito.complete(first, reply, generated(reply), "r1", finish_reason="stop")
        return first, await tito.prepare(None, follow), await render(None, follow)

    with patch(RENDER, render):
        first, second, full = asyncio.run(run())
    assert second.reason == "append"
    assert second.token_ids[: len(first.token_ids) + len(generated(reply))] == first.token_ids + generated(reply)
    assert "Counted the images." in tokenizer.decode(second.token_ids)
    assert "Counted the images." not in tokenizer.decode(full.token_ids) and "And?" in tokenizer.decode(full.token_ids)


def test_a_continuation_renders_only_the_dummy_and_the_new_messages() -> None:
    template = Template()

    async def run() -> None:
        tito = Tito(QwenBytes(END))
        messages = list(TASK)
        for new, reply in SCRIPTS["tool-and-user-images"]:
            chat = {"messages": [*messages, *new], "chat_template_kwargs": {"preserve_thinking": True}, "tools": TOOLS}
            before = len(template.requests)
            prepared = await tito.prepare(None, chat)
            sent = template.requests[before:]
            if prepared.reason == "initial":
                assert len(sent) == 1
            else:
                dummy, rendered = sent
                assert (
                    dummy["add_generation_prompt"] is False
                    and rendered["messages"][: len(dummy["messages"])] == dummy["messages"]
                )
                assert rendered["messages"][len(dummy["messages"]) :] == new  # never the history
                assert "You inspect images." not in json.dumps(sent) and "image_url" not in json.dumps(dummy)
                assert dummy["tools"] == TOOLS
            tito.complete(prepared, reply, _generated(reply), "r", finish_reason="stop")
            messages = [*chat["messages"], reply]

    with patch(RENDER, template):
        asyncio.run(run())


def test_failed_continuation_drains_the_other_render_before_returning() -> None:
    async def run() -> None:
        tito = Tito(cast(ContinuationFamily, QwenBytes(END)))
        transport = Mock(spec=RenderTransport)
        messages: list[JsonValue] = [dict(message) for message in TASK]
        first = await tito.prepare(transport, {"messages": messages})
        reply = _reply("Done.")
        tito.complete(first, reply, _generated(reply), "r", finish_reason="stop")
        waiting, drained = asyncio.Event(), asyncio.Event()

        async def fail_one(client: object, body: dict) -> RenderedPrompt:
            if body.get("add_generation_prompt") is False:
                await waiting.wait()
                raise ValueError("render rejected")
            waiting.set()
            try:
                await asyncio.Future()
            finally:
                drained.set()
            raise AssertionError("orphaned render")

        follow: dict[str, JsonValue] = {"messages": [*messages, reply, {"role": "tool", "content": "x"}]}
        with patch(RENDER, fail_one), pytest.raises(ValueError, match="render rejected"):
            await asyncio.wait_for(tito.prepare(transport, follow), 2)
        assert drained.is_set() and not tito.busy
        assert (await tito.prepare(transport, follow)).segment_id == first.segment_id

    with patch(RENDER, Template()):
        asyncio.run(run())


def test_add_vision_id_keeps_the_session_value_and_numbers_new_images_from_one() -> None:
    """Miles' consistent kwargs: a continued turn renders with its parent's add_vision_id. The dummy holds no
    history image, so a new image is "Picture 1" where the full render numbered it after the history."""

    template = Template()

    async def run() -> tuple:
        family = QwenBytes(END)
        tito = Tito(family)
        kwargs = {"preserve_thinking": True, "add_vision_id": True}
        first_chat = {
            "messages": [*TASK[:1], {"role": "user", "content": [_image("A"), _image("B")]}],
            "chat_template_kwargs": kwargs,
        }
        first = await tito.prepare(None, first_chat)
        reply = _reply("Two images.")
        tito.complete(first, reply, _generated(reply), "r1", finish_reason="stop")
        follow = [*first_chat["messages"], reply, {"role": "user", "content": [_image("C")]}]
        # The client turns numbering off; the continuation keeps the session's value.
        second = await tito.prepare(None, {"messages": follow, "chat_template_kwargs": {"preserve_thinking": True}})
        reference = await reference_continuation(
            lambda c: template(None, c),
            family,
            tito.snapshots[-1],
            {"messages": follow, "chat_template_kwargs": kwargs},
        )
        return second, reference

    with patch(RENDER, template):
        second, (ids, _, _) = asyncio.run(run())
    assert second.reason == "append" and second.chat["chat_template_kwargs"]["add_vision_id"] is True
    new = bytes(t for t in second.token_ids[len(ids) - 40 :] if t < 256)
    assert b"Picture 1: " in new and b"Picture 3: " in bytes(t for t in ids if t < 256)
    assert second.token_ids != ids and len(second.token_ids) == len(ids)


@pytest.mark.parametrize(
    ("new", "message"),
    [
        ([{"role": "system", "content": "Late rules."}], "cannot follow a generated turn"),
        ([{"role": "user", "content": "Next."}], "renders the conversation before the new messages differently"),
    ],
    ids=["role", "template-rewrite"],
)
def test_a_refused_continuation_leaves_no_state(new: list, message: str) -> None:
    template = Template(rewrite=message.startswith("renders"))

    async def run() -> None:
        tito = Tito(QwenBytes(END))
        chat = {"messages": list(TASK), "chat_template_kwargs": {"enable_thinking": True}}
        first = await tito.prepare(None, chat)
        reply = _reply("Done.")
        tito.complete(first, reply, _generated(reply), "r1", finish_reason="stop")
        snapshots, renders = list(tito.snapshots), len(template.requests)
        with pytest.raises(ValueError, match=message):
            await tito.prepare(None, {**chat, "messages": [*TASK, reply, *new]})
        assert tito.snapshots == snapshots and not tito.busy
        assert len(template.requests) == renders + (0 if message.startswith("cannot") else 2)
        # The session goes on: a valid continuation of the same parent appends.
        template.rewrite = False
        retry = await tito.prepare(None, {**chat, "messages": [*TASK, reply, {"role": "tool", "content": "x"}]})
        assert retry.reason == "append" and retry.segment_id == first.segment_id

    with patch(RENDER, template):
        asyncio.run(run())


@pytest.mark.parametrize("fault", ["boundary", "media-in-dummy", "media-count"])
def test_an_engine_render_contradicting_the_dummy_is_a_server_error(fault: str) -> None:
    template = Template()

    async def faulty(client: object, chat: dict) -> RenderedPrompt:
        rendered = await template(client, chat)
        dummy = chat.get("add_generation_prompt") is False
        if fault == "boundary" and dummy:
            return replace(rendered, token_ids=rendered.token_ids[:-1])
        if fault == "media-in-dummy" and rendered.features and not dummy:
            features = json.loads(json.dumps(rendered.features))
            features["mm_placeholders"]["image"][0]["offset"] = 1
            return replace(rendered, features=features)
        if fault == "media-count" and not dummy:
            return replace(rendered, media=rendered.media[1:])
        return rendered

    async def run() -> None:
        tito = Tito(QwenBytes(END))
        chat = {"messages": list(TASK), "chat_template_kwargs": {"preserve_thinking": True}}
        first = await tito.prepare(None, chat)
        reply = _reply("", calls=("a",))
        tito.complete(first, reply, _generated(reply), "r1", finish_reason="stop")
        with patch(RENDER, faulty), pytest.raises(ContinuationError):
            await tito.prepare(None, {**chat, "messages": [*TASK, reply, *TOOL_IMAGE]})
        assert not tito.busy and len(tito.snapshots) == 1

    with patch(RENDER, template):
        asyncio.run(run())


@pytest.mark.parametrize("history_length", [8192, 100_000, 200_000])
def test_verified_image_prefix_checks_only_the_new_text(history_length: int) -> None:
    template = Template()
    assert Qwen36.vision_validator({}) is None
    vision = Mock(spec=VisionValidator)
    vision.validate_prompt_tokens.return_value = None
    vision.validate_generated_tokens.return_value = None

    async def run() -> None:
        tito = Tito(cast(ContinuationFamily, QwenBytes(END)), vision=vision)
        transport = Mock(spec=RenderTransport)
        messages: list[JsonValue] = [
            {"role": "user", "content": [_image("A"), {"type": "text", "text": "x" * history_length}]}
        ]
        reply = _reply("Read it.")
        initial = await tito.prepare(transport, {"messages": messages})
        assert initial.validation_scope == "FULL" and tito.validate_prompt(initial) is None
        output = _generated(reply)
        with pytest.raises(ContinuationError, match="unchecked"):
            tito.complete(initial, reply, output, "r1", finish_reason="stop")
        assert tito.validate_generated_tokens(initial, list(output)) is None
        tito.complete(initial, reply, output, "r1", finish_reason="stop")
        (parent,) = tito.snapshots
        assert parent.features is not None
        with pytest.raises(TypeError, match="read-only"):
            cast(dict, parent.features)["mm_placeholders"]["image"][0]["offset"] += 1
        with pytest.raises(TypeError, match="read-only"):
            cast(dict, parent.media[0].artifacts)["processed"]["image_grid_thw"][1] += 1

        follow = [*messages, reply, {"role": "user", "content": "More?"}]
        second = await tito.prepare(transport, {"messages": follow})
        assert second.reason == "append" and second.validation_scope == "DELTA"
        assert second.features is parent.features and second.rendered.media is parent.media
        assert second.token_ids == parent.token_ids + second.context_delta
        assert tito.validate_prompt(second) is None
        vision.validate_prompt_tokens.assert_called_with(second.context_delta)
        assert len(second.context_delta) == len(b"\n") + len(template.rendered({"messages": [follow[-1]]}).token_ids)
        # An in-flight sibling branches off the same parent and must check its entire layout.
        branch = await tito.prepare(transport, {"messages": follow})
        assert branch.reason == "branch" and branch.validation_scope == "FULL"
        assert tito.validate_prompt(branch) is None
        assert vision.validate_prompt_tokens.call_args.args[0] is branch.token_ids
        tito.abort(branch)
        tito.abort(second)
        added = await tito.prepare(
            transport, {"messages": [*messages, reply, {"role": "user", "content": [_image("B")]}]}
        )
        assert added.reason == "append" and added.validation_scope == "FULL"
        assert tito.validate_prompt(added) is None
        assert len(vision.validate_prompt_tokens.call_args.kwargs["grids"]["image"]) == 2
        tito.abort(added)
        changed = await tito.prepare(transport, {"messages": cast(list[JsonValue], list(TASK))})
        assert changed.reason == "history_changed" and changed.validation_scope == "FULL"
        tito.abort(changed)

    with patch(RENDER, template):
        asyncio.run(run())
