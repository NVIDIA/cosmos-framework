# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""The proxy parses reasoning and content chunk by chunk, and a tool call once: from the chunk that opens it to the
generation's end, chunks are held and handed to the parser in one call when the generation finishes. A request with
tool_choice "none", or a family that declares no tool-call opening, parses every chunk as it arrives.

vLLM's parser is replaced by one that records its calls; that a held call parses as the streamed one does is checked
against the real parsers on recorded generations (see the proxy load replay of the stage 3 gate)."""

from __future__ import annotations

import importlib.util
import sys
import types

import pytest

from cosmos_framework.posttrain.roles.rollout.serving.families import Qwen3, Qwen36
from cosmos_framework.posttrain.roles.rollout.serving.parsing import OutputParser

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


class _Request:
    def __init__(self, chat: dict) -> None:
        self.tool_choice = chat.get("tool_choice", "auto")
        self.model, self.tools, self.chat_template_kwargs, self.structured_outputs = "m", [], None, None

    def model_dump(self, **_: object) -> dict:
        return {}


class _Delta:
    def __init__(self, text: str) -> None:
        self.text = text

    def model_dump(self, **_: object) -> dict:
        return {"content": self.text}


class _Parser:
    def __init__(self, tokenizer: object, tools: object, chat_template_kwargs: object = None) -> None:
        self.calls: list[tuple[str, list[int], bool]] = []

    def adjust_request(self, request: _Request) -> _Request:
        return request

    def parse_delta(self, *, delta_text, delta_token_ids, request, prompt_token_ids, finished):
        self.calls.append((delta_text, list(delta_token_ids), finished))
        return _Delta(delta_text)


@pytest.fixture(autouse=True)
def recording_parser(monkeypatch: pytest.MonkeyPatch) -> None:
    protocol = "vllm.entrypoints.openai.chat_completion.protocol"
    parts = protocol.split(".")
    # Without vLLM installed, its packages above the replaced modules stand empty for the import to pass through.
    if importlib.util.find_spec(parts[0]) is None:
        for depth in range(1, len(parts)):
            monkeypatch.setitem(sys.modules, ".".join(parts[:depth]), types.ModuleType(".".join(parts[:depth])))
    monkeypatch.setitem(
        sys.modules,
        protocol,
        types.SimpleNamespace(ChatCompletionRequest=types.SimpleNamespace(model_validate=_Request)),
    )
    manager = types.SimpleNamespace(ParserManager=types.SimpleNamespace(get_parser=lambda **_: _Parser))
    monkeypatch.setitem(sys.modules, "vllm.parser", manager)


def _parser(family: type, tool_choice: str = "auto") -> OutputParser:
    return OutputParser(types.SimpleNamespace(chat={"tool_choice": tool_choice}), None, object.__new__(family))


CHUNKS = [
    ("<think>", [1]),
    ("plan", [2]),
    ("</think>", [3]),
    ("Reading.", [4]),
    ("<tool_call>", [5]),
    ("\n<function=Read>", [6]),
    ("\n<parameter=path>a</parameter>", [7]),
    ("\n</function>\n</tool_call>", [8]),
]


def _feed(parser: OutputParser, chunks: list[tuple[str, list[int]]], *, finish: bool = True) -> list[dict]:
    return [
        parser.feed(text, ids, [0], finished=finish and i == len(chunks) - 1) for i, (text, ids) in enumerate(chunks)
    ]


def test_a_tool_call_is_held_from_its_opening_and_parsed_once_when_the_generation_finishes() -> None:
    parser = _parser(Qwen36)
    deltas = _feed(parser, CHUNKS)
    held = "".join(text for text, _ in CHUNKS[4:])
    assert parser.parser.calls == [
        ("<think>", [1], False),
        ("plan", [2], False),
        ("</think>", [3], False),
        ("Reading.", [4], False),
        (held, [5, 6, 7, 8], True),
    ]
    assert deltas[:4] == [{"content": text} for text, _ in CHUNKS[:4]]
    assert deltas[4:7] == [{}, {}, {}]
    assert deltas[7] == {"content": held}


def test_a_generation_that_opens_with_a_tool_call_is_held_whole() -> None:
    parser = _parser(Qwen36)
    _feed(parser, CHUNKS[4:])
    assert parser.parser.calls == [("".join(text for text, _ in CHUNKS[4:]), [5, 6, 7, 8], True)]


def test_a_generation_that_never_finishes_parses_nothing_it_held() -> None:
    parser = _parser(Qwen36)
    _feed(parser, CHUNKS[:6], finish=False)
    assert [call[0] for call in parser.parser.calls] == ["<think>", "plan", "</think>", "Reading."]


@pytest.mark.parametrize(("family", "tool_choice"), [(Qwen36, "none"), (Qwen3, "auto")])
def test_without_tool_parsing_or_a_declared_opening_every_chunk_streams(family: type, tool_choice: str) -> None:
    parser = _parser(family, tool_choice)
    deltas = _feed(parser, CHUNKS)
    assert parser.parser.calls == [(text, ids, i == len(CHUNKS) - 1) for i, (text, ids) in enumerate(CHUNKS)]
    assert deltas == [{"content": text} for text, _ in CHUNKS]
