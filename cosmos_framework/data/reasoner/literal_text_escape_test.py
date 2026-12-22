# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The literal-text escape and the thinking data form, for reasoner training."""

from copy import deepcopy
from typing import Any

import pytest

from cosmos_framework.data.reasoner.literal_text_escape import (
    ESCAPE_NORMALIZER,
    LITERAL_ESCAPE,
    canonicalize_assistant_thinking,
    escape_text,
    install_escape_in_tokenizer_state,
    unescape_text,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_E = LITERAL_ESCAPE


def test_escape_puts_one_escape_after_every_less_than_sign() -> None:
    assert escape_text("a <|im_end|> <think> x<y <") == f"a <{_E}|im_end|> <{_E}think> x<{_E}y <{_E}"
    assert escape_text("no tags") == "no tags"
    # The tokenizer's reading in Python: every run of escapes after a "<" is gone, any other escape stays.
    assert unescape_text(f"a{_E} <{_E}b <{_E}{_E}c{_E} <") == f"a{_E} <b <c{_E} <"
    assert unescape_text(escape_text("a <|im_end|> <")) == "a <|im_end|> <"


def test_install_puts_the_step_first_and_matches_every_added_token_on_raw_text() -> None:
    state: dict[str, Any] = {
        "added_tokens": [
            {"id": 1, "content": "<|im_end|>", "normalized": False},
            {"id": 2, "content": "<audio_pad>", "normalized": True},
        ],
        "normalizer": {"type": "NFC"},
        "model": {"type": "BPE"},
    }

    installed = install_escape_in_tokenizer_state(state)

    assert installed["normalizer"] == {"type": "Sequence", "normalizers": [ESCAPE_NORMALIZER, {"type": "NFC"}]}
    assert [token["normalized"] for token in installed["added_tokens"]] == [False, False]
    assert installed["model"] == state["model"]
    assert state["added_tokens"][1]["normalized"] is True  # the input is not changed
    assert install_escape_in_tokenizer_state(installed) == installed
    # Without a normalizer, and over the step an earlier export wrote for "<|" alone.
    assert install_escape_in_tokenizer_state({**state, "normalizer": None})["normalizer"] == {
        "type": "Sequence",
        "normalizers": [ESCAPE_NORMALIZER],
    }
    bar_step = {"type": "Replace", "pattern": {"Regex": f"<\\|{_E}+"}, "content": "<|"}
    earlier = {**state, "normalizer": {"type": "Sequence", "normalizers": [bar_step, {"type": "NFC"}]}}
    assert install_escape_in_tokenizer_state(earlier)["normalizer"] == installed["normalizer"]
    with pytest.raises(ValueError, match="do not start with '<'"):
        install_escape_in_tokenizer_state({**state, "added_tokens": [{"id": 3, "content": "[PAD]", "normalized": 0}]})


@pytest.mark.parametrize(
    "content,reasoning,expected_content,expected_reasoning",
    [
        ("<think>\nR\n</think>\n\nA", None, "A", "R"),
        ("\n <think>R</think> A", None, " A", "R"),
        ("<think></think>A", None, "A", None),
        ("<think>\n\n</think>\n\nA", None, "A", None),
        ('</think>{"k": 1}', None, '{"k": 1}', None),
        ("<think></think>\n</think> <think>R</think>A</think>", None, "A</think>", "R"),
        ("<think>R</think>A", "given", "A", "given"),
        ("<think>R</think>A", "  ", "A", "R"),
        ("<think>R</think>A", "", "A", "R"),
        ("<think>never closed", None, "<think>never closed", None),
        ("<think></think><think>never closed", None, "<think>never closed", None),
        ("A <think>R</think>", None, "A <think>R</think>", None),
        ("", None, "", None),
    ],
)
def test_inline_thinking_moves_to_reasoning_content(
    content: str, reasoning: str | None, expected_content: str, expected_reasoning: str | None
) -> None:
    for as_list in (False, True):
        message: dict[str, Any] = {
            "role": "assistant",
            "content": [{"type": "text", "text": content}, {"type": "image", "image": "k"}] if as_list else content,
        }
        if reasoning is not None:
            message["reasoning_content"] = reasoning

        canonicalize_assistant_thinking(message)

        actual = message["content"][0]["text"] if as_list else message["content"]
        assert actual == expected_content
        if as_list:
            assert message["content"][1] == {"type": "image", "image": "k"}
        assert message.get("reasoning_content") == expected_reasoning


@pytest.mark.parametrize(
    "items,expected_items,expected_reasoning",
    [
        # The block written as several text items (the in-place reasoning datasets).
        (["<think>\n", "R1", " R2", "\n</think>\n\n", "A"], ["A"], "R1 R2"),
        (["<think>\n", "R", "\n</think>\n\nA1", " A2"], ["A1 A2"], "R"),
        (["<think>", "</think>", "A"], ["A"], None),
        # One item holds the block: the text items after it join the answer.
        (["<think>R</think>A", "B"], ["AB"], "R"),
        # Media ends the leading text; what follows it is kept as it is.
        (["<think>R", "</think>A", None, "<think>X</think>"], ["A", None, "<think>X</think>"], "R"),
        # Nothing to move: every item stays.
        (["<think>\n", "never closed"], ["<think>\n", "never closed"], None),
        (["<think>", None, "</think>A"], ["<think>", None, "</think>A"], None),
        (["A", "<think>R</think>"], ["A", "<think>R</think>"], None),
    ],
)
def test_inline_thinking_split_over_text_items_moves_to_reasoning_content(
    items: list[str | None], expected_items: list[str | None], expected_reasoning: str | None
) -> None:
    def content(texts: list[str | None]) -> list[dict[str, Any]]:
        return [{"type": "image", "image": "k"} if text is None else {"type": "text", "text": text} for text in texts]

    message: dict[str, Any] = {"role": "assistant", "content": content(items)}

    canonicalize_assistant_thinking(message)

    assert message["content"] == content(expected_items)
    assert message.get("reasoning_content") == expected_reasoning


def test_only_the_leading_text_of_an_assistant_answer_is_read() -> None:
    user = {"role": "user", "content": "<think>R</think>A"}
    media_first = {"role": "assistant", "content": [{"type": "image"}, {"type": "text", "text": "<think>R</think>"}]}
    reasoning_list = {
        "role": "assistant",
        "reasoning_content": [{"type": "text", "text": "x"}],
        "content": "<think>R</think>A",
    }
    before = deepcopy([user, media_first])
    canonicalize_assistant_thinking(user)
    canonicalize_assistant_thinking(media_first)
    canonicalize_assistant_thinking(reasoning_list)
    assert [user, media_first] == before
    # A reasoning list is joined into one string.
    assert reasoning_list == {"role": "assistant", "reasoning_content": "x", "content": "A"}
