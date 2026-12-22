# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Keep data text distinct from added tokens during reasoner training.

``TokenizeData`` moves inline assistant thinking to ``reasoning_content`` and escapes
each ``<`` in the data before rendering the chat template. This prevents the raw
text from matching added tokens, all of which must begin with ``<``. Tokenizers
with other added tokens, such as Nemotron's ``[INST]``, retain their original behavior.

The tokenizer normalizer deletes runs of ``LITERAL_ESCAPE`` after ``<`` before
splitting text into tokens. Training removes those runs from the source text
first so that the chat template checks the same text the model reads.
"""

import re
from collections.abc import Iterable
from typing import Any

LITERAL_ESCAPE: str = ""
# Deletes the escapes after a "<"; the escape is the first normalizer step, ahead of the tokenizer's own.
ESCAPE_NORMALIZER: dict[str, Any] = {
    "type": "Replace",
    "pattern": {"Regex": f"<{LITERAL_ESCAPE}+"},
    "content": "<",
}
# The step exports made before this rule wrote: it deleted the escape after "<|" only.
_BAR_ESCAPE_NORMALIZER: dict[str, Any] = {
    "type": "Replace",
    "pattern": {"Regex": f"<\\|{LITERAL_ESCAPE}+"},
    "content": "<|",
}
_STORED_ESCAPES = re.compile(ESCAPE_NORMALIZER["pattern"]["Regex"])
_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"


def escape_text(text: str) -> str:
    """``text`` with ``LITERAL_ESCAPE`` after every ``<``: no added token can match in it."""
    return text.replace("<", "<" + LITERAL_ESCAPE)


def unescape_text(text: str) -> str:
    """``text`` as the tokenizer reads it: without the escapes after a ``<`` (``ESCAPE_NORMALIZER``, in Python)."""
    return _STORED_ESCAPES.sub(ESCAPE_NORMALIZER["content"], text)


def unescapable_added_tokens(tokens: Iterable[str]) -> list[str]:
    """The added ``tokens`` that do not start with ``<``: escaped data text could still spell them."""
    return sorted(token for token in tokens if not token.startswith("<"))


def install_escape_in_tokenizer_state(state: dict[str, Any]) -> dict[str, Any]:
    """Return the serialized fast tokenizer ``state`` (``tokenizer.json``) with the escape rule installed.

    ``ESCAPE_NORMALIZER`` becomes the first normalizer step, and every added token is matched on the raw text
    (``normalized=False``): a token matched on normalized text would be found again once the escape is gone. For the
    tokens these tokenizers have that is the same matching, since the normalizer leaves their spelling alone (NFC, or
    no normalizer). Installing again changes nothing; the step an earlier export wrote for ``<|`` alone is replaced.

    Raises:
        ValueError: An added token does not start with ``<``, so escaped data could still spell it.
    """
    unescapable = unescapable_added_tokens(token["content"] for token in state["added_tokens"])
    if unescapable:
        raise ValueError(f"added tokens {unescapable} do not start with '<'; data text could still spell them")
    state = {**state, "added_tokens": [{**token, "normalized": False} for token in state["added_tokens"]]}
    normalizer = state.get("normalizer")
    steps = [] if normalizer is None else [normalizer]
    if normalizer is not None and normalizer.get("type") == "Sequence":
        steps = list(normalizer["normalizers"])
    steps = [step for step in steps if step not in (ESCAPE_NORMALIZER, _BAR_ESCAPE_NORMALIZER)]
    state["normalizer"] = {"type": "Sequence", "normalizers": [ESCAPE_NORMALIZER, *steps]}
    return state


def canonicalize_assistant_thinking(message: dict[str, Any]) -> None:
    """Move thinking written inline at the start of an assistant answer into ``reasoning_content``, in place.

    A ``reasoning_content`` list of text items is joined into one string first. The prefix is read from the answer's
    leading text: a string content, or the text items a content list starts with, joined (data writes the block as one
    item or as several, e.g. ``"<think>\n"``, the reasoning, ``"\n</think>\n\n"`` and the answer; the chat templates
    join an answer's text items as well). After any whitespace, empty ``<think></think>`` blocks (whitespace inside)
    and lone ``</think>`` tags are dropped, one after another; a ``<think>...</think>`` block with text ends the
    prefix and becomes the reasoning (newlines around it stripped) when the message has no reasoning, and is dropped
    when it has some. Newlines in front of what remains are dropped, and in a content list what remains replaces the
    leading text items as one text item (with the first item's other keys). An answer that does not start with such a
    tag is left as it is, item by item, and so is an opening tag without a closing one in the leading text. Text after
    a media item is not read.
    """
    if message.get("role") != "assistant":
        return
    if isinstance(message.get("reasoning_content"), list):
        message["reasoning_content"] = "".join(
            item["text"]
            for item in message["reasoning_content"]
            if isinstance(item, dict) and isinstance(item.get("text"), str)
        )
    content = message.get("content")
    lead = 0  # the text items the content list starts with
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        for item in content:
            if not (isinstance(item, dict) and item.get("type") == "text" and isinstance(item.get("text"), str)):
                break
            lead += 1
        if lead == 0:
            return
        text = "".join(item["text"] for item in content[:lead])
    else:
        return
    rest, parsed, reasoning = text, False, None
    while True:
        head = rest.lstrip()
        if head.startswith(_THINK_CLOSE):
            rest, parsed = head[len(_THINK_CLOSE) :], True
            continue
        end = head.find(_THINK_CLOSE, len(_THINK_OPEN)) if head.startswith(_THINK_OPEN) else -1
        if end < 0:
            break
        block, rest, parsed = head[len(_THINK_OPEN) : end], head[end + len(_THINK_CLOSE) :], True
        if block.strip():
            reasoning = block.strip("\n")
            break
    if not parsed:
        return
    answer = rest.lstrip("\n")
    if isinstance(content, str):
        message["content"] = answer
    else:
        message["content"] = [{**content[0], "text": answer}, *content[lead:]]
    existing = message.get("reasoning_content")
    if reasoning is not None and not (isinstance(existing, str) and existing.strip()):
        message["reasoning_content"] = reasoning
