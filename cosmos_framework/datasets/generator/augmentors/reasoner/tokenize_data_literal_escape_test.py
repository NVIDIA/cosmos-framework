# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""``TokenizeData`` with a real tokenizer: data text never produces an added token.

The tests need a processor snapshot (e.g. Qwen3-VL Thinking or Instruct) and are skipped without one:

    REASONER_TOKENIZER_PATH=<snapshot directory> pytest <this file>

The reference ids are not written by hand. The rendered prompt is cut at the added tokens the template and the audio
expansion wrote, and every stretch of text between them, escapes removed, is tokenized by a copy of the tokenizer that
has no added tokens at all, i.e. as ordinary text. What the code did before the escape existed is the snapshot's
tokenizer as loaded, applied to the prompt the template renders from the same messages unescaped.
"""

import copy
import functools
import json
import os
import pickle
import re
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image
from tokenizers import Tokenizer
from transformers import AutoTokenizer

from cosmos_framework.data.reasoner.chat_template import validate_chat_template_model
from cosmos_framework.data.reasoner.literal_text_escape import (
    LITERAL_ESCAPE,
    canonicalize_assistant_thinking,
    escape_text,
)
from cosmos_framework.data.reasoner.processors.base import (
    convert_string_content_to_list_content,
    prepend_reasoning_content_unless_named,
)
from cosmos_framework.data.reasoner.processors.factory import LLMTokenizerProcessor, build_processor
from cosmos_framework.data.reasoner.processors.tokenization_qwen2 import Qwen2Tokenizer
from cosmos_framework.data.reasoner.structured_conversation import restore_agentic_messages
from cosmos_framework.datasets.generator.augmentors.reasoner import tokenize_data
from cosmos_framework.datasets.generator.augmentors.reasoner.prompt_format import PromptFormat
from cosmos_framework.datasets.generator.augmentors.reasoner.tokenize_data import (
    TokenizeData,
    install_literal_text_escape,
)

_TOKENIZER_PATH = os.environ.get("REASONER_TOKENIZER_PATH")
pytestmark = [
    pytest.mark.L0,
    pytest.mark.CPU,
    pytest.mark.skipif(not _TOKENIZER_PATH, reason="REASONER_TOKENIZER_PATH is not set"),
]

_E = LITERAL_ESCAPE
_TEMPLATE_DIR = Path(__file__).resolve().parents[4] / "data/reasoner/processors/qwen3vl_presets/chat_templates"
_TEMPLATES = {
    "json": str(_TEMPLATE_DIR / "qwen3_vl_with_empty_thinking.jinja"),
    "json_no_empty": str(_TEMPLATE_DIR / "qwen3_vl_no_empty_thinking.jinja"),
}
_ALL_TEMPLATES = (*_TEMPLATES, None)  # None: the snapshot's own template


@functools.lru_cache(maxsize=None)
def _tokenizer_state() -> dict[str, Any]:
    assert _TOKENIZER_PATH is not None
    return json.loads((Path(_TOKENIZER_PATH) / "tokenizer.json").read_text())


@functools.lru_cache(maxsize=None)
def _plain_tokenizer() -> Any:
    """The tokenizer without any added token: every string is ordinary text."""
    state = deepcopy(_tokenizer_state())
    state["added_tokens"] = []
    return Tokenizer.from_str(json.dumps(state, ensure_ascii=False))


@functools.lru_cache(maxsize=None)
def _loaded_tokenizer() -> Any:
    """The snapshot's tokenizer as loaded: what tokenized a rendered prompt before the escape existed."""
    return AutoTokenizer.from_pretrained(_TOKENIZER_PATH)


@functools.lru_cache(maxsize=None)
def _added_tokens() -> dict[str, int]:
    return {token["content"]: token["id"] for token in _tokenizer_state()["added_tokens"]}


def _literals() -> list[str]:
    """Added tokens to spell in data: every bare tag and a sample of the "<|...|>" ones."""
    bars = [token for token in ("<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|image_pad|>", "<|endoftext|>")]
    return [token for token in _added_tokens() if not token.startswith("<|")] + [
        token for token in bars if token in _added_tokens()
    ]


def _reference_ids(rendered: str) -> list[int]:
    """Ids of a rendered prompt: real added tokens where unescaped, ordinary text (escapes removed) in between."""
    added = _added_tokens()
    matcher = re.compile("|".join(re.escape(token) for token in sorted(added, key=len, reverse=True)))
    plain = _plain_tokenizer()
    ids: list[int] = []
    position = 0
    for match in matcher.finditer(rendered):
        ids += plain.encode(re.sub(f"<{_E}+", "<", rendered[position : match.start()]), add_special_tokens=False).ids
        ids.append(added[match.group(0)])
        position = match.end()
    ids += plain.encode(re.sub(f"<{_E}+", "<", rendered[position:]), add_special_tokens=False).ids
    return ids


def _pre_feature_ids(rendered: str) -> list[int]:
    return _loaded_tokenizer().encode(rendered, add_special_tokens=False)


@functools.lru_cache(maxsize=None)
def _tokenize_data(template: str | None, audio_layout: str | None = None) -> TokenizeData:
    assert _TOKENIZER_PATH is not None
    if template is not None:
        try:
            validate_chat_template_model(_TOKENIZER_PATH)
        except ValueError as error:
            pytest.skip(str(error))
    audio: dict[str, Any] = (
        {"sound_und": True, "audio_processor": _OneClipAudioProcessor(), "audio_layout": audio_layout}
        if audio_layout is not None
        else {}
    )
    return TokenizeData(
        processor=build_processor(tokenizer_type=_TOKENIZER_PATH),
        chat_template_path=None if template is None else _TEMPLATES[template],
        keep_raw_media=False,
        **audio,
    )


def _sample(conversation: list[dict[str, Any]], media: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "__key__": "literal-escape",
        "__url__": SimpleNamespace(root="root", path="path"),
        "conversation": deepcopy(conversation),
        "media": {} if media is None else media,
    }


def _render(tokenize: TokenizeData, conversation: list[dict[str, Any]]) -> str:
    messages, stored_tools = restore_agentic_messages(deepcopy(conversation))
    tools = next((message["tools"] for message in conversation if "tools" in message), stored_tools)
    # As Qwen3VLProcessor.apply_chat_template: a template that does not name reasoning_content gets the thinking block.
    messages = prepend_reasoning_content_unless_named(
        convert_string_content_to_list_content(messages), tokenize.processor.processor.chat_template
    )
    return tokenize.processor.processor.apply_chat_template(
        messages, tools=tools, tokenize=False, add_generation_prompt=False
    )


def _supervised(tokenize: TokenizeData, output: dict[str, Any]) -> str:
    return tokenize.processor.tokenizer.decode(output["input_ids"][output["token_mask"]])


def _counts(ids: Any) -> dict[str, int]:
    values = ids.tolist() if isinstance(ids, torch.Tensor) else list(ids)
    return {token: values.count(token_id) for token, token_id in _added_tokens().items()}


_NEUTRAL = "QZXQ"
_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run",
            "description": "Runs a shell command.",
            "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]},
        },
    }
]
_FIELDS = (
    "system",
    "user",
    "reasoning_content",
    "content",
    "tool_name",
    "argument_key",
    "argument_value",
    "argument_string",
    "tool_menu",
    "tool_result",
)
# The XML v1 templates refuse "<" in a function or parameter name and a JSON-encoded arguments string.
_XML_REFUSED_FIELDS = frozenset({"tool_name", "argument_key", "argument_string"})


def _conversation(field: str, literal: str) -> list[dict[str, Any]]:
    """An agentic conversation with ``literal`` in one field, in the middle of text and at both ends of a string."""

    def put(name: str, text: str) -> str:
        return text.replace("{}", literal if name == field else "plain")

    tools = deepcopy(_TOOLS)
    tools[0]["function"]["description"] = put("tool_menu", "Runs a command; {} is printed as is.")
    arguments: Any = {put("argument_key", "c{}d"): put("argument_value", "{}echo {} done{}")}
    if field == "argument_string":
        arguments = json.dumps({"cmd": f"echo {literal}"})
    return [
        {"role": "system", "content": put("system", "Be brief. {}"), "tools": tools},
        {"role": "user", "content": [{"type": "text", "text": put("user", "{}What does {} mean?\n{}")}]},
        {
            "role": "assistant",
            "reasoning_content": put("reasoning_content", "The user asks about {}.\n{} is a tag{}"),
            "content": [{"type": "text", "text": put("content", "It is a tag: {}. Let me check{}")}],
            "tool_calls": [
                {"type": "function", "function": {"name": put("tool_name", "run{}"), "arguments": arguments}}
            ],
        },
        {"role": "tool", "content": put("tool_result", "{}\nstdout: {} ok{}")},
        {"role": "assistant", "reasoning_content": "Done.", "content": "It printed the tag."},
    ]


def test_every_added_token_spelled_in_data_is_plain_text_and_bar_tokens_split_as_before() -> None:
    """Tokenizer level, every added token in many contexts: escaped == plain text. For the special ``<|...|>``
    tokens that is also what the earlier escape gave (``split_special_tokens=True``), so rows that spell them keep
    the ids offline packs were measured with."""
    tokenizer = AutoTokenizer.from_pretrained(_TOKENIZER_PATH)
    assert install_literal_text_escape(tokenizer)
    loaded = _loaded_tokenizer()
    special = {str(token) for token in loaded.added_tokens_decoder.values() if token.special}
    plain = _plain_tokenizer()
    contexts = ["{}", "a{}b", " {} ", "\n{}\n", "({})", '"{}"', "：{}。", "<{}>", "{}{}", "x {}y", "é{}́", "<<{}"]
    for token, token_id in _added_tokens().items():
        for context in contexts:
            text = context.replace("{}", token)
            actual = tokenizer.encode(escape_text(text), add_special_tokens=False)
            assert actual == plain.encode(text, add_special_tokens=False).ids, text
            assert token_id not in actual
            if token in special:
                assert actual == loaded.encode(text, add_special_tokens=False, split_special_tokens=True), text
        # The token as the template and the audio expansion write it is still the token.
        assert tokenizer.encode(f"a{token}b{token}", add_special_tokens=False).count(token_id) == 2


@pytest.mark.parametrize("template", _ALL_TEMPLATES)
@pytest.mark.parametrize("field", _FIELDS)
def test_literal_in_every_field_is_plain_text(template: str | None, field: str) -> None:
    """Each added token spelled in each field: ids equal the reference, added tokens come from the template only,
    and the loss mask covers what it covers when a neutral word stands in the literal's place."""
    tokenize = _tokenize_data(template)
    neutral = tokenize(_sample(_conversation(field, _NEUTRAL)))
    if template is not None and template.startswith("xml") and field in _XML_REFUSED_FIELDS:
        for literal in _literals():
            assert tokenize(_sample(_conversation(field, literal))) is None
        return
    assert neutral is not None
    for literal in _literals():
        output = tokenize(_sample(_conversation(field, literal)))
        assert output is not None, literal
        input_ids = output["input_ids"]  # [S]
        assert input_ids.tolist() == _reference_ids(_render(tokenize, output["conversation"])), literal
        assert _counts(input_ids) == _counts(neutral["input_ids"]), literal
        assert _E not in tokenize.processor.tokenizer.decode(input_ids)
        assert _supervised(tokenize, output) == _supervised(tokenize, neutral).replace(_NEUTRAL, literal), literal
        assert torch.equal(output["labels"][output["token_mask"]], input_ids[output["token_mask"]])


@pytest.mark.parametrize("template", _ALL_TEMPLATES)
def test_rows_that_spell_no_added_token_are_tokenized_as_before(template: str | None) -> None:
    """Thinking, tool calls, tool results, and "<" in text that spells no added token: the prompt is the one the
    template renders from the messages unescaped, and its ids are those of the loaded tokenizer."""
    tokenize = _tokenize_data(template)
    arguments: Any = {"cmd": "ls -la | grep '<a href>' && echo 1<2", "n": 3}
    conversations: list[list[dict[str, Any]]] = [
        _conversation("none", ""),
        _conversation("user", "<div>"),
        _conversation("reasoning_content", "a << b <= c <"),
        [
            {"role": "user", "content": "Why is x < y?\n"},
            {"role": "assistant", "reasoning_content": "Because.", "content": "It is <b>smaller</b>."},
            {"role": "user", "content": "And now?"},
            {"role": "assistant", "content": "Same."},
        ],
        [
            {"role": "user", "content": [{"type": "text", "text": "List files."}], "tools": deepcopy(_TOOLS)},
            {
                "role": "assistant",
                "reasoning_content": "I will list.",
                "content": "",
                "tool_calls": [{"function": {"name": "run", "arguments": arguments}}],
            },
            {"role": "user", "tool_call_id": "call_0", "content": "a.txt <dir>"},
            {"role": "assistant", "content": "a.txt", "loss": False},
            {"role": "user", "content": "Thanks."},
            {"role": "assistant", "reasoning_content": "Polite.", "content": "Welcome."},
        ],
    ]
    for conversation in conversations:
        output = tokenize(_sample(conversation))
        assert output is not None
        assert re.sub(f"<{_E}+", "<", _render(tokenize, output["conversation"])) == _render(tokenize, conversation)
        assert output["input_ids"].tolist() == _pre_feature_ids(_render(tokenize, conversation))


@pytest.mark.parametrize("template", _ALL_TEMPLATES)
@pytest.mark.parametrize(
    "answer",
    [
        "<think>\nR <think> x\n</think>\n\nA </think>",
        '</think>{\n  "analysis": "h5"}',
        "<think>\n\n</think>\n\n<think>second block</think>answer",
        "\n <think>R</think> A",
        "<think> never closed, the answer follows",
        "A <think>R</think>",
    ],
)
def test_inline_thinking_is_rendered_from_reasoning_content(template: str | None, answer: str) -> None:
    """Whatever the template: the prompt is the one it renders from the canonical form (thinking moved to
    ``reasoning_content``), and only the template writes thinking tokens."""
    tokenize = _tokenize_data(template)
    conversation = [{"role": "user", "content": "Go on."}, {"role": "assistant", "content": answer}]
    canonical = deepcopy(conversation)
    canonicalize_assistant_thinking(canonical[1])
    neutral = deepcopy(canonical)
    neutral[1]["content"] = neutral[1]["content"].replace("<", "(")
    if "reasoning_content" in neutral[1]:
        neutral[1]["reasoning_content"] = neutral[1]["reasoning_content"].replace("<", "(")

    output = tokenize(_sample(conversation))
    reference = tokenize(_sample(neutral))

    assert output is not None and reference is not None
    assert re.sub(f"<{_E}+", "<", _render(tokenize, output["conversation"])) == _render(tokenize, canonical)
    assert output["input_ids"].tolist() == _reference_ids(_render(tokenize, output["conversation"]))
    assert _counts(output["input_ids"]) == _counts(reference["input_ids"])


@pytest.mark.parametrize("template", ["json", None])
def test_reasoning_kept_structured_without_a_template_override_renders_as_merged_before(template: str | None) -> None:
    """``PromptFormat`` no longer merges reasoning into content when no template is given; the with-empty-thinking
    templates and the bundled Qwen3-VL Thinking templates render the structured form byte for byte as the
    merged one (checked against the rendering of the merged messages)."""
    tokenize = _tokenize_data(template)
    texts = [
        {"role": "user", "content": "Q1"},
        {"role": "assistant", "reasoning_content": "R1 <x>", "content": "A1"},
        {"role": "user", "content": "Q2"},
        {"role": "assistant", "reasoning_content": "\nR2\n", "content": "\n\nA2"},
    ]
    for mask in (False, True):
        sample = _sample([])
        del sample["conversation"]
        sample["texts"] = deepcopy(texts)
        prepared = PromptFormat(input_keys=["texts"], mask_inserted_reasoning_prefix=mask)(sample)
        assert prepared is not None
        assert prepared["conversation"][1]["reasoning_content"] == [{"type": "text", "text": "R1 <x>"}]
        merged = deepcopy(texts)
        for message in merged:
            if "reasoning_content" in message:
                message["content"] = f"<think>\n{message.pop('reasoning_content')}\n</think>\n\n{message['content']}"
        # What TokenizeData renders: the reasoning list joined (canonicalize_assistant_thinking).
        canonical = deepcopy(prepared["conversation"])
        for message in canonical:
            canonicalize_assistant_thinking(message)
        structured_render = _render(tokenize, canonical)
        chat_template = tokenize.processor.processor.chat_template
        if (
            template is None
            and "reasoning_content" in chat_template
            and "content.startswith('<think>')" not in chat_template
        ):
            pytest.skip("the bundled template prints reasoning_content in its own format")
        assert structured_render == _render(tokenize, merged)
        output = tokenize(prepared)
        assert output is not None
        assert output["input_ids"].tolist() == _pre_feature_ids(structured_render)


class _OneClipAudioProcessor:
    """Three audio tokens per clip, no model."""

    sampling_rate = 16_000

    def __call__(self, audios: Any, *, sampling_rate: int) -> dict[str, torch.Tensor]:
        num_clips = len(list(audios))
        return {
            "audio_features": torch.zeros(num_clips, 5, 128),  # [N,T,F]
            "audio_feature_lengths": torch.full((num_clips,), 5, dtype=torch.long),  # [N]
            "audio_token_lengths": torch.full((num_clips,), 3, dtype=torch.long),  # [N]
        }

    def get_token_timestamps(self, audio_feature_length: int) -> list[float]:
        return [0.0, 0.08, 0.16]


def _audio_counts(ids: Any) -> tuple[int, int, int]:
    counts = _counts(ids)
    return (counts["<audio_start>"], counts["<audio_pad>"], counts["<audio_end>"])


def _requires_audio_tokens() -> None:
    if not {"<audio_start>", "<audio_pad>", "<audio_end>"} <= set(_added_tokens()):
        pytest.skip("the snapshot's tokenizer has no audio tokens")


@pytest.mark.parametrize("layout", ["separate_with_timestamps", "separate_no_timestamps"])
def test_audio_expansion_stays_real_and_spelled_audio_tokens_are_text(layout: str) -> None:
    _requires_audio_tokens()
    tokenize = _tokenize_data("json", layout)
    media = {"audio_0": np.zeros(320, dtype=np.float32)}
    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "audio", "audio": "audio_0"},
                {"type": "text", "text": "What are <audio_start>, <audio_pad> and <audio_end>?"},
            ],
        },
        {"role": "assistant", "content": "Audio markers; <audio_pad> stands for one audio token."},
    ]
    quiet = deepcopy(conversation)
    quiet[0]["content"][1]["text"] = "What is this sound?"
    quiet[1]["content"] = "A bell."

    output = tokenize(_sample(conversation, dict(media)))
    reference = tokenize(_sample(quiet, dict(media)))

    assert output is not None and reference is not None
    assert _audio_counts(output["input_ids"]) == _audio_counts(reference["input_ids"]) == (1, 3, 1)
    assert _supervised(tokenize, output) == "\n\nAudio markers; <audio_pad> stands for one audio token.<|im_end|>"
    decoded = tokenize.processor.tokenizer.decode(output["input_ids"])
    assert "What are <audio_start>, <audio_pad> and <audio_end>?" in decoded and _E not in decoded
    # The audio item's text (timestamps included) is the same with and without spelled tokens elsewhere.
    ids, reference_ids = output["input_ids"].tolist(), reference["input_ids"].tolist()
    start, end = _added_tokens()["<audio_start>"], _added_tokens()["<audio_end>"]
    assert (
        ids[ids.index(start) : ids.index(end) + 1]
        == reference_ids[reference_ids.index(start) : reference_ids.index(end) + 1]
    )


def test_interleaved_audio_and_video_with_spelled_tokens() -> None:
    """interleaved_av splices the audio tokens by id after each video chunk; spelled ones in text stay text."""
    _requires_audio_tokens()
    tokenize = _tokenize_data("json", "interleaved_av")
    frames = [Image.new("RGB", (64, 64), color=(index * 40, 0, 0)) for index in range(4)]
    media = {"clip": {"videos": frames, "fps": 4.0}, "sound": np.zeros(320, dtype=np.float32)}
    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "video", "video": "clip"},
                {"type": "audio", "audio": "sound"},
                {"type": "text", "text": "Is <audio_pad> one token? </think> <|video_pad|>"},
            ],
        },
        {"role": "assistant", "content": "No, <audio_pad> is text here."},
    ]
    quiet = json.loads(json.dumps(conversation).replace("<", "("))

    output = tokenize(_sample(conversation, dict(media)))
    neutral = tokenize(_sample(quiet, dict(media)))

    assert output is not None and neutral is not None
    assert _counts(output["input_ids"]) == _counts(neutral["input_ids"])
    assert _audio_counts(output["input_ids"])[1] == 3
    decoded = tokenize.processor.tokenizer.decode(output["input_ids"])
    assert "Is <audio_pad> one token? </think> <|video_pad|>" in decoded and _E not in decoded
    assert _supervised(tokenize, output) == _supervised(tokenize, neutral).replace("(", "<")


def test_the_rule_survives_pickling_and_copying() -> None:
    """DataLoader workers receive TokenizeData pickled (spawn/forkserver) or copied (fork)."""
    tokenize = _tokenize_data("json")
    for clone in (pickle.loads(pickle.dumps(tokenize)), copy.deepcopy(tokenize)):
        assert (
            clone.processor.tokenizer.backend_tokenizer.to_str()
            == tokenize.processor.tokenizer.backend_tokenizer.to_str()
        )
        assert clone._escape_literal_text
        for literal in _literals():
            row = _conversation("content", literal)
            expected, actual = tokenize(_sample(row)), clone(_sample(row))
            assert expected is not None and actual is not None
            assert (
                actual["input_ids"].tolist()
                == expected["input_ids"].tolist()
                == _reference_ids(_render(clone, actual["conversation"]))
            )


@pytest.mark.parametrize("reason", ["is not a fast tokenizer", "has added tokens that do not start with '<'"])
def test_a_tokenizer_the_rule_cannot_cover_is_left_as_it_is(monkeypatch: pytest.MonkeyPatch, reason: str) -> None:
    """The framework's slow ``Qwen2Tokenizer`` (``LLMTokenizerProcessor``): no escape, one warning, nothing raised.

    The same for a fast tokenizer with an added token that data text could still spell (Nemotron's ``[INST]``).
    """
    warnings: list[str] = []
    monkeypatch.setattr(tokenize_data.log, "warning", lambda message, *args, **kwargs: warnings.append(message))
    monkeypatch.setattr(tokenize_data, "_LOGGED_ESCAPE_WARNINGS", set())
    if reason == "is not a fast tokenizer":
        tokenizer = Qwen2Tokenizer.from_pretrained(_TOKENIZER_PATH)
    else:
        tokenizer = AutoTokenizer.from_pretrained(_TOKENIZER_PATH)
        tokenizer.add_tokens(["[INST]"])
    before = tokenizer.encode("a <tool_call> b", add_special_tokens=False)

    first = TokenizeData(processor=LLMTokenizerProcessor(tokenizer))  # type: ignore[arg-type]
    second = TokenizeData(processor=LLMTokenizerProcessor(tokenizer))  # type: ignore[arg-type]

    assert not first._escape_literal_text and not second._escape_literal_text
    assert tokenizer.encode("a <tool_call> b", add_special_tokens=False) == before
    assert len(warnings) == 1 and f"{type(tokenizer).__name__} {reason}" in warnings[0]


