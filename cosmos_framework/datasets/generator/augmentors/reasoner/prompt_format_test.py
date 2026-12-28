# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import copy
from pathlib import Path
from typing import Any

import pytest
from jinja2.sandbox import ImmutableSandboxedEnvironment

from cosmos_framework.data.reasoner.literal_text_escape import (
    LITERAL_ESCAPE,
    canonicalize_assistant_thinking,
)
from cosmos_framework.data.reasoner.structured_conversation import REASONING_PREFILL_KEY
from cosmos_framework.datasets.generator.augmentors.reasoner.format_hot_fixes import FormatHotFixes
from cosmos_framework.datasets.generator.augmentors.reasoner.prompt_format import PromptFormat
from cosmos_framework.datasets.generator.augmentors.reasoner.tokenize_data import escape_conversation

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

TEMPLATE_PATH = str(
    Path(__file__).resolve().parents[4]
    / "data/reasoner/processors/qwen3vl_presets/chat_templates/qwen3_vl_no_empty_thinking.jinja"
)


def test_strip_thinking_removes_reasoning_and_inline_trace() -> None:
    formatter = PromptFormat(strip_thinking_prob=1.0)

    result = formatter(
        {
            "texts": [
                {"role": "user", "content": "Question"},
                {
                    "role": "assistant",
                    "reasoning_content": "Hidden reasoning",
                    "content": "<think>Inline reasoning</think>\nFinal answer",
                },
            ]
        }
    )

    assert result is not None
    assert result["is_thinking_stripped"] is True
    assert result["conversation"][0]["content"] == [{"type": "text", "text": "Question"}]
    assert result["conversation"][1]["content"] == [{"type": "text", "text": "Final answer"}]
    assert "reasoning_content" not in result["conversation"][1]


def test_zero_probability_preserves_thinking_without_prompt_injection() -> None:
    formatter = PromptFormat(strip_thinking_prob=0.0, chat_template_path=TEMPLATE_PATH)

    result = formatter(
        {
            "texts": [
                {"role": "user", "content": "Question"},
                {"role": "assistant", "reasoning_content": "Reasoning", "content": "Final answer"},
            ]
        }
    )

    assert result is not None
    assert result["is_thinking_stripped"] is False
    assert result["conversation"][0]["content"] == [{"type": "text", "text": "Question"}]
    assert result["conversation"][1]["content"] == [{"type": "text", "text": "Final answer"}]
    assert result["conversation"][1]["reasoning_content"] == "Reasoning"


def test_strip_thinking_drops_sample_without_assistant_supervision() -> None:
    formatter = PromptFormat(strip_thinking_prob=1.0)

    result = formatter(
        {
            "texts": [
                {"role": "user", "content": "Question"},
                {"role": "assistant", "reasoning_content": "Only reasoning", "content": ""},
            ]
        }
    )

    assert result is None


@pytest.mark.parametrize("probability", [-0.1, 1.1])
def test_strip_thinking_rejects_invalid_probability(probability: float) -> None:
    with pytest.raises(ValueError, match=r"must be in \[0, 1\]"):
        PromptFormat(strip_thinking_prob=probability)


@pytest.mark.parametrize("mask_prefix", [False, True])
def test_reasoning_prefix_supervision_is_explicit(mask_prefix: bool) -> None:
    source = {
        "texts": [
            {"role": "user", "content": "Question"},
            {"role": "assistant", "reasoning_content": "Reasoning", "content": "Answer", "loss": False},
        ]
    }
    original = copy.deepcopy(source)
    source_messages = source["texts"]
    result = PromptFormat(mask_inserted_reasoning_prefix=mask_prefix, chat_template_path=TEMPLATE_PATH)(source)
    assert result is not None
    message = result["conversation"][1]
    assert message.get(REASONING_PREFILL_KEY, False) is mask_prefix
    assert message["loss"] is False
    assert message["content"] == [{"type": "text", "text": "Answer"}]
    assert message["reasoning_content"] == "Reasoning"
    assert source_messages == original["texts"]


def test_reasoning_prefix_default_retains_processor_mask() -> None:
    result = PromptFormat(chat_template_path=TEMPLATE_PATH)(
        {
            "texts": [
                {"role": "user", "content": "Question"},
                {"role": "assistant", "reasoning_content": "Reasoning", "content": "Answer"},
            ]
        }
    )
    assert result is not None
    assert REASONING_PREFILL_KEY not in result["conversation"][1]


@pytest.mark.parametrize("content", ["", [], [{"type": "text", "text": ""}], "Checking.", "<think>\n</think>\n\n"])
@pytest.mark.parametrize("reasoning", [None, "Reasoning"])
def test_tool_call_newlines_match_for_string_and_list_content(
    content: str | list[dict[str, str]], reasoning: str | None
) -> None:
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "Question"},
        {
            "role": "assistant",
            "content": content,
            "tool_calls": [{"type": "function", "function": {"name": "lookup", "arguments": {}}}],
        },
    ]
    if reasoning is not None:
        messages[-1]["reasoning_content"] = reasoning
    formatted = PromptFormat(chat_template_path=TEMPLATE_PATH)({"texts": copy.deepcopy(messages)})
    assert formatted is not None
    template_path = (
        Path(__file__).resolve().parents[4]
        / "data/reasoner/processors/qwen3vl_presets/chat_templates/qwen3_vl_no_empty_thinking.jinja"
    )
    template = ImmutableSandboxedEnvironment().from_string(template_path.read_text())
    inference = template.render(messages=messages, add_generation_prompt=False)
    training = template.render(messages=formatted["conversation"], add_generation_prompt=False)
    assert training == inference
    prefix = "<think>\nReasoning\n</think>\n\n" if reasoning else ""
    body = "Checking.\n" if content == "Checking." else ""
    assert inference.endswith(
        f"<|im_start|>assistant\n{prefix}{body}"
        '<tool_call>\n{"name": "lookup", "arguments": {}}\n</tool_call><|im_end|>\n'
    )


@pytest.mark.parametrize("reasoning", ["Reasoning", [{"type": "text", "text": "Reasoning"}], "", " ", None])
def test_chat_template_renders_reasoning_without_empty_thinking(reasoning: str | list[dict[str, str]] | None) -> None:
    assistant: dict[str, Any] = {"role": "assistant", "content": "Answer"}
    if reasoning is not None:
        assistant["reasoning_content"] = reasoning
    result = PromptFormat(chat_template_path=TEMPLATE_PATH)(
        {"texts": [{"role": "user", "content": "Question"}, assistant]}
    )
    assert result is not None
    template_path = (
        Path(__file__).resolve().parents[4]
        / "data/reasoner/processors/qwen3vl_presets/chat_templates/qwen3_vl_no_empty_thinking.jinja"
    )
    template = ImmutableSandboxedEnvironment().from_string(template_path.read_text())
    rendered = template.render(messages=result["conversation"], add_generation_prompt=False)
    if reasoning and reasoning != " ":
        assert "<think>\nReasoning\n</think>\n\nAnswer" in rendered
        assert rendered.count("<think>") == 1
    else:
        assert "<think>" not in rendered and "</think>" not in rendered
    assert "Answer" in rendered


def test_chat_template_keeps_reasoning_in_its_own_turn() -> None:
    result = PromptFormat(chat_template_path=TEMPLATE_PATH)(
        {
            "texts": [
                {"role": "system", "content": "System"},
                {"role": "user", "content": "Question 1"},
                {"role": "assistant", "reasoning_content": "Reasoning 1", "content": "Answer 1"},
                {"role": "user", "content": "Question 2"},
                {"role": "assistant", "content": "<think></think>Answer 2"},
            ]
        }
    )
    assert result is not None
    template_path = (
        Path(__file__).resolve().parents[4]
        / "data/reasoner/processors/qwen3vl_presets/chat_templates/qwen3_vl_no_empty_thinking.jinja"
    )
    template = ImmutableSandboxedEnvironment().from_string(template_path.read_text())
    rendered = template.render(messages=result["conversation"], add_generation_prompt=True)
    assert rendered == (
        "<|im_start|>system\nSystem<|im_end|>\n"
        "<|im_start|>user\nQuestion 1<|im_end|>\n"
        "<|im_start|>assistant\n<think>\nReasoning 1\n</think>\n\nAnswer 1<|im_end|>\n"
        "<|im_start|>user\nQuestion 2<|im_end|>\n"
        "<|im_start|>assistant\nAnswer 2<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


@pytest.mark.parametrize(
    ("content", "expected", "trained"),
    [
        pytest.param("<think></think>ANSWER", "ANSWER", None, id="sheet-row-15"),
        pytest.param("<think></think>\n\nANSWER", "ANSWER", None, id="sheet-row-16"),
        pytest.param("<think>\n</think>", "", None, id="sheet-row-57"),
        pytest.param("<think>\n</think>\n\nANSWER", "ANSWER", None, id="sheet-row-96"),
        pytest.param("<think></think>", "", None, id="sheet-row-127"),
        pytest.param("<think>\n\n</think>\n\nANSWER", "ANSWER", None, id="sheet-row-193"),
        pytest.param("<think>  </think>ANSWER", "ANSWER", None, id="sheet-row-291"),
        pytest.param("</think>\nANSWER", "ANSWER", None, id="sheet-current-row-25"),
        pytest.param("</think> \n\\n  \nANSWER", "ANSWER", " \n\\n  \nANSWER", id="leading-close-mixed-whitespace"),
        pytest.param(
            "<think>\nREASONING<think>\n</think>\n\nANSWER",
            "<think>\nREASONING<think>\n</think>\n\nANSWER",
            None,
            id="sheet-row-1958",
        ),
        pytest.param(
            "<think>\nREASONING</think>\n\nANSWER <think> </think> ANSWER\n</think>\n\nANSWER\n\n</think>\n\nANSWER",
            "<think>\nREASONING</think>\n\nANSWER <think> </think> ANSWER\n</think>\n\nANSWER\n\n</think>\n\nANSWER",
            "<think>\nREASONING\n</think>\n\nANSWER <think> </think> ANSWER\n</think>\n\nANSWER\n\n</think>\n\nANSWER",
            id="sheet-row-2628",
        ),
        pytest.param(
            "<think>\n\\n</think>\n\nANSWER\n</think>\n\nANSWER",
            "ANSWER\n</think>\n\nANSWER",
            "<think>\n\\n\n</think>\n\nANSWER\n</think>\n\nANSWER",
            id="sheet-row-2827",
        ),
        pytest.param(
            "<think>\n\\n\\n</think>\n\nANSWER\n</think>\n\nANSWER",
            "ANSWER\n</think>\n\nANSWER",
            "<think>\n\\n\\n\n</think>\n\nANSWER\n</think>\n\nANSWER",
            id="sheet-row-2829",
        ),
        pytest.param(
            "<think>\n\\n\\n</think>\n\n\\n\\nANSWER</think>ANSWER\n</think>\n\nANSWER",
            "ANSWER</think>ANSWER\n</think>\n\nANSWER",
            "<think>\n\\n\\n\n</think>\n\n\\n\\nANSWER</think>ANSWER\n</think>\n\nANSWER",
            id="sheet-current-row-53",
        ),
        pytest.param(
            "<think></think>\n\n\\n  \n\\n  \nANSWER",
            "ANSWER",
            "\\n  \n\\n  \nANSWER",
            id="sheet-original-row-2449",
        ),
    ],
)
def test_chat_template_strips_baked_empty_traces_from_sheet(content: str, expected: str, trained: str | None) -> None:
    """Use observed patterns from the experiment sheet's Trace pattens tab."""
    template_path = (
        Path(__file__).resolve().parents[4]
        / "data/reasoner/processors/qwen3vl_presets/chat_templates/qwen3_vl_no_empty_thinking.jinja"
    )
    template = ImmutableSandboxedEnvironment().from_string(template_path.read_text())
    rendered = template.render(
        messages=[
            {"role": "user", "content": "Question"},
            {"role": "assistant", "content": content},
        ],
        add_generation_prompt=False,
    )
    assert rendered == (f"<|im_start|>user\nQuestion<|im_end|>\n<|im_start|>assistant\n{expected}<|im_end|>\n")
    # Training and the export move or drop the leading thinking prefix before the template sees the answer
    # (canonicalize_assistant_thinking), so the template's own clean-up then finds nothing to remove. ``trained`` is
    # that rendering where it differs from ``expected``, kept that way on purpose: an inline block is printed in the
    # canonical spacing, a block holding only a literal backslash-n is reasoning, and whitespace or backslash-n after
    # a dropped empty block or lone closing tag stays in the answer.
    assistant: dict[str, Any] = {"role": "assistant", "content": content}
    canonicalize_assistant_thinking(assistant)
    escape_conversation([assistant])
    rendered = template.render(
        messages=[{"role": "user", "content": "Question"}, assistant], add_generation_prompt=False
    )
    assert rendered.replace(LITERAL_ESCAPE, "") == (
        "<|im_start|>user\nQuestion<|im_end|>\n"
        f"<|im_start|>assistant\n{expected if trained is None else trained}<|im_end|>\n"
    )


@pytest.mark.parametrize(
    "reasoning",
    [
        "\nReasoning\n",
        "\n\nReasoning\n\n",
        "\n Reasoning\t\n",
        [{"type": "text", "text": "\nReason"}, {"type": "text", "text": "ing\n"}],
    ],
)
def test_chat_template_strips_only_reasoning_edge_newlines(reasoning: str | list[dict[str, str]]) -> None:
    template_path = (
        Path(__file__).resolve().parents[4]
        / "data/reasoner/processors/qwen3vl_presets/chat_templates/qwen3_vl_no_empty_thinking.jinja"
    )
    template = ImmutableSandboxedEnvironment().from_string(template_path.read_text())
    rendered = template.render(
        messages=[
            {
                "role": "assistant",
                "content": "Answer",
                "reasoning_content": reasoning,
            }
        ],
        add_generation_prompt=False,
    )
    expected = " Reasoning\t" if reasoning == "\n Reasoning\t\n" else "Reasoning"
    assert rendered == f"<|im_start|>assistant\n<think>\n{expected}\n</think>\n\nAnswer<|im_end|>\n"


@pytest.mark.parametrize(
    "content",
    [
        "Example: `<think></think>` then reply.",
        "A<think>\n</think>\n\nB",
        "```text\n<think></think>\n```",
        "<think>Reasoning</think>\n\nAnswer with `<think></think>`.",
    ],
)
def test_chat_template_preserves_thinking_examples_inside_answers(content: str) -> None:
    template_path = (
        Path(__file__).resolve().parents[4]
        / "data/reasoner/processors/qwen3vl_presets/chat_templates/qwen3_vl_no_empty_thinking.jinja"
    )
    template = ImmutableSandboxedEnvironment().from_string(template_path.read_text())
    rendered = template.render(messages=[{"role": "assistant", "content": content}], add_generation_prompt=False)
    assert rendered == "<|im_start|>assistant\n" + content + "<|im_end|>\n"


@pytest.mark.parametrize("leading", ["", "\n \t"])
def test_chat_template_removes_repeated_empty_prefixes_only(leading: str) -> None:
    template_path = (
        Path(__file__).resolve().parents[4]
        / "data/reasoner/processors/qwen3vl_presets/chat_templates/qwen3_vl_no_empty_thinking.jinja"
    )
    template = ImmutableSandboxedEnvironment().from_string(template_path.read_text())
    rendered = template.render(
        messages=[
            {
                "role": "assistant",
                "content": leading + "<think>\n</think>\n</think> \n<think></think>\nExample: `<think></think>`.",
            }
        ],
        add_generation_prompt=False,
    )
    assert rendered == "<|im_start|>assistant\nExample: `<think></think>`.<|im_end|>\n"


@pytest.mark.parametrize("reasoning", ["R", [{"type": "text", "text": "R"}]])
@pytest.mark.parametrize("template_path", [None, TEMPLATE_PATH])
def test_reasoning_stays_structured_with_and_without_a_template_override(
    reasoning: str | list[dict[str, str]], template_path: str | None
) -> None:
    """Without an override reasoning_content is no longer merged into content here: the model's own template prints it,
    or the processor puts it back in front of the answer for a template that does not name it."""
    result = PromptFormat(chat_template_path=template_path)(
        {
            "texts": [
                {"role": "user", "content": "Q"},
                {"role": "assistant", "reasoning_content": reasoning, "content": "A"},
            ]
        }
    )
    assert result is not None
    message = result["conversation"][1]
    # Without an override it stays the list of text items that the augmentors after PromptFormat saw before.
    assert message["reasoning_content"] == ("R" if template_path else [{"type": "text", "text": "R"}])
    assert message["content"] == [{"type": "text", "text": "A"}]


@pytest.mark.parametrize("content", ["A", "", None, [{"type": "text", "text": "A"}]])
def test_replayed_history_normalizes_reasoning_and_content_edge_newlines(
    content: str | list[dict[str, str]] | None,
) -> None:
    template = ImmutableSandboxedEnvironment().from_string(Path(TEMPLATE_PATH).read_text())
    calls = [{"function": {"name": "lookup", "arguments": {}}}]
    stored = {"role": "assistant", "reasoning_content": "R", "content": content, "tool_calls": calls}
    replayed = {**stored, "reasoning_content": "\n\nR\n\n", "content": "\n\nA\n" if content else None}
    assert template.render(messages=[stored]) == template.render(messages=[replayed])


def test_separate_reasoning_still_receives_identity_hotfix() -> None:
    result = PromptFormat(chat_template_path=TEMPLATE_PATH)(
        {
            "__url__": "nemotron_cascade_2_sft/instruction_following",
            "texts": [{"role": "assistant", "reasoning_content": "I am an NVIDIA model", "content": "A"}],
        }
    )
    assert result is not None
    assert FormatHotFixes()(result) is None
