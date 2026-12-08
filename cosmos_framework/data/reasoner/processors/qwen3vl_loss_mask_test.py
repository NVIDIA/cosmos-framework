# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

import cosmos_framework.data.reasoner.processors.factory as processors
from cosmos_framework.data.reasoner.processors.qwen3vl_processor import Qwen3VLProcessor

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_BOS_ID: int = 10
_EOS_ID: int = 11
_ASSISTANT_ID: int = 12
_THINK_START_ID: int = 20
_THINK_END_ID: int = 21
_NEWLINE_ID: int = 22
_DOUBLE_NEWLINE_ID: int = 23
_SPACE_ID: int = 24
_TAB_ID: int = 25
_LITERAL_NEWLINE_ID: int = 26
_HEADER_SEPARATOR_ID: int = 30
_ANSWER_ID: int = 40
_REASONING_ID: int = 41
_USER_ID: int = 50
_QUESTION_ID: int = 51
_NEMO_CHAT_V3_MODEL: str = "Qwen/Qwen3-VL-8B-Instruct-Nemo-Chat-v3"


def _make_loss_mask_processor_stub(
    assistant_role_ids: list[int] | None = None,
) -> Qwen3VLProcessor:
    processor = Qwen3VLProcessor.__new__(Qwen3VLProcessor)
    processor.processor = Mock()
    tokenizer = Mock()
    role_ids = assistant_role_ids or [_ASSISTANT_ID]
    token_ids = {
        "<|im_start|>": _BOS_ID,
        "<|im_end|>": _EOS_ID,
        "assistant": role_ids[0] if len(role_ids) == 1 else -1,
        "<think>": _THINK_START_ID,
        "</think>": _THINK_END_ID,
    }
    tokenizer.convert_tokens_to_ids.side_effect = token_ids.__getitem__

    def encode(text: str, add_special_tokens: bool = False) -> list[int]:
        assert not add_special_tokens
        return {
            "assistant": role_ids,
            "assistant\n": [*role_ids, _HEADER_SEPARATOR_ID],
            "<|im_start|>assistant\n": [_BOS_ID, *role_ids, _HEADER_SEPARATOR_ID],
        }[text]

    tokenizer.encode.side_effect = encode
    vocabulary = {
        _NEWLINE_ID: "\n",
        _DOUBLE_NEWLINE_ID: "\n\n",
        _SPACE_ID: " ",
        _TAB_ID: "\t",
        _LITERAL_NEWLINE_ID: "\\n",
        _REASONING_ID: "reasoning",
        _ANSWER_ID: "answer",
    }

    def decode(token_ids: list[int], skip_special_tokens: bool = False) -> str:
        assert not skip_special_tokens
        return "".join(vocabulary[token_id] for token_id in token_ids)

    tokenizer.decode.side_effect = decode

    processor.processor.tokenizer = tokenizer
    return processor


@pytest.mark.L0
def test_build_processor_preserves_compatibility_class_for_nemo_chat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected_processor = object()
    processor_class = Mock(return_value=expected_processor)
    monkeypatch.setattr(processors, "Qwen3VLNemoChatProcessor", processor_class)

    assert (
        processors.build_processor(_NEMO_CHAT_V3_MODEL, credentials="credentials", bucket="bucket")
        is expected_processor
    )
    processor_class.assert_called_once_with(
        _NEMO_CHAT_V3_MODEL, credentials="credentials", bucket="bucket", cache_dir=None
    )


@pytest.mark.L0
def test_build_processor_preserves_compatibility_class_for_local_nemo_chat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_path = tmp_path / _NEMO_CHAT_V3_MODEL
    model_path.mkdir(parents=True)
    expected_processor = object()
    processor_class = Mock(return_value=expected_processor)
    monkeypatch.setattr(processors, "Qwen3VLNemoChatProcessor", processor_class)

    processor = processors.build_processor(str(model_path), cache_dir="cache")

    assert processor is expected_processor
    processor_class.assert_called_once_with(str(model_path), cache_dir="cache")


@pytest.mark.L0
@pytest.mark.parametrize(
    ("assistant_content", "expected_content_mask"),
    [
        ([_THINK_START_ID, _THINK_END_ID, _ANSWER_ID], [False, False, True]),
        (
            [_THINK_START_ID, _NEWLINE_ID, _THINK_END_ID, _ANSWER_ID],
            [False, False, False, True],
        ),
        (
            [_THINK_START_ID, _DOUBLE_NEWLINE_ID, _THINK_END_ID, _DOUBLE_NEWLINE_ID, _ANSWER_ID],
            [False, False, False, True, True],
        ),
        (
            [_THINK_START_ID, _NEWLINE_ID, _SPACE_ID, _TAB_ID, _NEWLINE_ID, _THINK_END_ID, _SPACE_ID, _ANSWER_ID],
            [False, True, True, True, True, True, True, True],
        ),
        (
            [
                _THINK_START_ID,
                _NEWLINE_ID,
                _DOUBLE_NEWLINE_ID,
                _NEWLINE_ID,
                _THINK_END_ID,
                _DOUBLE_NEWLINE_ID,
                _ANSWER_ID,
            ],
            [False, False, False, False, False, True, True],
        ),
        ([_THINK_START_ID, _REASONING_ID, _THINK_END_ID, _ANSWER_ID], [False, True, True, True]),
        (
            [_THINK_START_ID, _NEWLINE_ID, _REASONING_ID, _THINK_END_ID, _ANSWER_ID],
            [False, True, True, True, True],
        ),
        (
            [_THINK_START_ID, _DOUBLE_NEWLINE_ID, _REASONING_ID, _THINK_END_ID, _DOUBLE_NEWLINE_ID, _ANSWER_ID],
            [False, True, True, True, True, True],
        ),
        ([_THINK_START_ID, _NEWLINE_ID, _ANSWER_ID], [False, True, True]),
        ([_ANSWER_ID], [True]),
        (
            [_THINK_START_ID, _LITERAL_NEWLINE_ID, _THINK_END_ID, _NEWLINE_ID, _ANSWER_ID],
            [False, True, True, True, True],
        ),
    ],
)
def test_qwen_loss_mask_depends_on_leading_think_tags(
    assistant_content: list[int],
    expected_content_mask: list[bool],
) -> None:
    processor = _make_loss_mask_processor_stub()
    tokens = [_BOS_ID, _ASSISTANT_ID, _HEADER_SEPARATOR_ID, *assistant_content, _EOS_ID]

    mask = processor.add_assistant_tokens_mask(tokens)

    assert mask == [False, False, False, *expected_content_mask, True]


@pytest.mark.L0
@pytest.mark.parametrize(
    "content,expected",
    [
        ([_THINK_START_ID, _REASONING_ID, _THINK_END_ID], [False, True, True]),
        ([_THINK_START_ID, _DOUBLE_NEWLINE_ID, _THINK_END_ID, _NEWLINE_ID], [False, False, False, True]),
    ],
)
def test_qwen35_factory_uses_shared_thinking_mask(
    monkeypatch: pytest.MonkeyPatch, content: list[int], expected: list[bool]
) -> None:
    processor = _make_loss_mask_processor_stub()
    processor_class = Mock(return_value=processor)
    monkeypatch.setattr(processors, "Qwen3VLProcessor", processor_class)
    actual = processors.build_processor("Qwen/Qwen3.5-27B", credentials="unused", bucket="unused")
    assert actual is processor
    processor_class.assert_called_once_with("Qwen/Qwen3.5-27B", credentials="unused", bucket="unused", cache_dir=None)
    tokens = [_BOS_ID, _ASSISTANT_ID, _HEADER_SEPARATOR_ID, *content, _EOS_ID]
    assert processor.add_assistant_tokens_mask(tokens) == [False, False, False, *expected, True]


@pytest.mark.L0
def test_qwen_loss_mask_supports_batched_multi_turn_tokens() -> None:
    processor = _make_loss_mask_processor_stub()
    tokens = torch.tensor(
        [
            [
                _BOS_ID,
                _USER_ID,
                _HEADER_SEPARATOR_ID,
                _QUESTION_ID,
                _EOS_ID,
                _BOS_ID,
                _ASSISTANT_ID,
                _HEADER_SEPARATOR_ID,
                _THINK_START_ID,
                _NEWLINE_ID,
                _THINK_END_ID,
                _ANSWER_ID,
                _EOS_ID,
            ],
            [
                _BOS_ID,
                _USER_ID,
                _HEADER_SEPARATOR_ID,
                _QUESTION_ID,
                _EOS_ID,
                _BOS_ID,
                _ASSISTANT_ID,
                _HEADER_SEPARATOR_ID,
                _THINK_START_ID,
                _NEWLINE_ID,
                _REASONING_ID,
                _THINK_END_ID,
                _EOS_ID,
            ],
        ]
    )  # [B,N_token]
    expected = torch.tensor(
        [
            [False, False, False, False, False, False, False, False, False, False, False, True, True],
            [False, False, False, False, False, False, False, False, False, True, True, True, True],
        ]
    )  # [B,N_token]

    mask = processor.add_assistant_tokens_mask(tokens)  # [B,N_token]

    assert isinstance(mask, torch.Tensor)
    assert torch.equal(mask, expected)


@pytest.mark.L0
def test_qwen_loss_mask_supports_multi_token_assistant_role() -> None:
    assistant_role_ids = [_ASSISTANT_ID, _ASSISTANT_ID + 1]
    processor = _make_loss_mask_processor_stub(assistant_role_ids)
    tokens = [
        _BOS_ID,
        *assistant_role_ids,
        _HEADER_SEPARATOR_ID,
        _THINK_START_ID,
        _THINK_END_ID,
        _ANSWER_ID,
        _EOS_ID,
    ]

    mask = processor.add_assistant_tokens_mask(tokens)

    assert mask == [False, False, False, False, False, False, True, True]


@pytest.mark.L0
def test_nemo_compatibility_class_inherits_main_mask() -> None:
    processor_class = processors.Qwen3VLNemoChatProcessor
    assert f"{processor_class.__module__}.{processor_class.__qualname__}" == (
        "cosmos_framework.data.reasoner.processors.qwen3vl_nemo_chat_processor.Qwen3VLNemoChatProcessor"
    )
    assert processor_class.add_assistant_tokens_mask is Qwen3VLProcessor.add_assistant_tokens_mask
