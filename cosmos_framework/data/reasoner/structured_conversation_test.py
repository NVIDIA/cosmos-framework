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


"""Supervision remains aligned when a role uses multiple BPE tokens."""

from typing import Any

import numpy as np
import pytest

from cosmos_framework.data.reasoner.structured_conversation import (
    REASONING_PREFILL_KEY,
    assistant_body_spans,
    restrict_assistant_loss,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


class _SplitRoleTokenizer:
    def __init__(self, merged_header: bool = False) -> None:
        self.merged_header = merged_header

    def convert_tokens_to_ids(self, token: str) -> int:
        return {"<|im_start|>": 1, "<|im_end|>": 2}.get(token, 999)

    def encode(self, text: str, **kwargs: Any) -> list[int]:
        return {
            "assistant": [10, 11],
            "assistant\n": [19] if self.merged_header else [10, 11, 12],
            "<think>\n": [16, 12],
        }[text]

    def decode(self, tokens: list[int], **kwargs: Any) -> str:
        pieces = {
            10: "assist",
            11: "ant",
            12: "\n",
            13: "\n ",
            16: "<think>",
            17: "reason",
            18: "answer",
            19: "assistant\n",
        }
        return "".join(pieces[token] for token in tokens)


@pytest.mark.parametrize(
    ("header", "body_offset", "merged_header"),
    [([10, 11, 12], 4, False), ([10, 11, 13], 3, False), ([19], 2, True)],
)
def test_context_turn_with_encoded_role(header: list[int], body_offset: int, merged_header: bool) -> None:
    tokenizer = _SplitRoleTokenizer(merged_header)
    user = [1, 30, 31, 2]
    context = [1, *header, 17, 18, 2]
    tool = [1, 32, 33, 2]
    answer = [1, *tokenizer.encode("assistant\n"), 18, 2]
    tokens = user + context + tool + answer
    mask = np.ones(len(tokens), dtype=bool)
    mask[-1] = False
    expected = mask.copy()
    expected[len(user) + body_offset : len(user) + len(context)] = False
    messages = [
        {"role": "user"},
        {"role": "assistant", "loss": False},
        {"role": "tool"},
        {"role": "assistant"},
    ]

    result = restrict_assistant_loss(tokens, mask, messages, tokenizer)

    np.testing.assert_array_equal(result, expected)
    assert np.all(~result | mask)


def test_inserted_reasoning_prefix_with_split_role() -> None:
    tokens = [1, 10, 11, 12, 16, 12, 17, 18, 2]
    mask = [False, False, False, False, True, True, True, True, True]
    result = restrict_assistant_loss(
        tokens, mask, [{"role": "assistant", REASONING_PREFILL_KEY: True}], _SplitRoleTokenizer()
    )
    assert result.tolist() == [False, False, False, False, False, False, True, True, True]


def test_malformed_encoded_assistant_header_still_rejected() -> None:
    with pytest.raises(ValueError, match="Unexpected assistant role header"):
        assistant_body_spans([1, 10, 11, 18, 2], _SplitRoleTokenizer())
