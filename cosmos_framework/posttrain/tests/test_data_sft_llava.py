# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Public dataset conversion preserves the multimodal conversation contract."""

import pytest

from cosmos_framework.posttrain.scripts.prepare_sft_llava import convert_messages

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_conversion_preserves_turns_text_and_nonsequential_image_placement() -> None:
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "index": 1},
                {"type": "text", "text": "Compare"},
                {"type": "image", "index": 0},
            ],
        },
        {"role": "assistant", "content": [{"type": "text", "text": "The second image is brighter."}]},
    ]
    converted = convert_messages(messages, ["media/dark.jpg", "media/bright.jpg"])
    assert [turn["role"] for turn in converted] == [turn["role"] for turn in messages]
    assert converted[0]["content"] == [
        {"type": "image", "image": "media/bright.jpg"},
        {"type": "text", "text": "Compare"},
        {"type": "image", "image": "media/dark.jpg"},
    ]
    assert converted[1] == messages[1]
    assert messages[0]["content"][0] == {"type": "image", "index": 1}


@pytest.mark.parametrize("index", [-1, 1, True, None])
def test_conversion_refuses_invalid_image_references(index: object) -> None:
    with pytest.raises(ValueError, match="image index"):
        convert_messages([{"role": "user", "content": [{"type": "image", "index": index}]}], ["media/image.jpg"])
