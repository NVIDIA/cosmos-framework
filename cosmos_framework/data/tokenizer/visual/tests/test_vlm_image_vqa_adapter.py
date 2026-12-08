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

"""Tests for VLM-to-tokenizer image-VQA row adaptation."""

from __future__ import annotations

import io
import json
import pickle as pkl
import random
import sys
from copy import deepcopy
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image

from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import (
    TOKENIZER_VQA_VISUALS_KEY,
    _decode_video_payload_to_tensor,
)
from cosmos_framework.data.tokenizer.visual.vlm_image_vqa_adapter import (
    VLMToTokenizerImageVQAAugmentor,
    adapt_vlm_image_vqa_sample,
)
from cosmos_framework.datasets.reasoner.augmentors.floating_number_format import FloatingNumberFormat
from cosmos_framework.datasets.reasoner.augmentors.format_describe_anything import (
    FormatDescribeAnything,
)
from cosmos_framework.datasets.reasoner.augmentors.format_hot_fixes import FormatHotFixes
from cosmos_framework.datasets.reasoner.augmentors.prompt_format import (
    REASONING_SUFFIX as VLM_REASONING_SUFFIX,
)
from cosmos_framework.datasets.reasoner.augmentors.prompt_format import PromptFormat

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _make_image() -> Image.Image:
    return Image.new("RGB", (16, 16), color=(10, 20, 30))


def _make_image_bytes() -> bytes:
    image_buffer = io.BytesIO()
    _make_image().save(image_buffer, format="PNG")
    return image_buffer.getvalue()


def _make_video_payload() -> dict[str, Any]:
    return {"videos": [_make_image(), Image.new("RGB", (16, 16), color=(30, 40, 50))], "fps": 1}


def _make_timestamp_video_payload() -> dict[str, Any]:
    return {"videos": [_make_image() for _ in range(5)], "fps": 2.0}


def _make_grounding_row(answer: str | None = None) -> dict[str, Any]:
    return {
        "texts": [
            {"from": "human", "value": "<image>\nCan you list out where the Clothing are situated?"},
            {
                "from": "gpt",
                "value": answer or '```json\n[{"bbox_2d": [27, 698, 1000, 982], "label": "Clothing"}]\n```',
            },
        ],
        "media": {"image_0": _make_image()},
    }


def _content_to_sharegpt_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content)

    parts: list[str] = []
    for item in content:
        if isinstance(item, str):
            parts.append(item)
            continue
        if not isinstance(item, dict):
            parts.append(str(item))
            continue
        item_type = item.get("type")
        if item_type == "text":
            text = str(item.get("text", ""))
            if parts and parts[-1] != "<image>":
                parts[-1] = parts[-1] + text
            else:
                parts.append(text)
        elif item_type in {"image", "video"}:
            parts.append("<image>")
    return "\n".join(part for part in parts if part).strip()


def _vlm_conversation_to_sharegpt(conversation: list[dict[str, Any]]) -> list[dict[str, str]]:
    role_map = {"system": "system", "user": "human", "assistant": "gpt"}
    output_turns: list[dict[str, str]] = []
    for turn in conversation:
        role = role_map.get(str(turn.get("role")))
        if role is None:
            continue
        text = _content_to_sharegpt_text(turn.get("content", ""))
        if text:
            output_turns.append({"from": role, "value": text})
    return output_turns


def _run_vlm_text_processors(
    row: dict[str, Any],
    augmentors: list[Any],
) -> list[dict[str, str]]:
    data = PromptFormat()(deepcopy(row))
    assert data is not None
    for augmentor in augmentors:
        data = augmentor(data)
        assert data is not None
    return _vlm_conversation_to_sharegpt(data["conversation"])


def _adapted_conversation(row: dict[str, Any], **kwargs: Any) -> list[dict[str, str]]:
    result = adapt_vlm_image_vqa_sample(deepcopy(row), **kwargs)
    assert result is not None
    return json.loads(result["conversations"])


def test_adapt_vlm_image_vqa_sample_converts_canonical_vlm_row() -> None:
    image = _make_image()
    row = {
        "__key__": "sample",
        "texts": [
            {
                "role": "user",
                "content": [{"type": "image", "image": "image_0"}, {"type": "text", "text": "What is shown?"}],
            },
            {"role": "assistant", "content": [{"type": "text", "text": "A square."}]},
        ],
        "media": {"image_0": image},
    }

    result = adapt_vlm_image_vqa_sample(row)

    assert result is not None
    assert result["image"] is image
    conversations = json.loads(result["conversations"])
    assert conversations == [
        {"from": "human", "value": "<image>\nWhat is shown?"},
        {"from": "gpt", "value": "A square."},
    ]
    assert result["__key__"] == "sample"


def test_adapt_vlm_image_vqa_sample_accepts_legacy_image_conversations_row() -> None:
    image = _make_image()
    conversations = [
        {"from": "human", "value": "<image>\nWhat is shown?"},
        {"from": "gpt", "value": "A square."},
    ]
    row = {
        "__key__": "legacy-sample",
        "image": image,
        "conversations": json.dumps(conversations).encode("utf-8"),
    }

    result = adapt_vlm_image_vqa_sample(row, reject_thinking=True, strip_thinking=True)

    assert result is not None
    assert result["image"] is image
    assert len(result["images"]) == 1
    assert result["images"][0] is image
    assert json.loads(result["conversations"]) == conversations
    assert result["__key__"] == "legacy-sample"


@pytest.mark.parametrize(
    ("row", "augmentors", "adapter_kwargs"),
    [
        (
            {
                "__url__": SimpleNamespace(root="vlm-db-exports/cosmos_reason2/plain-source"),
                "texts": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": "image_0"},
                            {"type": "text", "text": "What is shown?"},
                        ],
                    },
                    {"role": "assistant", "content": "A square."},
                ],
                "media": {"image_0": _make_image()},
            },
            [],
            {},
        ),
        (
            {
                "__url__": SimpleNamespace(root="vlm-db-exports/cosmos_reason2/reasoning_puzzle_20251119"),
                "texts": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": "image_0"},
                            {"type": "text", "text": "Answer."},
                        ],
                    },
                    {
                        "role": "assistant",
                        "reasoning_content": "Inspect the color.",
                        "content": "It is red.",
                    },
                ],
                "media": {"image_0": _make_image()},
            },
            [],
            {"reject_thinking": False, "strip_thinking": False},
        ),
        (
            {
                "__url__": SimpleNamespace(root="vlm-db-exports/erqa/erqa_qwen_prompts"),
                "texts": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": "image_0"},
                            {"type": "text", "text": "Which block is red?"},
                        ],
                    },
                    {"role": "assistant", "content": "<think>Inspect the image.</think>The left block."},
                ],
                "media": {"image_0": _make_image()},
            },
            [FormatHotFixes()],
            {"reject_thinking": False, "strip_thinking": False},
        ),
        (
            {
                "__url__": SimpleNamespace(root="vlm-db-exports/cosmos_reason2/3d_grounding_av-20260122"),
                "texts": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": "image_0"},
                            {"type": "text", "text": "Move to x=1.2345 and y=-0.005."},
                        ],
                    },
                    {"role": "assistant", "content": "The point is (3.14159, -2.71828)."},
                ],
                "media": {"image_0": _make_image()},
            },
            [FloatingNumberFormat(urls_needs_format=["3d_grounding_av-20260122"])],
            {},
        ),
        (
            {
                "__url__": SimpleNamespace(root="vlm-db-exports/cosmos_reason2/describe-anything-dataset"),
                "texts": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": "image_0"},
                            {"type": "text", "text": "Original prompt."},
                        ],
                    },
                    {
                        "role": "assistant",
                        "content": (
                            "```json\n"
                            '[{"subject_id": "1", "category": "cup", "caption": "A red cup on the table."}]'
                            "\n```"
                        ),
                    },
                ],
                "media": {"image_0": _make_image()},
            },
            [
                FormatDescribeAnything(
                    output_format="caption_one_object",
                    urls_needs_timestamp=["describe-anything-dataset"],
                )
            ],
            {"describe_anything_output_format": "caption_one_object"},
        ),
    ],
)
def test_adapt_vlm_image_vqa_sample_matches_vlm_text_processors(
    row: dict[str, Any],
    augmentors: list[Any],
    adapter_kwargs: dict[str, Any],
) -> None:
    random.seed(1234)
    expected_conversation = _run_vlm_text_processors(row, augmentors)

    random.seed(1234)
    assert _adapted_conversation(row, **adapter_kwargs) == expected_conversation


def test_adapt_vlm_image_vqa_sample_accepts_structured_image_with_duplicate_placeholder_prefix() -> None:
    """Android-control style rows include both an image item and a literal leading placeholder."""
    image = _make_image()
    row = {
        "texts": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": "image_0.png"},
                    {"type": "text", "text": "<image>**Task Goal:** open settings."},
                ],
            },
            {"role": "assistant", "content": [{"type": "text", "text": "Tap the settings icon."}]},
        ],
        "media": {"image_0.png": image},
    }

    result = adapt_vlm_image_vqa_sample(row)

    assert result is not None
    assert result["image"] is image
    assert json.loads(result["conversations"]) == [
        {"from": "human", "value": "<image>**Task Goal:** open settings."},
        {"from": "gpt", "value": "Tap the settings icon."},
    ]


def test_adapt_vlm_image_vqa_sample_rejects_text_only_row() -> None:
    row = {
        "texts": [
            {"role": "user", "content": [{"type": "text", "text": "What is two plus two?"}]},
            {"role": "assistant", "content": "four"},
        ],
        "media": {},
    }

    assert adapt_vlm_image_vqa_sample(row) is None


def test_adapt_vlm_image_vqa_sample_accepts_multi_image_row() -> None:
    image_0 = _make_image()
    image_1 = Image.new("RGB", (16, 16), color=(30, 20, 10))
    row = {
        "texts": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": "image_0"},
                    {"type": "image", "image": "image_1"},
                    {"type": "text", "text": "Compare them."},
                ],
            },
            {"role": "assistant", "content": "They are similar."},
        ],
        "media": {"image_0": image_0, "image_1": image_1},
    }

    result = adapt_vlm_image_vqa_sample(row)

    assert result is not None
    assert result["image"] is image_0
    assert result["images"] == [image_0, image_1]
    assert json.loads(result["conversations"]) == [
        {"from": "human", "value": "<image>\n<image>\nCompare them."},
        {"from": "gpt", "value": "They are similar."},
    ]


def test_adapt_vlm_image_vqa_sample_applies_multi_image_total_budget_by_url() -> None:
    image_0 = Image.new("RGB", (400, 200), color=(10, 20, 30))
    image_1 = Image.new("RGB", (400, 200), color=(30, 20, 10))
    row = {
        "__url__": SimpleNamespace(root="vlm-db-exports/cauldron_nlvr2/train"),
        "texts": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": "image_0"},
                    {"type": "image", "image": "image_1"},
                    {"type": "text", "text": "Compare them."},
                ],
            },
            {"role": "assistant", "content": "They are similar."},
        ],
        "media": {"image_0": image_0, "image_1": image_1},
    }

    result = adapt_vlm_image_vqa_sample(
        row,
        multi_image_total_max_pixels=20_000,
        multi_image_min_pixels_per_image=3136,
        multi_image_size_factor=16,
    )

    assert result is not None
    resized_images = result["images"]
    assert len(resized_images) == 2
    assert all(isinstance(image, Image.Image) for image in resized_images)
    assert all(image.width * image.height <= 10_000 for image in resized_images)
    assert resized_images[0].size != image_0.size


def test_adapt_vlm_image_vqa_sample_applies_opt_in_row_budget_to_generic_multi_image() -> None:
    image_0 = Image.new("RGB", (400, 200), color=(10, 20, 30))
    image_1 = Image.new("RGB", (400, 200), color=(30, 20, 10))
    row = {
        "__url__": SimpleNamespace(root="vlm-db-exports/generic_multi_image/train"),
        "texts": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": "image_0"},
                    {"type": "image", "image": "image_1"},
                    {"type": "text", "text": "Compare them."},
                ],
            },
            {"role": "assistant", "content": "They are similar."},
        ],
        "media": {"image_0": image_0, "image_1": image_1},
    }

    result = adapt_vlm_image_vqa_sample(
        row,
        multi_image_total_budget_url_patterns=(),
        multi_image_total_max_pixels=20_000,
        multi_image_min_pixels_per_image=3136,
        multi_image_size_factor=16,
        row_level_media_budget=True,
    )

    assert result is not None
    assert all(image.width * image.height <= 10_000 for image in result["images"])


def test_multi_image_exact_remainder_is_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmos_framework.data.tokenizer.visual import vlm_image_vqa_adapter

    images = [Image.new("RGB", (16, 16)) for _ in range(3)]
    observed_budgets: list[int] = []

    def fake_resize_image_to_max_pixels(
        image: Image.Image,
        *,
        max_pixels: int,
        min_pixels: int,
        size_factor: int,
    ) -> Image.Image:
        del min_pixels, size_factor
        observed_budgets.append(max_pixels)
        return image

    monkeypatch.setattr(
        vlm_image_vqa_adapter,
        "_resize_image_to_max_pixels",
        fake_resize_image_to_max_pixels,
    )

    assert (
        vlm_image_vqa_adapter._apply_multi_image_total_budget(
            images,
            total_max_pixels=2_500_000,
            min_pixels_per_image=3136,
            size_factor=16,
        )
        is not None
    )
    assert observed_budgets == [833_333, 833_333, 833_333]

    observed_budgets.clear()
    assert (
        vlm_image_vqa_adapter._apply_multi_image_total_budget(
            images,
            total_max_pixels=2_500_000,
            min_pixels_per_image=3136,
            size_factor=16,
            exact_allocation=True,
        )
        is not None
    )
    assert observed_budgets == [833_334, 833_333, 833_333]


def test_multi_image_training_budget_matches_geometry_preserving_eval_resize() -> None:
    """Train-side prebudgeting and eval-side direct resizing must select identical grids."""
    from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import _prepare_dense_media
    from cosmos_framework.data.tokenizer.visual.vlm_image_vqa_adapter import (
        _apply_multi_image_total_budget,
    )

    images = [
        Image.new("RGB", (301, 199), color=(10, 20, 30)),
        Image.new("RGB", (211, 307), color=(30, 20, 10)),
    ]
    resized_images = _apply_multi_image_total_budget(
        images,
        total_max_pixels=20_000,
        min_pixels_per_image=3136,
        size_factor=32,
    )

    assert resized_images is not None
    for source_image, train_image in zip(images, resized_images, strict=True):
        source_tensor = torch.zeros(source_image.height, source_image.width, 3)  # [H,W,3]
        eval_image = _prepare_dense_media(
            image=source_tensor,
            patch_size=(1, 16, 16),
            min_resolution=(64, 64),
            max_resolution=(4096, 4096),
            min_pixels=3136,
            max_pixels=10_000,
            size_factor=32,
            random_crop=False,
            random_resolution=False,
            preserve_spatial_geometry=True,
        )  # [1,H',W',3]
        assert (int(eval_image.shape[2]), int(eval_image.shape[1])) == train_image.size


def test_multi_image_training_budget_matches_eval_near_aligned_pixel_limit() -> None:
    """The per-image limit must be applied after token-grid alignment."""
    from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import _prepare_dense_media
    from cosmos_framework.data.tokenizer.visual.vlm_image_vqa_adapter import (
        _apply_multi_image_total_budget,
    )

    source_image = Image.new("RGB", (1752, 1712), color=(10, 20, 30))
    resized_images = _apply_multi_image_total_budget(
        [source_image, source_image],
        total_max_pixels=6_000_000,
        min_pixels_per_image=65_536,
        size_factor=32,
    )

    assert resized_images is not None
    assert all(image.size == (1728, 1696) for image in resized_images)
    assert all(image.width * image.height <= 3_000_000 for image in resized_images)

    source_tensor = torch.zeros(source_image.height, source_image.width, 3)  # [H,W,3]
    eval_image = _prepare_dense_media(
        image=source_tensor,
        patch_size=(1, 16, 16),
        min_resolution=(64, 64),
        max_resolution=(4096, 4096),
        min_pixels=65_536,
        max_pixels=3_000_000,
        size_factor=32,
        random_crop=False,
        random_resolution=False,
        preserve_spatial_geometry=True,
    )  # [1,H',W',3]
    assert (int(eval_image.shape[2]), int(eval_image.shape[1])) == resized_images[0].size


def test_adapt_vlm_image_vqa_sample_rejects_multi_image_budget_below_minimum() -> None:
    image_0 = Image.new("RGB", (400, 200), color=(10, 20, 30))
    image_1 = Image.new("RGB", (400, 200), color=(30, 20, 10))
    row = {
        "__url__": SimpleNamespace(root="vlm-db-exports/cauldron_nlvr2/train"),
        "texts": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": "image_0"},
                    {"type": "image", "image": "image_1"},
                    {"type": "text", "text": "Compare them."},
                ],
            },
            {"role": "assistant", "content": "They are similar."},
        ],
        "media": {"image_0": image_0, "image_1": image_1},
    }

    assert (
        adapt_vlm_image_vqa_sample(
            row,
            multi_image_total_max_pixels=5000,
            multi_image_min_pixels_per_image=3136,
            multi_image_size_factor=16,
        )
        is None
    )


def test_adapt_vlm_image_vqa_sample_preserves_explicit_image_reference_order() -> None:
    image_0 = _make_image()
    image_1 = Image.new("RGB", (16, 16), color=(30, 20, 10))
    row = {
        "texts": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": "image_1"},
                    {"type": "text", "text": "Describe the first view."},
                    {"type": "image", "image": "image_0"},
                    {"type": "text", "text": "Describe the second view."},
                ],
            },
            {"role": "assistant", "content": "The first referenced image is darker."},
        ],
        "media": {"image_0": image_0, "image_1": image_1},
    }

    result = adapt_vlm_image_vqa_sample(row)

    assert result is not None
    assert result["image"] is image_1
    assert result["images"] == [image_1, image_0]
    assert json.loads(result["conversations"]) == [
        {"from": "human", "value": "<image>\nDescribe the first view.\n<image>\nDescribe the second view."},
        {"from": "gpt", "value": "The first referenced image is darker."},
    ]


def test_adapt_vlm_image_vqa_sample_accepts_structural_video_row() -> None:
    video_payload = _make_video_payload()
    row = {
        "texts": [
            {
                "role": "user",
                "content": [{"type": "video", "video": "video_0"}, {"type": "text", "text": "What happens?"}],
            },
            {"role": "assistant", "content": "A person walks."},
        ],
        "media": {"video_0": video_payload},
    }

    result = adapt_vlm_image_vqa_sample(row)

    assert result is not None
    assert result["video"] == video_payload
    assert result["videos"] == [video_payload]
    assert "image" not in result
    assert json.loads(result["conversations"]) == [
        {"from": "human", "value": "<image>\nWhat happens?"},
        {"from": "gpt", "value": "A person walks."},
    ]


def test_adapt_vlm_image_vqa_sample_accepts_raw_video_placeholder() -> None:
    video_payload = _make_video_payload()
    row = {
        "texts": [
            {"from": "human", "value": "<video>\nWhat is shown?"},
            {"from": "gpt", "value": "A clip."},
        ],
        "media": {"video_0": video_payload},
    }

    result = adapt_vlm_image_vqa_sample(row)

    assert result is not None
    assert result["video"] == video_payload
    assert json.loads(result["conversations"])[0]["value"] == "<image>\nWhat is shown?"


def test_adapt_vlm_image_vqa_sample_accepts_video_bytes_with_container_header() -> None:
    video_payload = b"\x00\x00\x00\x18ftypmp42" + (b"\x00" * 64)
    row = {
        "texts": [
            {"from": "human", "value": "<video>\nWhat is shown?"},
            {"from": "gpt", "value": "A clip."},
        ],
        "media": {"video_0": video_payload},
    }

    result = adapt_vlm_image_vqa_sample(row)

    assert result is not None
    assert result["video"] == video_payload


def test_adapt_vlm_image_vqa_sample_rejects_non_video_bytes() -> None:
    row = {
        "texts": [
            {"from": "human", "value": "<video>\nWhat is shown?"},
            {"from": "gpt", "value": "A clip."},
        ],
        "media": {"video_0": b"not-a-video"},
    }

    assert adapt_vlm_image_vqa_sample(row) is None


def test_adapt_vlm_image_vqa_sample_accepts_tensor_video_wrapper() -> None:
    video_payload = {
        "videos": torch.zeros((3, 2, 16, 16), dtype=torch.uint8),  # [C,T,H,W]
        "fps": 1,
        "video_layout": "cthw",
    }
    row = {
        "texts": [
            {"from": "human", "value": "<video>\nWhat is shown?"},
            {"from": "gpt", "value": "A clip."},
        ],
        "media": {"video_0": video_payload},
    }

    result = adapt_vlm_image_vqa_sample(row)

    assert result is not None
    assert result["video"]["videos"] is video_payload["videos"]
    assert result["video"]["fps"] == video_payload["fps"]
    assert result["video"]["video_layout"] == "cthw"
    assert result["videos"][0]["videos"] is video_payload["videos"]


def test_adapt_vlm_image_vqa_sample_accepts_multiple_videos_in_reference_order() -> None:
    video_0 = _make_video_payload()
    video_1 = _make_video_payload()
    row = {
        "texts": [
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": "video_1"},
                    {"type": "text", "text": "Compare it with this clip."},
                    {"type": "video", "video": "video_0"},
                ],
            },
            {"from": "gpt", "value": "Two clips."},
        ],
        "media": {"video_0": video_0, "video_1": video_1},
    }

    result = adapt_vlm_image_vqa_sample(row)

    assert result is not None
    assert result["video"]["videos"] is video_1["videos"]
    assert result["videos"][0]["videos"] is video_1["videos"]
    assert result["videos"][1]["videos"] is video_0["videos"]
    assert json.loads(result["conversations"]) == [
        {"from": "human", "value": "<image>\nCompare it with this clip.\n<image>"},
        {"from": "gpt", "value": "Two clips."},
    ]


def test_adapt_vlm_image_vqa_sample_accepts_mixed_image_and_video() -> None:
    image_payload = _make_image()
    video_payload = _make_video_payload()
    row = {
        "texts": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": "image_0"},
                    {"type": "text", "text": "Compare this image with the clip."},
                    {"type": "video", "video": "video_0"},
                    {"type": "text", "text": "What changed?"},
                ],
            },
            {"role": "assistant", "content": "They differ."},
        ],
        "media": {"image_0": image_payload, "video_0": video_payload},
    }

    result = adapt_vlm_image_vqa_sample(row)

    assert result is not None
    assert result["image"] is image_payload
    assert result["video"]["videos"] is video_payload["videos"]
    assert [visual["type"] for visual in result[TOKENIZER_VQA_VISUALS_KEY]] == ["image", "video"]
    assert result[TOKENIZER_VQA_VISUALS_KEY][0]["payload"] is image_payload
    assert result[TOKENIZER_VQA_VISUALS_KEY][1]["payload"]["videos"] is video_payload["videos"]
    conversations = json.loads(result["conversations"])
    assert conversations[0]["value"].count("<image>") == 2
    assert "<video>" not in conversations[0]["value"]


@pytest.mark.parametrize(
    "authored_prefix",
    [
        pytest.param("<video>\n<image>", id="typed"),
        pytest.param("<image>\n<image>", id="generic-legacy"),
    ],
)
def test_adapt_vlm_image_vqa_sample_deduplicates_media_first_video_image_in_media_order(
    authored_prefix: str,
) -> None:
    """Media-first legacy markers should bind one-to-one in structured payload order."""
    image_payload = _make_image()
    video_payload = _make_video_payload()
    row = {
        "texts": [
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": "video_0"},
                    {"type": "image", "image": "image_0"},
                    {"type": "text", "text": f"{authored_prefix}\nCompare them."},
                ],
            },
            {"role": "assistant", "content": "They differ."},
        ],
        "media": {"image_0": image_payload, "video_0": video_payload},
    }

    result = adapt_vlm_image_vqa_sample(row)

    assert result is not None
    assert [visual["type"] for visual in result[TOKENIZER_VQA_VISUALS_KEY]] == ["video", "image"]
    assert json.loads(result["conversations"])[0]["value"] == "<image>\n<image>\nCompare them."


def test_adapt_vlm_image_vqa_sample_rejects_authored_placeholder_order_that_disagrees_with_media() -> None:
    """Typed legacy markers must not silently rebind structured training media."""
    row = {
        "texts": [
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": "video_0"},
                    {"type": "image", "image": "image_0"},
                    {"type": "text", "text": "<image>\n<video>\nCompare them."},
                ],
            },
            {"role": "assistant", "content": "They differ."},
        ],
        "media": {"image_0": _make_image(), "video_0": _make_video_payload()},
    }

    assert adapt_vlm_image_vqa_sample(row) is None


def test_adapt_vlm_image_vqa_sample_accepts_image_bytes() -> None:
    image_bytes = _make_image_bytes()
    row = {
        "texts": [
            {"from": "human", "value": "<image>\nWhat is shown?"},
            {"from": "gpt", "value": "A square."},
        ],
        "media": {"image_0": image_bytes},
    }

    result = adapt_vlm_image_vqa_sample(row)

    assert result is not None
    assert result["image"] == image_bytes


def test_adapt_vlm_image_vqa_sample_rejects_think_marker_row() -> None:
    row = {
        "texts": [
            {"role": "user", "content": [{"type": "image", "image": "image_0"}, {"type": "text", "text": "Answer."}]},
            {"role": "assistant", "content": "<think>reason</think>answer"},
        ],
        "media": {"image_0": _make_image()},
    }

    assert adapt_vlm_image_vqa_sample(row) is None


def test_adapt_vlm_image_vqa_sample_strips_think_marker_row() -> None:
    row = {
        "texts": [
            {"role": "user", "content": [{"type": "image", "image": "image_0"}, {"type": "text", "text": "Answer."}]},
            {"role": "assistant", "content": "<think>reason</think>answer"},
        ],
        "media": {"image_0": _make_image()},
    }

    result = adapt_vlm_image_vqa_sample(row, reject_thinking=False, strip_thinking=True)

    assert result is not None
    conversations = json.loads(result["conversations"])
    assert conversations[1]["value"] == "answer"


def test_adapt_vlm_image_vqa_sample_rejects_reasoning_content_without_think_marker() -> None:
    row = {
        "texts": [
            {"role": "user", "content": [{"type": "image", "image": "image_0"}, {"type": "text", "text": "Answer."}]},
            {"role": "assistant", "reasoning_content": "hidden chain", "content": "Final answer only."},
        ],
        "media": {"image_0": _make_image()},
    }

    assert adapt_vlm_image_vqa_sample(row) is None


def test_adapt_vlm_image_vqa_sample_strips_reasoning_content_without_think_marker() -> None:
    row = {
        "texts": [
            {"role": "user", "content": [{"type": "image", "image": "image_0"}, {"type": "text", "text": "Answer."}]},
            {"role": "assistant", "reasoning_content": "hidden chain", "content": "Final answer only."},
        ],
        "media": {"image_0": _make_image()},
    }

    result = adapt_vlm_image_vqa_sample(row, reject_thinking=False, strip_thinking=True)

    assert result is not None
    conversations = json.loads(result["conversations"])
    assert conversations[1]["value"] == "Final answer only."


def test_adapt_vlm_image_vqa_sample_preserves_reasoning_content_when_enabled() -> None:
    row = {
        "texts": [
            {"role": "user", "content": [{"type": "image", "image": "image_0"}, {"type": "text", "text": "Answer."}]},
            {"role": "assistant", "reasoning_content": "hidden chain", "content": "Final answer only."},
        ],
        "media": {"image_0": _make_image()},
    }

    result = adapt_vlm_image_vqa_sample(row, reject_thinking=False, strip_thinking=False)

    assert result is not None
    conversations = json.loads(result["conversations"])
    assert conversations[0]["value"] == f"<image>\nAnswer.{VLM_REASONING_SUFFIX}"
    assert conversations[1]["value"] == "<think>\nhidden chain\n</think>\n\nFinal answer only."


def test_adapt_vlm_image_vqa_sample_rejects_media_inside_preserved_reasoning() -> None:
    row = {
        "texts": [
            {"role": "user", "content": [{"type": "image", "image": "image_0"}, {"type": "text", "text": "Answer."}]},
            {
                "role": "assistant",
                "reasoning_content": [
                    {"type": "text", "text": "Inspect the crop."},
                    {"type": "image", "image": "image_0"},
                ],
                "content": "Final answer only.",
            },
        ],
        "media": {"image_0": _make_image()},
    }

    assert adapt_vlm_image_vqa_sample(row, reject_thinking=False, strip_thinking=False) is None


def test_adapt_vlm_image_vqa_sample_rejects_media_inside_preserved_assistant_answer() -> None:
    row = {
        "texts": [
            {"role": "user", "content": [{"type": "image", "image": "image_0"}, {"type": "text", "text": "Answer."}]},
            {
                "role": "assistant",
                "reasoning_content": "hidden chain",
                "content": [
                    {"type": "text", "text": "The answer references this image."},
                    {"type": "image", "image": "image_0"},
                ],
            },
        ],
        "media": {"image_0": _make_image()},
    }

    assert adapt_vlm_image_vqa_sample(row, reject_thinking=False, strip_thinking=False) is None


def test_adapt_vlm_image_vqa_sample_rejects_media_url_inside_preserved_reasoning() -> None:
    row = {
        "texts": [
            {"role": "user", "content": [{"type": "image", "image": "image_0"}, {"type": "text", "text": "Answer."}]},
            {
                "role": "assistant",
                "reasoning_content": [
                    {"type": "text", "text": "Inspect the referenced crop."},
                    {"type": "image_url", "image_url": {"url": "gs://bucket/crop.jpg"}},
                ],
                "content": "Final answer only.",
            },
        ],
        "media": {"image_0": _make_image()},
    }

    assert adapt_vlm_image_vqa_sample(row, reject_thinking=False, strip_thinking=False) is None


def test_adapt_vlm_image_vqa_sample_applies_floating_number_format_by_url() -> None:
    row = {
        "__url__": SimpleNamespace(root="vlm-db-exports/cosmos_reason2/3d_grounding_av-20260122"),
        "texts": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": "image_0"},
                    {"type": "text", "text": "Move to x=1.2345 and y=-0.005."},
                ],
            },
            {"role": "assistant", "content": "The point is (3.14159, -2.71828)."},
        ],
        "media": {"image_0": _make_image()},
    }

    result = adapt_vlm_image_vqa_sample(row)

    assert result is not None
    conversations = json.loads(result["conversations"])
    assert conversations[0]["value"] == "<image>\nMove to x=1.23 and y=-0.01."
    assert conversations[1]["value"] == "The point is (3.14, -2.72)."


def test_adapt_vlm_image_vqa_sample_skips_floating_number_format_when_url_does_not_match() -> None:
    row = {
        "__url__": SimpleNamespace(root="vlm-db-exports/spatial_g3d/refspatial_oim_v1"),
        "texts": [
            {
                "role": "user",
                "content": [{"type": "image", "image": "image_0"}, {"type": "text", "text": "Move 1.2345m."}],
            },
            {"role": "assistant", "content": "Value 6.789."},
        ],
        "media": {"image_0": _make_image()},
    }

    result = adapt_vlm_image_vqa_sample(row)

    assert result is not None
    conversations = json.loads(result["conversations"])
    assert conversations[0]["value"] == "<image>\nMove 1.2345m."
    assert conversations[1]["value"] == "Value 6.789."


def test_adapt_vlm_image_vqa_sample_applies_describe_anything_by_url() -> None:
    row = {
        "__url__": SimpleNamespace(root="vlm-db-exports/cosmos_reason2/describe-anything-dataset"),
        "texts": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": "image_0"},
                    {"type": "text", "text": "Original prompt."},
                ],
            },
            {
                "role": "assistant",
                "content": (
                    '```json\n[{"subject_id": "1", "category": "cup", "caption": "A red cup on the table."}]\n```'
                ),
            },
        ],
        "media": {"image_0": _make_image()},
    }

    result = adapt_vlm_image_vqa_sample(row, describe_anything_output_format="caption_one_object")

    assert result is not None
    conversations = json.loads(result["conversations"])
    assert conversations[0]["value"].startswith("<image>\n")
    assert "object with ID <1>" in conversations[0]["value"]
    assert conversations[1]["value"] == "A red cup on the table."


def test_adapt_vlm_image_vqa_sample_skips_describe_anything_when_url_does_not_match() -> None:
    assistant_content = '```json\n[{"subject_id": "1", "category": "cup", "caption": "A red cup on the table."}]\n```'
    row = {
        "__url__": SimpleNamespace(root="vlm-db-exports/cosmos_reason2/plain-source"),
        "texts": [
            {
                "role": "user",
                "content": [{"type": "image", "image": "image_0"}, {"type": "text", "text": "Original prompt."}],
            },
            {"role": "assistant", "content": assistant_content},
        ],
        "media": {"image_0": _make_image()},
    }

    result = adapt_vlm_image_vqa_sample(row)

    assert result is not None
    conversations = json.loads(result["conversations"])
    assert conversations[0]["value"] == "<image>\nOriginal prompt."
    assert conversations[1]["value"] == assistant_content


def test_adapt_vlm_image_vqa_sample_applies_base_timestamp_by_url() -> None:
    row = {
        "__url__": SimpleNamespace(root="vlm-db-exports/cosmos3_video/vcf_timeit_didemo_33k"),
        "texts": [
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": "video_0"},
                    {"type": "text", "text": "Original prompt."},
                ],
            },
            {
                "role": "assistant",
                "content": '```json\n[{"start": 0.2, "end": 1.8, "caption": "A person opens the door."}]\n```',
            },
        ],
        "media": {"video_0": _make_timestamp_video_payload()},
    }

    result = adapt_vlm_image_vqa_sample(
        row,
        timestamp_url_patterns=("vcf_timeit_",),
        timestamp_output_format="temporal_localization_json",
        timestamp_format="seconds",
    )

    assert result is not None
    assert result["video"]["fps"] == row["media"]["video_0"]["fps"]
    assert result["video"]["_tokenizer_presampled_video"] is True
    assert result["video"]["_tokenizer_video_max_pooled_tokens"] == 8192
    assert len(result["video"]["videos"]) == len(row["media"]["video_0"]["videos"])
    assert result["video"]["videos"][0].height > row["media"]["video_0"]["videos"][0].height
    conversations = json.loads(result["conversations"])
    assert conversations[0]["value"].startswith("<image>\n")
    assert "Use keywords 'start', 'end'" in conversations[0]["value"]
    assert '"start": 0.0' in conversations[1]["value"]
    assert '"end": 2.0' in conversations[1]["value"]


def test_adapt_vlm_image_vqa_sample_applies_without_end_timestamp_by_url() -> None:
    row = {
        "__url__": SimpleNamespace(root="vlm-db-exports/cosmos_reason2/tl_nexar_20250708_5min"),
        "texts": [
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": "video_0"},
                    {"type": "text", "text": "Original prompt."},
                ],
            },
            {"role": "assistant", "content": '```json\n[{"start": 1.7, "event": "hard brake"}]\n```'},
        ],
        "media": {"video_0": _make_timestamp_video_payload()},
    }

    result = adapt_vlm_image_vqa_sample(
        row,
        timestamp_output_format="single_event_localization",
        timestamp_format="seconds",
    )

    assert result is not None
    conversations = json.loads(result["conversations"])
    assert "start timestamp" in conversations[0]["value"]
    assert conversations[1]["value"] == "1.5"


@pytest.mark.parametrize(
    ("url_root", "format_function_name", "pattern_kwargs", "override_kwargs", "expected_output_format"),
    [
        (
            "vlm-db-exports/cosmos_reason2/base_timestamp_source",
            "_format_timestamp_in_conversation",
            {
                "timestamp_url_patterns": ("base_timestamp_source",),
                "timestamp_caption_url_patterns": (),
                "timestamp_without_end_url_patterns": (),
                "timestamp_subject_tracking_url_patterns": (),
            },
            {"timestamp_base_output_format": "temporal_localization"},
            "temporal_localization",
        ),
        (
            "vlm-db-exports/cosmos_reason2/without_end_timestamp_source",
            "_format_timestamp_without_end_in_conversation",
            {
                "timestamp_url_patterns": (),
                "timestamp_caption_url_patterns": (),
                "timestamp_without_end_url_patterns": ("without_end_timestamp_source",),
                "timestamp_subject_tracking_url_patterns": (),
            },
            {"timestamp_without_end_output_format": "temporal_localization"},
            "temporal_localization",
        ),
        (
            "vlm-db-exports/cosmos_reason2/subject_tracking_timestamp_source",
            "_format_timestamp_subject_tracking_in_conversation",
            {
                "timestamp_url_patterns": (),
                "timestamp_caption_url_patterns": (),
                "timestamp_without_end_url_patterns": (),
                "timestamp_subject_tracking_url_patterns": ("subject_tracking_timestamp_source",),
            },
            {"timestamp_subject_tracking_output_format": "temporal_location_subject"},
            "temporal_location_subject",
        ),
    ],
)
def test_adapt_vlm_image_vqa_sample_routes_family_timestamp_output_format(
    monkeypatch: pytest.MonkeyPatch,
    url_root: str,
    format_function_name: str,
    pattern_kwargs: dict[str, tuple[str, ...]],
    override_kwargs: dict[str, str],
    expected_output_format: str,
) -> None:
    from cosmos_framework.data.tokenizer.visual import vlm_image_vqa_adapter

    row = {
        "__url__": SimpleNamespace(root=url_root),
        "texts": [
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": "video_0"},
                    {"type": "text", "text": "Original prompt."},
                ],
            },
            {"role": "assistant", "content": "Original answer."},
        ],
        "media": {"video_0": _make_timestamp_video_payload()},
    }
    captured_format: dict[str, str] = {}

    def fake_format_timestamp_in_conversation(
        conversation: list[dict[str, Any]],
        *,
        timestamps: list[float],
        output_format: str,
        timestamp_format: str,
    ) -> list[dict[str, Any]]:
        del timestamps, timestamp_format
        captured_format["output_format"] = output_format
        return conversation

    monkeypatch.setattr(
        vlm_image_vqa_adapter,
        format_function_name,
        fake_format_timestamp_in_conversation,
    )

    result = adapt_vlm_image_vqa_sample(
        row,
        timestamp_output_format="random",
        timestamp_format="seconds",
        timestamp_without_augment_message_url_patterns=(),
        **pattern_kwargs,
        **override_kwargs,
    )

    assert result is not None
    assert captured_format == {"output_format": expected_output_format}


def test_adapt_vlm_image_vqa_sample_applies_caption_timestamp_route(monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmos_framework.data.tokenizer.visual import vlm_image_vqa_adapter

    row = {
        "__url__": SimpleNamespace(root="vlm-db-exports/cosmos_reason2/tl_2dvlm_recaption_20251121"),
        "texts": [
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": "video_0"},
                    {"type": "text", "text": "Original prompt."},
                ],
            },
            {
                "role": "assistant",
                "content": '```json\n[{"start": 0.2, "end": 1.8, "caption": "A person opens the door."}]\n```',
            },
        ],
        "media": {"video_0": _make_timestamp_video_payload()},
    }
    captured_format: dict[str, str] = {}

    def fake_format_timestamp_in_conversation(
        conversation: list[dict[str, Any]],
        *,
        timestamps: list[float],
        output_format: str,
        timestamp_format: str,
    ) -> list[dict[str, Any]]:
        del timestamps, timestamp_format
        captured_format["output_format"] = output_format
        return conversation

    monkeypatch.setattr(
        vlm_image_vqa_adapter,
        "_format_timestamp_in_conversation",
        fake_format_timestamp_in_conversation,
    )

    result = adapt_vlm_image_vqa_sample(
        row,
        timestamp_url_patterns=("tl_2dvlm",),
        timestamp_caption_url_patterns=("tl_2dvlm_recaption",),
        timestamp_without_end_url_patterns=(),
        timestamp_subject_tracking_url_patterns=(),
    )

    assert result is not None
    assert captured_format == {"output_format": "caption"}


def test_adapt_vlm_image_vqa_sample_applies_timestamp_overlay_without_message_rewrite() -> None:
    row = {
        "__url__": SimpleNamespace(root="vlm-db-exports/cosmos_reason2/rl_distill_tl_0729"),
        "texts": [
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": "video_0"},
                    {"type": "text", "text": "Keep this prompt unchanged."},
                ],
            },
            {"role": "assistant", "content": "Keep this answer unchanged."},
        ],
        "media": {"video_0": _make_timestamp_video_payload()},
    }

    result = adapt_vlm_image_vqa_sample(
        row,
        timestamp_url_patterns=(),
        timestamp_caption_url_patterns=(),
        timestamp_without_end_url_patterns=(),
        timestamp_subject_tracking_url_patterns=(),
        timestamp_without_augment_message_url_patterns=("rl_distill_tl_0729",),
    )

    assert result is not None
    assert result["video"]["_tokenizer_presampled_video"] is True
    assert result["video"]["_tokenizer_video_max_pooled_tokens"] == 8192
    assert len(result["video"]["videos"]) == len(row["media"]["video_0"]["videos"])
    assert result["video"]["videos"][0].height > row["media"]["video_0"]["videos"][0].height
    conversations = json.loads(result["conversations"])
    assert conversations == [
        {"from": "human", "value": "<image>\nKeep this prompt unchanged."},
        {"from": "gpt", "value": "Keep this answer unchanged."},
    ]


def test_adapt_vlm_image_vqa_sample_applies_subject_tracking_timestamp_by_url() -> None:
    row = {
        "__url__": SimpleNamespace(root="vlm-db-exports/cosmos_reason2/tl_plm_sav_20250714_5min"),
        "texts": [
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": "video_0"},
                    {"type": "text", "text": "Original prompt."},
                ],
            },
            {
                "role": "assistant",
                "content": (
                    '```json\n[{"subject_id": "7", "start": 0.2, "end": 1.8, "caption": "The person walks."}]\n```'
                ),
            },
        ],
        "media": {"video_0": _make_timestamp_video_payload()},
    }

    result = adapt_vlm_image_vqa_sample(
        row,
        timestamp_output_format="temporal_location_subject_json",
        timestamp_format="seconds",
    )

    assert result is not None
    conversations = json.loads(result["conversations"])
    assert "tracked object with ID <7>" in conversations[0]["value"]
    assert '"start": 0.0' in conversations[1]["value"]
    assert '"end": 2.0' in conversations[1]["value"]


def test_timestamp_grid_uses_explicit_frame_merge_size() -> None:
    from cosmos_framework.data.tokenizer.visual import vlm_image_vqa_adapter

    timestamps = vlm_image_vqa_adapter._sampled_video_timestamp_grid(
        frame_count=5,
        fps=2.0,
        timestamp_frame_merge_size=4,
    )

    assert timestamps == [0.8, 0.8, 0.8, 0.8, 2.0]


def test_timestamp_adapter_uses_configured_processor_geometry(monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmos_framework.data.tokenizer.visual import vlm_image_vqa_adapter

    row = {
        "__url__": SimpleNamespace(root="vlm-db-exports/cosmos_reason2/tl_activitynet_20250630"),
        "texts": [
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": "video_0"},
                    {"type": "text", "text": "Original prompt."},
                ],
            },
            {
                "role": "assistant",
                "content": '```json\n[{"start": 0.2, "end": 1.8, "caption": "A person opens the door."}]\n```',
            },
        ],
        "media": {"video_0": b"\x00\x00\x00\x18ftypmp42" + b"0" * 64},
    }
    captured_processor: dict[str, Any] = {}

    def fake_decode_video_payload_like_vlm(*args: object, **kwargs: object) -> dict[str, Any]:
        processor = kwargs["processor"]
        captured_processor.update(
            {
                "name": processor.name,
                "min_height_width": processor.min_height_width,
                "patch_size": processor.patch_size,
                "temporal_patch_size": processor.temporal_patch_size,
                "merge_size": processor.merge_size,
                "min_fps_thres": kwargs["min_fps_thres"],
            }
        )
        return {"videos": [_make_image() for _ in range(5)], "fps": 2.0}

    monkeypatch.setattr(vlm_image_vqa_adapter, "_decode_video_payload_like_vlm", fake_decode_video_payload_like_vlm)

    result = adapt_vlm_image_vqa_sample(
        row,
        timestamp_output_format="temporal_localization_json",
        timestamp_format="seconds",
        timestamp_processor_name="TokenizerEncoder",
        timestamp_processor_min_height_width=64,
        timestamp_processor_patch_size=16,
        timestamp_processor_temporal_patch_size=4,
        timestamp_processor_merge_size=2,
        timestamp_frame_merge_size=4,
        timestamp_min_fps_thres=3,
    )

    assert result is not None
    assert captured_processor == {
        "name": "TokenizerEncoder",
        "min_height_width": 64,
        "patch_size": 16,
        "temporal_patch_size": 4,
        "merge_size": 2,
        "min_fps_thres": 3,
    }
    conversations = json.loads(result["conversations"])
    assert '"start": 0.8' in conversations[1]["value"]
    assert '"end": 2.0' in conversations[1]["value"]


def test_adapt_vlm_image_vqa_sample_skips_timestamp_decode_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmos_framework.data.tokenizer.visual import vlm_image_vqa_adapter

    row = {
        "__url__": SimpleNamespace(root="vlm-db-exports/cosmos_reason2/tl_activitynet_20250630"),
        "texts": [
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": "video_0"},
                    {"type": "text", "text": "Original prompt."},
                ],
            },
            {"role": "assistant", "content": '```json\n[{"start": 0.0, "end": 1.0, "caption": "event"}]\n```'},
        ],
        "media": {"video_0": b"bad video bytes"},
    }

    def raise_decode_error(*args: object, **kwargs: object) -> None:
        raise AssertionError("decoder rejected this payload")

    monkeypatch.setattr(vlm_image_vqa_adapter, "_decode_video_payload_like_vlm", raise_decode_error)

    assert adapt_vlm_image_vqa_sample(row) is None


def test_adapt_vlm_image_vqa_sample_rejects_ambiguous_multi_video_timestamp_rewriting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Specialized timestamp labels cannot share one grid across two videos."""
    from cosmos_framework.data.tokenizer.visual import vlm_image_vqa_adapter

    row = {
        "__url__": SimpleNamespace(root="vlm-db-exports/cosmos_reason2/tl_activitynet_20250630"),
        "texts": [
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": "video_0"},
                    {"type": "video", "video": "video_1"},
                    {"type": "text", "text": "Compare the events."},
                ],
            },
            {"role": "assistant", "content": '[{"start": 0.0, "end": 1.0, "caption": "event"}]'},
        ],
        "media": {
            "video_0": _make_timestamp_video_payload(),
            "video_1": _make_timestamp_video_payload(),
        },
    }

    def fail_decode(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise AssertionError("Ambiguous multi-video timestamp rows must fail before decoding.")

    monkeypatch.setattr(vlm_image_vqa_adapter, "_decode_video_payload_like_vlm", fail_decode)

    assert adapt_vlm_image_vqa_sample(row) is None


def test_adapt_vlm_image_vqa_sample_decodes_plain_video_like_vlm(monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmos_framework.data.tokenizer.visual import vlm_image_vqa_adapter

    row = {
        "__url__": SimpleNamespace(root="vlm-db-exports/cosmos_reason2/plain_video_source"),
        "texts": [
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": "video_0"},
                    {"type": "text", "text": "What happens?"},
                ],
            },
            {"role": "assistant", "content": "A person opens a door."},
        ],
        "media": {"video_0": b"\x00\x00\x00\x18ftypmp42" + b"0" * 64},
    }
    captured_kwargs: dict[str, Any] = {}

    def fake_decode_video_payload_like_vlm(*args: object, **kwargs: object) -> dict[str, Any]:
        captured_kwargs.update(kwargs)
        processor = kwargs["processor"]
        captured_kwargs["processor_patch_size"] = processor.patch_size
        captured_kwargs["processor_temporal_patch_size"] = processor.temporal_patch_size
        captured_kwargs["processor_merge_size"] = processor.merge_size
        return {"videos": [_make_image() for _ in range(7)], "fps": 4.0}

    monkeypatch.setattr(vlm_image_vqa_adapter, "_decode_video_payload_like_vlm", fake_decode_video_payload_like_vlm)

    result = adapt_vlm_image_vqa_sample(
        row,
        timestamp_url_patterns=(),
        timestamp_without_end_url_patterns=(),
        timestamp_subject_tracking_url_patterns=(),
        plain_video_decode_like_vlm=True,
        plain_video_target_fps=4.0,
        plain_video_max_video_token_length=8192,
        plain_video_processor_patch_size=16,
        plain_video_processor_temporal_patch_size=1,
        plain_video_processor_merge_size=2,
    )

    assert result is not None
    assert captured_kwargs["min_fps_thres"] == 2
    assert captured_kwargs["target_fps"] == 4.0
    assert captured_kwargs["max_video_token_length"] == 8192
    assert captured_kwargs["processor_patch_size"] == 16
    assert captured_kwargs["processor_temporal_patch_size"] == 1
    assert captured_kwargs["processor_merge_size"] == 2
    assert result["video"]["_tokenizer_presampled_video"] is True
    assert result["video"]["_tokenizer_video_max_pooled_tokens"] == 8192
    assert len(result["video"]["videos"]) == 7
    assert json.loads(result["conversations"])[0]["value"] == "<image>\nWhat happens?"


def test_adapt_vlm_image_vqa_sample_decodes_each_plain_video_like_vlm(monkeypatch: pytest.MonkeyPatch) -> None:
    """The production smart-video decoder should run once per referenced video."""
    from cosmos_framework.data.tokenizer.visual import vlm_image_vqa_adapter

    video_bytes = b"\x00\x00\x00\x18ftypmp42" + b"0" * 64
    row = {
        "__url__": SimpleNamespace(root="vlm-db-exports/cosmos_reason2/plain_multi_video_source"),
        "texts": [
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": "video_1"},
                    {"type": "video", "video": "video_0"},
                    {"type": "text", "text": "Compare them."},
                ],
            },
            {"role": "assistant", "content": "The second clip moves faster."},
        ],
        "media": {"video_0": video_bytes, "video_1": video_bytes},
    }
    decoded_media_refs: list[str] = []

    def fake_decode_video_payload_like_vlm(*args: object, **kwargs: object) -> dict[str, Any]:
        del args
        media_ref = str(kwargs["media_ref"])
        decoded_media_refs.append(media_ref)
        frame_value = 32 if media_ref == "video_0" else 224
        return {
            "videos": [Image.new("RGB", (16, 16), color=(frame_value, frame_value, frame_value))],
            "fps": 4.0,
        }

    monkeypatch.setattr(vlm_image_vqa_adapter, "_decode_video_payload_like_vlm", fake_decode_video_payload_like_vlm)

    result = adapt_vlm_image_vqa_sample(
        row,
        timestamp_url_patterns=(),
        timestamp_without_end_url_patterns=(),
        timestamp_subject_tracking_url_patterns=(),
        plain_video_decode_like_vlm=True,
        plain_video_max_video_token_length=8192,
    )

    assert result is not None
    assert decoded_media_refs == ["video_1", "video_0"]
    assert len(result["videos"]) == 2
    assert all(video["_tokenizer_presampled_video"] is True for video in result["videos"])
    assert all(video["_tokenizer_video_max_pooled_tokens"] == 8192 for video in result["videos"])


def test_adapt_vlm_image_vqa_sample_splits_row_video_budget_by_duration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """S4 multi-video rows should divide one total cap in conversation order."""
    from cosmos_framework.data.tokenizer.visual import vlm_image_vqa_adapter

    video_0 = b"\x00\x00\x00\x18ftypmp42" + b"0" * 63 + b"0"
    video_1 = b"\x00\x00\x00\x18ftypmp42" + b"0" * 63 + b"1"
    row = {
        "__url__": SimpleNamespace(root="vlm-db-exports/cosmos_reason2/plain_multi_video_source"),
        "texts": [
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": "video_1"},
                    {"type": "video", "video": "video_0"},
                    {"type": "text", "text": "Compare them."},
                ],
            },
            {"role": "assistant", "content": "The second clip is longer."},
        ],
        "media": {"video_0": video_0, "video_1": video_1},
    }
    decoded_budgets: list[int] = []

    def fake_duration(video_payload: Any) -> float:
        return 1.0 if bytes(video_payload).endswith(b"1") else 3.0

    def fake_decode_video_payload_like_vlm(*args: object, **kwargs: object) -> dict[str, Any]:
        del args
        decoded_budgets.append(int(kwargs["max_video_token_length"]))
        return {"videos": [Image.new("RGB", (16, 16))], "fps": 4.0}

    monkeypatch.setattr(vlm_image_vqa_adapter, "_video_payload_duration_seconds", fake_duration)
    monkeypatch.setattr(vlm_image_vqa_adapter, "_decode_video_payload_like_vlm", fake_decode_video_payload_like_vlm)

    result = adapt_vlm_image_vqa_sample(
        row,
        timestamp_url_patterns=(),
        timestamp_without_end_url_patterns=(),
        timestamp_subject_tracking_url_patterns=(),
        plain_video_decode_like_vlm=True,
        plain_video_max_video_token_length=8192,
        row_level_media_budget=True,
    )

    assert result is not None
    assert decoded_budgets == [2048, 6144]
    assert [video["_tokenizer_video_max_pooled_tokens"] for video in result["videos"]] == [2048, 6144]


def test_adapt_vlm_image_vqa_sample_uses_equal_fallback_for_bare_frame_lists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Frame counts are not durations when bare predecoded lists have no FPS."""
    from cosmos_framework.data.tokenizer.visual import vlm_image_vqa_adapter

    short_frames = [Image.new("RGB", (16, 16))]
    long_frames = [Image.new("RGB", (16, 16)) for _ in range(3)]
    row = {
        "__url__": SimpleNamespace(root="vlm-db-exports/cosmos_reason2/predecoded_multi_video"),
        "texts": [
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": "short"},
                    {"type": "video", "video": "long"},
                    {"type": "text", "text": "Compare them."},
                ],
            },
            {"role": "assistant", "content": "The second has more frames."},
        ],
        "media": {"short": short_frames, "long": long_frames},
    }
    decoded_budgets: list[int] = []

    def fake_decode_video_payload_like_vlm(*args: object, **kwargs: object) -> dict[str, Any]:
        del args
        decoded_budgets.append(int(kwargs["max_video_token_length"]))
        return {"videos": [Image.new("RGB", (16, 16))], "fps": 1.0}

    monkeypatch.setattr(vlm_image_vqa_adapter, "_decode_video_payload_like_vlm", fake_decode_video_payload_like_vlm)

    result = adapt_vlm_image_vqa_sample(
        row,
        timestamp_url_patterns=(),
        timestamp_without_end_url_patterns=(),
        timestamp_subject_tracking_url_patterns=(),
        plain_video_decode_like_vlm=True,
        plain_video_max_video_token_length=12_288,
        row_level_media_budget=True,
    )

    assert result is not None
    assert decoded_budgets == [6144, 6144]


def test_plain_predecoded_video_is_downsampled_to_its_allocated_cap() -> None:
    from cosmos_framework.data.tokenizer.visual import vlm_image_vqa_adapter

    processor = vlm_image_vqa_adapter._make_vlm_video_processor(
        patch_size=16,
        temporal_patch_size=1,
        merge_size=2,
    )
    decoded = vlm_image_vqa_adapter._decode_plain_video_payload_like_vlm(
        {"videos": [Image.new("RGB", (2048, 2048))], "fps": 4.0},
        media_ref="predecoded",
        processor=processor,
        target_fps=4.0,
        max_video_token_length=3072,
        random_augmentation=False,
        frame_count_random_range=None,
    )

    assert decoded is not None
    resized_width, resized_height = decoded["videos"][0].size
    assert resized_height * resized_width // 32**2 <= 3072
    assert decoded["_tokenizer_video_max_pooled_tokens"] == 3072


@pytest.mark.parametrize(
    "payload_type",
    ["tensor_thwc", "numpy_thwc", "tensor_tchw", "tensor_cthw", "numpy_cthw"],
)
def test_plain_predecoded_video_accepts_tensor_and_numpy_payloads(payload_type: str) -> None:
    """Training supports the same predecoded array payloads as VLMEval."""
    from cosmos_framework.data.tokenizer.visual import vlm_image_vqa_adapter

    processor = vlm_image_vqa_adapter._make_vlm_video_processor(
        patch_size=16,
        temporal_patch_size=1,
        merge_size=2,
    )
    array = np.zeros((2, 96, 160, 3), dtype=np.uint8)
    if payload_type.endswith("tchw"):
        payload: object = torch.from_numpy(array.copy()).permute(0, 3, 1, 2)  # [T,3,H,W]
    elif payload_type.endswith("cthw"):
        cthw = np.transpose(array, (3, 0, 1, 2)).copy()  # [3,T,H,W]
        payload = torch.from_numpy(cthw) if payload_type.startswith("tensor") else cthw
    else:
        payload = torch.from_numpy(array.copy()) if payload_type.startswith("tensor") else array  # [T,H,W,3]
    decoded = vlm_image_vqa_adapter._decode_plain_video_payload_like_vlm(
        {"video": payload, "fps": 4.0},
        media_ref="predecoded",
        processor=processor,
        target_fps=4.0,
        max_video_token_length=128,
        random_augmentation=False,
        frame_count_random_range=None,
    )

    assert decoded is not None
    assert decoded["fps"] == 4.0
    assert len(decoded["videos"]) == 2
    assert decoded["videos"][0].size == (160, 96)


@pytest.mark.parametrize(("video_layout", "transpose"), [("cthw", None), ("tchw", (1, 0, 2, 3))])
def test_plain_predecoded_short_video_requires_layout_and_preserves_frames(
    video_layout: str,
    transpose: tuple[int, int, int, int] | None,
) -> None:
    """Short channel-first videos must use provenance instead of shape guesses."""
    from cosmos_framework.data.tokenizer.visual import vlm_image_vqa_adapter

    channels = [  # each [T,H,W]
        torch.arange(4, dtype=torch.uint8).view(4, 1, 1).expand(4, 64, 96) + channel_offset
        for channel_offset in (0, 10, 20)
    ]
    cthw = torch.stack(channels, dim=0)  # [C,T,H,W]
    payload = cthw if transpose is None else cthw.permute(*transpose).contiguous()  # [C,T,H,W] or [T,C,H,W]
    processor = vlm_image_vqa_adapter._make_vlm_video_processor(
        patch_size=16,
        temporal_patch_size=1,
        merge_size=2,
    )

    ambiguous = vlm_image_vqa_adapter._decode_plain_video_payload_like_vlm(
        {"video": payload, "fps": 4.0},
        media_ref="predecoded",
        processor=processor,
        target_fps=4.0,
        max_video_token_length=128,
        random_augmentation=False,
        frame_count_random_range=None,
    )
    decoded = vlm_image_vqa_adapter._decode_plain_video_payload_like_vlm(
        {"video": payload, "fps": 4.0, "video_layout": video_layout},
        media_ref="predecoded",
        processor=processor,
        target_fps=4.0,
        max_video_token_length=128,
        random_augmentation=False,
        frame_count_random_range=None,
    )

    assert ambiguous is None
    assert decoded is not None
    assert len(decoded["videos"]) == 4
    assert np.asarray(decoded["videos"][0])[0, 0].tolist() == [0, 10, 20]
    assert np.asarray(decoded["videos"][3])[0, 0].tolist() == [3, 13, 23]


def test_singular_predecoded_video_wrapper_preserves_fps_for_duration_and_decoding() -> None:
    """The supported ``video`` wrapper must not discard its source timebase."""
    from cosmos_framework.data.tokenizer.visual import vlm_image_vqa_adapter

    payload = {"video": [Image.new("RGB", (64, 64)) for _ in range(6)], "fps": 3.0}
    processor = vlm_image_vqa_adapter._make_vlm_video_processor(
        patch_size=16,
        temporal_patch_size=1,
        merge_size=2,
    )
    decoded = vlm_image_vqa_adapter._decode_plain_video_payload_like_vlm(
        payload,
        media_ref="predecoded",
        processor=processor,
        target_fps=4.0,
        max_video_token_length=128,
        random_augmentation=False,
        frame_count_random_range=None,
    )

    extracted = vlm_image_vqa_adapter._extract_video_payload({"clip": payload}, "clip")
    assert vlm_image_vqa_adapter._video_payload_duration_seconds(payload) == 2.0
    assert isinstance(extracted, dict)
    assert extracted["fps"] == 3.0
    assert decoded is not None
    assert decoded["fps"] == 3.0


def test_timestamp_predecoded_video_preserves_its_original_resolution() -> None:
    from cosmos_framework.data.tokenizer.visual import vlm_image_vqa_adapter

    processor = vlm_image_vqa_adapter._make_vlm_timestamp_processor(
        patch_size=16,
        temporal_patch_size=1,
        merge_size=2,
    )
    decoded = vlm_image_vqa_adapter._decode_video_payload_like_vlm(
        {"videos": [Image.new("RGB", (512, 512))], "fps": 4.0},
        media_ref="timestamp",
        processor=processor,
        target_fps=4.0,
        max_video_token_length=192,
        random_augmentation=False,
        frame_count_random_range=None,
    )

    assert decoded is not None
    assert decoded["videos"][0].size == (512, 512)


def test_decode_video_payload_like_vlm_uses_vlm_aligned_min_fps_threshold(monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmos_framework.data.tokenizer.visual import vlm_image_vqa_adapter

    captured_kwargs: dict[str, Any] = {}

    def fake_video_decoder_qwen_func(**kwargs: Any) -> dict[str, Any]:
        captured_kwargs.update(kwargs)
        return {"videos": torch.zeros(3, 1, 16, 16), "fps": 4.0}

    decoder_module_name = "cosmos_framework.datasets.reasoner.video_decoder_qwen"
    decoder_module = ModuleType(decoder_module_name)
    decoder_module._video_decoder_qwen_func = fake_video_decoder_qwen_func
    monkeypatch.setitem(sys.modules, decoder_module_name, decoder_module)

    result = vlm_image_vqa_adapter._decode_video_payload_like_vlm(
        b"fake video bytes",
        media_ref="video_0",
        processor=vlm_image_vqa_adapter._make_vlm_timestamp_processor(),
        target_fps=4.0,
        max_video_token_length=8192,
        random_augmentation=False,
        frame_count_random_range=None,
    )

    assert result is not None
    assert captured_kwargs["min_fps_thres"] == 2


def test_presampled_timestamp_video_payload_is_not_sampled_twice() -> None:
    video_payload = {
        "videos": [_make_image() for _ in range(5)],
        "fps": 2.0,
        "_tokenizer_presampled_video": True,
    }

    video = _decode_video_payload_to_tensor(
        video_payload,
        num_frames=2,
        random_frame=None,
        random_stride=None,
        min_stride=0,
        is_training=False,
    )  # [T,H,W,3] or None

    assert video is not None
    assert int(video.shape[0]) == 5


@pytest.mark.parametrize(("video_layout", "transpose"), [("cthw", None), ("tchw", (1, 0, 2, 3))])
def test_sparse_video_decode_preserves_explicit_short_channel_first_layout(
    video_layout: str,
    transpose: tuple[int, int, int, int] | None,
) -> None:
    """Sparse VQA decoding must retain layout provenance for ambiguous short videos."""
    channels = [  # each [T,H,W]
        torch.arange(4, dtype=torch.uint8).view(4, 1, 1).expand(4, 8, 12) + channel_offset
        for channel_offset in (0, 10, 20)
    ]
    cthw = torch.stack(channels, dim=0)  # [C,T,H,W]
    payload = cthw if transpose is None else cthw.permute(*transpose).contiguous()  # [C,T,H,W] or [T,C,H,W]

    decoded = _decode_video_payload_to_tensor(
        {
            "videos": payload,
            "video_layout": video_layout,
            "_tokenizer_presampled_video": True,
        },
        num_frames=2,
        random_frame=None,
        random_stride=None,
        min_stride=0,
        is_training=False,
    )  # [T,H,W,3] or None

    assert decoded is not None
    assert tuple(decoded.shape) == (4, 8, 12, 3)
    assert decoded[:, 0, 0].tolist() == [
        [0, 10, 20],
        [1, 11, 21],
        [2, 12, 22],
        [3, 13, 23],
    ]


def test_sparse_video_decode_rejects_ambiguous_short_channel_first_layout_without_provenance() -> None:
    """Ambiguous channel-first tensors must fail closed instead of mixing time and RGB."""
    ambiguous_video = torch.zeros((4, 3, 8, 12), dtype=torch.uint8)  # [4,3,H,W]

    decoded = _decode_video_payload_to_tensor(
        {
            "videos": ambiguous_video,
            "_tokenizer_presampled_video": True,
        },
        num_frames=2,
        random_frame=None,
        random_stride=None,
        min_stride=0,
        is_training=False,
    )  # [T,H,W,3] or None

    assert decoded is None


def test_adapt_vlm_image_vqa_sample_preserves_grounding_text_by_default() -> None:
    row = _make_grounding_row()

    result = adapt_vlm_image_vqa_sample(row)

    assert result is not None
    conversations = json.loads(result["conversations"])
    assert conversations[1]["value"] == row["texts"][1]["value"]


def test_adapt_vlm_image_vqa_sample_rejects_malformed_grounding_by_default() -> None:
    row = _make_grounding_row()
    non_grounding_row = _make_grounding_row(answer="The clothing is near the bottom.")
    malformed_grounding_row = _make_grounding_row(answer='```json\n[{"bbox_2d": [27, 698]}]\n```')

    result = adapt_vlm_image_vqa_sample(row)

    assert result is not None
    assert adapt_vlm_image_vqa_sample(non_grounding_row) is not None
    assert adapt_vlm_image_vqa_sample(malformed_grounding_row) is None


def test_adapt_vlm_image_vqa_sample_rejects_legacy_ref_box_grounding() -> None:
    row = _make_grounding_row(answer="<ref>Clothing</ref>:<box>[27, 698, 1000, 982]</box>")

    assert adapt_vlm_image_vqa_sample(row) is None


def test_adapt_vlm_image_vqa_sample_validates_point_2d_grounding() -> None:
    valid_row = _make_grounding_row(
        answer='The people are at: ```json\n[{"point_2d": [277, 496], "label": "people"}]\n```'
    )
    malformed_row = _make_grounding_row(answer='The people are at: ```json\n[{"point_2d": [277]}]\n```')

    result = adapt_vlm_image_vqa_sample(valid_row)

    assert result is not None
    assert json.loads(result["conversations"])[1]["value"] == valid_row["texts"][1]["value"]
    assert adapt_vlm_image_vqa_sample(malformed_row) is None


def test_adapt_vlm_image_vqa_sample_rejects_missing_media_ref() -> None:
    row = {
        "texts": [
            {"role": "user", "content": [{"type": "image", "image": "image_0"}, {"type": "text", "text": "Read it."}]},
            {"role": "assistant", "content": "text"},
        ],
        "media": {},
    }

    assert adapt_vlm_image_vqa_sample(row) is None


def test_adapt_vlm_image_vqa_sample_maps_multiple_sharegpt_placeholders_to_media_order() -> None:
    image_0 = _make_image()
    image_1 = Image.new("RGB", (16, 16), color=(30, 20, 10))
    row = {
        "texts": [
            {"from": "human", "value": "<image>\n<image>\nCompare them."},
            {"from": "gpt", "value": "They are similar."},
        ],
        "media": {"image_1": image_1, "image_0": image_0},
    }

    result = adapt_vlm_image_vqa_sample(row)

    assert result is not None
    assert result["images"] == [image_0, image_1]


def test_adapt_vlm_image_vqa_sample_deduplicates_cross_turn_image_references() -> None:
    """One image reused in later turns must remain one encoder input."""
    image = _make_image()
    row = {
        "texts": [
            {
                "role": "user",
                "content": [{"type": "image", "image": "image_0"}, {"type": "text", "text": "First question."}],
            },
            {"role": "assistant", "content": "First answer."},
            {
                "role": "user",
                "content": [{"type": "image", "image": "image_0"}, {"type": "text", "text": "Second question."}],
            },
            {"role": "assistant", "content": "Second answer."},
        ],
        "media": {"image_0": image},
    }

    result = adapt_vlm_image_vqa_sample(row)

    assert result is not None
    assert result["image"] is image
    assert result["images"] == [image]
    conversations = json.loads(result["conversations"])
    assert sum(turn["value"].count("<image>") for turn in conversations) == 1
    assert "<image>" not in conversations[2]["value"]


def test_adapt_vlm_image_vqa_sample_deduplicates_cross_turn_video_references() -> None:
    """One video reused in later turns must remain one encoder input."""
    video = _make_video_payload()
    row = {
        "texts": [
            {
                "role": "user",
                "content": [{"type": "video", "video": "video_0"}, {"type": "text", "text": "What happens?"}],
            },
            {"role": "assistant", "content": "An action."},
            {
                "role": "user",
                "content": [{"type": "video", "video": "video_0"}, {"type": "text", "text": "Then what?"}],
            },
            {"role": "assistant", "content": "It continues."},
        ],
        "media": {"video_0": video},
    }

    result = adapt_vlm_image_vqa_sample(row)

    assert result is not None
    assert result["video"] == video
    assert result["videos"] == [video]
    conversations = json.loads(result["conversations"])
    assert sum(turn["value"].count("<image>") for turn in conversations) == 1
    assert "<image>" not in conversations[2]["value"]


def test_adapt_vlm_image_vqa_sample_rejects_same_turn_duplicate_reference() -> None:
    """Two placeholders for one visual in one turn are malformed, not reuse."""
    row = {
        "texts": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": "image_0"},
                    {"type": "image", "image": "image_0"},
                    {"type": "text", "text": "Compare these."},
                ],
            },
            {"role": "assistant", "content": "They are identical."},
        ],
        "media": {"image_0": _make_image()},
    }

    assert adapt_vlm_image_vqa_sample(row) is None


def test_adapt_vlm_image_vqa_sample_deduplicates_multi_visual_cross_turn_reuse() -> None:
    """Repeated earlier visuals must not consume later distinct visual payloads."""
    image_0 = _make_image()
    image_1 = Image.new("RGB", (16, 16), color=(30, 20, 10))
    row = {
        "texts": [
            {
                "role": "user",
                "content": [{"type": "image", "image": "image_0"}, {"type": "text", "text": "First image?"}],
            },
            {"role": "assistant", "content": "First answer."},
            {
                "role": "user",
                "content": [{"type": "image", "image": "image_0"}, {"type": "text", "text": "Again?"}],
            },
            {"role": "assistant", "content": "Repeated answer."},
            {
                "role": "user",
                "content": [{"type": "image", "image": "image_1"}, {"type": "text", "text": "Second image?"}],
            },
            {"role": "assistant", "content": "Second answer."},
        ],
        "media": {"image_0": image_0, "image_1": image_1},
    }

    result = adapt_vlm_image_vqa_sample(row)

    assert result is not None
    assert result["images"] == [image_0, image_1]
    conversations = json.loads(result["conversations"])
    assert sum(turn["value"].count("<image>") for turn in conversations) == 2
    assert "<image>" in conversations[0]["value"]
    assert "<image>" not in conversations[2]["value"]
    assert "<image>" in conversations[4]["value"]


def test_adapt_vlm_image_vqa_sample_rejects_placeholder_media_count_mismatch() -> None:
    row = {
        "texts": [
            {"from": "human", "value": "<image>\n<image>\nCompare them."},
            {"from": "gpt", "value": "They are similar."},
        ],
        "media": {"image_0": _make_image()},
    }

    assert adapt_vlm_image_vqa_sample(row) is None


def test_adapt_vlm_image_vqa_sample_selects_first_candidate_conversation() -> None:
    image = _make_image()
    row = {
        "texts": [
            [
                {
                    "role": "user",
                    "content": [{"type": "image", "image": "image_0"}, {"type": "text", "text": "First."}],
                },
                {"role": "assistant", "content": "first answer"},
            ],
            [
                {
                    "role": "user",
                    "content": [{"type": "image", "image": "image_0"}, {"type": "text", "text": "Second."}],
                },
                {"role": "assistant", "content": "second answer"},
            ],
        ],
        "media": {"image_0": image},
    }

    result = adapt_vlm_image_vqa_sample(row)

    assert result is not None
    conversations = json.loads(result["conversations"])
    assert conversations[0]["value"] == "<image>\nFirst."
    assert conversations[1]["value"] == "first answer"


def test_nested_conversation_sampling_matches_signemo_prompt_format(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """S4 should select one complete shared-media conversation exactly as SigNeMo does."""
    image = _make_image()
    row = {
        "texts": [
            [
                {
                    "role": "user",
                    "content": [{"type": "image", "image": "image_0"}, {"type": "text", "text": "First."}],
                },
                {"role": "assistant", "content": "first answer"},
            ],
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": "image_0"},
                        {"type": "text", "text": "Describe the object."},
                    ],
                },
                {"role": "assistant", "content": "It is a square."},
                {"role": "user", "content": "What color is it?"},
                {"role": "assistant", "content": "It is dark blue."},
            ],
        ],
        "media": {"image_0": image},
    }
    monkeypatch.setattr(random, "sample", lambda population, count: [population[-1]] if count == 1 else [])
    monkeypatch.setattr(random, "choice", lambda sequence: sequence[-1])

    signemo_conversation = _run_vlm_text_processors(deepcopy(row), augmentors=[])
    result = adapt_vlm_image_vqa_sample(row, random_select_conversation=True)

    assert result is not None
    assert result["image"] is image
    s4_conversation = json.loads(result["conversations"])
    assert s4_conversation == signemo_conversation
    assert len(s4_conversation) == 4
    assert sum(turn["value"].count("<image>") for turn in s4_conversation) == 1
    assert s4_conversation[2]["value"] == "What color is it?"


def test_adapt_vlm_image_vqa_sample_unpickles_media_dict() -> None:
    image = _make_image()
    row = {
        "texts": json.dumps(
            [
                {
                    "role": "user",
                    "content": [{"type": "image", "image": "image_0"}, {"type": "text", "text": "Read it."}],
                },
                {"role": "assistant", "content": "text"},
            ]
        ).encode("utf-8"),
        "media": pkl.dumps({"image_0": {"image": image}}),
    }

    result = adapt_vlm_image_vqa_sample(row)

    assert result is not None
    assert result["image"].size == image.size
    assert result["image"].getpixel((0, 0)) == image.getpixel((0, 0))


def test_vlm_to_tokenizer_image_vqa_augmentor_wraps_adapter() -> None:
    image = _make_image()
    augmentor = VLMToTokenizerImageVQAAugmentor()
    row = {
        "texts": [
            {
                "role": "user",
                "content": [{"type": "image", "image": "image_0"}, {"type": "text", "text": "What is shown?"}],
            },
            {"role": "assistant", "content": "A square."},
        ],
        "media": {"image_0": image},
    }

    result = augmentor(row)

    assert result is not None
    assert result["image"] is image
    assert json.loads(result["conversations"])[0]["value"] == "<image>\nWhat is shown?"


def test_vlm_to_tokenizer_image_vqa_augmentor_wraps_multi_image_adapter() -> None:
    image_0 = _make_image()
    image_1 = Image.new("RGB", (16, 16), color=(30, 20, 10))
    augmentor = VLMToTokenizerImageVQAAugmentor()
    row = {
        "texts": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": "image_0"},
                    {"type": "image", "image": "image_1"},
                    {"type": "text", "text": "Compare them."},
                ],
            },
            {"role": "assistant", "content": "They are similar."},
        ],
        "media": {"image_0": image_0, "image_1": image_1},
    }

    result = augmentor(row)

    assert result is not None
    assert result["images"] == [image_0, image_1]
    assert json.loads(result["conversations"])[0]["value"] == "<image>\n<image>\nCompare them."
