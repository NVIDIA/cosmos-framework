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

"""Timestamp clocks for native temporal patches and independent source frames."""

import copy
import importlib
import random
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image, ImageDraw, ImageFont

from cosmos_framework.data.reasoner.chat_template import resolve_chat_template_path
from cosmos_framework.datasets.generator.augmentors.reasoner.prompt_format import PromptFormat
from cosmos_framework.datasets.generator.augmentors.reasoner.timestamp import (
    TimeStamp,
    markdown_to_list,
    overlay_text,
)
from cosmos_framework.datasets.generator.augmentors.reasoner.timestamp_without_augment_message import (
    TimeStampWithoutAugmentMessage,
)
from cosmos_framework.datasets.generator.augmentors.reasoner.timestamp_without_end_time import (
    TimeStampWithoutEndTime,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.mark.parametrize("augmentor_class", [TimeStamp, TimeStampWithoutEndTime])
@pytest.mark.parametrize("reasoning", [None, "", "The event starts at 0.0 seconds and ends at 2.0 seconds."])
def test_timestamp_rewrites_only_rows_without_separate_reasoning(
    monkeypatch: pytest.MonkeyPatch, augmentor_class: type, reasoning: str | None
) -> None:
    template = resolve_chat_template_path(
        "cosmos_framework/data/reasoner/processors/qwen3vl_presets/chat_templates/qwen3_vl_no_empty_thinking.jinja"
    )
    assistant = {"role": "assistant", "content": '[{"start": 0, "end": 2, "caption": "A person walks."}]'}
    if reasoning is not None:
        assistant["reasoning_content"] = reasoning
    sample = PromptFormat(chat_template_path=str(template))(
        {
            "__url__": SimpleNamespace(root="av_reasoning_localization_20250627"),
            "__key__": "test",
            "media": {"video": {"videos": [Image.new("RGB", (64, 64)) for _ in range(6)], "fps": 1.0}},
            "texts": [{"role": "user", "content": "Describe this video."}, assistant],
        }
    )
    assert sample is not None
    original_conversation = copy.deepcopy(sample["conversation"])
    frames = sample["media"]["video"]["videos"]
    # Fix output style and timestamp units, retaining native timestamp snapping.
    monkeypatch.setattr(random, "choice", lambda choices: choices[0])
    augmentor = augmentor_class(
        processor=SimpleNamespace(name="example/Qwen3-VL-8B", merge_size=2),
        output_format="dense_video_caption",
    )
    result = augmentor(sample)
    if reasoning:
        assert result is None
        assert sample["conversation"] == original_conversation
        assert sample["media"]["video"]["videos"] is frames
    else:
        assert result is sample
        event = markdown_to_list(sample["conversation"][-1]["content"])[0]
        assert event["start"] == 0.5
        assert event["caption"] == "A person walks."
        if augmentor_class is TimeStamp:
            assert event["end"] == 2.5
        else:
            assert "end" not in event


def test_timestamp_clock_preserves_native_and_framewise_values() -> None:
    images = [Image.new("RGB", (64, 64)) for _ in range(4)]
    processor = SimpleNamespace(name="Qwen/Qwen3.5-27B", merge_size=2)
    native, timestamps = overlay_text(images, 2.0, processor=processor)
    assert native is images
    assert timestamps == [0.2, 0.2, 1.2, 1.2]
    framewise, timestamps = overlay_text(
        images,
        2.0,
        processor=processor,
        source_frames_indices=[0, 20, 39, 59],
        source_fps=30.0,
    )
    assert framewise is images
    assert timestamps == [0.0, 0.7, 1.3, 2.0]


def test_framewise_overlay_renders_the_same_source_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    images = [Image.new("RGB", (64, 64)) for _ in range(3)]
    font = ImageFont.load_default()
    monkeypatch.setattr(ImageFont, "truetype", lambda *args, **kwargs: font)
    drawn: list[str] = []
    original_text = ImageDraw.ImageDraw.text

    def capture_text(self: ImageDraw.ImageDraw, xy: tuple[float, float], text: str, **kwargs: object) -> None:
        drawn.append(text)
        original_text(self, xy, text, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", capture_text)
    processed, timestamps = overlay_text(
        images,
        2.0,
        source_frames_indices=[0, 10, 35],
        source_fps=30.0,
    )
    assert timestamps == [0.0, 0.3, 1.2]
    assert drawn == ["0.00s", "0.30s", "1.20s"]
    assert all(image.size == (64, 92) for image in processed)


@pytest.mark.parametrize(
    "indices,source_fps,match",
    [
        ([0], None, "both"),
        (None, 30.0, "both"),
        ([0, 1], 30.0, "one source index"),
        ([0], 0.0, "positive finite"),
        ([0], float("nan"), "positive finite"),
    ],
)
def test_timestamp_rejects_inconsistent_source_metadata(
    indices: list[int] | None,
    source_fps: float | None,
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        overlay_text([Image.new("RGB", (64, 64))], 2.0, source_frames_indices=indices, source_fps=source_fps)


def test_overlay_only_augmentor_uses_framewise_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    images = [Image.new("RGB", (64, 64)) for _ in range(4)]
    observed: list[list[float]] = []

    def capture_overlay(*args: object, **kwargs: object) -> tuple[list[Image.Image], list[float]]:
        output, timestamps = overlay_text(*args, **kwargs)
        observed.append(timestamps)
        return output, timestamps

    monkeypatch.setattr(
        "cosmos_framework.datasets.generator.augmentors.reasoner.timestamp_without_augment_message.overlay_text",
        capture_overlay,
    )
    conversation = [{"role": "assistant", "content": "Keep the original target."}]
    sample = {
        "__url__": SimpleNamespace(root="temporal-test"),
        "media": {
            "video": {"videos": images, "fps": 2.0, "source_frames_indices": [0, 20, 39, 59], "source_fps": 30.0}
        },
        "conversation": conversation,
    }
    augmentor = TimeStampWithoutAugmentMessage(
        urls_needs_timestamp=["temporal-test"],
        processor=SimpleNamespace(name="Qwen/Qwen3.5-27B", merge_size=2),
    )
    assert augmentor(sample) is sample
    assert sample["conversation"] is conversation
    assert observed == [[0.0, 0.7, 1.3, 2.0]]


@pytest.mark.parametrize("family", ["generator.augmentors.reasoner", "reasoner.augmentors"])
@pytest.mark.parametrize(
    "module_name,class_name",
    [
        ("timestamp", "TimeStamp"),
        ("timestamp_without_end_time", "TimeStampWithoutEndTime"),
        ("timestamp_with_subject_tracking", "TimeStampWithSubjectTracking"),
        ("format_describe_anything", "FormatDescribeAnything"),
    ],
)
@pytest.mark.parametrize(
    "reasoning_kind", ["separate", "structured", "embedded", "empty_default", "empty_prefix", "orphan_prefix"]
)
def test_json_target_rewriters_reject_reasoning_before_mutation(
    family: str, module_name: str, class_name: str, reasoning_kind: str
) -> None:
    module = importlib.import_module(f"cosmos_framework.datasets.{family}.{module_name}")
    options: dict[str, Any] = {"urls_needs_timestamp": ["target"]}
    if module_name != "format_describe_anything":
        options["processor"] = SimpleNamespace(name="example/Qwen3-VL-8B", merge_size=2)
    augmentor = getattr(module, class_name)(**options)
    assistant: dict[str, Any] = {"role": "assistant", "content": '[{"start":0.4,"end":0.6,"caption":"Walk"}]'}
    if reasoning_kind == "empty_default":
        formatted = PromptFormat()({"texts": [assistant | {"reasoning_content": ""}]})
        assert formatted is not None
        assistant = formatted["conversation"][0]
    elif reasoning_kind == "empty_prefix":
        assistant["content"] = "<think></think>\\n<think>Reasoning</think>" + assistant["content"]
    elif reasoning_kind == "orphan_prefix":
        assistant["content"] = "</think>\\n" + assistant["content"]
    elif reasoning_kind == "embedded":
        assistant["content"] = [
            {"type": "text", "text": "<think>The event is at 0.4–0.6.</think>" + assistant["content"]}
        ]
    else:
        assistant["reasoning_content"] = (
            [{"type": "text", "text": "The event is at 0.4–0.6."}]
            if reasoning_kind == "structured"
            else "The event is at 0.4–0.6."
        )
    conversation = [{"role": "user", "content": [{"type": "text", "text": "Describe"}]}, assistant]
    original = copy.deepcopy(conversation)
    # The guard must run before media mutation or JSON parsing.
    sample = {"__url__": SimpleNamespace(root="target"), "conversation": conversation, "media": {}}
    assert augmentor(sample) is None
    assert conversation == original
    # A nonmatching dataset is unaffected even if it carries reasoning.
    sample["__url__"] = SimpleNamespace(root="unrelated")
    assert augmentor(sample) is sample


@pytest.mark.parametrize("family", ["generator.augmentors.reasoner", "reasoner.augmentors"])
@pytest.mark.parametrize("subject_tracking", [False, True])
def test_json_target_rewriters_keep_reasoning_free_samples(
    monkeypatch: pytest.MonkeyPatch, family: str, subject_tracking: bool
) -> None:
    name = "timestamp_with_subject_tracking" if subject_tracking else "format_describe_anything"
    module = importlib.import_module(f"cosmos_framework.datasets.{family}.{name}")
    options: dict[str, Any] = {"urls_needs_timestamp": ["target"]}
    if subject_tracking:
        options.update(processor=SimpleNamespace(), output_format="temporal_caption_subject")
        monkeypatch.setattr(module, "overlay_text", lambda *args, **kwargs: (args[0], [0.0, 1.0]))
    else:
        options["output_format"] = "caption_one_object"
    cls = module.TimeStampWithSubjectTracking if subject_tracking else module.FormatDescribeAnything
    sample = {
        "__url__": SimpleNamespace(root="target"),
        "media": {"video": {"videos": [], "fps": 1.0}},
        "conversation": [
            {"role": "user", "content": [{"type": "text", "text": "Describe"}]},
            {
                "role": "assistant",
                "content": '[{"subject_id":"0","category":"person","start":0.4,"end":0.6,"caption":"Walk"}]',
                "reasoning_content": "",
            },
        ],
    }
    assert cls(**options)(sample) is sample
    assert sample["conversation"][-1]["content"] == "Walk"


@pytest.mark.parametrize(
    "module_name,class_name",
    [
        ("timestamp", "TimeStamp"),
        ("timestamp_without_end_time", "TimeStampWithoutEndTime"),
        ("timestamp_with_subject_tracking", "TimeStampWithSubjectTracking"),
    ],
)
def test_source_pts_configuration_error_is_not_hidden_by_reasoning(module_name: str, class_name: str) -> None:
    from cosmos_framework.data.reasoner.processors.source_video_timing import SOURCE_VIDEO_TIMING_KEY

    module = importlib.import_module(
        f"cosmos_framework.datasets.generator.augmentors.reasoner.{module_name}"
    )
    sample = {
        "__url__": SimpleNamespace(root="target"),
        "media": {"video": {SOURCE_VIDEO_TIMING_KEY: {}}},
        "conversation": [{"role": "assistant", "content": "[]", "reasoning_content": "reason"}],
    }
    with pytest.raises(ValueError, match="source_pts does not support"):
        getattr(module, class_name)(urls_needs_timestamp=["target"])(sample)
