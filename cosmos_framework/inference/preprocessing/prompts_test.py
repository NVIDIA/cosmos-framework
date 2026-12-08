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

"""The ``Meta:`` caption layout of inference prompts, matching the training augmentors."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from cosmos_framework.inference.preprocessing import prompts

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

DURATION_TEMPLATE = "The video is {duration:.1f} seconds long and is of {fps:.0f} FPS."
RESOLUTION_TEMPLATE = "This video is of {height}x{width} resolution."


def _sample(**over: Any) -> SimpleNamespace:
    fields: dict[str, Any] = dict(
        fps=24,
        num_frames=48,
        aspect_ratio="16,9",
        resolution_template=RESOLUTION_TEMPLATE,
        native_prompt_upsampling=False,
        transfer_hints={},
        multiview=None,
    )
    fields.update(over)
    return SimpleNamespace(**fields)


def test_text_prompt_gets_a_meta_paragraph_with_duration_then_resolution() -> None:
    caption = prompts._format_sample_prompt(
        "A dog runs across a field.", _sample(), h=480, w=832, duration_template=DURATION_TEMPLATE
    )
    assert caption == (
        "A dog runs across a field.\n\nMeta: The video is 2.0 seconds long and is of 24 FPS. "
        "This video is of 480x832 resolution."
    )
    # Without duration metadata, resolution opens the paragraph.
    assert prompts._format_sample_prompt("A dog runs", _sample(), h=480, w=832, duration_template=None) == (
        "A dog runs\n\nMeta: This video is of 480x832 resolution."
    )


def test_json_prompt_with_a_description_becomes_the_natural_language_caption() -> None:
    raw = json.dumps({"description": "A dog runs across a field.", "resolution": {"H": 1, "W": 1}})
    caption = prompts._format_sample_prompt(raw, _sample(), h=480, w=832, duration_template=None)
    assert caption == "A dog runs across a field.\n\nMeta: This video is of 480x832 resolution."
    # A JSON prompt without a description keeps the structured fields.
    structured = prompts._format_sample_prompt(
        json.dumps({"scene": "rain"}), _sample(), h=480, w=832, duration_template=None
    )
    assert json.loads(structured) == {
        "scene": "rain",
        "duration": "2s",
        "fps": 24.0,
        "resolution": {"H": 480, "W": 832},
        "aspect_ratio": "16,9",
    }


def test_empty_caption_stays_empty_like_training() -> None:
    # The metadata augmentors skip an empty caption, e.g. a per-view dropout slot.
    assert prompts._format_sample_prompt("", _sample(), h=480, w=832, duration_template=DURATION_TEMPLATE) == ""


def test_same_mode_negative_prompt_uses_the_meta_paragraph() -> None:
    sample = _sample(
        prompt="A dog runs.",
        negative_prompt="blurry",
        negative_metadata_mode=prompts.NegativeMetadataMode.SAME,
        duration_template=DURATION_TEMPLATE,
        inverse_duration_template="",
        num_outputs=1,
        autoregressive=False,
    )
    data = prompts.get_prompt_sample_data(
        sample, SimpleNamespace(input_caption_key="ai_caption"), h=480, w=832, device=None
    )
    assert data["neg_ai_caption"] == [
        "blurry\n\nMeta: The video is 2.0 seconds long and is of 24 FPS. This video is of 480x832 resolution."
    ]


def test_empty_duration_template_adds_no_empty_meta_paragraph() -> None:
    # A pre-timestamped caption disables duration with an empty template; resolution still opens one paragraph.
    caption = "[0.0s-5.0s]: A robot picks up a red ball."
    assert prompts._format_sample_prompt(caption, _sample(), h=720, w=1280, duration_template="") == (
        caption + "\n\nMeta: This video is of 720x1280 resolution."
    )


@pytest.mark.parametrize(
    ("audio", "expected_audio"),
    [
        ("A bell rings three times.", "\n\nAudio description: A bell rings three times."),
        ("Speech: NA\n\nMusic: A bell rings.", "\n\nSpeech: NA\n\nMusic: A bell rings."),
    ],
)
def test_json_prompt_keeps_its_audio_description_before_the_meta_paragraph(audio: str, expected_audio: str) -> None:
    # Training appends the audio caption (AudioCaptionAppender) before the duration/resolution metadata.
    raw = json.dumps({"description": "A dog runs.", "audio_description": audio})
    assert prompts._format_sample_prompt(raw, _sample(), h=480, w=832, duration_template=None) == (
        f"A dog runs.{expected_audio}\n\nMeta: This video is of 480x832 resolution."
    )


@pytest.mark.parametrize("mode,frames", [(prompts.ModelMode.TEXT2IMAGE, 1), (prompts.ModelMode.TEXT2VIDEO, 48)])
@pytest.mark.parametrize("caption", ["A dog.", '{"description": "A dog.", "scene": "field"}'])
def test_public_text_generation_caption_pair(mode, frames, caption, monkeypatch):
    monkeypatch.setattr(prompts, "_PUBLIC_INFERENCE_CAPTIONS", True)
    sample = _sample(
        model_mode=mode,
        num_frames=frames,
        prompt=caption,
        negative_prompt=None,
        negative_metadata_mode=prompts.NegativeMetadataMode.SAME,
        duration_template=DURATION_TEMPLATE,
        inverse_duration_template=None,
        num_outputs=1,
        autoregressive=False,
    )
    data = prompts.get_prompt_sample_data(
        sample, SimpleNamespace(input_caption_key="ai_caption"), h=480, w=832, device=None
    )
    metadata = (
        "The video is 2.0 seconds long and is of 24 FPS. " if frames > 1 else ""
    ) + "This video is of 480x832 resolution."
    assert data["neg_ai_caption"] == [metadata]
    if caption.startswith("{"):
        expected = json.loads(caption)
        if frames > 1:
            expected.update(duration="2s", fps=24.0)
        expected.update(resolution={"H": 480, "W": 832}, aspect_ratio="16,9")
        assert data["ai_caption"] == [json.dumps(expected)]
    else:
        assert data["ai_caption"] == ["A dog. " + metadata]
