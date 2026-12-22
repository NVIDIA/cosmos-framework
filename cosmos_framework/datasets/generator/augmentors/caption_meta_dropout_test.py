# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Tests for ``CaptionMetaDropout`` and its place in the JSON-caption video pipeline."""

import random
from typing import Any

import pytest

from cosmos_framework.datasets.generator.augmentor_provider import (
    get_video_augmentor_v3_json_caption,
)
from cosmos_framework.datasets.generator.augmentors.caption_meta_dropout import (
    CaptionMetaDropout,
    drop_meta_paragraph,
)

CAPTION = (
    "[0.0s-2.0s]: A dog runs.\n\nSpeech: none.\n\nMeta: The video is 2.0 seconds long and is of 24 FPS. It is 480x832."
)


@pytest.mark.L0
@pytest.mark.CPU
def test_drop_meta_paragraph_removes_only_the_final_paragraph() -> None:
    assert drop_meta_paragraph(CAPTION) == "[0.0s-2.0s]: A dog runs.\n\nSpeech: none."
    assert drop_meta_paragraph("No metadata here.") == "No metadata here."
    assert drop_meta_paragraph("Meta: inline is kept.") == "Meta: inline is kept."


@pytest.mark.L0
@pytest.mark.CPU
def test_caption_meta_dropout_applies_with_its_probability() -> None:
    assert CaptionMetaDropout([], args={"prob": 1.0})({"ai_caption": CAPTION})["ai_caption"] == (
        "[0.0s-2.0s]: A dog runs.\n\nSpeech: none."
    )
    assert CaptionMetaDropout([], args={"prob": 0.0})({"ai_caption": CAPTION})["ai_caption"] == CAPTION
    # Empty captions (classifier-free guidance) stay empty.
    assert CaptionMetaDropout([], args={"prob": 1.0})({"ai_caption": ""})["ai_caption"] == ""
    with pytest.raises(ValueError):
        CaptionMetaDropout([], args={"prob": 1.5})

    augmentor = CaptionMetaDropout([], args={"prob": 0.1})
    # Reseeding the global RNG, as the per-sample augmentation seed does, does not repeat the choice.
    dropped = 0
    for _ in range(20_000):
        random.seed(0)
        dropped += augmentor({"ai_caption": CAPTION})["ai_caption"] != CAPTION
    assert dropped / 20_000 == pytest.approx(0.1, abs=0.01)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("append_audio_caption", [True, False])
def test_pipeline_drops_meta_after_it_is_complete_and_before_tokenization(append_audio_caption: bool) -> None:
    kwargs: dict[str, Any] = dict(
        resolution="480",
        caption_config={"json_field_dropout_rate": 0.0},
        append_duration_fps_timestamps=True,
        append_resolution_info=True,
        append_audio_caption=append_audio_caption,
    )
    assert "caption_meta_dropout" not in get_video_augmentor_v3_json_caption(**kwargs)
    keys = list(get_video_augmentor_v3_json_caption(**kwargs, caption_meta_dropout_prob=0.1))
    position = keys.index("caption_meta_dropout")
    assert keys[position - 1] == "resolution_info"
    assert keys[position + 1] == "text_tokenization"
    assert keys.index("duration_fps_timestamps") < position
    with pytest.raises(ValueError, match="natural_language_caption"):
        get_video_augmentor_v3_json_caption(
            resolution="480",
            caption_config={"json_field_dropout_rate": 0.0},
            natural_language_caption=False,
            caption_meta_dropout_prob=0.1,
        )
