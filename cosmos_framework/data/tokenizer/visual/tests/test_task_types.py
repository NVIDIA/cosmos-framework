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

"""Tests for fail-closed tokenizer task-family parsing."""

from __future__ import annotations

import pytest

from cosmos_framework.data.tokenizer.visual.task_types import (
    TaskFamily,
    get_task_family,
    normalize_task_type,
    task_type_is,
)

pytestmark = [pytest.mark.L0]


@pytest.mark.parametrize(
    ("task_type", "expected"),
    [
        ("image_rec_p16", TaskFamily.IMAGE_RECONSTRUCTION),
        ("davis_720p_image_rec", TaskFamily.IMAGE_RECONSTRUCTION),
        ("tokenbench_video_rec_480p_fps16", TaskFamily.VIDEO_RECONSTRUCTION),
        ("imagenet_image_text", TaskFamily.IMAGE_TEXT),
        ("s4_vlm_image_vqa_guardrail", TaskFamily.IMAGE_VQA),
        ("rec_tokenbench_fps16_480p", None),
        ("notimage_rec_p16", None),
    ],
)
def test_get_task_family_uses_delimited_exact_markers(task_type: str, expected: TaskFamily | None) -> None:
    assert get_task_family(task_type) is expected


def test_get_task_family_rejects_ambiguous_names() -> None:
    with pytest.raises(ValueError, match="ambiguously matches multiple families"):
        get_task_family("image_vqa_video_rec_p16")


def test_normalize_task_type_accepts_homogeneous_collated_metadata() -> None:
    assert normalize_task_type(["image_vqa_p16", "image_vqa_p16"], default="image_rec") == "image_vqa_p16"
    assert normalize_task_type([], default="image_rec_p16") == "image_rec_p16"


def test_normalize_task_type_rejects_mixed_collated_metadata() -> None:
    with pytest.raises(ValueError, match="mixes task types"):
        normalize_task_type(["image_vqa_p16", "image_caption_p16"], default="image_rec")


def test_normalize_task_type_accepts_uniform_tuple_batch() -> None:
    """Tuple-based collators should use the same uniform-label contract as list-based collators."""
    assert normalize_task_type(("image_vqa_p16", "image_vqa_p16"), default="unknown") == "image_vqa_p16"


def test_task_type_is_uses_validated_family() -> None:
    assert task_type_is("video_rec_720_p16", TaskFamily.VIDEO_RECONSTRUCTION)
    assert not task_type_is("video_rec_720_p16", TaskFamily.IMAGE_RECONSTRUCTION)
