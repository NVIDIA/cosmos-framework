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

"""Compact structured AV captions and align ROI metadata with the sampled window."""

import json
import random
from typing import Any

from cosmos_framework.data.generator.caption_roi import prepare_caption_roi_metadata

STRUCTURED_JSON_MARKER: str = "STRUCTURED_JSON:"


def format_structured_caption(caption: str) -> str:
    """Compact valid JSON; preserve captions with unusable annotations unchanged."""
    prose, marker, payload = caption.partition(STRUCTURED_JSON_MARKER)
    if not marker:
        return caption
    # Parse rather than removing whitespace globally: spaces inside descriptions matter.
    try:
        structured = json.loads(payload)
    except json.JSONDecodeError:
        # Keep the training caption. The ROI parser skips malformed annotations.
        return caption
    return prose + marker + " " + json.dumps(structured, ensure_ascii=False, separators=(",", ":"))


class StructuredCaptionTransform:
    """Compact every camera caption before tokenization.

    Insert before duration/resolution decorators, while the annotation JSON is
    still the last section of each caption. CFG dropout remains downstream.
    """

    def __call__(self, data_dict: dict[str, Any]) -> dict[str, Any]:
        captions = data_dict["ai_caption"]
        if not isinstance(captions, list) or not all(isinstance(caption, str) for caption in captions):
            raise TypeError("Structured-caption transforms require separate per-view text captions.")
        # Preserve the augmentation RNG position of the existing compact-caption runs.
        random.random()
        data_dict["ai_caption"] = [format_structured_caption(caption) for caption in captions]
        if "caption_auxiliary" in data_dict:
            metadata = json.loads(data_dict["caption_auxiliary"])
            for view, caption in zip(metadata["views"], data_dict["ai_caption"], strict=True):
                view["caption"] = caption
            data_dict["caption_auxiliary"] = json.dumps(metadata)
        return data_dict


class FinalizeCaptionAuxiliary:
    """Finalize camera-local boxes/spans and the sampled sensor-window offset."""

    def __call__(self, data_dict: dict[str, Any]) -> dict[str, Any]:
        metadata = json.loads(data_dict["caption_auxiliary"])
        first_frame = int(data_dict["frame_indices"][0])
        for view in metadata["views"]:
            view["time_offset_s"] += (first_frame - view.pop("source_frame_start")) / view.pop("source_fps")
            view["roi_annotations"] = prepare_caption_roi_metadata(
                view["caption"], tuple(view.pop("original_hw")), tuple(view.pop("target_hw"))
            )
        data_dict["caption_auxiliary"] = json.dumps(metadata)
        return data_dict
