# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import json

import pytest
import torch

from cosmos_framework.datasets.generator.augmentors.structured_caption import (
    STRUCTURED_JSON_MARKER,
    FinalizeCaptionAuxiliary,
    StructuredCaptionTransform,
    format_structured_caption,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_compaction_preserves_prose_and_annotation_values() -> None:
    prose = "Camera rig header.\nCAPTION: A blue car passes a Café.\n\n"
    annotations = {
        "dynamic_objects": [{"time_s": 1.5, "description": "Dark blue car, Café sign", "bbox_2d": [20, 30, 40, 50]}],
        "static_objects": [],
    }
    caption = prose + STRUCTURED_JSON_MARKER + "\n" + json.dumps(annotations, indent=2)
    compact = format_structured_caption(caption)
    assert compact == prose + STRUCTURED_JSON_MARKER + " " + json.dumps(
        annotations, ensure_ascii=False, separators=(",", ":")
    )
    assert json.loads(compact.split(STRUCTURED_JSON_MARKER)[1]) == annotations
    assert format_structured_caption(prose) == prose
    malformed = prose + STRUCTURED_JSON_MARKER + "broken"
    assert format_structured_caption(malformed) == malformed


@pytest.mark.parametrize("malformed", [False, True])
def test_caption_metadata_uses_compact_text_and_actual_sensor_window(malformed: bool) -> None:
    caption = 'CAPTION: A car.\nSTRUCTURED_JSON: {"dynamic_objects": [{"description": "A blue car", "time_s": 1, "bbox_2d": [1,2,3,4]}]}'
    if malformed:
        caption = caption[:-1]
    data = {
        "ai_caption": [caption],
        "frame_indices": torch.tensor([9, 12, 15]),  # [T]
        "caption_auxiliary": json.dumps(
            {
                "views": [
                    {
                        "caption": caption,
                        "time_offset_s": 0.1,
                        "source_frame_start": 3,
                        "source_fps": 30.0,
                        "original_hw": [720, 1280],
                        "target_hw": [720, 1280],
                    }
                ]
            }
        ),
    }
    data = StructuredCaptionTransform()(data)
    data = FinalizeCaptionAuxiliary()(data)
    view = json.loads(data["caption_auxiliary"])["views"][0]
    assert view["caption"] == data["ai_caption"][0]
    if malformed:
        assert view["caption"] == caption
    assert view["time_offset_s"] == pytest.approx(0.3)
    assert "source_frame_start" not in view


def test_finalize_crops_boxes_and_keeps_original_caption_spans() -> None:
    caption = 'STRUCTURED_JSON: {"dynamic_objects":[{"description":"A car","time_s":2,"bbox_2d":[250,0,750,500]}]}'
    data = {
        "frame_indices": [30],
        "caption_auxiliary": json.dumps(
            {
                "views": [
                    {
                        "caption": caption,
                        "time_offset_s": 0.0,
                        "source_frame_start": 0,
                        "source_fps": 30.0,
                        "original_hw": [100, 200],
                        "target_hw": [100, 100],
                    }
                ]
            }
        ),
    }
    view = json.loads(FinalizeCaptionAuxiliary()(data)["caption_auxiliary"])["views"][0]
    (obj,) = view["roi_annotations"]["objects"]
    assert obj["bbox_xyxy"] == [0, 0, 1000, 500]
    assert obj["bbox_reference_time_s"] == 2.0 and view["time_offset_s"] == 1.0
    assert caption[slice(*obj["description_char_span"])] == "A car"
    assert caption[slice(*obj["bbox_char_span"])] == "[250,0,750,500]"
