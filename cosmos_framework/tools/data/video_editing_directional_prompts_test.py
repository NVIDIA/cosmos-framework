# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Exercise directional evidence binding and all caption variants."""

import json
from typing import Any

import pytest

from cosmos_framework.tools.data.video_editing_directional_prompts import (
    decode_captions,
    direction_input,
    parse_direction_response,
    text_sha256,
    validate_directional_prompt,
)

pytestmark = [pytest.mark.CPU, pytest.mark.L0]


def directional_fixture() -> tuple[dict[str, Any], str, dict[str, Any]]:
    original = json.dumps(
        {d: {v: f"{d} the red ball ({v})" for v in ("original", "short", "medium", "long")} for d in ("add", "remove")}
    )
    row: dict[str, Any] = {
        "midtrain_instruction": original,
        "midtrain_source_video_uri": "present.mp4",
        "midtrain_edited_video_uri": "removed.mp4",
    }
    payload = json.dumps(
        {
            d: parse_direction_response(
                json.dumps({v: f"{d} only the ball {v}" for v in ("short", "medium", "long")}),
                decode_captions(original)[d]["original"],
            )
            for d in ("add", "remove")
        }
    )
    provenance: dict[str, Any] = {
        "method": "m4_physical_relations_add_remove",
        "template_sha256": "b" * 64,
        "source_version": 1,
        "original_instruction_sha256": text_sha256(original),
        "rewritten_prompt_sha256": text_sha256(payload),
        "direction_source_only_no_target_feedback": True,
        "directions": {
            d: {
                "direction": d,
                "input_video_uri": direction_input(row, d)["midtrain_source_video_uri"],
                "original_direction_sha256": text_sha256(decode_captions(original)[d]["original"]),
                "source_only_no_target_feedback": True,
            }
            for d in ("add", "remove")
        },
    }
    return row, payload, provenance


def test_both_directions_use_their_own_source_and_keep_original_variant() -> None:
    row, payload, provenance = directional_fixture()
    assert direction_input(row, "add")["midtrain_source_video_uri"] == "removed.mp4"
    assert direction_input(row, "remove")["midtrain_source_video_uri"] == "present.mp4"
    assert direction_input(row, "add")["midtrain_edited_video_uri"] == "present.mp4"
    assert row["midtrain_source_video_uri"] == "present.mp4"
    validate_directional_prompt(
        payload,
        row["midtrain_instruction"],
        json.dumps(provenance),
        template_hash="b" * 64,
        source_version=1,
        source_uri="present.mp4",
        edited_uri="removed.mp4",
    )


@pytest.mark.parametrize(
    "fault",
    ["swapped_source", "missing_direction", "wrong_template", "stale_source", "changed_payload", "target_feedback"],
)
def test_invalid_directional_provenance_is_rejected(fault: str) -> None:
    row, payload, provenance = directional_fixture()
    if fault == "swapped_source":
        provenance["directions"]["add"]["input_video_uri"] = "present.mp4"
    if fault == "missing_direction":
        del provenance["directions"]["remove"]
    if fault == "wrong_template":
        provenance["template_sha256"] = "c" * 64
    if fault == "stale_source":
        provenance["source_version"] = 2
    if fault == "changed_payload":
        payload = payload.replace("only", "all")
    if fault == "target_feedback":
        provenance["directions"]["remove"]["source_only_no_target_feedback"] = False
    with pytest.raises(ValueError):
        validate_directional_prompt(
            payload,
            row["midtrain_instruction"],
            json.dumps(provenance),
            template_hash="b" * 64,
            source_version=1,
            source_uri="present.mp4",
            edited_uri="removed.mp4",
        )


@pytest.mark.parametrize("raw", ['{"add":{}}', '{"rewritten_prompt":"Remove a ball"}', '{"add":null,"remove":null}'])
def test_flat_or_partial_captions_are_rejected(raw: str) -> None:
    with pytest.raises(ValueError):
        decode_captions(raw)
