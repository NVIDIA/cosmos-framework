# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Direction-aware M4 request and provenance contract for SAM/SVOR captions."""

import copy
import hashlib
import json
from typing import Any

DIRECTIONS: tuple[str, ...] = ("add", "remove")
VARIANTS: tuple[str, ...] = ("original", "short", "medium", "long")
DIRECTIONAL_PROMPT_COLUMN: str = "upsampled_prompt_add_remove"
DIRECTIONAL_METADATA_COLUMN: str = "upsampled_prompt_add_remove_metadata"


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def decode_captions(raw: str) -> dict[str, dict[str, str]]:
    """Reject partial directions or variants before a loader can sample them."""
    value = json.loads(raw)
    if not isinstance(value, dict) or set(value) != set(DIRECTIONS):
        raise ValueError("Captions require exactly add and remove directions")
    for direction in DIRECTIONS:
        variants = value[direction]
        if not isinstance(variants, dict) or set(variants) != set(VARIANTS):
            raise ValueError(f"Missing caption variants for {direction}")
        if any(not isinstance(text, str) or not text.strip() for text in variants.values()):
            raise ValueError(f"Empty caption variant for {direction}")
    return value


def directional_template(base: dict[str, Any]) -> dict[str, Any]:
    """Retain the M4 policy, replacing only its single-output response contract."""
    request = copy.deepcopy(base)
    previous = 'Return only valid JSON with exactly one string field: {"rewritten_prompt":"the complete editing instruction"}. Do not emit analysis or method labels.'
    replacement = (
        "Return only valid JSON with exactly three nonempty string fields: short, medium, long. "
        "Each is a complete M4 rewrite of the same supplied directional instruction. "
        "Use concise, intermediate and detailed wording respectively without changing the requested edit. "
        "Do not emit analysis, original captions, method labels or the opposite edit direction."
    )
    system = request["messages"][0]["content"]
    if not isinstance(system, str) or system.count(previous) != 1:
        raise ValueError("Unexpected base M4 response contract")
    request["messages"][0]["content"] = system.replace(previous, replacement)
    request["messages"][1]["content"] = []
    return request


def template_sha256(template: dict[str, Any]) -> str:
    return text_sha256(json.dumps(template, sort_keys=True))


def direction_input(row: dict[str, Any], direction: str) -> dict[str, Any]:
    """The removed clip is the ADD input; the object-present clip is REMOVE input."""
    if direction not in DIRECTIONS:
        raise ValueError("Unknown editing direction")
    captions = decode_captions(row["midtrain_instruction"])
    result = dict(row)
    if direction == "add":
        result["midtrain_source_video_uri"], result["midtrain_edited_video_uri"] = (
            row["midtrain_edited_video_uri"],
            row["midtrain_source_video_uri"],
        )
    result["midtrain_instruction"] = captions[direction]["original"]
    return result


def parse_direction_response(raw: str, original: str) -> dict[str, str]:
    value = json.loads(raw)
    if not isinstance(value, dict) or set(value) != {"short", "medium", "long"}:
        raise ValueError("Directional rewrite requires short, medium and long")
    if any(not isinstance(text, str) or not text.strip() for text in value.values()):
        raise ValueError("Directional rewrites must be nonempty strings")
    return {"original": original, **{key: text.strip() for key, text in value.items()}}


def validate_directional_prompt(
    payload: str,
    original: str,
    metadata: str,
    *,
    template_hash: str,
    source_version: int,
    source_uri: str,
    edited_uri: str,
) -> None:
    """Bind both directions to their own input and preserve the original variant."""
    validate_directional_payload(payload, original)
    validate_directional_metadata(
        metadata,
        original,
        template_hash=template_hash,
        source_version=source_version,
        source_uri=source_uri,
        edited_uri=edited_uri,
        payload=payload,
    )


def validate_directional_payload(payload: str, original: str) -> None:
    """Validate present captions even when their provenance has not arrived."""
    captions, baseline = decode_captions(payload), decode_captions(original)
    for direction in DIRECTIONS:
        if captions[direction]["original"] != baseline[direction]["original"]:
            raise ValueError("The original directional caption must be preserved")


def validate_directional_metadata(
    metadata: str,
    original: str,
    *,
    template_hash: str,
    source_version: int,
    source_uri: str,
    edited_uri: str,
    payload: str | None = None,
) -> None:
    """Validate available source bindings; check the payload digest when present."""
    baseline = decode_captions(original)
    provenance = json.loads(metadata)
    expected = {
        "method": "m4_physical_relations_add_remove",
        "template_sha256": template_hash,
        "source_version": source_version,
        "original_instruction_sha256": text_sha256(original),
        "direction_source_only_no_target_feedback": True,
    }
    if not isinstance(provenance, dict) or any(provenance.get(k) != v for k, v in expected.items()):
        raise ValueError("Directional rewrite provenance mismatch")
    digest = provenance.get("rewritten_prompt_sha256")
    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or any(char not in "0123456789abcdef" for char in digest)
        or (payload is not None and digest != text_sha256(payload))
    ):
        raise ValueError("Directional rewrite provenance mismatch")
    directions = provenance.get("directions")
    if not isinstance(directions, dict) or set(directions) != set(DIRECTIONS):
        raise ValueError("Both directional evidence records are required")
    for direction in DIRECTIONS:
        evidence = directions[direction]
        expected_direction = {
            "direction": direction,
            "input_video_uri": edited_uri if direction == "add" else source_uri,
            "original_direction_sha256": text_sha256(baseline[direction]["original"]),
            "source_only_no_target_feedback": True,
        }
        if not isinstance(evidence, dict) or any(evidence.get(k) != v for k, v in expected_direction.items()):
            raise ValueError(f"Directional source binding mismatch for {direction}")
