# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""The minimal RL export: shared selection/projection rules for serving and saved-trace validation."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import cast

from cosmos_framework.posttrain.roles.rollout.serving.types import JsonObject

# The export of a trace whose requests record ``weight_version_spans``: they stay required, as in the full trace.
RL_TRACE_PROTOCOL = "posttrain.agent-trace.rl.v2"
# Exports written before the spans: each request ran under its session's admitted version.
SPANLESS_RL_TRACE_PROTOCOL = "posttrain.agent-trace.rl.v1"


def input_requests(trace: JsonObject) -> set[str]:
    """Keep each segment's final prompt and sampled refusals, including when no routing was requested."""
    last: dict[str, str] = {}
    failed: set[str] = set()
    for record in trace["requests"]:
        if record["status"] == "completed":
            last[record["segment_id"]] = record["request_id"]
        elif record["status"] == "failed" and record["output_token_ids"]:
            failed.add(record["request_id"])
    if set(last) != set(trace["segments"]):
        raise ValueError("RL export segment inventory differs from completed generations")
    return set(last.values()) | failed


def image_occurrences(data: JsonObject) -> Iterator[tuple[dict, dict]]:
    """The same ordered image references drive both the RL input and the archive's payload inventory."""
    # Session.begin materializes this list from the renderer's MediaOccurrence records.
    for item in cast(list[dict], data["media"]):
        if item["modality"] == "image":
            decoded = item["artifacts"].get("decoded")
            if not isinstance(decoded, dict):
                raise ValueError("Missing decoded image for the strict vLLM teacher")
            yield item, decoded


def training_input(data: JsonObject, *, decoded_images: bool = False) -> JsonObject:
    """The prompt, processed inputs and, only for teachers that reprocess them, decoded image pixels."""
    features = data["features"]
    if features is not None and features.get("kwargs_refs") is not None:
        features = {
            **features,
            "kwargs_refs": {
                modality: [
                    {
                        **ref,
                        "path": "media/" + Path(ref["path"]).name,
                    }
                    if "tq" not in ref
                    else ref
                    for ref in refs
                ]
                for modality, refs in features["kwargs_refs"].items()
            },
        }
    result = {"token_ids": data["token_ids"], "features": features}
    if decoded_images:
        result["media"] = [
            {
                "modality": "image",
                "message_index": item["message_index"],
                "part_index": item["part_index"],
                "artifacts": {"decoded": ref if "tq" in ref else {**ref, "path": "media/" + Path(ref["path"]).name}},
            }
            for item, ref in image_occurrences(data)
        ]
    return result


def training_segment(segment: JsonObject) -> JsonObject:
    if not len(segment["token_ids"]) == len(segment["loss_mask"]) == len(segment["token_logprobs"]):
        raise ValueError(f"segment {segment['segment_id']}: misaligned token, mask and probability arrays")
    return {key: value for key, value in segment.items() if key not in {"messages", "tools"}}


def training_trace(trace: JsonObject) -> JsonObject:
    """Retain sampling, identity, lineage and request/event attribution (`origin`, `events`); omit human-readable replies and raw media."""
    return {
        **trace,
        "protocol": RL_TRACE_PROTOCOL,
        "events": [
            {
                **{key: value for key, value in event.items() if key == "timestamp"},
                "extra": {
                    key: value
                    for key, value in (event.get("extra") or {}).items()
                    if key in {"event_type", "response_id"}
                },
            }
            for event in trace.get("events", [])
        ],
        "requests": [
            {**{key: value for key, value in record.items() if key not in {"reply", "media"}}, "media": []}
            for record in trace["requests"]
        ],
    }
