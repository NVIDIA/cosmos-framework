# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""JSON wire values shared by agent serving clients."""

from __future__ import annotations

from typing import Literal, TypeAlias

from pydantic import JsonValue

JsonObject: TypeAlias = dict[str, JsonValue]
ClientProtocol: TypeAlias = Literal["chat", "responses", "anthropic"]

SINGLE_TURN_AGENT = "single-turn-grpo"
DIRECT_AGENT = "direct-generate"
SINGLE_TURN_ENDPOINT = "/v1/posttrain/single_turn"
SINGLE_TURN_PROMPTS = "/admin/single_turn/prompts"
DIRECT_GROUPS = "/admin/direct/groups"
SINGLE_TURN_STREAM_HEADER = "X-Posttrain-Single-Turn"
SINGLE_TURN_SIBLINGS_HEADER = "X-Posttrain-Prompt-Siblings"

# The abort reason of a training session whose output would span more than ``serving.max_weight_version_span``
# weight versions: the proxy refuses its calls and the verifier does not grade it.
STALENESS_ABORTED = "staleness_aborted"
TRAJECTORY_PARTS = ("segments", "atif", "requests", "routing", "rl", "sft")


def trajectory_parts(value: object, name: str) -> tuple[str, ...]:
    if (
        not isinstance(value, (list, tuple))
        or any(part not in TRAJECTORY_PARTS for part in value)
        or len(set(value)) != len(value)
    ):
        raise ValueError(f"{name} must list distinct parts from {list(TRAJECTORY_PARTS)}")
    if "rl" in value and set(value) - {"rl", "routing"}:
        raise ValueError(f"{name}: rl replaces segments/requests/atif; only routing may accompany it")
    if "sft" in value and set(value) - {"sft"}:
        raise ValueError(f"{name}: sft replaces segments/requests/atif/rl/routing and must stand alone")
    return tuple(value)
