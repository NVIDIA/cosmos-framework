# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Minimal pure messages+tools SFT export for serving and saved-trace validation."""

from __future__ import annotations

import copy

from cosmos_framework.posttrain.roles.rollout.serving.protocols import reasoning_text, tool_arguments
from cosmos_framework.posttrain.roles.rollout.serving.trace_refs import MEDIA_REF
from cosmos_framework.posttrain.roles.rollout.serving.types import JsonObject, JsonValue

SFT_TRACE_PROTOCOL = "posttrain.agent-trace.sft.v1"
SFT_SEGMENT_KEYS = ("segment_id", "parent_request_id", "requests", "status", "split_reason", "messages", "tools")
_RETRY_MARKERS = frozenset({"superseded", "replayed"})


def _leading(value: JsonObject, keys: tuple[str, ...]) -> JsonObject:
    return {**{key: value[key] for key in keys if key in value}, **value}


def contains_externalized_media_ref(value: object) -> bool:
    """Return True if any nested mapping is an externalized ``$media`` reference."""
    if isinstance(value, dict):
        if set(value) == {MEDIA_REF}:
            return True
        return any(contains_externalized_media_ref(item) for item in value.values())
    if isinstance(value, list):
        return any(contains_externalized_media_ref(item) for item in value)
    return False


def sft_message(message: JsonObject, *, allow_partial_arguments: bool = False) -> JsonObject:
    """Normalize one conversation turn for ``posttrain.agent-trace.sft.v1`` without media externalization."""
    copied: JsonObject = copy.deepcopy(message)
    has_reasoning = "reasoning" in copied or "reasoning_content" in copied
    reasoning = reasoning_text(copied) if has_reasoning else ""
    copied.pop("reasoning", None)
    copied.pop("reasoning_content", None)
    if has_reasoning:
        copied["reasoning_content"] = reasoning
    if (
        copied.get("content") is None
        and copied.get("role") == "assistant"
        and (has_reasoning or copied.get("tool_calls"))
    ):
        copied["content"] = ""

    if isinstance(copied.get("content"), list):
        copied["content"] = [
            _leading(part, ("type",)) if isinstance(part, dict) else part for part in copied["content"]
        ]

    if copied.get("tool_calls"):
        normalized_calls: list[JsonValue] = []
        for raw_call in copied["tool_calls"]:  # type: ignore[union-attr]
            if not isinstance(raw_call, dict) or not isinstance(raw_call.get("function"), dict):
                raise ValueError("SFT export tool_calls entries must carry a function object")
            fn = dict(raw_call["function"])
            raw_args = fn.get("arguments")
            if isinstance(raw_args, dict):
                fn["arguments"] = copy.deepcopy(raw_args)
            elif isinstance(raw_args, str):
                parsed = tool_arguments(raw_args)
                if parsed is not None:
                    fn["arguments"] = parsed
                elif allow_partial_arguments:
                    fn["arguments"] = raw_args
                else:
                    raise ValueError(f"completed SFT tool call {fn.get('name')!r} has non-object arguments")
            else:
                raise ValueError(
                    f"SFT tool call {fn.get('name')!r} has unsupported arguments {type(raw_args).__name__}"
                )
            normalized_calls.append(
                {
                    **_leading(raw_call, ("id", "type", "function")),
                    "function": _leading(fn, ("name", "arguments")),
                }
            )
        copied["tool_calls"] = normalized_calls

    return _leading(copied, ("role", "name", "tool_call_id", "content", "reasoning_content", "tool_calls"))


def sft_segment(
    segment: JsonObject,
    chat: JsonObject,
    reply: JsonObject,
    *,
    first_chat: JsonObject | None = None,
    last_finish_reason: str | None = None,
) -> JsonObject:
    """Project one segment to pure ``messages`` + ``tools`` with inline media preserved verbatim."""
    history = [sft_message(msg, allow_partial_arguments=False) for msg in chat["messages"]]  # type: ignore[union-attr]
    final_turn = sft_message(reply, allow_partial_arguments=(last_finish_reason == "length"))
    messages = [*history, final_turn]
    requests = list(segment["requests"])  # type: ignore[arg-type]
    if first_chat is not None:
        prompt_len = len(first_chat["messages"])  # type: ignore[arg-type]
        added_assistants = sum(1 for msg in messages[prompt_len:] if msg.get("role") == "assistant")
        if added_assistants != len(requests):
            raise ValueError(
                f"SFT segment {segment['segment_id']} added {added_assistants} assistant turns for {len(requests)} requests"
            )
    return {
        "segment_id": segment["segment_id"],
        "parent_request_id": segment["parent_request_id"],
        "requests": requests,
        "status": segment["status"],
        "split_reason": segment["split_reason"],
        "messages": messages,
        "tools": copy.deepcopy(chat.get("tools", [])),
    }


def validate_sft_segment_payload(segment: object, where: str) -> None:
    """Validate the structural invariants of a saved ``posttrain.agent-trace.sft.v1`` segment."""
    if not isinstance(segment, dict) or set(segment.keys()) != set(SFT_SEGMENT_KEYS):
        raise ValueError(f"Saved SFT segment {where} keys differ from {SFT_SEGMENT_KEYS}")
    if (
        not isinstance(segment["segment_id"], str)
        or not segment["segment_id"]
        or not isinstance(segment["requests"], list)
        or not segment["requests"]
        or not isinstance(segment["messages"], list)
        or not segment["messages"]
        or not isinstance(segment["tools"], list)
    ):
        raise ValueError(f"Saved SFT segment {where} has invalid identity, requests, messages or tools")
    assistant_count = sum(1 for msg in segment["messages"] if isinstance(msg, dict) and msg.get("role") == "assistant")
    if assistant_count < len(segment["requests"]):
        raise ValueError(
            f"Saved SFT segment {where} has fewer assistant turns ({assistant_count}) than requests ({len(segment['requests'])})"
        )
    if contains_externalized_media_ref(segment["messages"]):
        raise ValueError(f"Saved SFT segment {where} contains externalized $media reference")


def sft_trace(trace: JsonObject) -> JsonObject:
    """Project ``trace.json`` for ``trajectory_parts=['sft']``: retain metadata, sampling, lineage and attribution."""
    requests: list[JsonValue] = []
    for record in trace["requests"]:  # type: ignore[union-attr]
        if not isinstance(record, dict):
            raise ValueError("trace requests must be objects")
        if record.get("status") in _RETRY_MARKERS:
            requests.append(copy.deepcopy(record))
            continue
        output_ids = record.get("output_token_ids")
        projected: JsonObject = {
            key: copy.deepcopy(value)
            for key, value in record.items()
            if key not in {"reply", "media", "output_token_ids", "output_logprobs", "routing"}
        }
        projected["output_tokens"] = (
            len(output_ids) if isinstance(output_ids, list) else int(record.get("output_tokens", 0))  # type: ignore[arg-type]
        )
        projected["media"] = []
        requests.append(projected)
    return {
        **trace,
        "protocol": SFT_TRACE_PROTOCOL,
        "routed_experts": False,
        "events": [
            {
                **{key: value for key, value in event.items() if key == "timestamp"},
                "extra": {
                    key: value
                    for key, value in (event.get("extra") or {}).items()
                    if key in {"event_type", "response_id"}
                },
            }
            for event in trace.get("events", [])  # type: ignore[union-attr]
            if isinstance(event, dict)
        ],
        "requests": requests,
    }
