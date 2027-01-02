# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Minimal pure messages+tools SFT export for serving and saved-trace validation."""

from __future__ import annotations

import base64
import copy
import hashlib
import io
import re
from collections.abc import Callable, Iterator
from pathlib import Path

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


def _images(segment: dict) -> Iterator[tuple[int, int, dict, str]]:
    for index, message in enumerate(segment["messages"]):
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for position, part in enumerate(content):
            if not isinstance(part, dict) or part.get("type") != "image_url":
                continue
            source = part.get("image_url")
            url = source.get("url") if isinstance(source, dict) else source
            if not isinstance(url, str) or not url:
                raise ValueError(f"Invalid SFT image at messages[{index}].content[{position}]")
            yield index, position, part, url


def recorded_sft_segment(
    segment: dict,
    inputs: dict[str, dict],
    requests: dict[str, dict],
    read_media: Callable[[str, str], bytes],
    *,
    tq_collection: str | None = None,
    snapshot_media: dict[str, dict] | None = None,
) -> dict:
    """Project the held session, without mutating any evidence a subsequent RL export will read."""
    last = segment["requests"][-1]
    data, record = inputs[last], requests[last]
    messages = list(data["chat"]["messages"])
    # A client may echo only call IDs, edit the tool arguments or omit reasoning. TITO inherited
    # the original generations on append/branch, but not across a fully re-rendered history.
    turn = record
    while turn["split_reason"] in ("append", "branch"):
        parent = turn["parent_request_id"]
        turn = requests[parent]
        index = len(inputs[parent]["chat"]["messages"])
        if index >= len(messages) or messages[index].get("role") != "assistant":
            raise ValueError(f"Missing inherited assistant turn for SFT request {parent}")
        messages[index] = turn["reply"]
    result = sft_segment(
        segment,
        {**data["chat"], "messages": messages},
        record["reply"],
        first_chat=inputs[segment["requests"][0]]["chat"],
        last_finish_reason=record.get("finish_reason"),
    )
    captured = {(m["message_index"], m["part_index"]): m for m in data["media"] if m["modality"] == "image"}
    for index, position, part, url in _images(result):
        if snapshot_media is None and url.startswith("data:"):
            continue
        occurrence = captured.get((index, position))
        if occurrence is None:
            raise ValueError(f"Missing original image for SFT messages[{index}].content[{position}]")
        original = occurrence["artifacts"]["original"]
        if snapshot_media is not None:
            digest = occurrence["source_digest"]
            if original.get("sha256") != digest or not original.get("tq"):
                raise ValueError(f"Missing SFT original at messages[{index}].content[{position}]")
            if url.startswith("data:") and not url.startswith(f"data:{original['mime']};base64,"):
                raise ValueError(f"SFT image MIME differs from capture at messages[{index}].content[{position}]")
            if snapshot_media.setdefault(digest, original) != original:
                raise ValueError("Inconsistent original image references in one SFT recording")
            reference = image_path(digest, original["mime"])
            if isinstance(part["image_url"], dict):
                part["image_url"]["url"] = reference
            else:
                part["image_url"] = reference
            continue
        if tq_collection is not None:
            from cosmos_framework.posttrain.roles.rollout.serving.tq_export import read_sft_original

            raw = read_sft_original(tq_collection, original)
        else:
            raw = read_media(original["path"], original["sha256"])
        if len(raw) != original["size"] or original["sha256"] != occurrence["source_digest"]:
            raise ValueError(f"SFT original image differs from capture at messages[{index}].content[{position}]")
        from PIL import Image

        # Inspect the container only; never decode and re-encode its pixels or fetch the URL again.
        with Image.open(io.BytesIO(raw)) as image:
            mime = Image.MIME.get(image.format or "")
            if not mime:
                raise ValueError(f"Unknown SFT image format at messages[{index}].content[{position}]")
        inline = f"data:{mime};base64," + base64.b64encode(raw).decode("ascii")
        if isinstance(part["image_url"], dict):
            part["image_url"]["url"] = inline
        else:
            part["image_url"] = inline
    return result


_IMAGE_EXTENSIONS = {"image/png": "png", "image/jpeg": "jpg", "image/webp": "webp", "image/gif": "gif"}


def image_path(digest: str, mime: str) -> str:
    """Canonical SFT image name relative to the run's sft_trajectories directory."""
    if (
        not isinstance(digest, str)
        or not re.fullmatch("[0-9a-f]{64}", digest)
        or not isinstance(mime, str)
        or mime not in _IMAGE_EXTENSIONS
    ):
        raise ValueError("Invalid SFT image digest or MIME type")
    return f"media/{digest[:2]}/{digest}.{_IMAGE_EXTENSIONS[mime]}"


def image_mime(raw: bytes) -> str:
    """Inspect the captured image container without decoding or re-encoding its pixels."""
    from PIL import Image

    try:
        with Image.open(io.BytesIO(raw)) as image:
            mime = Image.MIME.get(image.format or "")
    except OSError as exc:
        raise ValueError("Invalid SFT image container") from exc
    if not mime or mime not in _IMAGE_EXTENSIONS:
        raise ValueError("Unsupported SFT image format")
    return mime


def collection_sft_root(collection: Path) -> Path | None:
    """Infer the shared media root only for <run>/collect/<draw>."""
    return collection.parent.parent / "sft_trajectories" if collection.parent.name == "collect" else None


def checked_image_path(sft_root: Path, digest: str, mime: str) -> Path:
    path = sft_root / image_path(digest, mime)
    if any(node.is_symlink() for node in (sft_root, path.parent.parent, path.parent, path)):
        raise ValueError(f"SFT image path contains a symbolic link: {path}")
    return path


def check_image_bytes(raw: bytes, digest: str, mime: str, size: int) -> None:
    if (
        type(size) is not int
        or len(raw) != size
        or hashlib.sha256(raw).hexdigest() != digest
        or image_mime(raw) != mime
    ):
        raise ValueError(f"SFT image size, digest or MIME mismatch: {digest}")


def _verify_sft_image(sft_root: Path, url: str, ref: dict, verified_images: dict[Path, int] | None) -> None:
    digest, mime, size = ref.get("sha256"), ref.get("mime"), ref.get("size")
    if not isinstance(digest, str) or not isinstance(mime, str) or type(size) is not int or size <= 0:
        raise ValueError("Invalid SFT image digest, MIME type or size")
    if url != image_path(digest, mime):
        raise ValueError("SFT image path differs from its recorded digest or MIME type")
    if verified_images is not None and verified_images.get(sft_root / url) == size:
        return
    path = checked_image_path(sft_root, digest, mime)
    if not path.is_file() or path.stat().st_size != size:
        raise ValueError(f"Missing SFT image or size mismatch: {path}")
    check_image_bytes(path.read_bytes(), digest, mime, size)
    if verified_images is not None:
        verified_images[path] = size


def validate_sft_segment_payload(
    segment: object,
    where: str,
    *,
    last_request: dict | None = None,
    sft_root: Path | None = None,
    verified_images: dict[Path, int] | None = None,
) -> None:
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
    if contains_externalized_media_ref(segment["messages"]) or contains_externalized_media_ref(segment["tools"]):
        raise ValueError(f"Saved SFT segment {where} contains externalized $media reference")
    if last_request is None:
        return
    messages = segment["messages"]
    for tool in segment["tools"]:
        function = tool.get("function") if isinstance(tool, dict) else None
        if not isinstance(function, dict) or not isinstance(function.get("name"), str) or not function["name"]:
            raise ValueError(f"Saved SFT segment {where} has an invalid tool definition")
    for index, message in enumerate(messages):
        if not isinstance(message, dict) or message.get("role") not in (
            "system",
            "developer",
            "user",
            "tool",
            "assistant",
        ):
            raise ValueError(f"Invalid SFT message {where} at index {index}")
        if message.get("content") is not None and not isinstance(message["content"], (str, list)):
            raise ValueError(f"Invalid SFT content {where} at index {index}")
        if message["role"] == "tool" and (
            not isinstance(message.get("tool_call_id"), str) or not message["tool_call_id"]
        ):
            raise ValueError(f"Missing SFT tool_call_id {where} at index {index}")
        if "reasoning" in message or (
            "reasoning_content" in message and not isinstance(message["reasoning_content"], str)
        ):
            raise ValueError(f"Invalid SFT reasoning_content {where} at index {index}")
        calls = message.get("tool_calls")
        if calls is not None:
            if message["role"] != "assistant" or not isinstance(calls, list):
                raise ValueError(f"Invalid SFT tool_calls {where} at index {index}")
            partial = index == len(messages) - 1 and last_request.get("finish_reason") == "length"
            for call in calls:
                fn = call.get("function") if isinstance(call, dict) else None
                if (
                    not isinstance(fn, dict)
                    or not isinstance(fn.get("name"), str)
                    or not fn["name"]
                    or not isinstance(fn.get("arguments"), (dict, str) if partial else dict)
                ):
                    raise ValueError(f"Invalid SFT tool call {where} at index {index}")
    if messages[-1]["role"] != "assistant" or "content" not in messages[-1]:
        raise ValueError(f"Missing final SFT assistant content: {where}")
    expected = last_request.get("image_digests")
    images = list(_images(segment))
    if expected is not None and (not isinstance(expected, list) or len(expected) != len(images)):
        raise ValueError(f"SFT image inventory differs from capture: {where}")
    for ordinal, (index, position, _, url) in enumerate(images):
        ref = expected[ordinal] if expected is not None else None
        if expected is not None and (
            not isinstance(ref, dict)
            or type(ref.get("message_index")) is not int
            or type(ref.get("part_index")) is not int
            or ref.get("message_index") != index
            or ref.get("part_index") != position
        ):
            raise ValueError(f"SFT image position differs from capture: {where}")
        if url.startswith("data:"):
            header, _, encoded = url.partition(",")
            if not header.endswith(";base64") or not encoded:
                raise ValueError(f"SFT image is not inline base64: {where}")
            raw = base64.b64decode(encoded, validate=True)
            if ref is not None:
                if hashlib.sha256(raw).hexdigest() != ref.get("sha256"):
                    raise ValueError(f"SFT image bytes differ from capture: {where}")
                if "size" in ref or "mime" in ref:
                    if ref.get("size") != len(raw) or ref.get("mime") != header[5:-7] or image_mime(raw) != ref["mime"]:
                        raise ValueError(f"SFT inline image size or MIME type differs from capture: {where}")
        elif sft_root is None or ref is None:
            raise ValueError(f"SFT image needs a shared root and capture digest: {where}")
        else:
            _verify_sft_image(sft_root, url, ref, verified_images)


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
        # Keep only the original byte digests, never a path into session storage or an RL export.
        images: list[JsonValue] = [
            {"message_index": item["message_index"], "part_index": item["part_index"], "sha256": item["source_digest"]}
            for item in record["media"]
            if item["modality"] == "image"
        ]
        if images:
            projected["image_digests"] = images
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
