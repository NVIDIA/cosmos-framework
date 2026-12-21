# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Media references inside a stored agent trace (since ``posttrain.agent-trace.v7``): one owner for writer and readers.

A trajectory stores each media object once under ``media/``: a request's original bytes (``<sha>.source``), its
decoded array (``<sha>.npy``) and each processed item (``<sha>.mm``, vLLM's msgpack encoding of one
``MultiModalKwargsItem``). JSON that would repeat them refers to them instead:

- ``features.kwargs_refs[modality][i]`` is ``{"path": "media/<sha>.mm", "sha256": ..., "size": ...}``, parallel to
  ``features.mm_hashes``; v6 inlined the same bytes as base64 in ``features.kwargs_data``;
- a string of the client request, the normalized chat or a segment's messages whose base64 payload decodes to a
  stored original becomes ``{"$media": {"object": "media/<sha>.source", "prefix": ..., "sha256": ...}}``. The
  string is ``prefix + base64(object)``, checked against ``sha256`` of the whole string, so it restores exactly.
  A string whose base64 does not re-encode identically stays inline. A client object that itself has the single key
  ``$media`` is stored escaped, ``{"$media": {"literal": <its value>}}``, and restores as written.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
from collections.abc import Callable, Mapping
from pathlib import Path

from cosmos_framework.posttrain.roles.rollout.serving.types import JsonObject, JsonValue

MEDIA_REF = "$media"
LITERAL = "literal"
# Media payloads are kilobytes or more; shorter strings are never worth a reference.
_SHORTEST = 1024


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _reference(text: str, sources: Mapping[str, str]) -> JsonObject | None:
    if len(text) < _SHORTEST:
        return None
    prefix, payload = "", text
    if text.startswith("data:"):
        head, separator, payload = text.partition(",")
        if not separator or not head.endswith(";base64"):
            return None
        prefix = head + separator
    try:
        data = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError):
        return None
    path = sources.get(_sha256(data))
    if path is None or base64.b64encode(data).decode("ascii") != payload:
        return None
    return {MEDIA_REF: {"object": path, "prefix": prefix, "sha256": _sha256(text.encode())}}


def externalize(value: JsonValue, sources: Mapping[str, str]) -> JsonValue:
    """``value`` with every media string whose decoded bytes are a stored original replaced by its reference, and
    every client object shaped like a reference escaped, so ``restore`` returns ``value`` exactly.

    ``sources`` maps the SHA-256 of an original's bytes to its path in the trajectory.
    """

    def replace(item: JsonValue) -> JsonValue:
        if isinstance(item, str):
            return (_reference(item, sources) if sources else None) or item
        if isinstance(item, list):
            return [replace(element) for element in item]
        if isinstance(item, dict):
            if set(item) == {MEDIA_REF}:
                return {MEDIA_REF: {LITERAL: replace(item[MEDIA_REF])}}
            return {key: replace(element) for key, element in item.items()}
        return item

    return replace(value)


def trajectory_reader(directory: Path) -> Callable[[str], bytes]:
    """Read a file a trace refers to, refusing paths outside the trajectory."""
    root = directory.resolve()

    def read(relative: str) -> bytes:
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"trace reference {relative!r} leaves the trajectory {directory}")
        return path.read_bytes()

    return read


def restore(value: JsonValue, read: Callable[[str], bytes]) -> JsonValue:
    """``value`` with every ``$media`` reference replaced by the exact string it stands for, and every escaped
    client object as the client wrote it."""
    if isinstance(value, dict):
        if set(value) == {MEDIA_REF}:
            reference = value[MEDIA_REF]
            if set(reference) == {LITERAL}:
                return {MEDIA_REF: restore(reference[LITERAL], read)}
            text = reference["prefix"] + base64.b64encode(read(reference["object"])).decode("ascii")
            if _sha256(text.encode()) != reference["sha256"]:
                raise ValueError(f"media reference {reference['object']} does not restore its recorded string")
            return text
        return {key: restore(item, read) for key, item in value.items()}
    if isinstance(value, list):
        return [restore(item, read) for item in value]
    return value


def processed_items(features: Mapping[str, JsonValue], read: Callable[[str], bytes]) -> dict[str, list[bytes]]:
    """Each modality's processed items as vLLM msgpack bytes: v7 objects, checked, or v6 inline base64."""
    references = features.get("kwargs_refs")
    if references is not None:
        items: dict[str, list[bytes]] = {}
        for modality, refs in references.items():
            items[modality] = []
            for ref in refs:
                data = read(ref["path"])
                if len(data) != ref["size"] or _sha256(data) != ref["sha256"]:
                    raise ValueError(f"processed media object {ref['path']} is missing bytes or changed")
                items[modality].append(data)
        return items
    return {
        modality: [base64.b64decode(item) for item in encoded]
        for modality, encoded in (features.get("kwargs_data") or {}).items()
    }
