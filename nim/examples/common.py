# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Dependency-free primitives shared by the directly editable examples."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any


DEFAULT_TIMEOUT_SECONDS = 30 * 60
SERVER_URL = "http://localhost:18000"


class ExampleRequestError(RuntimeError):
    """An expected failure while preparing or running a local example."""


def media_to_data_url(path: Path) -> str:
    """Read a supported local image or video and return a base64 data URL."""
    mime_types = {
        ".jpeg": "image/jpeg",
        ".jpg": "image/jpeg",
        ".mp4": "video/mp4",
        ".png": "image/png",
        ".webp": "image/webp",
    }
    path = path.resolve()
    if not path.is_file():
        raise ExampleRequestError(f"Media file does not exist: {path}")
    mime_type = mime_types.get(path.suffix.lower())
    if mime_type is None:
        supported = ", ".join(sorted(mime_types))
        raise ExampleRequestError(
            f"Unsupported media type {path.suffix or '<none>'}; use one of: {supported}"
        )
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def json_bytes(value: Any) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")


def write_json(path: Path, value: Any) -> None:
    path.write_bytes(json_bytes(value))


def summarize_data_urls(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: summarize_data_urls(item) for key, item in value.items()}
    if isinstance(value, list):
        return [summarize_data_urls(item) for item in value]
    if isinstance(value, str) and value.startswith("data:") and ";base64," in value:
        header, encoded = value.split(",", 1)
        approximate_bytes = len(encoded.rstrip("=")) * 3 // 4
        return f"<{header},... {approximate_bytes} bytes>"
    return value
