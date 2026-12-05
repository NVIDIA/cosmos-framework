# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Dependency-free primitives shared by the directly editable examples."""

from __future__ import annotations

import base64
from collections.abc import Callable, Mapping
import json
import tempfile
from pathlib import Path
from typing import Any


ExampleRequest = dict[str, Any] | Callable[[], dict[str, Any]]

DEFAULT_TIMEOUT_SECONDS = 30 * 60
SERVER_URL = "http://localhost:18000"


def new_output_root(parent: Path) -> Path:
    parent.mkdir(parents=True, exist_ok=True)
    attempt = Path(tempfile.mkdtemp(prefix="attempt.", dir=parent))
    print(f"Attempt directory: {attempt}", flush=True)
    return attempt


class ExampleRequestError(RuntimeError):
    """An expected failure while preparing or running a local example."""

    def __init__(self, message: str, *, http_status: int | None = None):
        super().__init__(message)
        self.http_status = http_status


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
    data = path.read_bytes()
    if data.startswith(b"version https://git-lfs.github.com/spec/v1"):
        raise ExampleRequestError(
            f"{path} is a Git LFS pointer. From the cosmos-framework checkout root, "
            'run git lfs pull --include="nim/examples/assets/*" and retry.'
        )
    encoded = base64.b64encode(data).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


class LocalMediaRequests(Mapping[str, dict]):
    """Expose JSON-ready requests while loading only the selected case's files."""

    def __init__(self, templates: dict[str, dict]):
        self.templates = templates

    def __iter__(self):
        return iter(self.templates)

    def __len__(self):
        return len(self.templates)

    def __getitem__(self, case):
        return _inline_media(self.templates[case])


def _inline_media(value):
    if isinstance(value, Path):
        return media_to_data_url(value)
    if isinstance(value, dict):
        return {key: _inline_media(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_inline_media(item) for item in value]
    return value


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


def prepare_request(
    output_dir: Path,
    source: ExampleRequest,
    response_files: tuple[str, ...],
) -> tuple[dict[str, Any], bytes]:
    """Invalidate the previous result before loading any media for this request."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for pattern in ("result.json", "request.json", *response_files):
        for path in output_dir.glob(pattern):
            path.unlink()

    try:
        request = source() if callable(source) else source
        try:
            payload = json_bytes(request)
        except (TypeError, ValueError) as exc:
            raise ExampleRequestError(f"Request is not JSON serializable: {exc}") from exc
        request_path = output_dir / "request.json"
        request_path.write_bytes(payload)
    except Exception as exc:
        write_json(output_dir / "result.json", {"stage": "preparation", "error": str(exc)})
        raise

    print("Request:")
    print(json.dumps(summarize_data_urls(request), indent=2, sort_keys=True))
    print(f"Saved exact request body to {request_path}")
    return request, payload
