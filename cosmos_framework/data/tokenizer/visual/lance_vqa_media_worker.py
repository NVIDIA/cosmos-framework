# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Isolated exact-range transport for tokenizer Lance VQA media.

The unified tokenizer initializes CUDA, NCCL, and a large model before its
first VQA sample. Both botocore and a second in-process Rust HTTP runtime can
then stop making progress even though the same request is healthy from a clean
process. This deliberately small worker owns no CUDA or distributed state. It
uses the Rust object-store implementation already used by Lance and exchanges
validated requests with the trainer over a private inherited socket.
"""

from __future__ import annotations

import time
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

import obstore

from cosmos_framework.runtime.io.tokenizer.uniae_media import build_vqa_object_store


def _require_nonempty_string(request: dict[str, Any], key: str) -> str:
    """Return one required non-empty request string."""
    value = request.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"VQA media worker request requires non-empty {key!r}.")
    return value


def _read_request(
    request: dict[str, Any],
    *,
    creds_path: Path,
) -> tuple[bytes, float, float]:
    """Execute one request with a fresh store and return phase timings."""
    if request.get("operation") != "read":
        raise ValueError(f"Unsupported VQA media worker operation {request.get('operation')!r}.")
    bucket = _require_nonempty_string(request, "bucket")
    key = _require_nonempty_string(request, "key")
    build_started = time.perf_counter()
    store = build_vqa_object_store(creds_path, bucket)
    build_seconds = time.perf_counter() - build_started
    start = request.get("start")
    length = request.get("length")
    read_started = time.perf_counter()
    if start is None and length is None:
        payload = bytes(obstore.get(store, key).bytes())
        return payload, build_seconds, time.perf_counter() - read_started
    if not isinstance(start, int) or isinstance(start, bool) or start < 0:
        raise ValueError(f"VQA media worker start must be a nonnegative integer, got {start!r}.")
    if not isinstance(length, int) or isinstance(length, bool) or length <= 0:
        raise ValueError(f"VQA media worker length must be a positive integer, got {length!r}.")
    payload = bytes(obstore.get_range(store, key, start=start, length=length))
    return payload, build_seconds, time.perf_counter() - read_started


def serve_vqa_media_requests(connection: Connection, creds_path: Path) -> None:
    """Serve requests until the parent closes the private channel or asks to stop."""
    request_index = 0
    try:
        while True:
            try:
                message = connection.recv()
            except EOFError:
                return
            if not isinstance(message, dict):
                connection.send({"ok": False, "error_type": "TypeError", "error": "Request must be a dictionary."})
                continue
            if message.get("operation") == "shutdown":
                return
            request_index += 1
            request_started = time.perf_counter()
            try:
                payload, build_seconds, read_seconds = _read_request(message, creds_path=creds_path)
                connection.send(
                    {
                        "ok": True,
                        "payload": payload,
                        "request_index": request_index,
                        "timing_seconds": {
                            "build_store": build_seconds,
                            "read_object": read_seconds,
                            "total": time.perf_counter() - request_started,
                        },
                    }
                )
            except Exception as error:
                connection.send(
                    {
                        "ok": False,
                        "error_type": type(error).__name__,
                        "error": str(error),
                        "request_index": request_index,
                        "elapsed_seconds": time.perf_counter() - request_started,
                    }
                )
    finally:
        connection.close()
