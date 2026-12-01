# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""OpenAI-compatible client helpers for the Cosmos3 Reasoner examples."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from openai import OpenAI, OpenAIError
from openai.types.chat import ChatCompletion
from openai.types.responses import Response as OpenAIResponse

from examples.common import (
    DEFAULT_TIMEOUT_SECONDS,
    SERVER_URL,
    ExampleRequestError,
    json_bytes,
    summarize_data_urls,
    write_json,
)


_EXTRA_BODY_FIELDS = (
    "media_io_kwargs",
    "skip_early_mm_lookup",
    "top_k",
    "structured_outputs",
)


def check_health(server_url: str, *, timeout: float = 10) -> None:
    """Require the readiness endpoint to return a successful response.

    EXAMPLES_HEALTH_PATH selects it for servers without /v1/health/ready.
    """
    url = server_url.rstrip("/") + os.environ.get("EXAMPLES_HEALTH_PATH", "/v1/health/ready")
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            response.read()
    except (OSError, urllib.error.URLError) as exc:
        raise ExampleRequestError(f"Server is not ready at {url}: {exc}") from exc


def _prepare_request_artifacts(
    request_data: dict[str, Any],
    output_name: str,
    outputs_root: Path | None = None,
) -> tuple[Path, bytes]:
    """Validate, serialize, log, and save one example request."""

    if Path(output_name).name != output_name or output_name in {"", ".", ".."}:
        raise ExampleRequestError(
            f"Output name must be one directory name: {output_name!r}"
        )
    if outputs_root is None:
        outputs_root = Path(__file__).resolve().parent / "outputs"
    output_dir = outputs_root / output_name
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        payload = json_bytes(request_data)
    except (TypeError, ValueError) as exc:
        raise ExampleRequestError(f"Request is not JSON serializable: {exc}") from exc
    request_path = output_dir / "request.json"
    request_path.write_bytes(payload)

    print("Request:")
    print(json.dumps(summarize_data_urls(request_data), indent=2, sort_keys=True))
    print(f"Saved exact request body to {request_path}")
    return output_dir, payload


def _error_result(
    output_dir: Path,
    *,
    status: int | None,
    elapsed: float | None,
    error: str,
) -> None:
    result: dict[str, Any] = {"error": error}
    if status is not None:
        result["http_status"] = status
    if elapsed is not None:
        result["elapsed_seconds"] = round(elapsed, 3)
    write_json(output_dir / "result.json", result)


def write_chat_completion_artifacts(
    output_dir: Path,
    response: ChatCompletion,
    *,
    status: int,
    elapsed: float,
) -> dict[str, Any]:
    """Validate and save a typed OpenAI chat completion."""
    if not response.choices:
        raise ExampleRequestError("Chat response has no non-empty 'choices' list")
    first_choice = response.choices[0]
    content = first_choice.message.content
    if not isinstance(content, str):
        raise ExampleRequestError(
            "Chat response choices[0].message has no string content"
        )

    response_data = response.model_dump(mode="json")
    response_path = output_dir / "response.json"
    text_path = output_dir / "response.txt"
    write_json(response_path, response_data)
    text_path.write_text(
        content + ("" if content.endswith("\n") else "\n"),
        encoding="utf-8",
    )

    result: dict[str, Any] = {
        "http_status": status,
        "elapsed_seconds": round(elapsed, 3),
        "text": {"path": text_path.name, "characters": len(content)},
        "response": {"path": response_path.name},
    }
    for key in ("id", "model", "created", "usage"):
        if response_data.get(key) is not None:
            result[key] = response_data[key]
    if first_choice.finish_reason is not None:
        result["finish_reason"] = first_choice.finish_reason
    write_json(output_dir / "result.json", result)
    return result


def write_responses_artifacts(
    output_dir: Path,
    response: OpenAIResponse,
    *,
    status: int,
    elapsed: float,
) -> dict[str, Any]:
    """Validate and save a typed OpenAI Responses API result."""
    content = response.output_text
    if not isinstance(content, str):
        raise ExampleRequestError("Responses API result has no string output_text")

    response_data = response.model_dump(mode="json")
    response_path = output_dir / "response.json"
    text_path = output_dir / "response.txt"
    write_json(response_path, response_data)
    text_path.write_text(
        content + ("" if content.endswith("\n") else "\n"),
        encoding="utf-8",
    )

    result: dict[str, Any] = {
        "http_status": status,
        "elapsed_seconds": round(elapsed, 3),
        "text": {"path": text_path.name, "characters": len(content)},
        "response": {"path": response_path.name},
    }
    for key in ("id", "model", "created_at", "status", "usage"):
        if response_data.get(key) is not None:
            result[key] = response_data[key]
    write_json(output_dir / "result.json", result)
    return result


def prepare_chat_completion_request(
    request_data: dict[str, Any],
) -> dict[str, Any]:
    """Move Cosmos3/vLLM extensions into the OpenAI client's extra body."""

    openai_request = dict(request_data)
    extra_body = {
        key: openai_request.pop(key)
        for key in _EXTRA_BODY_FIELDS
        if key in openai_request
    }
    if extra_body:
        openai_request["extra_body"] = extra_body
    return openai_request


def run_chat_completion_request(
    request_data: dict[str, Any],
    output_name: str,
    *,
    server_url: str = SERVER_URL,
    outputs_root: Path | None = None,
    timeout: float | None = DEFAULT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Run one reasoner request through the OpenAI client and save artifacts."""
    output_dir, _ = _prepare_request_artifacts(
        request_data,
        output_name,
        outputs_root,
    )

    if request_data.get("stream") is True:
        raise ExampleRequestError(
            "Use examples/reasoner_stream.py for streaming requests"
        )

    check_health(server_url)
    openai_request = prepare_chat_completion_request(request_data)

    start = time.perf_counter()
    try:
        with OpenAI(
            base_url=f"{server_url.rstrip('/')}/v1",
            api_key="not-used",
            timeout=timeout,
        ) as client:
            response = client.chat.completions.create(**openai_request)
    except (OpenAIError, TypeError) as exc:
        elapsed = time.perf_counter() - start
        status = getattr(exc, "status_code", None)
        message = f"Reasoner request failed: {exc}"
        _error_result(output_dir, status=status, elapsed=elapsed, error=message)
        raise ExampleRequestError(message) from exc
    elapsed = time.perf_counter() - start

    try:
        result = write_chat_completion_artifacts(
            output_dir,
            response,
            status=200,
            elapsed=elapsed,
        )
    except ExampleRequestError as exc:
        _error_result(output_dir, status=200, elapsed=elapsed, error=str(exc))
        raise
    print(f"Saved response artifacts to {output_dir}")
    return result


def run_responses_request(
    request_data: dict[str, Any],
    output_name: str,
    *,
    server_url: str = SERVER_URL,
    outputs_root: Path | None = None,
    timeout: float | None = DEFAULT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Run one reasoner request through the OpenAI Responses API."""
    output_dir, _ = _prepare_request_artifacts(
        request_data,
        output_name,
        outputs_root,
    )

    if request_data.get("stream") is True:
        raise ExampleRequestError(
            "This example helper supports non-streaming Responses requests only"
        )

    check_health(server_url)
    start = time.perf_counter()
    try:
        with OpenAI(
            base_url=f"{server_url.rstrip('/')}/v1",
            api_key="not-used",
            timeout=timeout,
        ) as client:
            response = client.responses.create(**request_data)
    except (OpenAIError, TypeError) as exc:
        elapsed = time.perf_counter() - start
        status = getattr(exc, "status_code", None)
        message = f"Reasoner Responses API request failed: {exc}"
        _error_result(output_dir, status=status, elapsed=elapsed, error=message)
        raise ExampleRequestError(message) from exc
    elapsed = time.perf_counter() - start

    try:
        result = write_responses_artifacts(
            output_dir,
            response,
            status=200,
            elapsed=elapsed,
        )
    except ExampleRequestError as exc:
        _error_result(output_dir, status=200, elapsed=elapsed, error=str(exc))
        raise
    print(f"Saved response artifacts to {output_dir}")
    return result


def run_streaming_request(
    request_data: dict[str, Any],
    *,
    server_url: str = SERVER_URL,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> str:
    """Print response deltas as they arrive, then print the assembled output."""

    if request_data.get("stream") is not True:
        raise ExampleRequestError("Streaming example requires stream=True")

    check_health(server_url)
    openai_request = prepare_chat_completion_request(request_data)
    parts: list[str] = []
    print("Streamed tokens:")

    try:
        with OpenAI(
            base_url=f"{server_url.rstrip('/')}/v1",
            api_key="not-used",
            timeout=timeout,
        ) as client:
            stream = client.chat.completions.create(**openai_request)
            for chunk in stream:
                if not chunk.choices:
                    continue
                content = chunk.choices[0].delta.content
                if content:
                    print(content, end="", flush=True)
                    parts.append(content)
    except (OpenAIError, TypeError) as exc:
        raise ExampleRequestError(f"Streaming reasoner request failed: {exc}") from exc

    final_output = "".join(parts)
    print("\n\nFinal output:")
    print(final_output)
    return final_output
