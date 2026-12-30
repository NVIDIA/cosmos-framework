# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Proxy request failures use vLLM's error schema, so clients classify context overflow, and a failed generation
names its reason."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator

import httpx
import pytest

from cosmos_framework.posttrain.roles.rollout.serving.proxy import UpstreamError, _generation_failure
from cosmos_framework.posttrain.tests.helpers.proxy_errors import VLLM_MESSAGE, overflowing_proxy

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.fixture
def base_url() -> Iterator[str]:
    with overflowing_proxy() as url:
        yield url


def test_openai_endpoints_use_vllm_error_schema(base_url: str) -> None:
    for path in ("/v1/chat/completions", "/v1/responses"):
        response = httpx.post(base_url + path, json={"model": "served-model"})
        assert response.status_code == 400
        assert response.json() == {
            "error": {"message": VLLM_MESSAGE, "type": "BadRequestError", "param": "input_tokens", "code": 400}
        }


def test_messages_endpoint_uses_vllm_anthropic_error_schema(base_url: str) -> None:
    response = httpx.post(base_url + "/v1/messages", json={"model": "served-model"})
    assert response.status_code == 400
    assert response.json() == {"type": "error", "error": {"type": "BadRequestError", "message": VLLM_MESSAGE}}


VLLM_REFUSAL = b'{"error": {"message": "engine refused", "type": "BadRequestError", "param": null, "code": 400}}'


@pytest.mark.parametrize(
    ("error", "status", "error_type", "reason", "upstream_status"),
    [
        (UpstreamError.from_response(400, VLLM_REFUSAL), 400, "BadRequestError", "upstream_rejected", 400),
        # vLLM 0.30 refuses most of a streaming generation inside its stream, after its own 200: the record's code.
        (
            UpstreamError.from_record({"message": "refused", "code": 400}),
            400,
            "BadRequestError",
            "upstream_rejected",
            400,
        ),
        (UpstreamError.from_response(500, b"boom"), 500, "InternalServerError", "upstream_error", 500),
        (UpstreamError("stream ended without a terminal record"), 502, "InternalServerError", "upstream_error", None),
        (httpx.ConnectError("refused"), 503, "InternalServerError", "upstream_unavailable", None),
        (httpx.ReadTimeout("no headers"), 503, "InternalServerError", "upstream_timeout", None),
        (asyncio.CancelledError(), 499, "InternalServerError", "client_disconnected", None),
        (RuntimeError("bug"), 502, "InternalServerError", "internal_error", None),
    ],
    ids=["rejected", "rejected-in-stream", "vllm-error", "no-terminal", "unreachable", "timeout", "cancelled", "bug"],
)
def test_a_failed_generation_names_its_reason_and_vllm_status(
    error: BaseException, status: int, error_type: str, reason: str, upstream_status: int | None
) -> None:
    for committed in (False, True):
        failure = _generation_failure(error, committed=committed)
        assert (failure.status, failure.error_type) == (status, error_type)
        assert failure.fields == {"reason": reason, "upstream_status": upstream_status, "committed": committed}
