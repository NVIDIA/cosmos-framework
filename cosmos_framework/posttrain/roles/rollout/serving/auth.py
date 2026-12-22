# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Credential checks shared by the rollout proxy's protocol adapters."""

import os
import secrets
from collections.abc import Mapping
from pathlib import Path

from fastapi import HTTPException, Request
from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send


def credential(path: str) -> str:
    value = Path(path).read_text().strip()
    if not value:
        raise ValueError(f"credential file is empty: {path}")
    return value


def authorize(request: Request, token: str, *other_tokens: str) -> None:
    supplied = request.headers.get("authorization", "")
    if not any(secrets.compare_digest(supplied, "Bearer " + candidate) for candidate in (token, *other_tokens)):
        raise HTTPException(401, "invalid serving credential")


def is_engine_authorized(headers: Mapping[str, str], *, token: str | None = None) -> bool:
    """Verify the private engine Bearer credential shared by vLLM and posttrain middlewares."""
    expected = os.environ["VLLM_API_KEY"] if token is None else token
    return bool(expected) and secrets.compare_digest(headers.get("authorization", ""), "Bearer " + expected)


class EngineControlAuth:
    """vLLM authenticates inference prefixes only. Protect its private mutating and weight-inspection routes."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app
        self.token = os.environ["VLLM_API_KEY"]

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            path = scope["path"]
            private = path in {"/weight_info", "/is_sleeping"} or (
                scope["method"] not in {"GET", "HEAD", "OPTIONS"}
                and not path.startswith(("/v1/", "/v2/", "/inference/", "/cohere/"))
            )
            if private and not is_engine_authorized(Headers(scope=scope), token=self.token):
                await JSONResponse({"error": "invalid engine credential"}, 401)(scope, receive, send)
                return
        await self.app(scope, receive, send)
