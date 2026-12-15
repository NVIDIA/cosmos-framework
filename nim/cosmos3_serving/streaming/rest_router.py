# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""REST access to streaming sessions, with a shorter idle timeout for abandoned clients."""

import json

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from vllm.logger import init_logger

from cosmos3_serving.streaming.http_body import MAX_BODY_BYTES, read_body

from .protocol import (
    MAX_FRAME_BYTES,
    SessionRequest,
    StreamingError,
    decode_base64_frame,
)

logger = init_logger(__name__)

_PREFIX = "/v1/streaming"


def _error(message: str, status_code: int) -> JSONResponse:
    """One error shape for every route, mirroring the WebSocket envelope's
    ``message``/``code`` fields so a client can share error handling."""
    return JSONResponse(
        {"error": {"message": message, "code": status_code}},
        status_code=status_code,
    )


def _require_serving(app: FastAPI):
    serving = getattr(app.state, "openai_serving_streaming", None)
    if serving is None:
        raise StreamingError("streaming API is not enabled (requires a generate model)", 501)
    return serving


async def _frame_bytes(request: Request) -> tuple[bytes, str]:
    """Read raw image bytes or a JSON body with image_b64 and optional text."""
    content_type = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    limit = MAX_BODY_BYTES if content_type == "application/json" else MAX_FRAME_BYTES
    body = await read_body(request, limit)
    if body is None:
        raise StreamingError(f"frame body exceeds {limit} bytes", 413)
    if not body:
        raise StreamingError("empty frame body")

    text = ""
    if content_type == "application/json":
        try:
            payload = json.loads(body)
        except (json.JSONDecodeError, UnicodeDecodeError, RecursionError) as exc:
            raise StreamingError("frame body is not valid JSON") from exc
        if not isinstance(payload, dict) or "image_b64" not in payload:
            raise StreamingError("JSON frame body must carry 'image_b64'")
        encoded = payload["image_b64"]
        text = payload.get("text", "")
        if not isinstance(text, str):
            raise StreamingError("'text' must be a string")
        if not isinstance(encoded, str):
            raise StreamingError("'image_b64' must be a string")
        frame = decode_base64_frame(encoded)
    else:
        frame = body

    if not frame:
        raise StreamingError("empty frame image")
    return frame, text


def attach_rest_router(app: FastAPI) -> None:
    """Attach the REST session routes to ``app``."""

    async def create_session(request: Request) -> JSONResponse:
        try:
            serving = _require_serving(app)
            try:
                payload = await request.json()
            except (json.JSONDecodeError, UnicodeDecodeError, RecursionError) as exc:
                raise StreamingError("request body is not valid JSON") from exc
            req = SessionRequest.model_validate(payload)
            resp = await serving.create_session(
                req, idle_timeout_s=getattr(app.state, "streaming_rest_idle_timeout_s", None)
            )
        except StreamingError as exc:
            return _error(exc.message, exc.status_code)
        except ValueError as exc:
            return _error(f"invalid session config: {exc}", 400)
        return JSONResponse(resp.model_dump(), status_code=201)

    async def push_frame(session_id: str, request: Request) -> JSONResponse:
        try:
            serving = _require_serving(app)
            frame_bytes, text = await _frame_bytes(request)
            resp = await serving.push_frame(session_id, frame_bytes, text=text)
        except StreamingError as exc:
            return _error(exc.message, exc.status_code)
        return JSONResponse(resp.model_dump())

    async def delete_session(session_id: str) -> JSONResponse:
        try:
            serving = _require_serving(app)
            resp = await serving.close_session(session_id)
        except StreamingError as exc:
            return _error(exc.message, exc.status_code)
        return JSONResponse(resp.model_dump())

    app.add_api_route(
        _PREFIX + "/sessions",
        create_session,
        methods=["POST"],
        name="streaming_create_session",
    )
    app.add_api_route(
        _PREFIX + "/sessions/{session_id}/frame",
        push_frame,
        methods=["POST"],
        name="streaming_push_frame",
    )
    app.add_api_route(
        _PREFIX + "/sessions/{session_id}",
        delete_session,
        methods=["DELETE"],
        name="streaming_delete_session",
    )
    logger.info("Streaming REST routes attached at %s/sessions", _PREFIX)
