# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""One streaming session per WebSocket, with one frame and reply at a time."""

import json
from typing import TYPE_CHECKING

from fastapi import FastAPI, WebSocket
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ValidationError
from starlette.websockets import WebSocketDisconnect, WebSocketState
from vllm.logger import init_logger

from .protocol import (
    MAX_FRAME_BYTES,
    StreamingError,
    WsClosedResponse,
    WsCreatedResponse,
    WsCreateRequest,
    WsDeleteRequest,
    WsErrorResponse,
    WsFrameRequest,
    WsFrameResponse,
    decode_base64_frame,
)
from .serving import OpenAIServingStreaming

if TYPE_CHECKING:
    from vllm.engine.protocol import EngineClient

logger = init_logger(__name__)

_PREFIX = "/v1/streaming"

# WebSocket close codes. 1008 = policy violation, 1011 = internal error.
_CLOSE_POLICY = 1008
_CLOSE_INTERNAL = 1011


async def _send(ws: WebSocket, payload: BaseModel) -> None:
    """Send one JSON envelope, tolerating a client that already vanished."""
    if ws.client_state is not WebSocketState.CONNECTED:
        return
    try:
        await ws.send_text(payload.model_dump_json())
    except (WebSocketDisconnect, RuntimeError):
        # RuntimeError: starlette raises it when the socket closed underneath
        # us. Nothing to report to a client that is already gone.
        logger.debug("streaming ws: send on a closed socket", exc_info=True)


async def _send_error(ws: WebSocket, message: str, code: int, *, fatal: bool = False) -> None:
    await _send(ws, WsErrorResponse(message=message, code=code, fatal=fatal))


def _loads(text: str) -> dict:
    """Parse a client JSON object, reporting malformed input as a protocol error."""
    try:
        decoded = json.loads(text)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise StreamingError(f"message is not valid JSON: {exc}") from exc
    except RecursionError as exc:
        raise StreamingError("message is nested too deeply") from exc
    if not isinstance(decoded, dict):
        raise StreamingError("message must be a JSON object")
    return decoded


async def _read_create(ws: WebSocket) -> WsCreateRequest:
    """Read and validate the mandatory first message."""
    try:
        raw = await ws.receive()
    except (WebSocketDisconnect, RuntimeError) as exc:
        raise WebSocketDisconnect(code=1000) from exc
    if raw.get("type") == "websocket.disconnect":
        raise WebSocketDisconnect(code=raw.get("code", 1000))
    text = raw.get("text")
    if text is None:
        raise StreamingError(
            "the first message must be a JSON text frame with "
            '{"op": "create", ...}; got a binary message'
        )
    decoded = _loads(text)
    op = decoded.get("op", "create")
    if op != "create":
        raise StreamingError(f'the first message must be {{"op": "create", ...}}; got op={op!r}')
    try:
        # ValueError covers StreamingRetentionParams.__post_init__, which
        # pydantic surfaces during model construction.
        return WsCreateRequest(**decoded)
    except (ValidationError, ValueError, TypeError) as exc:
        raise StreamingError(f"invalid session config: {exc}") from exc


async def _next_frame_bytes(ws: WebSocket, frame_format: str) -> tuple[bytes, str] | None:
    """Await the next client message.

    Returns the frame's raw bytes and text, or ``None`` on a close request.
    Raises ``StreamingError`` for a recoverable protocol error (the caller
    reports it and keeps the session alive) and ``WebSocketDisconnect`` when
    the socket is gone.
    """
    raw = await ws.receive()
    if raw.get("type") == "websocket.disconnect":
        raise WebSocketDisconnect(code=raw.get("code", 1000))

    payload = raw.get("bytes")
    if payload is not None:
        if frame_format != "binary":
            raise StreamingError(
                "session negotiated frame_format='base64'; send frames as "
                '{"op": "frame", "image_b64": ...} text messages'
            )
        if len(payload) > MAX_FRAME_BYTES:
            raise StreamingError(f"frame exceeds {MAX_FRAME_BYTES} bytes", status_code=413)
        return payload, ""

    text = raw.get("text")
    if text is None:
        raise StreamingError("received an empty websocket message")
    decoded = _loads(text)

    op = decoded.get("op")
    if op == "delete":
        try:
            WsDeleteRequest(**decoded)
        except (ValidationError, TypeError) as exc:
            raise StreamingError(f"invalid delete: {exc}") from exc
        return None
    if op == "frame":
        if frame_format != "base64":
            raise StreamingError(
                "session negotiated frame_format='binary'; send frames as binary websocket messages"
            )
        try:
            frame_req = WsFrameRequest(**decoded)
        except (ValidationError, TypeError) as exc:
            raise StreamingError(f"invalid frame: {exc}") from exc
        return decode_base64_frame(frame_req.image_b64), frame_req.text
    if op == "create":
        raise StreamingError(
            "this connection already has a session; open another connection for a second session"
        )
    raise StreamingError(f"unknown op {op!r}; expected 'frame' or 'delete'")


async def streaming_ws(websocket: WebSocket) -> None:
    """Drive one streaming caption session for the life of this connection."""
    serving = getattr(websocket.app.state, "openai_serving_streaming", None)
    if serving is None:
        # Accept first: a client reading the close reason needs a completed
        # handshake, and starlette cannot send a policy close before accept.
        await websocket.accept()
        await _send_error(
            websocket,
            "streaming API is not enabled (requires a generate model)",
            501,
            fatal=True,
        )
        await websocket.close(code=_CLOSE_POLICY)
        return

    await websocket.accept()

    session_id: str | None = None
    try:
        try:
            create = await _read_create(websocket)
            created = await serving.create_session(create)
        except StreamingError as exc:
            await _send_error(websocket, exc.message, exc.status_code, fatal=True)
            await websocket.close(code=_CLOSE_POLICY)
            return
        except (ValidationError, ValueError, TypeError) as exc:
            await _send_error(websocket, f"invalid session config: {exc}", 400, fatal=True)
            await websocket.close(code=_CLOSE_POLICY)
            return

        session_id = created.session_id
        await _send(
            websocket,
            WsCreatedResponse(
                session_id=created.session_id,
                model=created.model,
                fps=created.fps,
                retention=created.retention,
                frame_format=create.frame_format,
            ),
        )

        while True:
            try:
                frame_input = await _next_frame_bytes(websocket, create.frame_format)
            except StreamingError as exc:
                # Protocol-level and therefore recoverable: report and keep
                # the session (and its warm KV) alive.
                await _send_error(websocket, exc.message, exc.status_code)
                continue

            if frame_input is None:
                break

            frame_bytes, text = frame_input
            try:
                frame = await serving.push_frame(session_id, frame_bytes, text=text)
            except StreamingError as exc:
                fatal = exc.status_code in (404, 409)
                await _send_error(websocket, exc.message, exc.status_code, fatal=fatal)
                if fatal:
                    # The engine-side session is gone or wedged; a further
                    # frame cannot succeed, so stop rather than spin.
                    await websocket.close(code=_CLOSE_POLICY)
                    return
                continue

            await _send(websocket, WsFrameResponse(**frame.model_dump()))

    except WebSocketDisconnect:
        logger.info("streaming ws disconnected (session=%s)", session_id)
        return
    except Exception:
        logger.exception("streaming ws failed (session=%s)", session_id)
        if websocket.client_state is WebSocketState.CONNECTED:
            await _send_error(websocket, "internal error", 500, fatal=True)
            await websocket.close(code=_CLOSE_INTERNAL)
        return
    finally:
        # Release engine state on deletion, disconnect, failure, or cancellation.
        if session_id is not None:
            frames = 0
            try:
                closed = await serving.close_session(session_id)
            except StreamingError:
                # Already gone: reaped for idleness, or deregistered by its
                # driver-task done-callback. Still owed a terminal envelope --
                # a client that sent `delete` is waiting for exactly one reply
                # and would otherwise hang until its own read timeout.
                logger.debug("streaming ws: session %s already closed", session_id)
            except Exception:
                logger.exception("streaming ws: failed to close session %s", session_id)
            else:
                frames = closed.frames
            await _send(
                websocket,
                WsClosedResponse(session_id=session_id, frames=frames),
            )

    if websocket.client_state is WebSocketState.CONNECTED:
        await websocket.close()


def attach_router(app: FastAPI) -> None:
    """Attach the streaming routes (WebSocket, REST sessions, config) to ``app``."""
    attach_config_route(app)
    app.add_api_websocket_route(_PREFIX + "/ws", streaming_ws, name="streaming_ws")
    logger.info("Streaming WebSocket router attached at %s/ws", _PREFIX)

    from .rest_router import attach_rest_router

    attach_rest_router(app)


def attach_config_route(app: FastAPI) -> None:
    """Expose the active streaming configuration over HTTP."""
    async def config_endpoint() -> JSONResponse:
        serving = getattr(app.state, "openai_serving_streaming", None)
        if serving is None:
            return JSONResponse(
                {"error": "streaming API is not enabled (requires a generate model)"},
                status_code=501,
            )
        return JSONResponse(serving.config().model_dump())

    app.add_api_route(
        _PREFIX + "/config", config_endpoint, methods=["GET"], name="streaming_config"
    )


def init_streaming_state(
    engine_client: "EngineClient",
    app: FastAPI,
    *,
    max_sessions: int,
    max_video_segments: int,
    idle_timeout_s: float | None = None,
    rest_idle_timeout_s: float | None = None,
    request_logger=None,
    supports_generate: bool = True,
) -> None:
    """Attach an ``OpenAIServingStreaming`` to ``app.state``.

    ``max_video_segments`` becomes the default retention window for sessions
    that do not specify one, and must match what the engine's image budget was
    sized for (see ``_apply_streaming_engine_constraints``); otherwise a
    default session is refused at admission.

    Sessions require token generation, so ``state.openai_serving_streaming`` is
    left as ``None`` (routes answer 501) for non-generate models.
    """
    if not supports_generate:
        app.state.openai_serving_streaming = None
        return
    # Read by the REST router per created session: HTTP has no disconnect
    # signal, so those sessions are reaped sooner than WebSocket ones.
    app.state.streaming_rest_idle_timeout_s = rest_idle_timeout_s
    from vllm.v1.streaming.retention import StreamingRetentionParams

    kwargs = {}
    if idle_timeout_s is not None:
        kwargs["idle_timeout_s"] = idle_timeout_s
    app.state.openai_serving_streaming = OpenAIServingStreaming(
        engine_client,
        retention=StreamingRetentionParams(max_video_segments=max_video_segments),
        request_logger=request_logger,
        max_sessions=max_sessions,
        **kwargs,
    )
