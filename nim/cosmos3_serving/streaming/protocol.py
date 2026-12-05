# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared payload validation and request/response models for the streaming API."""

import base64
import binascii
from typing import Any, Literal, Self

from pydantic import BaseModel, Field, model_validator
from vllm.v1.streaming.retention import StreamingRetentionParams

MAX_FRAME_BYTES = 8 * 1024 * 1024
_MAX_FRAME_B64_CHARS = (MAX_FRAME_BYTES + 2) // 3 * 4


class StreamingError(Exception):
    """Client-facing error shared by the REST and WebSocket transports."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def decode_base64_frame(encoded: str) -> bytes:
    """Accept MIME line wrapping, but reject malformed or oversized frames."""
    if len(encoded) > _MAX_FRAME_B64_CHARS:
        raise StreamingError(f"frame exceeds {MAX_FRAME_BYTES} bytes", status_code=413)
    try:
        frame = base64.b64decode("".join(encoded.split()), validate=True)
    except (binascii.Error, ValueError) as exc:
        raise StreamingError("'image_b64' is not valid base64") from exc
    if len(frame) > MAX_FRAME_BYTES:
        raise StreamingError(f"frame exceeds {MAX_FRAME_BYTES} bytes", status_code=413)
    return frame


class SamplingConfig(BaseModel):
    """Per-reply sampling settings for a session (applied to every frame).

    ``max_tokens`` bounds each frame's reply, not the session. At most one of
    the ``guided_*`` fields may be set; it constrains every reply's output
    (JSON schema, choice list, or regex).
    """

    max_tokens: int = 24
    temperature: float = 0.3
    top_p: float = 0.9
    repetition_penalty: float = 1.1
    frequency_penalty: float = 0.0
    guided_json: Any | None = None
    guided_choice: list[str] | None = None
    guided_regex: str | None = None

    @model_validator(mode="after")
    def _at_most_one_guided(self) -> Self:
        n = sum(x is not None for x in (self.guided_json, self.guided_choice, self.guided_regex))
        if n > 1:
            raise ValueError("at most one of guided_json / guided_choice / guided_regex may be set")
        return self


class SessionRequest(BaseModel):
    """Client-supplied inputs for a streaming session (the ``create`` op)."""

    system_prompt: str
    """Pinned task prompt; survives eviction for the whole session."""

    question: str = ""
    """Optional user turn sent alongside the first frame only."""

    fps: float = 1.0
    """Nominal frame rate of the client's stream (informational)."""

    model: str | None = None
    """Requested model name; the server hosts exactly one model."""

    retention: StreamingRetentionParams | None = None
    """KV/encoder retention policy for this session (see
    ``StreamingRetentionParams``). Omit it to take the server's default, which
    is what the engine's encoder budget was sized for; overriding it upward may
    be refused at admission."""

    sampling: SamplingConfig = Field(default_factory=SamplingConfig)
    """Per-reply sampling settings for this session."""


class SessionResponse(BaseModel):
    """Reply to ``create``: the new session's id plus its echoed effective
    config."""

    session_id: str
    model: str
    fps: float
    retention: StreamingRetentionParams


class ConfigResponse(BaseModel):
    """The server's model and the DEFAULT retention/sampling config (sessions
    may override per-create). Served over ``GET /v1/streaming/config``."""

    model: str
    retention: StreamingRetentionParams
    sampling: SamplingConfig


class FrameResponse(BaseModel):
    """Reply to one pushed frame: the model's text for that frame plus
    per-frame timing/token accounting.

    ``ttft_s`` (submit -> first output text) and ``latency_s`` (submit ->
    finish) are None when no timing was captured for the frame.
    """

    frame_index: int
    text: str
    finish_reason: str | None = None
    token_count: int = 0
    ttft_s: float | None = None
    latency_s: float | None = None
    # Per-stage server timings, so a latency number can be attributed instead
    # of guessed at (JPEG decode vs chat-template render + multimodal
    # processing vs engine). All optional so older clients are unaffected.
    decode_ms: float | None = None  # JPEG bytes -> PIL image
    build_ms: float | None = None  # chat template render + mm processing
    engine_ms: float | None = None  # prompt ready -> completion in hand
    inqueue_ms: float | None = None  # waiting behind other frames' work


class CloseResponse(BaseModel):
    """Reply to ``delete``: how many frames the session answered before
    closing."""

    session_id: str
    frames: int
    closed: bool = True


# --- WebSocket envelope ------------------------------------------------------
#
# One session per connection. The client opens the socket, sends exactly one
# `create`, then streams frames, then optionally sends `delete`. Every
# server->client message is JSON text carrying a discriminating `op`.

FrameFormat = Literal["binary", "base64"]
"""How the client will deliver frame bytes for the rest of the session.

``binary`` frames arrive as WebSocket binary messages (no base64 tax, ~33%
smaller on a per-frame hot path); ``base64`` frames arrive as
``{"op": "frame", "image_b64": ...}`` text messages, which are easier to log
and to drive from environments without binary WS support.
"""


class WsCreateRequest(SessionRequest):
    """First message on the socket: ``{"op": "create", ...}``.

    Inherits every field of ``SessionRequest`` and adds the frame-transport
    negotiation, so the session config stays identical to the REST shape.
    """

    op: Literal["create"] = "create"

    frame_format: FrameFormat = "binary"
    """Transport for this session's frames; enforced for the whole session."""


class WsFrameRequest(BaseModel):
    """A base64-mode image with optional per-frame text."""

    op: Literal["frame"] = "frame"
    image_b64: str
    text: str = Field(default="", strict=True)


class WsDeleteRequest(BaseModel):
    """Explicit teardown: ``{"op": "delete"}``. Closing the socket is
    equivalent; this form just gets an acknowledged frame count back."""

    op: Literal["delete"] = "delete"


class WsCreatedResponse(SessionResponse):
    """Reply to ``create``, echoing the negotiated frame transport."""

    op: Literal["created"] = "created"
    frame_format: FrameFormat


class WsFrameResponse(FrameResponse):
    """Reply to one pushed frame."""

    op: Literal["frame"] = "frame"


class WsClosedResponse(CloseResponse):
    """Reply to ``delete``, sent immediately before the server closes."""

    op: Literal["closed"] = "closed"


class WsErrorResponse(BaseModel):
    """A non-fatal protocol or admission error.

    ``code`` mirrors the HTTP status the equivalent REST call would have
    returned (400 malformed, 404 no session, 409 busy/dead, 413 oversized,
    503 at capacity) so existing client error handling ports over unchanged.
    ``fatal`` tells the client whether the server is about to close.
    """

    op: Literal["error"] = "error"
    message: str
    code: int = 400
    fatal: bool = False
