# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Tests for the streaming-video WebSocket and REST transports.

Runs against the real patched vLLM and FastAPI in the serving image. The
serving layer is faked at the engine boundary so the protocol, the
multi-session admission policy, and the session-per-connection teardown are
exercised without a loaded model.
"""

import base64
import io
from typing import Any

import pytest

StreamingRetentionParams = pytest.importorskip(
    "vllm.v1.streaming.retention"
).StreamingRetentionParams


# --------------------------------------------------------------------------
# Real streaming package
# --------------------------------------------------------------------------


@pytest.fixture
def streaming(vllm_streaming):
    return vllm_streaming


# --------------------------------------------------------------------------
# Fakes for the serving layer
# --------------------------------------------------------------------------


class _FakeServing:
    """Records session lifecycle so tests can assert on teardown."""

    def __init__(self, protocol, *, frame_text="a car", fail_push=None):
        self._protocol = protocol
        self.created: list[Any] = []
        self.closed: list[str] = []
        # Per-session frames, so a test can assert frames reach the right
        # session rather than a single shared bucket.
        self.frames_by_session: dict[str, list[bytes]] = {}
        self._fail_push = fail_push
        self._counter = 0
        self._live: set[str] = set()
        # Per-session idle timeout each create was given, in creation order.
        self.idle_timeouts: list[float | None] = []
        self.inputs = []
        self.default_retention = StreamingRetentionParams(max_video_segments=16)

    @property
    def frames(self) -> list[bytes]:
        """Every frame pushed, in arrival order across sessions."""
        return [f for frames in self.frames_by_session.values() for f in frames]

    async def create_session(self, req, *, idle_timeout_s=None):
        # Mirrors the real signature: the REST router passes a shorter timeout
        # for sessions that have no socket to die with.
        self.idle_timeouts.append(idle_timeout_s)
        self._counter += 1
        session_id = f"sess-{self._counter}"
        self.created.append(req)
        self._live.add(session_id)
        self.frames_by_session[session_id] = []
        # Mirrors the real serving layer: an omitted policy takes the server
        # default rather than staying None.
        retention = (
            req.retention if req.retention is not None else self.default_retention
        )
        return self._protocol.SessionResponse(
            session_id=session_id,
            model="nvidia/cosmos3-nano-reasoner",
            fps=req.fps,
            retention=retention,
        )

    async def push_frame(self, session_id, frame_bytes, text=""):
        if self._fail_push is not None:
            raise self._fail_push
        if session_id not in self._live:
            raise self._streaming_error(f"unknown session {session_id}", 404)
        self.frames_by_session[session_id].append(frame_bytes)
        self.inputs.append((session_id, frame_bytes, text))
        return self._protocol.FrameResponse(
            frame_index=len(self.frames_by_session[session_id]) - 1,
            text="a car",
            finish_reason="stop",
            token_count=3,
            decode_ms=1.25,
            inqueue_ms=2.5,
            build_ms=3.75,
            engine_ms=4.0,
        )

    async def close_session(self, session_id):
        # The real close_session raises 404 when the session was already
        # deregistered (idle reaper, or its driver task ending).
        if session_id not in self._live:
            raise self._streaming_error(f"unknown session {session_id}", 404)
        self._live.discard(session_id)
        self.closed.append(session_id)
        return self._protocol.CloseResponse(
            session_id=session_id, frames=len(self.frames_by_session[session_id])
        )

    def _streaming_error(self, message, code):
        import importlib

        return importlib.import_module("cosmos3_serving.streaming.serving").StreamingError(
            message, status_code=code
        )


def _make_app(streaming, serving):
    from fastapi import FastAPI

    app = FastAPI()
    streaming.ws_router.attach_router(app)
    app.state.openai_serving_streaming = serving
    return app


def _png_bytes() -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (10, 20, 30)).save(buf, format="PNG")
    return buf.getvalue()


_CREATE = {"op": "create", "system_prompt": "describe the scene"}


# --------------------------------------------------------------------------
# Protocol
# --------------------------------------------------------------------------


def test_create_defaults_to_binary_frames(streaming):
    req = streaming.protocol.WsCreateRequest(**_CREATE)
    assert req.op == "create"
    assert req.frame_format == "binary"
    assert req.fps == 1.0
    # Omitted retention stays None so the server can supply the policy its
    # encoder budget was sized for.
    assert req.retention is None


def test_error_envelope_defaults_to_non_fatal(streaming):
    err = streaming.protocol.WsErrorResponse(message="nope")
    assert (err.op, err.code, err.fatal) == ("error", 400, False)


# --------------------------------------------------------------------------
# WebSocket lifecycle
# --------------------------------------------------------------------------


def test_binary_frame_roundtrip_and_explicit_delete(streaming):
    from fastapi.testclient import TestClient

    serving = _FakeServing(streaming.protocol)
    with TestClient(_make_app(streaming, serving)) as client:
        with client.websocket_connect("/v1/streaming/ws") as ws:
            ws.send_json(_CREATE)
            created = ws.receive_json()
            assert created["op"] == "created"
            assert created["frame_format"] == "binary"
            session_id = created["session_id"]

            ws.send_bytes(_png_bytes())
            frame = ws.receive_json()
            assert frame["op"] == "frame"
            assert frame["frame_index"] == 0
            assert frame["text"] == "a car"
            assert {
                name: frame[name]
                for name in ("decode_ms", "inqueue_ms", "build_ms", "engine_ms")
            } == {
                "decode_ms": 1.25,
                "inqueue_ms": 2.5,
                "build_ms": 3.75,
                "engine_ms": 4.0,
            }

            ws.send_json({"op": "delete"})
            closed = ws.receive_json()
            assert closed["op"] == "closed"
            assert closed["frames"] == 1

    assert serving.closed == [session_id]


def test_base64_frames_when_negotiated(streaming):
    from fastapi.testclient import TestClient

    serving = _FakeServing(streaming.protocol)
    payload = _png_bytes()
    with TestClient(_make_app(streaming, serving)) as client:
        with client.websocket_connect("/v1/streaming/ws") as ws:
            ws.send_json({**_CREATE, "frame_format": "base64"})
            assert ws.receive_json()["frame_format"] == "base64"

            ws.send_json(
                {"op": "frame", "image_b64": base64.b64encode(payload).decode()}
            )
            assert ws.receive_json()["op"] == "frame"

    # The server must hand the engine the exact decoded bytes.
    assert serving.frames == [payload]


def test_frame_format_is_enforced_both_ways(streaming):
    from fastapi.testclient import TestClient

    serving = _FakeServing(streaming.protocol)
    with TestClient(_make_app(streaming, serving)) as client:
        # binary session rejects base64 frames
        with client.websocket_connect("/v1/streaming/ws") as ws:
            ws.send_json(_CREATE)
            ws.receive_json()
            ws.send_json({"op": "frame", "image_b64": "aGk="})
            err = ws.receive_json()
            assert err["op"] == "error"
            assert "binary websocket messages" in err["message"]
            assert err["fatal"] is False

        # base64 session rejects binary frames
        with client.websocket_connect("/v1/streaming/ws") as ws:
            ws.send_json({**_CREATE, "frame_format": "base64"})
            ws.receive_json()
            ws.send_bytes(b"\x89PNG")
            err = ws.receive_json()
            assert err["op"] == "error"
            assert "image_b64" in err["message"]

    assert serving.frames == []


def test_protocol_error_is_recoverable(streaming):
    """A bad message must not cost the client its warm session."""
    from fastapi.testclient import TestClient

    serving = _FakeServing(streaming.protocol)
    with TestClient(_make_app(streaming, serving)) as client:
        with client.websocket_connect("/v1/streaming/ws") as ws:
            ws.send_json(_CREATE)
            ws.receive_json()

            ws.send_json({"op": "teleport"})
            err = ws.receive_json()
            assert err["op"] == "error" and err["fatal"] is False

            ws.send_bytes(_png_bytes())
            assert ws.receive_json()["op"] == "frame"


def test_disconnect_without_delete_still_closes_session(streaming):
    """The whole point of session-per-connection: no KV leak on a dropped
    socket."""
    from fastapi.testclient import TestClient

    serving = _FakeServing(streaming.protocol)
    with TestClient(_make_app(streaming, serving)) as client:
        with client.websocket_connect("/v1/streaming/ws") as ws:
            ws.send_json(_CREATE)
            session_id = ws.receive_json()["session_id"]
            ws.send_bytes(_png_bytes())
            ws.receive_json()
            # leave the block without sending delete -> client disconnects

    assert serving.closed == [session_id]


def test_first_message_must_be_create(streaming):
    from fastapi.testclient import TestClient

    serving = _FakeServing(streaming.protocol)
    with TestClient(_make_app(streaming, serving)) as client:
        with client.websocket_connect("/v1/streaming/ws") as ws:
            ws.send_json({"op": "frame", "image_b64": "aGk="})
            err = ws.receive_json()
            assert err["op"] == "error" and err["fatal"] is True

    # Nothing was created, so nothing must be closed.
    assert serving.created == [] and serving.closed == []


def test_binary_first_message_is_rejected(streaming):
    from fastapi.testclient import TestClient

    serving = _FakeServing(streaming.protocol)
    with TestClient(_make_app(streaming, serving)) as client:
        with client.websocket_connect("/v1/streaming/ws") as ws:
            ws.send_bytes(_png_bytes())
            err = ws.receive_json()
            assert err["op"] == "error" and err["fatal"] is True
            assert "create" in err["message"]


def test_invalid_retention_is_a_client_error(streaming):
    from fastapi.testclient import TestClient

    serving = _FakeServing(streaming.protocol)
    with TestClient(_make_app(streaming, serving)) as client:
        with client.websocket_connect("/v1/streaming/ws") as ws:
            ws.send_json({**_CREATE, "retention": {"max_video_segments": 0}})
            err = ws.receive_json()
            assert err["op"] == "error"
            assert err["code"] == 400 and err["fatal"] is True


def test_admission_rejection_is_reported_then_closed(streaming):
    from fastapi.testclient import TestClient

    serving = _FakeServing(streaming.protocol)

    async def _busy(_req):
        raise streaming.serving.StreamingError("at capacity", status_code=503)

    serving.create_session = _busy

    with TestClient(_make_app(streaming, serving)) as client:
        with client.websocket_connect("/v1/streaming/ws") as ws:
            ws.send_json(_CREATE)
            err = ws.receive_json()
            assert err["op"] == "error"
            assert err["code"] == 503 and err["fatal"] is True

    assert serving.closed == []


def test_dead_session_closes_the_socket(streaming):
    from fastapi.testclient import TestClient

    serving = _FakeServing(
        streaming.protocol,
        fail_push=None,
    )
    err_cls = streaming.serving.StreamingError

    async def _dead(_sid, _b, text=""):
        raise err_cls("session ended", status_code=409)

    serving.push_frame = _dead

    with TestClient(_make_app(streaming, serving)) as client:
        with client.websocket_connect("/v1/streaming/ws") as ws:
            ws.send_json(_CREATE)
            session_id = ws.receive_json()["session_id"]
            ws.send_bytes(_png_bytes())
            err = ws.receive_json()
            assert err["code"] == 409 and err["fatal"] is True

    # Even on a fatal engine error the session must be released.
    assert serving.closed == [session_id]


def test_oversized_frames_are_rejected_before_the_engine(streaming):
    from fastapi.testclient import TestClient

    serving = _FakeServing(streaming.protocol)
    oversize = streaming.ws_router.MAX_FRAME_BYTES + 1
    with TestClient(_make_app(streaming, serving)) as client:
        with client.websocket_connect("/v1/streaming/ws") as ws:
            ws.send_json(_CREATE)
            ws.receive_json()
            ws.send_bytes(b"\x00" * oversize)
            err = ws.receive_json()
            assert err["code"] == 413

    assert serving.frames == []


def test_second_create_on_one_connection_is_rejected(streaming):
    from fastapi.testclient import TestClient

    serving = _FakeServing(streaming.protocol)
    with TestClient(_make_app(streaming, serving)) as client:
        with client.websocket_connect("/v1/streaming/ws") as ws:
            ws.send_json(_CREATE)
            ws.receive_json()
            ws.send_json(_CREATE)
            err = ws.receive_json()
            assert err["op"] == "error"
            assert "another connection" in err["message"]

    assert len(serving.created) == 1


def test_routes_answer_501_when_streaming_is_disabled(streaming):
    from fastapi.testclient import TestClient

    app = _make_app(streaming, None)
    app.state.openai_serving_streaming = None
    with TestClient(app) as client:
        assert client.get("/v1/streaming/config").status_code == 501
        with client.websocket_connect("/v1/streaming/ws") as ws:
            err = ws.receive_json()
            assert err["code"] == 501 and err["fatal"] is True


def test_concurrent_connections_get_distinct_sessions(streaming):
    from fastapi.testclient import TestClient

    serving = _FakeServing(streaming.protocol)
    with TestClient(_make_app(streaming, serving)) as client:
        with client.websocket_connect("/v1/streaming/ws") as first:
            first.send_json(_CREATE)
            first_id = first.receive_json()["session_id"]
            with client.websocket_connect("/v1/streaming/ws") as second:
                second.send_json(_CREATE)
                second_id = second.receive_json()["session_id"]
                assert first_id != second_id

    assert sorted(serving.closed) == sorted([first_id, second_id])


# --------------------------------------------------------------------------
# Regressions for issues found in adversarial review
# --------------------------------------------------------------------------


def test_deeply_nested_json_is_a_recoverable_error(streaming):
    """RecursionError is not a ValueError, so it must be caught explicitly or
    it kills the session with a 500."""
    from fastapi.testclient import TestClient

    serving = _FakeServing(streaming.protocol)
    bomb = "[" * 20000 + "]" * 20000

    with TestClient(_make_app(streaming, serving)) as client:
        with client.websocket_connect("/v1/streaming/ws") as ws:
            ws.send_json(_CREATE)
            ws.receive_json()

            ws.send_text(bomb)
            err = ws.receive_json()
            assert err["op"] == "error"
            assert err["code"] == 400 and err["fatal"] is False

            # The session must survive it.
            ws.send_bytes(_png_bytes())
            assert ws.receive_json()["op"] == "frame"


def test_delete_is_acknowledged_even_if_the_session_was_already_reaped(streaming):
    """A client that sent `delete` waits for exactly one reply; if the idle
    reaper got there first it must still receive one, not hang."""
    from fastapi.testclient import TestClient

    serving = _FakeServing(streaming.protocol)

    with TestClient(_make_app(streaming, serving)) as client:
        with client.websocket_connect("/v1/streaming/ws") as ws:
            ws.send_json(_CREATE)
            session_id = ws.receive_json()["session_id"]

            # Simulate the reaper dropping it out from under the connection.
            serving._live.discard(session_id)

            ws.send_json({"op": "delete"})
            closed = ws.receive_json()
            assert closed["op"] == "closed"
            assert closed["session_id"] == session_id


def test_frames_are_routed_to_their_own_session(streaming):
    """Two live connections must not have their frames commingled."""
    from fastapi.testclient import TestClient

    serving = _FakeServing(streaming.protocol)
    first_payload = _png_bytes()
    second_payload = first_payload + b"\x00"  # distinguishable

    with TestClient(_make_app(streaming, serving)) as client:
        with client.websocket_connect("/v1/streaming/ws") as first:
            first.send_json(_CREATE)
            first_id = first.receive_json()["session_id"]
            with client.websocket_connect("/v1/streaming/ws") as second:
                second.send_json(_CREATE)
                second_id = second.receive_json()["session_id"]

                first.send_bytes(first_payload)
                assert first.receive_json()["op"] == "frame"
                second.send_bytes(second_payload)
                assert second.receive_json()["op"] == "frame"

    assert serving.frames_by_session[first_id] == [first_payload]
    assert serving.frames_by_session[second_id] == [second_payload]


def test_close_failure_still_sends_a_terminal_envelope(streaming):
    """An unexpected close_session error must not leave the client waiting."""
    from fastapi.testclient import TestClient

    serving = _FakeServing(streaming.protocol)

    async def _boom(_sid):
        raise RuntimeError("engine exploded")

    serving.close_session = _boom

    with TestClient(_make_app(streaming, serving)) as client:
        with client.websocket_connect("/v1/streaming/ws") as ws:
            ws.send_json(_CREATE)
            ws.receive_json()
            ws.send_json({"op": "delete"})
            closed = ws.receive_json()
            assert closed["op"] == "closed"


def test_frame_text_validation_and_recovery(streaming):
    from fastapi.testclient import TestClient

    serving = _FakeServing(streaming.protocol)
    payload = _png_bytes()
    encoded = base64.b64encode(payload).decode()
    with TestClient(_make_app(streaming, serving)) as client:
        with client.websocket_connect("/v1/streaming/ws") as ws:
            ws.send_json({**_CREATE, "frame_format": "base64"})
            sid = ws.receive_json()["session_id"]
            for text in [None, 42, [], {}, True]:
                ws.send_json({"op": "frame", "image_b64": encoded, "text": text})
                error = ws.receive_json()
                assert error["code"] == 400 and not error["fatal"]
            for fields in [{"text": "Describe cars"}, {"text": "歩行者は？"}, {"text": ""}, {}]:
                ws.send_json({"op": "frame", "image_b64": encoded, **fields})
                assert ws.receive_json()["op"] == "frame"
            assert serving.inputs == [(sid, payload, text) for text in
                                      ["Describe cars", "歩行者は？", "", ""]]


# The REST create body is a plain SessionRequest -- no ``op`` envelope, and no
# ``frame_format``, which is a WebSocket-only negotiation (REST picks the
# format per request from Content-Type).
_CREATE_REST = {"system_prompt": "describe the scene"}


def _make_rest_app(streaming, serving, *, rest_idle_timeout_s=None):
    from fastapi import FastAPI

    app = FastAPI()
    streaming.ws_router.attach_router(app)
    app.state.openai_serving_streaming = serving
    app.state.streaming_rest_idle_timeout_s = rest_idle_timeout_s
    return app


# --------------------------------------------------------------------------
# Session lifecycle
# --------------------------------------------------------------------------


def test_create_frame_delete_roundtrip(streaming):
    from fastapi.testclient import TestClient

    serving = _FakeServing(streaming.protocol)
    with TestClient(_make_rest_app(streaming, serving)) as client:
        created = client.post("/v1/streaming/sessions", json=_CREATE_REST)
        assert created.status_code == 201, created.text
        sid = created.json()["session_id"]

        payload = _png_bytes()
        framed = client.post(
            f"/v1/streaming/sessions/{sid}/frame",
            content=payload,
            headers={"content-type": "application/octet-stream"},
        )
        assert framed.status_code == 200, framed.text
        assert framed.json()["frame_index"] == 0
        assert framed.json()["text"] == "a car"
        # The engine must receive the exact bytes that were posted.
        assert serving.frames == [payload]

        closed = client.delete(f"/v1/streaming/sessions/{sid}")
        assert closed.status_code == 200
        assert closed.json()["frames"] == 1

    assert serving.closed == [sid]


def test_unknown_session_is_404(streaming):
    from fastapi.testclient import TestClient

    serving = _FakeServing(streaming.protocol)
    with TestClient(_make_rest_app(streaming, serving)) as client:
        framed = client.post(
            "/v1/streaming/sessions/sess-nope/frame", content=_png_bytes()
        )
        deleted = client.delete("/v1/streaming/sessions/sess-nope")

    assert framed.status_code == 404
    assert deleted.status_code == 404


# --------------------------------------------------------------------------
# Frame validation
# --------------------------------------------------------------------------


def test_empty_frame_body_is_rejected(streaming):
    from fastapi.testclient import TestClient

    serving = _FakeServing(streaming.protocol)
    with TestClient(_make_rest_app(streaming, serving)) as client:
        sid = client.post("/v1/streaming/sessions", json=_CREATE_REST).json()["session_id"]
        resp = client.post(f"/v1/streaming/sessions/{sid}/frame", content=b"")

    assert resp.status_code == 400
    assert serving.frames == []


def test_oversized_frame_is_rejected_before_the_engine(streaming):
    """Rejecting on size before the engine sees it is what keeps a hostile
    client from spending decode time."""
    from fastapi.testclient import TestClient

    serving = _FakeServing(streaming.protocol)
    with TestClient(_make_rest_app(streaming, serving)) as client:
        sid = client.post("/v1/streaming/sessions", json=_CREATE_REST).json()["session_id"]
        resp = client.post(
            f"/v1/streaming/sessions/{sid}/frame",
            content=b"\x00" * (streaming.rest_router.MAX_FRAME_BYTES + 1),
        )

    assert resp.status_code == 413
    assert serving.frames == []


def test_malformed_bodies_are_client_errors(streaming):
    from fastapi.testclient import TestClient

    serving = _FakeServing(streaming.protocol)
    with TestClient(_make_rest_app(streaming, serving)) as client:
        sid = client.post("/v1/streaming/sessions", json=_CREATE_REST).json()["session_id"]
        no_field = client.post(
            f"/v1/streaming/sessions/{sid}/frame", json={"not_a_frame": 1}
        )
        bad_b64 = client.post(
            f"/v1/streaming/sessions/{sid}/frame", json={"image_b64": "!!!not-b64!!!"}
        )

    assert no_field.status_code == 400
    assert bad_b64.status_code == 400


# --------------------------------------------------------------------------
# Teardown policy
# --------------------------------------------------------------------------


def test_rest_sessions_take_the_shorter_idle_timeout(streaming):
    """A REST session has no socket to die with, so it must be reaped sooner
    than a WebSocket one or an abandoned client holds a slot for the full
    WebSocket timeout."""
    from fastapi.testclient import TestClient

    serving = _FakeServing(streaming.protocol)
    app = _make_rest_app(streaming, serving, rest_idle_timeout_s=120.0)
    with TestClient(app) as client:
        assert client.post(
            "/v1/streaming/sessions", json=_CREATE_REST
        ).status_code == 201

    assert serving.idle_timeouts == [120.0]


def test_websocket_sessions_keep_the_registry_default(streaming):
    """The shorter timeout must apply only to REST; a WebSocket session is torn
    down by its own socket and should keep the long one."""
    from fastapi.testclient import TestClient

    serving = _FakeServing(streaming.protocol)
    app = _make_rest_app(streaming, serving, rest_idle_timeout_s=120.0)
    with TestClient(app) as client:
        with client.websocket_connect("/v1/streaming/ws") as ws:
            ws.send_json(_CREATE)
            assert ws.receive_json()["op"] == "created"

    assert serving.idle_timeouts == [None], "WS session took the REST timeout"


# --------------------------------------------------------------------------
# Disabled
# --------------------------------------------------------------------------


@pytest.mark.parametrize("text", [None, 42, [], {}, True])
def test_json_rejects_non_string_text(streaming, text):
    from fastapi.testclient import TestClient

    serving = _FakeServing(streaming.protocol)
    with TestClient(_make_rest_app(streaming, serving)) as client:
        response = client.post("/v1/streaming/sessions/unused/frame",
                               json={"image_b64": "aGk=", "text": text})
        assert response.status_code == 400
        assert serving.inputs == []
