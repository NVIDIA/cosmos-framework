# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

import asyncio
import base64
import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI


def post(app, path, **kwargs):
    async def run():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url="http://test"
        ) as client:
            return await client.post(path, **kwargs)

    return asyncio.run(run())


@pytest.mark.parametrize("encoded", ["aGVsbG8=", "aGVs\nbG8=\n"])
def test_transports_decode_the_same_frame(streaming, encoded):
    received = []

    async def push_frame(session_id, data, text):
        received.append((session_id, data, text))
        return streaming.protocol.FrameResponse(frame_index=0, text="caption")

    app = FastAPI()
    app.state.openai_serving_streaming = SimpleNamespace(push_frame=push_frame)
    streaming.rest_router.attach_rest_router(app)
    response = post(
        app,
        "/v1/streaming/sessions/test/frame",
        json={"image_b64": encoded, "text": "question"},
    )
    assert response.status_code == 200
    assert received == [("test", b"hello", "question")]

    async def receive():
        return {"text": json.dumps({"op": "frame", "image_b64": encoded})}

    frame, text = asyncio.run(
        streaming.ws_router._next_frame_bytes(
            SimpleNamespace(receive=receive),
            "base64",
        )
    )
    assert (frame, text) == (b"hello", "")


@pytest.mark.parametrize("encoded", ["aGVsbG8=???", "not base64", "☃"])
def test_rest_rejects_invalid_base64_before_sending_to_engine(streaming, encoded):
    app = FastAPI()
    app.state.openai_serving_streaming = object()
    streaming.rest_router.attach_rest_router(app)
    response = post(app, "/v1/streaming/sessions/test/frame", json={"image_b64": encoded})
    assert response.status_code == 400
    assert "not valid base64" in response.json()["error"]["message"]


def test_frame_size_limit_checks_decoded_size_too(streaming):
    encoded = base64.b64encode(b"x" * (streaming.protocol.MAX_FRAME_BYTES + 1)).decode()
    with pytest.raises(streaming.protocol.StreamingError) as caught:
        streaming.protocol.decode_base64_frame(encoded)
    assert caught.value.status_code == 413


@pytest.mark.parametrize(
    ("content_type", "body", "frame"),
    [("image/jpeg", b"abc", b"abc"), ("application/json; charset=utf-8", b'{"image_b64":"YWJj"}', b"abc")],
)
def test_chunked_frame_size_boundary(streaming, monkeypatch, content_type, body, frame):
    router = streaming.rest_router
    monkeypatch.setattr(router, "MAX_FRAME_BYTES", len(frame))
    monkeypatch.setattr(router, "MAX_BODY_BYTES", len(b'{"image_b64":"YWJj"}'))

    async def chunks(extra):
        yield body[:2]
        yield body[2:]
        if extra:
            yield b" "
            pytest.fail("the route read another chunk after exceeding the limit")

    def read(extra):
        request = SimpleNamespace(headers={"content-type": content_type}, stream=lambda: chunks(extra))
        return asyncio.run(router._frame_bytes(request))

    assert read(False) == (frame, "")
    with pytest.raises(streaming.protocol.StreamingError) as caught:
        read(True)
    assert caught.value.status_code == 413


def test_disabled_streaming_and_invalid_create_requests(streaming):
    app = FastAPI()
    streaming.rest_router.attach_rest_router(app)
    assert post(app, "/v1/streaming/sessions", json={}).status_code == 501
    app.state.openai_serving_streaming = object()
    assert post(app, "/v1/streaming/sessions", content="{").status_code == 400
    assert post(app, "/v1/streaming/sessions", json={}).status_code == 400
