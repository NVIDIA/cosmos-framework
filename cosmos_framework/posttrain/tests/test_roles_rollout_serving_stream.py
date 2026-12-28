# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Engine SSE records preserve JSON text across Unicode and network boundaries."""

import asyncio
import json
from collections.abc import AsyncIterator

import httpx
import pytest

from cosmos_framework.posttrain.roles.rollout.serving.proxy import _engine_records

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


class _Chunks(httpx.AsyncByteStream):
    payload: bytes
    size: int

    def __init__(self, payload: bytes, size: int) -> None:
        self.payload = payload
        self.size = size

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for start in range(0, len(self.payload), self.size):
            yield self.payload[start : start + self.size]


@pytest.mark.parametrize(("ending", "chunk_size"), [(b"\n", 1), (b"\r\n", 7), (b"\r", 4096)])
def test_stream_keeps_unicode_separators_inside_json(ending: bytes, chunk_size: int) -> None:
    records = [{"text": "first\u2028second\u2029third\u0085last"}, {"text": "tail"}]
    payload = b"".join(b"data: " + json.dumps(record, ensure_ascii=False).encode() + ending * 2 for record in records)
    payload += b"data: [DONE]" + ending * 2 + b"data: invalid-after-done" + ending

    async def receive() -> list[dict[str, str]]:
        response = httpx.Response(200, stream=_Chunks(payload, chunk_size))
        return [json.loads(data) async for data in _engine_records(response, streaming=True)]

    assert asyncio.run(receive()) == records


def test_stream_flushes_final_record_without_newline() -> None:
    async def receive() -> list[str]:
        response = httpx.Response(200, stream=_Chunks(b'data: {"text": "tail"}', 3))
        return [data async for data in _engine_records(response, streaming=True)]

    assert asyncio.run(receive()) == ['{"text": "tail"}']


def test_nonstreaming_response_preserves_unicode() -> None:
    payload = json.dumps({"text": "first\u2028second"}, ensure_ascii=False)

    async def receive() -> list[str]:
        response = httpx.Response(200, stream=_Chunks(payload.encode(), 1))
        return [data async for data in _engine_records(response, streaming=False)]

    assert asyncio.run(receive()) == [payload]
