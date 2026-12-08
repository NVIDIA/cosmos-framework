# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

from fastapi import Request

MAX_BODY_BYTES = 12 * 1024 * 1024  # Includes base64 JSON around an 8 MiB frame.


async def read_body(request: Request, limit: int) -> bytes | None:
    """Return None as soon as the incoming body exceeds the limit."""
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > limit:
            return None
        body.extend(chunk)
    return bytes(body)
