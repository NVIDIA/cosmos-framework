# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1
"""Route streaming config and REST operations to Dynamo workers.

The session-to-worker mapping is stored in the public ID itself:
``<worker-instance-id>.<local-session-id>``. encode_session_id() stores it;
resolve_session_owner() reads it for SessionBridge's direct dispatch.
There is no bridge-owned mapping dictionary, database, or affinity TTL.

Two separate registries complete the lookup: Dynamo discovery resolves the
worker instance to its transport address, and the worker's
``app.state.openai_serving_streaming.sessions[local_session_id]`` holds the
actual session/engine state (see streaming/serving.py). Worker-side deletion,
idle expiry, or driver completion removes that local registry entry. The
public ID keeps its original owner; it is never rebound to another worker.
"""

import asyncio
import base64
import logging
import math
import os
import re
from dataclasses import dataclass
from urllib.parse import quote

import httpx
from fastapi import Request
from fastapi.responses import JSONResponse, Response

logger = logging.getLogger(__name__)
PREFIX = "/v1/streaming/sessions"
CONFIG_PATH = "/v1/streaming/config"
MAX_BODY_BYTES = 12 * 1024 * 1024  # includes base64 JSON around an 8 MiB frame
DEFAULT_REQUEST_TIMEOUT_S = 180.0
_PUBLIC_SESSION_ID = re.compile(
    r"(?P<worker_instance_id>[0-9]{1,20})\."
    r"(?P<local_session_id>[a-zA-Z0-9_-]{1,128})\Z"
)


@dataclass(frozen=True)
class SessionOwner:
    """Immutable routing information carried in a public session ID."""

    worker_instance_id: int
    local_session_id: str


def encode_session_id(*, worker_instance_id: int, local_session_id: str) -> str:
    """Store the owner mapping in the ID returned to the client."""
    return f"{worker_instance_id}.{local_session_id}"


def resolve_session_owner(public_session_id: str) -> SessionOwner | None:
    """Recover the owner from the ID; no external mapping table is consulted."""
    match = _PUBLIC_SESSION_ID.fullmatch(public_session_id)
    if match is None:
        return None
    worker_instance_id = int(match["worker_instance_id"])
    if worker_instance_id > 2**64 - 1:
        return None
    return SessionOwner(
        worker_instance_id=worker_instance_id,
        local_session_id=match["local_session_id"],
    )


def endpoint_path(namespace="dynamo", component="backend"):
    return os.environ.get(
        "COSMOS3_DYNAMO__STREAMING_ENDPOINT", f"{namespace}.{component}.streaming"
    )


def get_request_timeout() -> float:
    name = "COSMOS3_DYNAMO_STREAMING_REQUEST_TIMEOUT_S"
    raw = os.environ.get(name, str(DEFAULT_REQUEST_TIMEOUT_S))
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive finite number, got {raw!r}") from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {raw!r}")
    return value


def error(message, status):
    return JSONResponse({"error": {"message": message, "code": status}}, status)


async def read_body(request):
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > MAX_BODY_BYTES:
            return None
        body.extend(chunk)
    return bytes(body)


def attach_proxy_routes(app, forward):
    """Register streaming config and REST session operations."""

    async def config(request: Request):
        return await forward(request, "config", None)

    async def create(request: Request):
        return await forward(request, "create", None)

    async def frame(session_id: str, request: Request):
        return await forward(request, "frame", session_id)

    async def delete(session_id: str, request: Request):
        return await forward(request, "delete", session_id)

    app.add_api_route(CONFIG_PATH, config, methods=["GET"])
    app.add_api_route(PREFIX, create, methods=["POST"])
    app.add_api_route(PREFIX + "/{session_id}/frame", frame, methods=["POST"])
    app.add_api_route(PREFIX + "/{session_id}", delete, methods=["DELETE"])
    logger.info(
        "[Dynamo streaming] HTTP routes attached: GET %s; POST %s; "
        "POST %s/{session_id}/frame; DELETE %s/{session_id}",
        CONFIG_PATH,
        PREFIX,
        PREFIX,
        PREFIX,
    )


class SessionBridge:
    """Select a worker at creation; recover its identity on every follow-up.

    Before creation there is no session ID, so use round-robin or an explicit
    worker hint. After creation the client supplies the returned public ID in
    the URL. That ID carries the immutable owner mapping across frontend
    replicas and restarts. X-Dynamo-Session-ID is not used for this lookup.
    """

    def __init__(self, client, *, timeout=None):
        self.client = client
        self.timeout = get_request_timeout() if timeout is None else timeout

    async def forward(self, request, operation, public_session_id):
        target_worker_id = None
        local_session_id = None
        if public_session_id is not None:
            owner = resolve_session_owner(public_session_id)
            if owner is None:
                return error("unknown streaming session", 404)
            target_worker_id = owner.worker_instance_id
            local_session_id = owner.local_session_id
        hints = [
            request.headers[name]
            for name in ("x-worker-instance-id", "x-dynamo-worker-instance-id")
            if name in request.headers
        ]
        if hints:
            if (
                any(
                    len(value) > 20
                    or not value.isascii()
                    or not value.isdecimal()
                    or int(value) > 2**64 - 1
                    for value in hints
                )
                or len({int(value) for value in hints}) != 1
            ):
                return error("invalid or conflicting worker routing hints", 400)
            target = int(hints[0])
            if target_worker_id is not None and target != target_worker_id:
                return error(
                    "worker routing hint conflicts with the session owner", 400
                )
            target_worker_id = target
        try:
            async with asyncio.timeout(self.timeout):
                body = await read_body(request)
                if body is None:
                    return error("streaming request body is too large", 413)
                payload = {
                    "operation": operation,
                    "session_id": local_session_id,
                    "body": base64.b64encode(body).decode("ascii"),
                    "content_type": request.headers.get("content-type", ""),
                }
                # No wait_for_instances here: absent workers must return 503,
                # not leave clients waiting during startup or outages.
                if not self.client.instance_ids():
                    return error("no streaming workers are available", 503)
                if (
                    target_worker_id is not None
                    and target_worker_id not in self.client.instance_ids()
                ):
                    # Discovery tracks reachability, not session ownership. A
                    # missing owner cannot be replaced: other workers lack state.
                    return error(
                        "streaming session worker is unavailable; create a new session",
                        503,
                    )
                if target_worker_id is None:
                    stream = await self.client.round_robin(payload, annotated=False)
                else:
                    stream = await self.client.direct(
                        payload, target_worker_id, annotated=False
                    )
                # Drain the unary response so the request plane sees completion.
                responses = [response async for response in stream]
            if len(responses) != 1:
                raise RuntimeError("streaming worker returned an invalid response")
            response = responses[0]
            return Response(
                base64.b64decode(response["body"]),
                status_code=response["status"],
                media_type="application/json",
            )
        except TimeoutError:
            logger.warning(
                "Dynamo streaming request timed out after %.1f seconds", self.timeout
            )
            return error("streaming worker request timed out", 504)
        except Exception:
            logger.exception("Dynamo streaming request failed")
            # Never retry a frame/create: it may already have mutated the worker.
            return error("streaming worker request failed", 503)


class RestWorker:
    """Dispatch using local IDs; encode this worker's identity in returned IDs.

    The REST handlers manage the session registry in streaming/serving.py.
    This adapter only converts between worker-local and public session IDs.
    """

    def __init__(self, app, instance_id):
        self.app = app
        self.instance_id = instance_id
        self.http = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://streaming-worker"
        )

    async def handle(self, payload):
        operation = payload["operation"]
        local_session_id = payload.get("session_id")
        if operation == "config":
            method, path = "GET", CONFIG_PATH
        elif operation == "create":
            method, path = "POST", PREFIX
        elif operation in {"frame", "delete"} and local_session_id:
            method = "POST" if operation == "frame" else "DELETE"
            path = PREFIX + "/" + quote(local_session_id, safe="")
            if operation == "frame":
                path += "/frame"
        else:
            raise ValueError("invalid streaming operation")
        response = await self.http.request(
            method,
            path,
            content=base64.b64decode(payload["body"], validate=True),
            headers={"content-type": payload["content_type"]},
        )
        body = response.content
        if response.is_success:
            data = response.json()
            if "session_id" in data:
                # This is where the public session-to-worker mapping is
                # issued. Keep the registry key worker-local; return the same
                # owner prefix on create, frame, and delete responses.
                data["session_id"] = encode_session_id(
                    worker_instance_id=self.instance_id,
                    local_session_id=data["session_id"],
                )
            body = JSONResponse(data).body
        yield {
            "status": response.status_code,
            "body": base64.b64encode(body).decode("ascii"),
        }

    async def close(self):
        # Shutdown releases worker-local sessions. No frontend mapping table
        # needs cleanup; old public IDs still name the original worker.
        serving = getattr(self.app.state, "openai_serving_streaming", None)
        if serving is not None:
            if serving._reaper_task is not None:
                serving._reaper_task.cancel()
                await asyncio.gather(serving._reaper_task, return_exceptions=True)
            await asyncio.gather(
                *(serving.close_session(sid) for sid in list(serving.sessions)),
                return_exceptions=True,
            )
        await self.http.aclose()
