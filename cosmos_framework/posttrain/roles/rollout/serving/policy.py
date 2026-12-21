# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Policy protocol adapter for the rollout proxy; no simulator or model implementation.

The binary policy wire stays opaque. No retry is safe after an ambiguous inference response;
only the caller knows whether advancing its simulator would duplicate an action.
"""

import socket
from contextlib import asynccontextmanager
from dataclasses import dataclass

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response

from cosmos_framework.posttrain.roles.rollout.serving.auth import authorize, credential


@dataclass(frozen=True)
class PolicyProxyConfig:
    protocol: str
    backend_url: str
    token_file: str
    backend_token_file: str
    identity: str
    request_timeout: float = 900
    max_body_bytes: int = 64 << 20

    def __post_init__(self) -> None:
        import math
        from urllib.parse import urlsplit

        url = urlsplit(self.backend_url)
        if (
            url.scheme != "http"
            or url.hostname not in {"127.0.0.1", "localhost", "::1"}
            or url.path not in {"", "/"}
            or url.query
            or url.fragment
            or url.username
            or url.password
        ):
            raise ValueError("Owned policy backend must use a loopback HTTP address")
        if self.protocol not in {"yang", "robodojo_frozen", "model"} or not self.identity:
            raise ValueError("Policy proxy requires a supported protocol and model identity")
        if (
            not math.isfinite(self.request_timeout)
            or self.request_timeout <= 0
            or type(self.max_body_bytes) is not int
            or self.max_body_bytes <= 0
        ):
            raise ValueError("Policy proxy limits must be positive")


def install_policy_routes(app: FastAPI, config: PolicyProxyConfig) -> None:
    """Install only inference/control-read routes; backend registration/drain stay private."""
    paths = ("/policy/v1/describe", "/policy/v1/infer-batch") if config.protocol == "yang" else ("/infer",)
    if config.protocol == "model":
        paths = ("/infer", "/infer_batch", "/session/open", "/session/observe", "/session/infer", "/session/close")

    async def forward(request: Request) -> Response:
        authorize(request, app.state.policy_token)
        if config.protocol == "model":
            replica = request.headers.get("X-Lepton-Replica-Target")
            instance = request.headers.get("X-Policy-Incarnation")
            if not replica or not instance:
                raise HTTPException(400, "Model requests require owner headers")
            if replica != socket.gethostname() or instance != app.state.model_description["server_instance_id"]:
                raise HTTPException(409, "Model owner changed")
            if request.url.path not in app.state.model_description["operations"]:
                raise HTTPException(404, "Model does not support this operation")
        body = bytearray()
        async for chunk in request.stream():
            body.extend(chunk)
            if len(body) > config.max_body_bytes:
                raise HTTPException(413, "policy request exceeds configured limit")
        # A sandbox cannot choose another upstream or forward its own credentials/headers.
        headers = {"Content-Type": request.headers.get("content-type", "application/octet-stream")}
        if config.protocol == "model":
            headers["X-Policy-Incarnation"] = app.state.model_description["server_instance_id"]
        try:
            async with app.state.policy_backend.stream(
                "POST", request.url.path, content=bytes(body), headers=headers
            ) as response:
                result = bytearray()
                async for chunk in response.aiter_bytes():
                    result.extend(chunk)
                    if len(result) > config.max_body_bytes:
                        raise HTTPException(502, "policy response exceeds configured limit")
                # Forward the policy wire status/body, but never backend headers or cookies.
                return Response(
                    bytes(result),
                    status_code=response.status_code,
                    headers={"Content-Type": response.headers.get("content-type", "application/octet-stream")},
                )
        except httpx.TimeoutException as error:
            raise HTTPException(504, "policy backend timed out; request was not replayed") from error
        except httpx.HTTPError as error:
            raise HTTPException(502, "policy backend unavailable; request was not replayed") from error

    for path in paths:
        app.add_api_route(path, forward, methods=["POST"])

    @app.get("/describe")
    @app.get("/health")
    async def health(request: Request) -> dict:
        authorize(request, app.state.policy_token)
        try:
            response = await app.state.policy_backend.get("/health", timeout=5)
            response.raise_for_status()
            value = response.json()
        except (httpx.HTTPError, ValueError) as error:
            raise HTTPException(503, "policy backend unavailable") from error
        if config.protocol == "model":
            if (
                value.get("ready") is not True
                or value.get("model") != config.identity
                or value.get("server_instance_id") != app.state.model_description["server_instance_id"]
            ):
                raise HTTPException(503, "Model readiness or incarnation changed")
            return value
        if config.protocol == "robodojo_frozen":
            if value.get("loaded") is not True or value.get("checkpoint") != config.identity:
                raise HTTPException(503, "policy backend identity/readiness changed")
            return {"loaded": True, "checkpoint": config.identity}
        if value.get("ready") is not True:
            raise HTTPException(503, "policy backend not ready")
        return {"status": "ok", "model": config.identity}


@asynccontextmanager
async def policy_lifespan(app: FastAPI, config: PolicyProxyConfig):
    app.state.policy_token = credential(config.token_file)
    async with httpx.AsyncClient(
        base_url=config.backend_url,
        headers={"Authorization": "Bearer " + credential(config.backend_token_file)},
        timeout=config.request_timeout,
        follow_redirects=False,
        trust_env=False,
    ) as client:
        app.state.policy_backend = client
        if config.protocol == "model":
            response = await client.get("/describe")
            response.raise_for_status()
            description = response.json()
            if (
                description.get("protocol") != "model-serving-v1"
                or description.get("model") != config.identity
                or description.get("ready") is not True
                or not description.get("server_instance_id")
                or not isinstance(description.get("operations"), list)
            ):
                raise ValueError("Invalid model serving description")
            app.state.model_description = description
        yield
