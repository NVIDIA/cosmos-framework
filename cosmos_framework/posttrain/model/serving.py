# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Model-owned inference contract and its shared, private HTTP host.

Payload schemas belong to the model. Rollout only knows these operations, readiness
and owner identity; adding a model does not add a rollout protocol adapter.
"""

from typing import Protocol, runtime_checkable
from uuid import uuid4


class SessionError(ValueError):
    """The requested session operation cannot safely continue."""


class ModelServing(Protocol):
    def describe(self) -> dict: ...
    def is_ready(self) -> bool: ...
    async def infer(self, request: dict) -> object: ...
    async def infer_batch(self, requests: list[dict]) -> list: ...
    async def close(self) -> None: ...


@runtime_checkable
class SessionServing(Protocol):
    """Optional ordered-history extension; state and replay belong to the model."""

    async def session_open(self, request: dict) -> dict: ...
    async def session_observe(self, request: dict) -> dict: ...
    async def session_infer(self, request: dict) -> dict: ...
    async def session_close(self, request: dict) -> None: ...


def create_model_app(model: ModelServing, *, identity: str, token: str, max_body_bytes: int = 64 << 20):
    import secrets

    import msgpack
    from fastapi import FastAPI, HTTPException, Request, Response

    def authorize(request, token):
        if not secrets.compare_digest(request.headers.get("authorization", ""), "Bearer " + token):
            raise HTTPException(401, "Invalid model credential")

    instance = uuid4().hex
    app = FastAPI()
    operations = {"/infer": model.infer, "/infer_batch": model.infer_batch}
    if isinstance(model, SessionServing):
        operations.update(
            {
                "/session/open": model.session_open,
                "/session/observe": model.session_observe,
                "/session/infer": model.session_infer,
                "/session/close": model.session_close,
            }
        )
    description = dict(
        protocol="model-serving-v1",
        model=identity,
        server_instance_id=instance,
        operations=list(operations),
        metadata=model.describe(),
        ready=True,
    )

    @app.get("/describe")
    @app.get("/health")
    async def describe(request: Request):
        authorize(request, token)
        if not model.is_ready():
            raise HTTPException(503, "Model is not ready")
        return description

    def route(path, method):
        async def invoke(request: Request):
            authorize(request, token)
            if not model.is_ready():
                raise HTTPException(503, "Model is not ready")
            if request.headers.get("X-Policy-Incarnation") != instance:
                raise HTTPException(409, "Model incarnation changed")
            body = bytearray()
            async for chunk in request.stream():
                body.extend(chunk)
                if len(body) > max_body_bytes:
                    raise HTTPException(413, "Model request exceeds configured limit")
            try:
                value = msgpack.unpackb(body, raw=False, strict_map_key=False)
            except (ValueError, TypeError, msgpack.UnpackException) as error:
                raise HTTPException(400, "Expected MessagePack") from error
            if path == "/infer_batch":
                if not isinstance(value, list) or not all(isinstance(v, dict) for v in value):
                    raise HTTPException(400, "Expected a list of inference requests")
            elif not isinstance(value, dict):
                raise HTTPException(400, "Expected an inference request")
            if path.startswith("/session/"):
                fields = (
                    {"session_id"}
                    if path.endswith("/open")
                    else {"session_id", "incarnation", "generation", "sequence"}
                )
                required = fields - ({"sequence"} if path.endswith("/close") else set())
                if path.endswith("/observe"):
                    fields.update({"observation", "observations"})
                    if ("observation" in value) == ("observations" in value):
                        raise HTTPException(400, "Provide exactly one observation payload")
                if path.endswith("/infer"):
                    fields.add("context")
                if required - value.keys() or value.keys() - fields:
                    raise HTTPException(400, "Invalid session fields")
                if not isinstance(value["session_id"], str) or not value["session_id"]:
                    raise HTTPException(400, "Expected a nonempty session_id")
            try:
                result = await method(value)
            except SessionError as error:
                raise HTTPException(409, str(error)) from error
            except (ValueError, TypeError, KeyError) as error:
                raise HTTPException(400, "Invalid model input") from error
            encoded = msgpack.packb(result, use_bin_type=True)
            if len(encoded) > max_body_bytes:
                raise HTTPException(502, "Model response exceeds configured limit")
            return Response(encoded, media_type="application/msgpack")

        return invoke

    for path, method in operations.items():
        app.add_api_route(path, route(path, method), methods=["POST"])
    return app, description


async def serve_model(
    model: ModelServing, *, identity: str, token: str, host: str, port: int, output, metadata: dict | None = None
) -> None:
    """Own the private HTTP host and binding; all model implementations share this lifecycle."""
    import asyncio
    from pathlib import Path

    import uvicorn

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    binding = output / "binding.json"
    server = task = None
    try:
        app, description = create_model_app(model, identity=identity, token=token)
        if metadata and (set(metadata) & (set(description) | {"endpoint"})):
            raise ValueError("Model metadata cannot override the serving identity")
        server = uvicorn.Server(uvicorn.Config(app, host=host, port=port, log_level="info"))
        task = asyncio.create_task(server.serve())
        while not server.started:
            if task.done():
                await task
                raise RuntimeError("Model server exited before readiness")
            await asyncio.sleep(0.05)
        if not model.is_ready():
            raise RuntimeError("Model is not ready after startup")
        value = dict(description, endpoint=f"http://{host}:{port}", **(metadata or {}))
        from cosmos_framework.posttrain.checkpoint.io import atomic_write_json

        atomic_write_json(str(binding), value)
        while not task.done():
            if not model.is_ready():
                raise RuntimeError("Model became unavailable; terminating without replay")
            await asyncio.sleep(0.25)
        await task
    finally:
        binding.unlink(missing_ok=True)
        if server is not None:
            server.should_exit = True
        try:
            if task is not None:
                await asyncio.wait_for(task, 10)
        finally:
            await model.close()
