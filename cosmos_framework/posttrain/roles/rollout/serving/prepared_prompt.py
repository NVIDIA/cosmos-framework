# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Keep one native vLLM multimodal prompt on its serving worker for a single-turn sibling group."""

from __future__ import annotations

import asyncio
import re
import secrets
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import httpx
from fastapi import HTTPException, Request
from starlette.requests import ClientDisconnect
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp, Receive, Scope, Send

from cosmos_framework.posttrain.roles.rollout.serving.auth import is_engine_authorized
from cosmos_framework.posttrain.roles.rollout.serving.types import JsonObject

if TYPE_CHECKING:
    from cosmos_framework.posttrain.roles.rollout.serving.engines import EnginePool
    from cosmos_framework.posttrain.roles.rollout.serving.sharding import SharedEngineLoad

_WORKER_ROUTE = "/v1/posttrain/prepared_prompts/"
_PROMPT_ID = re.compile(r"[0-9a-f]{32}")
_OWNER = "X-Posttrain-Prompt-Owner"
_LOST_REPLY = (httpx.ReadError, httpx.ReadTimeout, httpx.WriteError, httpx.WriteTimeout, httpx.RemoteProtocolError)


@dataclass
class _WorkerPrompt:
    owner: str
    ready: asyncio.Event = field(default_factory=asyncio.Event)
    receipt: Response | None = None
    items: Any = None


# The official token endpoint calls media.processed_item in the same API process. Each sibling
# gets the exact processed tensor objects and sparse placeholder mask prepared by this worker.
_worker_prompts: dict[str, _WorkerPrompt] = {}


def worker_item(reference: JsonObject) -> Any:
    prompt = _worker_prompts.get(reference["prepared_prompt_id"])
    if prompt is None or prompt.items is None:
        raise ValueError("prepared multimodal prompt is unavailable on this worker")
    items = prompt.items.get(reference["modality"], ())
    index = reference["index"]
    if type(index) is not int or not 0 <= index < len(items):
        raise ValueError("invalid prepared multimodal item reference")
    return items[index]


class PreparedPromptMiddleware:
    """Private, backend-authenticated prepare/delete operations beside vLLM's token endpoint."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not scope["path"].startswith(_WORKER_ROUTE):
            await self.app(scope, receive, send)
            return
        request = Request(scope, receive=receive)
        prompt_id = scope["path"][len(_WORKER_ROUTE) :]
        owner = request.headers.get(_OWNER, "")
        if not is_engine_authorized(request.headers):
            response: Response = JSONResponse({"detail": "invalid backend credential"}, status_code=401)
        elif not _PROMPT_ID.fullmatch(prompt_id) or not _PROMPT_ID.fullmatch(owner):
            response = JSONResponse({"detail": "invalid prepared prompt ID or owner"}, status_code=400)
        else:
            response = await self._owned_request(request, prompt_id, owner)
        await response(scope, receive, send)

    async def _owned_request(self, request: Request, prompt_id: str, owner: str) -> Response:
        slot = _worker_prompts.get(prompt_id)
        if slot is not None and slot.owner != owner:
            return JSONResponse({"detail": "prepared prompt ID belongs to another registration"}, status_code=409)
        if request.method == "DELETE":
            if slot is not None:
                del _worker_prompts[prompt_id]
                slot.ready.set()
            return Response(status_code=204)
        if request.method not in {"GET", "PUT"}:
            return Response(status_code=405)
        if slot is None:
            if request.method == "GET":
                return Response(status_code=404)
            slot = _worker_prompts[prompt_id] = _WorkerPrompt(owner)
            try:
                slot.receipt = JSONResponse(await self._prepare(request, prompt_id, slot))
            except (ClientDisconnect, asyncio.CancelledError):
                # An incomplete upload never produced a receipt. Its owner may send the same bytes again.
                if _worker_prompts.get(prompt_id) is slot:
                    del _worker_prompts[prompt_id]
                raise
            except HTTPException as error:
                slot.receipt = JSONResponse({"detail": error.detail}, status_code=error.status_code)
            except (KeyError, TypeError, ValueError) as error:
                slot.receipt = JSONResponse({"detail": str(error)}, status_code=400)
            except Exception:
                # A receipt lookup after a lost 500 must not execute the failed renderer a second time.
                slot.receipt = JSONResponse({"detail": "worker failed to prepare the prompt"}, status_code=500)
                raise
            finally:
                slot.ready.set()
        else:
            # A retry can arrive while the first PUT still owns the renderer.
            await slot.ready.wait()
        if _worker_prompts.get(prompt_id) is not slot:
            return Response(status_code=404)
        assert slot.receipt is not None
        return slot.receipt

    @staticmethod
    async def _prepare(request: Request, prompt_id: str, slot: _WorkerPrompt) -> JsonObject:
        from vllm.renderers.inputs.preprocess import parse_model_prompt

        from cosmos_framework.posttrain.roles.rollout.serving.packed_prompt import decode_packed_prompt

        payload = await request.body()
        prompt = await asyncio.to_thread(decode_packed_prompt, payload)
        handler = request.app.state.serving_tokens
        if handler is None:
            raise ValueError("engine does not serve token generation requests")
        renderer = handler.online_renderer.renderer
        # This is LLM.generate's render_cmpl input path. In particular, let vLLM expand
        # the recipe's own image/video markers and apply its UUIDs and processor kwargs.
        (engine_input,) = await renderer.render_cmpl_async(
            [parse_model_prompt(handler.model_config, prompt)], skip_mm_cache=True
        )
        return _bind_input(prompt_id, slot, engine_input)


def _bind_input(prompt_id: str, slot: _WorkerPrompt, engine_input: Any) -> JsonObject:
    from vllm.entrypoints.scale_out.token_in_token_out.mm_features import placeholder_ranges_from_engine_input

    if engine_input["type"] not in ("token", "multimodal"):
        raise ValueError(f"unsupported single-turn input type {engine_input['type']!r}")
    features = None
    if engine_input["type"] == "multimodal":
        slot.items = engine_input["mm_kwargs"]
        placeholders = placeholder_ranges_from_engine_input(engine_input)
        assert placeholders is not None
        hashes = engine_input["mm_hashes"]
        for modality, uuids in hashes.items():
            items = slot.items[modality]
            if len(items) != len(uuids) or any(item is None for item in items):
                raise ValueError(f"processor did not return every {modality} item")
        features = {
            "mm_hashes": hashes,
            "mm_placeholders": {kind: [item.model_dump() for item in ranges] for kind, ranges in placeholders.items()},
            "kwargs_refs": {
                kind: [{"prepared_prompt_id": prompt_id, "modality": kind, "index": i} for i in range(len(ids))]
                for kind, ids in hashes.items()
            },
        }
    return {"prompt_token_ids": engine_input["prompt_token_ids"], "features": features}


@dataclass(frozen=True)
class PreparedRolloutPrompt:
    worker: str
    token_ids: list[int]
    features: JsonObject | None


@dataclass
class _Registration:
    # A release must wait for a PUT's outcome, including one whose client disconnected.
    owner: str = field(default_factory=lambda: secrets.token_hex(16))
    ready: asyncio.Event = field(default_factory=asyncio.Event)
    release_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    worker: str | None = None
    prompt: PreparedRolloutPrompt | None = None
    engine_idx: int | None = None
    reserved_remaining: int = 0


class PreparedPromptPool:
    """Proxy ownership of worker-local prompts until their sibling collection finishes."""

    def __init__(self, engines: EnginePool, load_tracker: SharedEngineLoad | None = None) -> None:
        self.engines = engines
        self.load_tracker = load_tracker
        self._registrations: dict[str, _Registration] = {}

    def get(self, prompt_id: str) -> PreparedRolloutPrompt:
        registration = self._registrations.get(prompt_id)
        if registration is None or registration.prompt is None:
            raise ValueError("unknown or unprepared single-turn prompt ID")
        return registration.prompt

    def consume_one(self, prompt_id: str) -> None:
        """Decrement one completed sibling from this prepared prompt's upfront load reservation."""
        registration = self._registrations.get(prompt_id)
        if (
            registration is not None
            and self.load_tracker is not None
            and registration.engine_idx is not None
            and registration.reserved_remaining > 0
        ):
            registration.reserved_remaining -= 1
            self.load_tracker.release(registration.engine_idx, 1)

    async def register(
        self, prompt_id: str, payload: bytes, *, replica: int | None = None, siblings: int = 1
    ) -> PreparedRolloutPrompt:
        if not _PROMPT_ID.fullmatch(prompt_id):
            raise HTTPException(400, "a prepared prompt requires a 32-character lowercase hex ID")
        if replica is not None and not 0 <= replica < len(self.engines.urls):
            raise HTTPException(400, "rollout replica index is outside the serving pool")
        if type(siblings) is not int or siblings < 1:
            raise HTTPException(400, "prepared prompt siblings must be a positive integer")
        if prompt_id in self._registrations:
            raise HTTPException(409, "prepared prompt ID already registered")
        registration = self._registrations[prompt_id] = _Registration()
        try:
            if self.load_tracker is not None:
                if replica is not None:
                    worker = await self.engines.next_renderer(replica=replica)
                    if worker is None:
                        raise HTTPException(503, "no qualified engine for single-turn VL preparation")
                    engine_idx = self.load_tracker.acquire(weight=siblings, replica=replica)
                else:
                    healthy = await self.engines.healthy_indices()
                    if not healthy:
                        raise HTTPException(503, "no qualified engine for single-turn VL preparation")
                    engine_idx = self.load_tracker.acquire(weight=siblings, healthy=healthy)
                    worker = self.engines.urls[engine_idx]
                registration.engine_idx = engine_idx
                registration.reserved_remaining = siblings
            else:
                worker = await self.engines.next_renderer(replica=replica)
                if worker is None:
                    raise HTTPException(503, "no qualified engine for single-turn VL preparation")
            registration.worker = worker
            url = worker + _WORKER_ROUTE + prompt_id
            headers = {_OWNER: registration.owner, "Content-Type": "application/msgpack"}

            async def upload() -> httpx.Response:
                return await self.engines.client.put(
                    url, content=payload, headers=headers, timeout=self.engines.render_timeout
                )

            try:
                reply = await upload()
            except _LOST_REPLY:
                # One lookup can recover a completed or still-running PUT without resending media.
                # Only a missing receipt warrants another upload, to the same owner on the same worker.
                reply = await self.engines.client.get(url, headers=headers, timeout=self.engines.render_timeout)
                if reply.status_code == 404:
                    reply = await upload()
            reply.raise_for_status()
            result = reply.json()
            registration.prompt = PreparedRolloutPrompt(worker, result["prompt_token_ids"], result["features"])
            return registration.prompt
        except BaseException:
            registration.ready.set()
            # The worker may have committed even when the PUT response did not arrive.
            await asyncio.shield(self._release_owned(prompt_id, registration))
            raise
        finally:
            registration.ready.set()

    async def release(self, prompt_id: str, *, expected: PreparedRolloutPrompt | None = None) -> None:
        registration = self._registrations.get(prompt_id)
        if registration is not None and (expected is None or registration.prompt is expected):
            await self._release_owned(prompt_id, registration)

    async def _release_owned(self, prompt_id: str, registration: _Registration) -> None:
        await registration.ready.wait()
        async with registration.release_lock:
            if self._registrations.get(prompt_id) is not registration:
                return
            try:
                if registration.worker is not None:
                    url = registration.worker + _WORKER_ROUTE + prompt_id
                    headers = {_OWNER: registration.owner}
                    try:
                        reply = await self.engines.client.delete(
                            url, headers=headers, timeout=self.engines.render_timeout
                        )
                    except _LOST_REPLY:
                        # A worker can free the last sibling's media and close the connection before we get its 204.
                        reply = await self.engines.client.delete(
                            url, headers=headers, timeout=self.engines.render_timeout
                        )
                    if reply.status_code != 409:  # a later owner has already replaced this registration
                        reply.raise_for_status()
                del self._registrations[prompt_id]
            finally:
                if (
                    self.load_tracker is not None
                    and registration.engine_idx is not None
                    and registration.reserved_remaining > 0
                ):
                    remaining = registration.reserved_remaining
                    registration.reserved_remaining = 0
                    self.load_tracker.release(registration.engine_idx, remaining)

    async def close(self) -> None:
        failures = await asyncio.gather(
            *(self.release(key) for key in tuple(self._registrations)), return_exceptions=True
        )
        for result in failures:
            if isinstance(result, BaseException):
                raise result
