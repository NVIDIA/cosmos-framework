# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Stateless one-shot single-turn generation relay over raw SSE/JSON pass-through.

Bypasses per-sample ``Session`` state, ``OutputParser``, and Node 0 JSON parsing while preserving
the zero-TOCTOU ``SharedAdmission`` weight-sync gate, ``SharedEngineLoad`` accounting, and shielded
engine ``/abort_requests`` on client disconnect.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator, Callable
from contextlib import AsyncExitStack, aclosing
from dataclasses import dataclass
from typing import TYPE_CHECKING
from uuid import uuid4

import anyio
import httpx
from fastapi import HTTPException, Request
from fastapi.responses import Response
from starlette.requests import ClientDisconnect

from cosmos_framework.posttrain.roles.rollout.serving.families import SingleTurn
from cosmos_framework.posttrain.roles.rollout.serving.prepared_prompt import PreparedRolloutPrompt
from cosmos_framework.posttrain.roles.rollout.serving.sampling import SESSION_PURPOSES
from cosmos_framework.posttrain.roles.rollout.serving.types import JsonObject

if TYPE_CHECKING:
    from cosmos_framework.posttrain.roles.rollout.serving.proxy import AgentProxy

# Only retry failures guaranteed to happen before any request bytes can reach the engine.
# When engine acceptance is uncertain (e.g., ReadError, RemoteProtocolError, WriteError),
# propagate after a single best-effort abort so the engine can never receive duplicate submissions.
_PRE_SEND_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)
_SAMPLING_KEYS = (
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "presence_penalty",
    "frequency_penalty",
    "repetition_penalty",
    "seed",
    "stop",
    "include_stop_str_in_output",
)


def _publication_record(proxy: AgentProxy, reason: str, *, streaming: bool) -> bytes:
    """The failed publication's error record, as an SSE event or the whole JSON body."""
    error = proxy.publication_error(reason, committed=True)
    record = json.dumps({"error": {"type": "server_error", "message": str(error), **error.fields}})
    return f"data: {record}\n\n".encode() if streaming else record.encode()


async def _relayed(
    proxy: AgentProxy, upstream: httpx.Response, *, retract: bool, streaming: bool
) -> AsyncGenerator[bytes, None]:
    """The engine's response bytes. Retract: paced as a session call's records are (``AgentProxy._paced``), with
    keepalives for a streaming client while admission is closed, and ended by the publication's error record as soon
    as a publication fails, without waiting for the engine (``on_publication_failure`` aborts its request). A streaming
    reply is sent whole SSE events at a time and a buffered one whole once it has all arrived, so neither a keepalive
    nor the error record ever lands inside an engine event or leaves its client with part of the JSON."""
    from cosmos_framework.posttrain.roles.rollout.serving.proxy import KEEPALIVE, PublicationFailed

    chunks = upstream.aiter_bytes()
    if not retract:
        async for chunk in chunks:
            if chunk:
                yield chunk
        return
    # Streaming: the bytes of an engine event not yet complete; buffered: the whole body. A bytearray grows in place:
    # a routed-experts reply can be tens of MiB.
    pending = bytearray()
    try:
        async with aclosing(proxy._paced(chunks, keepalive=streaming)) as paced:
            async for chunk in paced:
                if chunk is None:
                    if not pending:  # a keepalive waits for the event in progress to complete
                        yield KEEPALIVE
                    continue
                pending.extend(chunk)
                if streaming and (end := pending.rfind(b"\n\n")) >= 0:
                    yield bytes(pending[: end + 2])
                    del pending[: end + 2]
    except PublicationFailed as failed:
        yield _publication_record(proxy, failed.reason, streaming=streaming)
        return
    if pending:
        yield bytes(pending)


@dataclass(frozen=True)
class _StatelessPlan:
    prompt_id: str | None
    group_prompt: PreparedRolloutPrompt | None
    prompt_token_ids: list[int]
    replica: int | None
    training: bool
    streaming: bool
    sampling_params: JsonObject
    expected_version: int | None


def _parse_stateless_request(proxy: AgentProxy, body: JsonObject) -> _StatelessPlan:
    """Validate and resolve a one-shot single-turn request using ``AgentProxy``'s shared contracts."""
    if not isinstance(proxy.family, SingleTurn):
        raise HTTPException(400, "stateless single-turn endpoint requires the SingleTurn family")
    if body.get("model") != proxy.config.model:
        raise HTTPException(400, f"model must be the served model {proxy.config.model!r}")
    purpose = body.get("purpose", "training")
    if purpose not in SESSION_PURPOSES:
        raise HTTPException(400, f"purpose must be one of {SESSION_PURPOSES}, got {purpose!r}")

    prompt_id = body.get("prepared_prompt_id")
    prompt_token_ids = body.get("prompt_token_ids")
    group_prompt: PreparedRolloutPrompt | None = None
    if prompt_id is not None:
        if not isinstance(prompt_id, str) or prompt_token_ids is not None:
            raise HTTPException(400, "prepared_prompt_id and prompt_token_ids are mutually exclusive")
        try:
            group_prompt = proxy.prepared_prompts.get(prompt_id)
        except ValueError as error:
            raise HTTPException(400, str(error)) from error
        prompt_token_ids = group_prompt.token_ids
    else:
        try:
            prompt_token_ids = proxy.validate_prompt_token_ids(prompt_token_ids)
        except ValueError as error:
            raise HTTPException(400, getattr(error, "message", str(error))) from error

    replica = body.get("rollout_replica")
    if replica is not None and (
        group_prompt is not None or type(replica) is not int or not 0 <= replica < len(proxy.pool.urls)
    ):
        raise HTTPException(400, "rollout_replica must identify a valid text engine index")

    chat: JsonObject = {
        key: body[key]
        for key in (*_SAMPLING_KEYS, "max_tokens", "max_completion_tokens", "n")
        if body.get(key) is not None
    }
    try:
        _, requested_max = proxy.apply_sampling_and_budget(chat, purpose=purpose, return_sample=True)
    except ValueError as error:
        raise HTTPException(400, getattr(error, "message", str(error))) from error

    remaining = proxy.config.max_model_len - len(prompt_token_ids)
    if remaining <= 0:
        raise HTTPException(
            400,
            f"This model's maximum context length is {proxy.config.max_model_len} tokens. "
            f"However, your prompt has {len(prompt_token_ids)} tokens.",
        )

    training = purpose == "training"
    sampler_top_k = proxy.config.sampler_top_k if training else 0
    collect_routes = training and proxy.config.routed_experts
    streaming = not (collect_routes or sampler_top_k)

    params: JsonObject = {key: chat[key] for key in _SAMPLING_KEYS if key in chat}
    if params.get("top_k") == 0:
        params["top_k"] = -1
    params.update({"logprobs": sampler_top_k, "detokenize": True, "max_tokens": min(requested_max, remaining)})
    if streaming:
        params["stream_interval"] = proxy.config.single_turn_stream_interval

    return _StatelessPlan(
        prompt_id=prompt_id if isinstance(prompt_id, str) else None,
        group_prompt=group_prompt,
        prompt_token_ids=list(prompt_token_ids),
        replica=replica,
        training=training,
        streaming=streaming,
        sampling_params=params,
        expected_version=body.get("weight_version"),
    )


async def _open_upstream(
    proxy: AgentProxy,
    target_url: str,
    payload: JsonObject,
    upstream_headers: dict[str, str],
    stack: AsyncExitStack,
) -> httpx.Response:
    """Open the upstream vLLM generation stream, retrying only pre-send connection failures."""
    max_attempts = 3
    for attempt in range(max_attempts):
        try:
            headers = upstream_headers if attempt < max_attempts - 1 else {**upstream_headers, "Connection": "close"}
            return await stack.enter_async_context(
                proxy.engines.stream("POST", target_url + "/inference/v1/generate", json=payload, headers=headers)
            )
        except _PRE_SEND_ERRORS as error:
            if attempt == max_attempts - 1:
                raise
            proxy.single_turn_stats["retries"] += 1
            print(
                f"Single-turn pre-send retry {attempt + 1}/{max_attempts - 1}: "
                f"engine={target_url} error={type(error).__name__} "
                f"(retries={proxy.single_turn_stats['retries']})",
                flush=True,
            )
    raise AssertionError("unreachable")


async def _open_watched(
    proxy: AgentProxy,
    target_url: str,
    payload: JsonObject,
    upstream_headers: dict[str, str],
    stack: AsyncExitStack,
    *,
    request: Request | None,
    retract: bool,
) -> httpx.Response:
    """``_open_upstream``, ended early when the client leaves (``request``) or, retract, when a publication fails
    (``PublicationFailed``): vLLM can hold a generation's headers through a whole publication."""
    from cosmos_framework.posttrain.roles.rollout.serving.proxy import PublicationFailed

    open_task = asyncio.create_task(_open_upstream(proxy, target_url, payload, upstream_headers, stack))
    disconnect_task = asyncio.create_task(_wait_for_disconnect(request)) if request is not None else None
    failed_task = asyncio.create_task(proxy._publication_failed.wait()) if retract else None
    watchers = {task for task in (disconnect_task, failed_task) if task is not None}
    try:
        done, _ = await asyncio.wait({open_task, *watchers}, return_when=asyncio.FIRST_COMPLETED)
        if disconnect_task in done:
            raise ClientDisconnect()
        if failed_task in done:
            raise PublicationFailed(proxy.publication_failure or "publication_failed")
        return await open_task
    finally:
        for task in (open_task, *watchers):
            if not task.done():
                task.cancel()
        # AnyIO cancels again at every await after a disconnect: let the open unwind before the caller closes it.
        with anyio.CancelScope(shield=True):
            await asyncio.gather(open_task, *watchers, return_exceptions=True)


async def _wait_for_disconnect(request: Request) -> None:
    """Block until the client disconnects so pre-header upstream awaits abort promptly."""
    if getattr(request, "_is_disconnected", False):
        return
    while True:
        message = await request.receive()
        if message.get("type") == "http.disconnect":
            return


async def _relay_streaming(
    proxy: AgentProxy,
    *,
    request: Request,
    target_url: str,
    request_id: str,
    payload: JsonObject,
    upstream_headers: dict[str, str],
    response_headers: dict[str, str],
    release_resources: Callable[[], None],
    retract: bool,
) -> Response:
    """Open streaming upstream before committing HTTP 200 while watching for client disconnects and, retract, for a
    failed publication, which answers with its real 503 since nothing was sent yet."""
    from cosmos_framework.posttrain.roles.rollout.serving.proxy import PublicationFailed, SessionStreamingResponse

    stack = AsyncExitStack()
    try:
        upstream = await _open_watched(
            proxy, target_url, payload, upstream_headers, stack, request=request, retract=retract
        )
        if upstream.is_error:
            detail = (await upstream.aread()).decode("utf-8", errors="replace")
            if upstream.status_code >= 500:
                proxy.pool.suspend(target_url, reason=f"HTTP {upstream.status_code}")
            with anyio.CancelScope(shield=True):
                await stack.aclose()
            release_resources()
            raise HTTPException(upstream.status_code, detail[:1024])
    except HTTPException:
        raise
    except ClientDisconnect:
        with anyio.CancelScope(shield=True):
            try:
                await proxy.abort_engine_request(target_url, request_id)
                await stack.aclose()
            finally:
                release_resources()
        return Response(status_code=499)
    except PublicationFailed as failed:
        with anyio.CancelScope(shield=True):
            try:
                await stack.aclose()
            finally:
                release_resources()
        # on_publication_failure already aborts this request on every engine.
        raise proxy.publication_error(failed.reason, committed=False) from failed
    except BaseException as error:
        if isinstance(error, httpx.HTTPError) and not isinstance(error, httpx.PoolTimeout):
            proxy.pool.suspend(target_url, reason=type(error).__name__)
        with anyio.CancelScope(shield=True):
            try:
                if not isinstance(error, _PRE_SEND_ERRORS):
                    await proxy.abort_engine_request(target_url, request_id)
                await stack.aclose()
            finally:
                release_resources()
        raise

    started_relay = False

    async def release_open_stream() -> None:
        try:
            if not started_relay:
                try:
                    await proxy.abort_engine_request(target_url, request_id)
                finally:
                    await stack.aclose()
        finally:
            release_resources()

    async def relay_bytes() -> AsyncGenerator[bytes, None]:
        nonlocal started_relay
        started_relay = True
        completed = False
        try:
            async with aclosing(_relayed(proxy, upstream, retract=retract, streaming=True)) as relayed:
                async for raw_chunk in relayed:
                    yield raw_chunk
            completed = True
        except BaseException:
            if not completed:
                with anyio.CancelScope(shield=True):
                    await proxy.abort_engine_request(target_url, request_id)
            raise
        finally:
            with anyio.CancelScope(shield=True):
                try:
                    await stack.aclose()
                finally:
                    release_resources()

    return SessionStreamingResponse(
        relay_bytes(),
        release_open_stream,
        media_type="text/event-stream",
        headers=response_headers,
    )


def _relay_non_streaming(
    proxy: AgentProxy,
    *,
    target_url: str,
    request_id: str,
    payload: JsonObject,
    upstream_headers: dict[str, str],
    response_headers: dict[str, str],
    release_resources: Callable[[], None],
    retract: bool,
) -> Response:
    """Relay a non-streaming JSON generation (routed experts or sampler top-k) with shielded abort."""
    from cosmos_framework.posttrain.roles.rollout.serving.proxy import PublicationFailed, SessionStreamingResponse

    async def relay_bytes() -> AsyncGenerator[bytes, None]:
        completed = False
        stack = AsyncExitStack()
        try:
            try:
                upstream = await _open_watched(
                    proxy, target_url, payload, upstream_headers, stack, request=None, retract=retract
                )
            except PublicationFailed as failed:
                # Its 200 is already sent; on_publication_failure aborts the engine request.
                yield _publication_record(proxy, failed.reason, streaming=False)
                completed = True
                return
            if upstream.is_error:
                detail = (await upstream.aread()).decode("utf-8", errors="replace")
                if upstream.status_code >= 500:
                    proxy.pool.suspend(target_url, reason=f"HTTP {upstream.status_code}")
                yield json.dumps({"error": f"Engine HTTP {upstream.status_code}: {detail[:1024]}"}).encode("utf-8")
                completed = True
                return
            async with aclosing(_relayed(proxy, upstream, retract=retract, streaming=False)) as relayed:
                async for raw_chunk in relayed:
                    yield raw_chunk
            completed = True
        except httpx.HTTPError as error:
            if not isinstance(error, httpx.PoolTimeout):
                proxy.pool.suspend(target_url, reason=type(error).__name__)
            if not isinstance(error, _PRE_SEND_ERRORS):
                with anyio.CancelScope(shield=True):
                    await proxy.abort_engine_request(target_url, request_id)
            yield json.dumps({"error": f"Engine transport error: {error}"}).encode("utf-8")
            completed = True
            return
        except BaseException:
            if not completed:
                with anyio.CancelScope(shield=True):
                    await proxy.abort_engine_request(target_url, request_id)
            raise
        finally:
            with anyio.CancelScope(shield=True):
                try:
                    await stack.aclose()
                finally:
                    release_resources()

    return SessionStreamingResponse(
        relay_bytes(),
        release_resources,
        media_type="application/json",
        headers=response_headers,
    )


async def stream_single_turn_stateless(proxy: AgentProxy, body: JsonObject, request: Request) -> Response:
    """Execute one stateless single-turn generation with raw SSE/JSON pass-through and zero-TOCTOU gating."""
    proxy.authorize_admin(request)
    plan = _parse_stateless_request(proxy, body)
    await proxy.wait_at_session_gate()

    # Resolve healthy candidates BEFORE the admission check so no await intervenes between checking
    # SharedAdmission["open"] and recording request_id in proxy._inflight_single_turn.
    healthy_indices: list[int] | None = None
    if plan.group_prompt is None:
        if plan.replica is not None:
            if await proxy.pool.next_renderer(replica=plan.replica) is None:
                raise HTTPException(503, "requested single-turn engine replica is unavailable")
        else:
            healthy_indices = await proxy.pool.healthy_indices()
            if not healthy_indices:
                raise HTTPException(503, "no qualified engine available for single-turn generation")

    admission = proxy.admission
    if not admission["open"]:
        raise HTTPException(503, "session admission is closed while rollout weights are updated")
    admitted_version = admission["weight_version"]
    if proxy.config.weight_updates and plan.expected_version is not None and admitted_version != plan.expected_version:
        raise HTTPException(
            409,
            f"single-turn requested weight version {plan.expected_version}; serving {admitted_version}",
        )

    request_id = uuid4().hex
    mode = proxy.session_mode("training" if plan.training else "evaluation")
    proxy._inflight_single_turn[request_id] = mode
    acquired_engine_idx: int | None = None
    released = False

    def release_resources() -> None:
        nonlocal released
        if released:
            return
        released = True
        proxy._inflight_single_turn.pop(request_id, None)
        if plan.group_prompt is not None and plan.prompt_id is not None:
            proxy.prepared_prompts.consume_one(plan.prompt_id)
        elif acquired_engine_idx is not None and proxy.load_tracker is not None:
            proxy.load_tracker.release(acquired_engine_idx, 1)

    try:
        if plan.group_prompt is not None:
            target_url = plan.group_prompt.worker
        elif proxy.load_tracker is not None:
            acquired_engine_idx = proxy.load_tracker.acquire(weight=1, healthy=healthy_indices, replica=plan.replica)
            target_url = proxy.pool.urls[acquired_engine_idx]
        else:
            assert healthy_indices is not None or plan.replica is not None
            target_url = proxy.pool.urls[plan.replica if plan.replica is not None else healthy_indices[0]]
        expected_worker_id = proxy.pool.worker_id_for_url(target_url) or ""
    except BaseException:
        release_resources()
        raise

    payload: JsonObject = {
        "request_id": request_id,
        "model": proxy.config.model,
        "token_ids": plan.prompt_token_ids,
        "sampling_params": plan.sampling_params,
        "stream": plan.streaming,
        "return_token_ids": True,
    }
    if plan.group_prompt is not None and plan.group_prompt.features is not None:
        payload["features"] = plan.group_prompt.features

    upstream_headers = {"X-Session-ID": request_id}
    if plan.training:
        upstream_headers["X-Posttrain-Training"] = "1"
    response_headers = {
        "X-Posttrain-Request-Id": request_id,
        "X-Posttrain-Weight-Version": "" if admitted_version is None else str(admitted_version),
        "X-Posttrain-Weight-Update-Mode": mode,
        "X-Posttrain-Engine-Worker-Id": expected_worker_id,
        "X-Posttrain-Effective-Sampling": json.dumps(plan.sampling_params, separators=(",", ":")),
        "X-Posttrain-Upstream-Streaming": "1" if plan.streaming else "0",
    }

    if plan.streaming:
        return await _relay_streaming(
            proxy,
            request=request,
            target_url=target_url,
            request_id=request_id,
            payload=payload,
            upstream_headers=upstream_headers,
            response_headers=response_headers,
            release_resources=release_resources,
            retract=mode == "retract",
        )
    return _relay_non_streaming(
        proxy,
        target_url=target_url,
        request_id=request_id,
        payload=payload,
        upstream_headers=upstream_headers,
        response_headers=response_headers,
        release_resources=release_resources,
        retract=mode == "retract",
    )
