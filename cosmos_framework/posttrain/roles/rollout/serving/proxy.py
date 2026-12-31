# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Agent protocol ingress over the independent token server and TITO journal."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import copy
import dataclasses
import hashlib
import inspect
import io
import json
import re
import secrets
import time
from builtins import ExceptionGroup
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, TypeGuard, TypeVar, cast
from uuid import uuid4

import anyio
import httpx
import numpy as np
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.types import Receive, Scope, Send

from cosmos_framework.posttrain.roles.rollout.serving.abort_control import AbortControl
from cosmos_framework.posttrain.roles.rollout.serving.auth import authorize
from cosmos_framework.posttrain.roles.rollout.serving.auth import credential as _credential
from cosmos_framework.posttrain.roles.rollout.serving.config import ServingConfig
from cosmos_framework.posttrain.roles.rollout.serving.engines import EnginePool, RenderRoute
from cosmos_framework.posttrain.roles.rollout.serving.families import (
    SingleTurn,
    load_family,
    uses_shared_engine_load,
)
from cosmos_framework.posttrain.roles.rollout.serving.generation_load import parse_engine_metrics
from cosmos_framework.posttrain.roles.rollout.serving.media import render
from cosmos_framework.posttrain.roles.rollout.serving.parsing import OutputParser
from cosmos_framework.posttrain.roles.rollout.serving.policy import (
    PolicyProxyConfig,
    install_policy_routes,
    policy_lifespan,
)
from cosmos_framework.posttrain.roles.rollout.serving.prepared_prompt import PreparedPromptPool, PreparedRolloutPrompt
from cosmos_framework.posttrain.roles.rollout.serving.protocols import NormalizedRequest, normalize_request
from cosmos_framework.posttrain.roles.rollout.serving.publication import WeightPublication, install_weight_routes
from cosmos_framework.posttrain.roles.rollout.serving.sampling import SESSION_PURPOSES
from cosmos_framework.posttrain.roles.rollout.serving.sessions import EvidenceError, Session
from cosmos_framework.posttrain.roles.rollout.serving.sharding import (
    EngineLoadReservation,
    SharedAdmission,
    SharedEngineLoad,
    admission_state,
    issue,
    validate_hex_group_id,
    validate_positive_siblings,
)
from cosmos_framework.posttrain.roles.rollout.serving.streaming import ProtocolStream, RefusedOutput
from cosmos_framework.posttrain.roles.rollout.serving.tito import ContinuationError, PreparedPrompt
from cosmos_framework.posttrain.roles.rollout.serving.tq_export import RoutingRef
from cosmos_framework.posttrain.roles.rollout.serving.types import (
    DIRECT_AGENT,
    DIRECT_GROUPS,
    SINGLE_TURN_AGENT,
    SINGLE_TURN_ENDPOINT,
    SINGLE_TURN_PROMPTS,
    SINGLE_TURN_SIBLINGS_HEADER,
    SINGLE_TURN_STREAM_HEADER,
    STALENESS_ABORTED,
    ClientProtocol,
    JsonObject,
    trajectory_parts,
)
from cosmos_framework.posttrain.roles.rollout.serving.versions import extend_weight_version_spans
from cosmos_framework.posttrain.roles.rollout.serving.vision import INVALID_VISION_TOKENS, VisionValidator

# How long a retry waits for a live generation of the same request, abandoned by its client, to end.
DUPLICATE_GRACE_SECONDS = 2.0
# A registration reply can reach the forwarder without ever reaching its owner.
REGISTRATION_LEASE_SECONDS = 60.0
# Transport only. Neither hidden decode progress nor a publication pause is a model delta.
KEEPALIVE = b": keepalive\n\n"
# Why a retract publication ended its calls and training sessions: worker 0 reported the publication failed, or it
# outlived ``serving.publication_timeout``.
PUBLICATION_FAILURES = ("publication_failed", "publication_timeout")


class InvalidRequestError(ValueError):
    """A rejected client request whose offending field vLLM reports as ``param``."""

    def __init__(self, message: str, param: str) -> None:
        super().__init__(message)
        self.param = param


class ProtocolError(Exception):
    """Client-visible failure rendered in the error schema vLLM uses for the same endpoint.

    A failed generation also names its ``reason``, the HTTP status vLLM answered with (``upstream_status``), and
    whether its client had already received ``200`` (``committed``); its body, SSE ``error`` event and request record
    carry all three (``fields``).
    """

    def __init__(
        self,
        status: int,
        message: str,
        error_type: str,
        param: str | None = None,
        *,
        reason: str | None = None,
        upstream_status: int | None = None,
        committed: bool = False,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.error_type = error_type
        self.param = param
        self.reason = reason
        self.upstream_status = upstream_status
        self.committed = committed

    @property
    def fields(self) -> JsonObject:
        if self.reason is None:
            return {}
        return {
            "reason": self.reason,
            "upstream_status": self.upstream_status,
            "committed": self.committed,
            **({"retryable": False} if self.reason in (INVALID_VISION_TOKENS, STALENESS_ABORTED) else {}),
        }


def _vision_error(*, committed: bool = False) -> ProtocolError:
    return ProtocolError(
        400,
        "Invalid visual token layout; the session cannot continue",
        "BadRequestError",
        reason=INVALID_VISION_TOKENS,
        committed=committed,
    )


def _check_session(session: Session) -> None:
    if session.vision_issue is not None:
        raise _vision_error()


def _render_route(pool: EnginePool, session: Session, *, generation: bool = False) -> RenderRoute:
    """Token counting and generation share a collection. Only generation can export SFT sources."""
    route = pool.route(session.id, lambda: _check_session(session))
    route.retry_transient = generation and session.metadata.get("purpose") == "training"
    if isinstance(collection := session.metadata.get("tq_collection"), str):
        route.collection = collection
        route.capture_sft = generation and session.metadata.get("tq_sft") is True
        route.capture_decoded = generation and session.metadata.get("rl_decoded_images") is True
    return route


_Record = TypeVar("_Record")


class PublicationFailed(RuntimeError):
    """A retract publication failed while a call waited on vLLM (``AgentProxy.on_publication_failure``)."""

    def __init__(self, reason: str) -> None:
        super().__init__(f"rollout weight publication ended with {reason}")
        self.reason = reason


class UpstreamError(RuntimeError):
    """vLLM failed a generation: an error response before its stream, an error record inside it (vLLM validates
    most of a streaming request only after its own 200), or no terminal record. ``status`` is the code vLLM gave."""

    def __init__(self, message: str, status: int | None = None, error_type: str | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.error_type = error_type

    @classmethod
    def from_response(cls, status: int, body: bytes) -> UpstreamError:
        text = body.decode("utf-8", errors="replace")
        try:
            error = json.loads(text).get("error")
        except (ValueError, AttributeError):
            error = None
        if isinstance(error, dict) and isinstance(error.get("message"), str):
            return cls.from_record(error, status)
        return cls(text, status)

    @classmethod
    def from_record(cls, error: object, status: int | None = None) -> UpstreamError:
        """vLLM's ``ErrorResponse.error`` (``message``, ``type``, ``code``); its ``code`` stands in for ``status``."""
        if not isinstance(error, dict) or not isinstance(error.get("message"), str):
            return cls(f"Engine error: {error}", status)
        code, kind = error.get("code"), error.get("type")
        if status is None and type(code) is int and 400 <= code < 600:
            status = code
        return cls(error["message"], status, kind if isinstance(kind, str) else None)


def _generation_failure(error: BaseException, *, committed: bool) -> ProtocolError:
    """The status and reason of a generation that failed after it was handed to vLLM. Before ``committed``, transport
    failures answer 503 and vLLM's own errors keep vLLM's status, also when vLLM sent its error inside its stream."""
    if isinstance(error, ProtocolError):
        # A placement waiting on qualification can itself encounter a failed publication or a stale session.
        return error
    message = f"{type(error).__name__}: {error}"
    if isinstance(error, UpstreamError) and error.status is not None:
        client = error.status < 500
        return ProtocolError(
            error.status,
            message,
            error.error_type or ("BadRequestError" if client else "InternalServerError"),
            reason="upstream_rejected" if client else "upstream_error",
            upstream_status=error.status,
            committed=committed,
        )
    if isinstance(error, httpx.TimeoutException):
        status, reason = 503, "upstream_timeout"
    elif isinstance(error, httpx.TransportError):
        status, reason = 503, "upstream_unavailable"
    elif isinstance(error, EvidenceError):
        status, reason = 502, "evidence_error"
    elif isinstance(error, RefusedOutput):
        status, reason = 502, "output_refused"
    elif isinstance(error, UpstreamError):
        status, reason = 502, "upstream_error"
    elif not isinstance(error, Exception):
        # Cancellation: the client left, or the session was released under the call.
        status, reason = 499, "client_disconnected"
    else:
        status, reason = 502, "internal_error"
    return ProtocolError(status, message, "InternalServerError", reason=reason, committed=committed)


def _request_failure(
    error: ValueError | httpx.HTTPError | ContinuationError, *, training: bool = False, direct_eval: bool = False
) -> ProtocolError:
    if isinstance(error, ContinuationError):
        return ProtocolError(500, str(error), "InternalServerError")
    if isinstance(error, ValueError):
        return ProtocolError(400, str(error), "BadRequestError", getattr(error, "param", None))
    if isinstance(error, httpx.HTTPStatusError):
        # Direct evaluation decides whether to retry on resume after checking the released session.
        if direct_eval and error.response.status_code == 408:
            return ProtocolError(408, "Renderer request timed out", "RequestTimeoutError")
        if (training or direct_eval) and error.response.status_code == 429:
            return ProtocolError(429, "Renderer rate limited", "RateLimitError")
        client = error.response.status_code < 500
        return ProtocolError(
            400 if client else 502,
            f"{error.request.url.path}: {error.response.text}",
            "BadRequestError" if client else "InternalServerError",
        )
    return ProtocolError(502, str(error) or type(error).__name__, "InternalServerError")


def _context_length_error(max_model_len: int, output_tokens: int, prompt_tokens: int) -> InvalidRequestError:
    # vLLM 0.30.0 renderers/params.py wording; OpenAI-compatible clients (LiteLLM,
    # Harbor Terminus-2) recognize "maximum context length" as a context overflow.
    return InvalidRequestError(
        f"This model's maximum context length is {max_model_len} tokens. However, you requested "
        f"{output_tokens} output tokens and your prompt contains {prompt_tokens} input tokens, "
        f"for a total of {output_tokens + prompt_tokens} tokens. Please reduce the length of the "
        "input prompt or the number of requested output tokens.",
        "input_tokens",
    )


class _LeasedSession(Session):
    """Only opted-in sessions need an acknowledgement. No separate history of confirmed IDs."""

    lease: asyncio.TimerHandle | None = None


def _registration_pending(session: Session) -> TypeGuard[_LeasedSession]:
    return isinstance(session, _LeasedSession) and session.lease is not None


class _RegistrationResponse(JSONResponse):
    """Return ownership to the proxy when the registration reply cannot reach its caller."""

    def __init__(self, value: JsonObject, abandon: Callable[[], Awaitable[None]]) -> None:
        super().__init__(value)
        self.abandon = abandon

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            # The whole request body has been consumed. The owner may have left during drain or render.
            if await Request(scope, receive).is_disconnected():
                raise HTTPException(499, "registration owner disconnected")
            await super().__call__(scope, receive, send)
        except BaseException:
            with anyio.CancelScope(shield=True):
                await self.abandon()
            raise


class SessionStreamingResponse(StreamingResponse):
    """Own cleanup even when sending headers fails before the iterator is entered."""

    def __init__(
        self,
        stream: AsyncGenerator[bytes, None],
        release: Callable[[], Awaitable[None] | None],
        *,
        media_type: str = "text/event-stream",
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(stream, media_type=media_type, headers=headers)
        self._stream = stream
        self._release = release

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                try:
                    await self._stream.aclose()
                finally:
                    result = self._release()
                    if inspect.isawaitable(result):
                        await result


_SessionStreamingResponse = SessionStreamingResponse


async def _engine_lines(response: httpx.Response) -> AsyncIterator[str]:
    # HTTPX aiter_lines uses str.splitlines(), which also splits Unicode separators
    # inside valid JSON strings. SSE line boundaries are CR/LF bytes only.
    pending: list[bytes] = []
    async for chunk in response.aiter_bytes():
        for line in chunk.splitlines(keepends=True):
            pending.append(line)
            if line.endswith((b"\r", b"\n")):
                yield b"".join(pending).decode("utf-8")
                pending.clear()
    if pending:
        yield b"".join(pending).decode("utf-8")


async def engine_records(response: httpx.Response, *, streaming: bool) -> AsyncGenerator[str, None]:
    """Yield raw JSON text frames from a streaming SSE or non-streaming engine response."""
    if not streaming:
        yield (await response.aread()).decode("utf-8")
        return
    async for line in _engine_lines(response):
        if line.startswith("data:"):
            data = line[5:].strip()
            if data == "[DONE]":
                return
            yield data


_engine_records = engine_records


def _detach_routing(
    chunk: JsonObject, request_id: str, session: Session | None = None
) -> np.ndarray | RoutingRef | None:
    """Validate native routing metadata or detach file-mode .npy data from a finished chunk."""
    routed = None
    for choice in chunk.get("choices", []):
        encoded = choice.get("routed_experts")
        if encoded is None:
            continue
        if routed is not None:
            raise EvidenceError("one generation returned its routed experts more than once")
        collection = session.metadata.get("tq_collection") if session is not None else None
        if session is not None and isinstance(collection, str):
            if not isinstance(encoded, dict):
                raise EvidenceError("Engine did not return a native TQ routing reference")
            try:
                routed = RoutingRef.parse(encoded, collection, session.id, request_id)
            except (KeyError, TypeError, ValueError) as error:
                raise EvidenceError(f"Invalid TQ routing reference: {error}") from error
        else:
            routed = np.load(io.BytesIO(base64.b64decode(encoded, validate=True)), allow_pickle=False)
            choice["routed_experts"] = {"recorded_as": f"routing/{request_id}.npy"}
    return routed


def _credential_digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def extract_choice_evidence(
    choice: JsonObject,
    ids: list[int],
    probabilities: list[float | None],
    weight_version_spans: list[JsonObject],
    *,
    collect_routes: bool,
    sampler_top_k: int,
    sample_evidence: JsonObject,
) -> tuple[list[int], str | None]:
    """Append one engine choice's tokens/logprobs/weight version spans and validate optional single-turn proofs."""
    delta_ids = choice.get("token_ids") or []
    entries = (choice.get("logprobs") or {}).get("content") or []
    if collect_routes:
        routes = choice.get("routed_experts")
        if not isinstance(routes, str) or not routes:
            raise EvidenceError("Engine omitted routed experts required for routing replay")
        sample_evidence["routed_experts"] = routes
    if sampler_top_k:
        head = (choice.get("logprobs") or {}).get("sampler_head")
        if not isinstance(head, dict) or head.get("k") != sampler_top_k:
            raise EvidenceError("Engine omitted the ranked logprobs required for score centering")
        sample_evidence["sampler_head"] = head
    try:
        # Checked whole before it appends, so a refused choice leaves ids, logprobs and spans aligned.
        extend_weight_version_spans(weight_version_spans, choice.get("weight_version_spans"), len(delta_ids))
    except ValueError as error:
        raise EvidenceError(str(error)) from error
    ids.extend(delta_ids)
    observed = [
        entries[index].get("logprob")
        if index < len(entries) and entries[index].get("token") == f"token_id:{token_id}"
        else None
        for index, token_id in enumerate(delta_ids)
    ]
    probabilities.extend(observed)
    if len(entries) != len(delta_ids) or any(value is None for value in observed):
        raise EvidenceError("Engine output tokens have missing or misaligned logprobs")
    if "text" not in choice:
        raise EvidenceError("Engine lacks the qualified text-stream extension")
    return delta_ids, choice.get("finish_reason")


_KV_METRIC_RE = re.compile(
    r"^vllm:(?:kv|gpu)_cache_usage_perc(?:\{[^}]*\})?\s+([\d.eE+-]+)",
    re.MULTILINE,
)
_KV_POLL_INTERVAL_SECONDS = 2.0


class DirectGroupPool:
    """Proxy-owned group-level engine reservation backed by ``SharedEngineLoad`` for Direct single-turn draws.

    Explicit ``POST/DELETE /admin/direct/groups`` separates group-level engine reservation from per-sibling
    session open so unsubmitted slots (e.g., cancelled or failed before session open) are reclaimed
    deterministically on ``DELETE`` or proxy shutdown without relying on proxy-side TTL heuristics.
    """

    def __init__(self, engines: EnginePool, load_tracker: SharedEngineLoad | None = None) -> None:
        self.engines = engines
        self.load_tracker = load_tracker
        # ``None`` marks an in-flight registration before the first ``await`` so concurrent duplicate IDs fail 409.
        self._groups: dict[str, EngineLoadReservation | None] = {}

    async def acquire(self, group_id: str, *, siblings: int) -> int:
        try:
            validate_hex_group_id(group_id, label="a Direct group")
            validate_positive_siblings(siblings, label="Direct group")
        except ValueError as error:
            raise HTTPException(400, str(error)) from error
        if group_id in self._groups:
            raise HTTPException(409, "Direct group ID already registered")
        self._groups[group_id] = None
        try:
            if self.load_tracker is not None:
                healthy = await self.engines.healthy_indices()
                if not healthy:
                    raise HTTPException(503, "no qualified engine for Direct group placement")
                engine_idx = self.load_tracker.acquire(weight=siblings, healthy=healthy)
            else:
                worker = await self.engines.next_renderer()
                if worker is None:
                    raise HTTPException(503, "no qualified engine for Direct group placement")
                engine_idx = self.engines.urls.index(worker)
            self._groups[group_id] = EngineLoadReservation(self.load_tracker, engine_idx, siblings)
            return engine_idx
        except BaseException:
            if self._groups.get(group_id) is None:
                self._groups.pop(group_id, None)
            raise

    def replica_for(self, group_id: str) -> int | None:
        """Return the engine index owned by an active Direct group, or ``None`` if unknown or pending."""
        group = self._groups.get(group_id)
        return group.engine_idx if group is not None else None

    def consume_one(self, group_id: str) -> None:
        """Release one sibling slot from this group's upfront ``SharedEngineLoad`` reservation."""
        group = self._groups.get(group_id)
        if group is not None:
            group.consume_one()

    def transfer_one(self, group_id: str, new_engine_idx: int) -> bool:
        """Transfer one reserved sibling slot from the group's original engine to ``new_engine_idx`` on failover."""
        group = self._groups.get(group_id)
        if group is None:
            return False
        return group.transfer_one(new_engine_idx)

    def release(self, group_id: str) -> None:
        """Idempotently release any remaining reserved slots for ``group_id``."""
        group = self._groups.pop(group_id, None)
        if group is not None:
            group.release_remaining()

    def close(self) -> None:
        for group_id in tuple(self._groups):
            self.release(group_id)


class AgentProxy:
    def __init__(
        self,
        config: ServingConfig,
        process_index: int = 0,
        shared_admission: SharedAdmission | None = None,
        shared_load: SharedEngineLoad | None = None,
    ) -> None:
        from transformers import AutoTokenizer
        from vllm.tokenizers.hf import get_cached_tokenizer

        if not 0 <= process_index < config.processes:
            raise ValueError(f"proxy worker {process_index} is not one of serving.processes={config.processes}")
        self.config = config
        # This worker opens only sessions whose id and credential name it (``sharding``).
        self.process_index = process_index
        self.admin_token = _credential(config.admin_token_file)
        backend_token = _credential(config.backend_token_file) if config.backend_token_file else None
        headers = {"Authorization": "Bearer " + backend_token} if backend_token else {}
        per_worker_conns = max(128, -(-config.router_max_connections // config.processes) * 2)
        keepalive_conns = min(per_worker_conns, 512)
        # Keep client-side idle expiry strictly below uvicorn's 5s default so reused engine sockets
        # never race with server-side keep-alive teardown.
        pool_limits = httpx.Limits(
            max_connections=per_worker_conns,
            max_keepalive_connections=keepalive_conns,
            keepalive_expiry=3.0,
        )
        self.backend = httpx.AsyncClient(
            base_url=config.router_url,
            headers=headers,
            timeout=config.request_timeout,
            limits=pool_limits,
        )
        # Every engine renders the sessions assigned to it and answers identity checks, single-turn draws, and aborts.
        self.engines = httpx.AsyncClient(headers=headers, timeout=config.request_timeout, limits=pool_limits)

        # Render and stateless generation can hold every data connection during cancellation.
        # Keep both cancellation and recovery independent of those streams and of each other.
        def control_client(limit: int, timeout: float) -> httpx.AsyncClient:
            return httpx.AsyncClient(
                headers=headers, timeout=timeout, limits=httpx.Limits(max_connections=limit, keepalive_expiry=3.0)
            )

        self.abort_client = control_client(128, config.abort_timeout)
        self.abort_control = AbortControl(self.abort_client, config.abort_timeout)
        self.health_client = control_client(32, config.render_timeout)
        family = load_family(config.model_family)
        mode = SingleTurn.logprobs_mode(config.sampler_top_k) if family is SingleTurn else family.training_logprobs_mode
        self.pool = EnginePool(
            self.engines,
            config.worker_urls,
            config.revision,
            config.render_timeout,
            logprobs_mode=mode if config.weight_updates else None,
            single_turn=family is SingleTurn,
            process_index=process_index,
            health_client=self.health_client,
        )
        # Official parser construction otherwise rebuilds the large vocabulary per request.
        self.tokenizer = get_cached_tokenizer(
            AutoTokenizer.from_pretrained(
                config.tokenizer_path or config.model,
                revision=config.revision,
                trust_remote_code=config.trust_remote_code,
            )
        )
        family.load_parsers()
        self.family = family(self.tokenizer)
        self.vision: VisionValidator | None = None
        # A shared service can collect training and held-out episodes with independent placement policies.
        self._native_purposes = {
            purpose
            for purpose, policy in (
                ("training", config.multi_turn_session_routing),
                ("evaluation", config.multi_turn_eval_session_routing),
            )
            if policy == "least_load" and len(self.pool.urls) > 1 and family is not SingleTurn
        }
        self.load_tracker = shared_load
        if self.load_tracker is None and uses_shared_engine_load(
            family,
            direct_group_affinity=config.direct_group_affinity,
            multi_turn_session_routing=config.multi_turn_session_routing,
            multi_turn_eval_session_routing=config.multi_turn_eval_session_routing,
            replicas=len(config.worker_urls),
        ):
            self.load_tracker = SharedEngineLoad(None, len(config.worker_urls), config.engine_max_num_seqs or 128)
        self._native_load = self.load_tracker if self._native_purposes else None
        # Enabling Native placement alone must not change sibling placement or reserve Direct groups.
        group_load = self.load_tracker if family is SingleTurn or config.direct_group_affinity else None
        self.prepared_prompts = PreparedPromptPool(self.pool, load_tracker=group_load)
        self.direct_groups = DirectGroupPool(self.pool, load_tracker=group_load)
        self.sessions: dict[str, Session] = {}
        self._closing_registrations = False
        # Stateless one-shot single-turn generations currently in flight, by request id, with their
        # ``weight_update_mode`` (``session_mode``; checked by close_session_gate).
        self._inflight_single_turn: dict[str, str] = {}
        self.single_turn_stats: dict[str, int] = {"retries": 0, "aborts_sent": 0, "aborts_failed": 0}
        # Training sessions this worker ended for ``serving.max_weight_version_span``.
        self.version_span_aborts = 0
        self.metrics_client = (
            control_client(32, 1.0)
            if process_index == 0 and self.load_tracker is not None and len(self.pool.urls) > 1
            else None
        )
        self._kv_poller: asyncio.Task[None] | None = None
        # Sessions by the SHA-256 of their credential: a request finds its session without scanning them all.
        self.credentials: dict[str, Session] = {}
        self.identity: JsonObject = {}
        # Session admission and the committed weights it serves. Fixed-weight serving is always open with
        # no version; training serving opens only once the rollout publishes committed weights.
        if config.weight_updates and config.processes > 1 and shared_admission is None:
            raise ValueError("multi-process training requires a shared admission gate")
        self.shared_admission = shared_admission
        self._admission: JsonObject = admission_state(not config.weight_updates, None)
        # Retract: the publication failure this worker acted on (``PUBLICATION_FAILURES``), its signal to the calls,
        # and the wall-clock intervals publications kept admission closed (``paused_intervals``).
        self.publication_failure: str | None = None
        self._publication_failed = asyncio.Event()
        self._pauses: list[tuple[float, float]] = []
        self._paused_since: float | None = None
        self._publication_watcher: asyncio.Task[None] | None = None
        self._background: set[asyncio.Task] = set()

        self.weights = WeightPublication(self, backend_token) if config.weight_updates and process_index == 0 else None
        # Retracted generations retain their backend connections while publication verifies the router.
        # Only the publisher needs this pool, and publication is serialized.
        self.router_control = (
            httpx.AsyncClient(
                base_url=config.router_url,
                headers=headers,
                timeout=config.control_timeout,
                limits=httpx.Limits(max_connections=4, max_keepalive_connections=0),
            )
            if self.weights is not None
            else None
        )

    @property
    def admission(self) -> JsonObject:
        return self._admission if self.shared_admission is None else self.shared_admission.read()

    async def _query_peer_live_sessions(self, endpoint: int | str) -> list[str]:
        headers = {"Authorization": "Bearer " + self.admin_token}
        if isinstance(endpoint, int):
            response = await self.engines.get(
                f"http://127.0.0.1:{endpoint}/admin/admission?live=true",
                headers=headers,
                timeout=self.config.control_timeout,
            )
        else:
            transport = httpx.AsyncHTTPTransport(uds=endpoint)
            async with httpx.AsyncClient(transport=transport, timeout=self.config.control_timeout) as peer:
                response = await peer.get("http://localhost/admin/admission?live=true", headers=headers)
        response.raise_for_status()
        return list(response.json()["live_sessions"])

    def _write_admission(self, state: JsonObject) -> None:
        if self.shared_admission is None:
            self._admission = state
        else:
            self.shared_admission.write(
                state["open"], state["weight_version"], failed=state["failed"], closed_at=state["closed_at"]
            )

    def _update_admission(self, change: Callable[[JsonObject], JsonObject | None]) -> JsonObject:
        """The admission after ``change`` (None keeps it), read and written as one step for every worker."""
        if self.shared_admission is None:
            self._admission = change(self._admission) or self._admission
            return self._admission
        return self.shared_admission.update(change)

    def _past_deadline(self, admission: JsonObject) -> bool:
        closed_at = admission["closed_at"]
        return closed_at is not None and time.monotonic() >= closed_at + self.config.publication_timeout

    def session_mode(self, purpose: str) -> str:
        """The ``weight_update_mode`` of a new session: training sessions follow the service, evaluation sessions
        always drain, since they score one version."""
        return self.config.weight_update_mode if purpose == "training" else "session_drain"

    async def close_session_gate(self) -> list[str]:
        version = self.admission["weight_version"]
        if self.shared_admission is None:
            self._admission = admission_state(False, version)
            return self.live_sessions()
        self.shared_admission.write(False, version)
        # After closing admission an asynchronous renderer assignment must recheck the shared
        # gate before issuing credentials. A worker cannot add another session after its census.
        endpoints = self.shared_admission.endpoints(self.config.processes)
        answers = await asyncio.gather(
            *(
                self._query_peer_live_sessions(endpoint)
                for index, endpoint in enumerate(endpoints)
                if index != self.process_index
            )
        )
        live = self.live_sessions()
        for peer_live in answers:
            live.extend(peer_live)
        return sorted(live)

    def hold_session_gate(self) -> None:
        """Retract: from now the closed admission holds every call, for up to ``serving.publication_timeout``."""
        self._write_admission(admission_state(False, self.admission["weight_version"], closed_at=time.monotonic()))

    def fail_session_gate(self) -> None:
        """Retract: the publication will never reopen admission; every worker ends its calls (``watch_publications``)."""
        self._update_admission(lambda admission: admission | {"open": False, "failed": True})

    def open_session_gate(self, version: int) -> None:
        self._write_admission(admission_state(True, version))

    def reopen_session_gate(self, version: int) -> bool:
        """Retract: reopen admission at ``version`` unless the publication failed or passed its deadline; past it,
        record the publication failed instead. Decided in one step with the deadline check of every other worker
        (``publication_failure_of``), so a worker never ends its calls for a publication that reopened."""

        def reopen(admission: JsonObject) -> JsonObject | None:
            if admission["failed"]:
                return None
            if self._past_deadline(admission):
                return admission | {"failed": True}
            return admission_state(True, version)

        return self._update_admission(reopen)["open"]

    def live_sessions(self) -> list[str]:
        """Sessions and stateless single-turn requests that can still generate and must finish before a weight update:
        all of them under ``session_drain``; under ``retract``, those that do not train (``session_mode``)."""
        active = [
            sid
            for sid, s in self.sessions.items()
            if (s.state in ("OPEN", "SEALING") or s.tasks) and s.metadata.get("weight_update_mode") != "retract"
        ]
        active.extend(rid for rid, mode in self._inflight_single_turn.items() if mode != "retract")
        return sorted(active)

    def publication_failure_of(self, admission: JsonObject) -> str | None:
        """Retract: why the publication that closed ``admission`` will never reopen it (``PUBLICATION_FAILURES``):
        past its deadline on the shared clock, or reported failed by worker 0. A worker that sees the deadline pass
        records the failure in the shared admission in one step with worker 0's reopen (``reopen_session_gate``):
        whichever comes first holds for every worker."""
        if self.config.weight_update_mode != "retract" or admission["open"]:
            return None
        if not admission["failed"]:
            if not self._past_deadline(admission):
                return None

            def timed_out(current: JsonObject) -> JsonObject | None:
                if current["open"] or current["failed"] or not self._past_deadline(current):
                    return None
                return current | {"failed": True}

            admission = self._update_admission(timed_out)
            if admission["open"] or not admission["failed"]:
                return None
        return "publication_timeout" if self._past_deadline(admission) else "publication_failed"

    def publication_error(self, reason: str, *, committed: bool) -> ProtocolError:
        return ProtocolError(
            503,
            f"rollout weight publication ended with {reason}; the session cannot continue",
            "InternalServerError",
            reason=reason,
            committed=committed,
        )

    def version_span_error(self, detail: str = "") -> ProtocolError:
        """A session ended for its weight version span: a client error, so no client retries it."""
        return ProtocolError(
            400,
            f"the session's output would span more than max_weight_version_span="
            f"{self.config.max_weight_version_span} weight versions{detail}; the session cannot continue",
            "BadRequestError",
            reason=STALENESS_ABORTED,
        )

    def check_version_span(self, session: Session, served_version: int) -> None:
        """Retract: refuse a call, and end its session ``staleness_aborted``, when the serving version is more than
        ``serving.max_weight_version_span`` past the oldest version of the session's recorded output. Calls still
        running count once recorded, so a session is caught at its next call; equality is allowed."""
        limit = self.config.max_weight_version_span
        if limit < 0:
            return
        oldest = session.oldest_weight_version()
        if oldest is None or served_version - oldest <= limit:
            return
        session.abort_for_version_span()
        self.version_span_aborts += 1
        print(
            f"Session staleness abort: session={session.id} oldest_weight_version={oldest} "
            f"served_version={served_version} max_weight_version_span={limit} "
            f"(version_span_aborts={self.version_span_aborts})",
            flush=True,
        )
        raise self.version_span_error(f" (oldest output v{oldest}, served v{served_version})")

    async def wait_at_session_gate(self, session: Session | None = None) -> list[float] | None:
        """Retract: hold a call while a publication keeps admission closed (``closed_at``), before anything is sent,
        so a failure still answers with a real status. Returns the wall-clock ``[start, end]`` of the wait, None
        when it did not wait; raises the publication's ``publication_error`` when it fails."""
        if self.config.weight_update_mode != "retract":
            return None
        started = None
        while True:
            if session is not None:
                _check_session(session)
            admission = self._observe(self.admission)
            reason = self.publication_failure or self.publication_failure_of(admission)
            if reason is not None:
                raise self.publication_error(reason, committed=False)
            if admission["open"] or admission["closed_at"] is None:
                return None if started is None else [started, time.time()]
            started = started or time.time()
            await asyncio.sleep(self.config.admission_poll_interval)

    def _observe(self, admission: JsonObject) -> JsonObject:
        """Note a publication's pause from the first read on this worker that sees it start or end: a call forwarded
        after a reopen has read the reopen itself, so no pause that ended before it is counted as its own."""
        if self._paused_since is None and not admission["open"] and admission["closed_at"] is not None:
            # The shared monotonic close time, as wall-clock time on this node.
            self._paused_since = time.time() - (time.monotonic() - admission["closed_at"])
        elif self._paused_since is not None and admission["open"]:
            self._pauses.append((self._paused_since, time.time()))
            self._paused_since = None
        return admission

    def paused_intervals(self, since: float) -> list[list[float]]:
        """The wall-clock intervals since ``since`` in which a retract publication kept admission closed."""
        pauses = [*self._pauses, *([(self._paused_since, time.time())] if self._paused_since is not None else [])]
        return [[max(start, since), end] for start, end in pauses if end > since]

    async def watch_publications(self) -> None:
        """Retract, on every worker: note each publication's pause, and end this worker's calls and training sessions
        as soon as one fails. It reads only shared admission, so it acts even when worker 0 or a replica hangs."""
        while self.publication_failure is None:
            await asyncio.sleep(self.config.admission_poll_interval)
            admission = self._observe(self.admission)
            reason = self.publication_failure_of(admission)
            if reason is not None:
                self.on_publication_failure(reason)

    def on_publication_failure(self, reason: str) -> None:
        """End every retract call and training session of this worker for a failed publication. Calls answer their
        clients themselves (the preparation scope, the pre-header watchers and ``_paced`` end on
        ``_publication_failed``) before anything is cancelled; sessions only become ABORTED with ``abort_reason``; their engine requests are aborted in the
        background, and a replica that does not confirm dies in the relaunch that follows."""
        self.publication_failure = reason
        self._publication_failed.set()
        if self.weights is not None:
            # Worker 0: the transaction never resumes an engine; the trainer's next call fails and relaunches serving.
            self.weights.fail()
        for session in tuple(self.sessions.values()):
            if session.metadata.get("weight_update_mode") == "retract":
                session.abort_by_publication(reason)
                if _registration_pending(session):
                    self.in_background(self.abandon_registration(session))
        stateless = [rid for rid, mode in self._inflight_single_turn.items() if mode == "retract"]
        for url in self.pool.urls if stateless else ():
            for request_id in stateless:
                self.in_background(self.abort_engine_request(url, request_id))

    def in_background(self, work: Awaitable[object]) -> None:
        task = asyncio.ensure_future(work)
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    async def _cancel_on_publication_failure(self, scope: anyio.CancelScope) -> None:
        await self._publication_failed.wait()
        scope.cancel()

    async def _paced(self, records: AsyncIterator[_Record], *, keepalive: bool) -> AsyncGenerator[_Record | None, None]:
        """Retract: the upstream ``records`` of one call, with None whenever a streaming client is due a keepalive
        (silent for ``serving.keepalive_interval`` while admission is closed); raises the publication's error as soon
        as a publication fails, without waiting for the upstream."""
        failed = asyncio.ensure_future(self._publication_failed.wait())
        pending = asyncio.ensure_future(anext(records))
        try:
            while True:
                done, _ = await asyncio.wait(
                    {pending, failed},
                    timeout=self.config.keepalive_interval if keepalive else None,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if failed in done:
                    raise PublicationFailed(self.publication_failure or "publication_failed")
                if pending in done:
                    try:
                        record = pending.result()
                    except StopAsyncIteration:
                        return
                    yield record
                    pending = asyncio.ensure_future(anext(records))
                elif not self.admission["open"]:
                    yield None
        finally:
            for task in (pending, failed):
                task.cancel()
            # AnyIO cancels again at every await after a disconnect: let the upstream read unwind before it is closed.
            with anyio.CancelScope(shield=True):
                await asyncio.gather(pending, failed, return_exceptions=True)

    async def _poll_engine_kv(self) -> None:
        """Worker 0 refreshes placement gauges, independently timestamping Native replicas as they respond."""
        assert self.load_tracker is not None
        client = self.metrics_client
        assert client is not None

        async def fetch(idx: int, url: str) -> float | None:
            sample = None
            try:
                reply = await client.get(url + "/metrics")
                if reply.status_code != 200:
                    return None
                if self._native_load is not None:
                    sample = parse_engine_metrics(reply.text)
                    # Direct training may share this service with load-aware Native evaluation.
                    return sample.kv if self.config.direct_group_affinity else None
                matches = _KV_METRIC_RE.findall(reply.text)
                if not matches:
                    return None
                return max(float(v) for v in matches)
            except Exception:
                return None
            finally:
                if self._native_load is not None:
                    self._native_load.update_engine_metrics(idx, sample)

        while True:
            try:
                await asyncio.sleep(_KV_POLL_INTERVAL_SECONDS)
                readings = await asyncio.gather(*(fetch(i, url) for i, url in enumerate(self.pool.urls)))
                if any(value is not None for value in readings):
                    self.load_tracker.update_kv(readings)
            except asyncio.CancelledError:
                return
            except Exception:
                continue

    async def start(self) -> None:
        baseline = await self.pool.start()
        if self._native_load is not None and "engine_max_num_seqs" in baseline:
            # Auto-sized engines resolve their scheduler limit only after loading the model.
            limit = baseline["engine_max_num_seqs"]
            if type(limit) is not int or limit <= 0:
                raise ValueError("Invalid Native scheduler capacity")
            self._native_load.generation_capacity = limit
        self.vision = self.family.vision_validator(baseline)
        if baseline["return_routed_experts"] != self.config.routed_experts:
            raise ValueError(
                f"the engines return routed experts: {baseline['return_routed_experts']}; this service records them: "
                f"{self.config.routed_experts}. Both follow runtime.return_routed_experts"
            )
        source_files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob("*.py")}
        baseline["proxy_source_sha256"] = hashlib.sha256(json.dumps(source_files, sort_keys=True).encode()).hexdigest()
        baseline["proxy_configuration"] = {
            "model": self.config.model,
            "revision": self.config.revision,
            "max_model_len": self.config.max_model_len,
            "max_tokens": self.config.max_tokens,
            "request_timeout": self.config.request_timeout,
            "render_timeout": self.config.render_timeout,
            "sampling": self.config.sampling,
            "evaluation_sampling": self.config.evaluation_sampling,
            "temperatures": {
                "training": self.config.training_temperature,
                "evaluation": self.config.evaluation_temperature,
            },
            "model_family": self.config.model_family,
            "model_family_files": type(self.family).file_digests(),
        }
        runtime_image = Path(self.config.output_dir) / "runtime-image.json"
        if runtime_image.is_file():
            baseline["runtime_image"] = json.loads(runtime_image.read_text())
        self.identity = baseline
        # Sessions are memory-only; a restart loses trajectories not yet handed to their callers.
        if self.metrics_client is not None:
            self._kv_poller = asyncio.create_task(self._poll_engine_kv())
        if self.config.weight_update_mode == "retract":
            self._publication_watcher = asyncio.create_task(self.watch_publications())

    async def close(self) -> None:
        self._closing_registrations = True
        for task in (self._kv_poller, self._publication_watcher, *self._background):
            if task is not None:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        self._kv_poller = self._publication_watcher = None
        errors = []
        # Discard handlers may remove sessions while release() yields.
        for session in tuple(self.sessions.values()):
            try:
                if _registration_pending(session):
                    await self.abandon_registration(session)
                else:
                    await session.release()
            except Exception as error:
                errors.append(error)
        try:
            await self.prepared_prompts.close()
        except Exception as error:
            errors.append(error)
        self.direct_groups.close()
        if self.weights is not None:
            self.weights.close()
        if self.router_control is not None:
            await self.router_control.aclose()
        if self.metrics_client is not None:
            await self.metrics_client.aclose()
        await self.pool.close()
        await self.health_client.aclose()
        await self.abort_control.aclose()
        await self.abort_client.aclose()
        await self.backend.aclose()
        await self.engines.aclose()
        if errors:
            raise ExceptionGroup("Session shutdown release failed", errors)

    def authorize_admin(self, request: Request) -> None:
        authorize(request, self.admin_token)

    def authorize_session(self, request: Request) -> Session:
        value = request.headers.get("authorization", "").removeprefix("Bearer ")
        session = self.credentials.get(_credential_digest(value))
        # A released session keeps its entry but no credential.
        if session is not None and session.access_token and secrets.compare_digest(value, session.access_token):
            return session
        raise HTTPException(401, "invalid or released session credential")

    def _sync_direct_load_after_render(self, session: Session) -> None:
        """If Direct placement fallback or ``RenderRoute.render()`` moved a session to another engine, move its 1-slot charge."""
        slot = session.direct_load_slot
        if slot is None:
            return
        group_id, old_idx = slot
        current_url = self.pool.renderers.get(session.id)
        if current_url is None or current_url == self.pool.urls[old_idx]:
            return
        try:
            new_idx = self.pool.urls.index(current_url)
        except ValueError:
            return
        if group_id is not None:
            if self.direct_groups.transfer_one(group_id, new_idx):
                session.transfer_direct_load(new_idx)
        elif self.load_tracker is not None:
            self.load_tracker.release(old_idx, 1)
            self.load_tracker.acquire(weight=1, replica=new_idx)
            session.transfer_direct_load(new_idx)
        session.metadata["rollout_replica"] = new_idx

    def _consume_direct_session_slot(self, session: Session) -> None:
        """Release this Direct sibling's reserved engine slot at most once (session-owned state)."""
        slot = session.take_direct_load()
        if slot is None:
            return
        group_id, engine_idx = slot
        if group_id is not None:
            self.direct_groups.consume_one(group_id)
        elif self.load_tracker is not None:
            self.load_tracker.release(engine_idx, 1)

    async def _reserve_native_generation(self, session: Session, task_id: str, served_version: int | None) -> str:
        """Bind at the first real generation. Only the owning event loop can change a session's binding."""
        assert self._native_load is not None
        bound = session.generation_engine_idx
        if bound is None:
            healthy = await self.pool.healthy_indices()
        else:
            healthy = [bound] if await self.pool.qualified_url(bound) is not None else []
        retract = session.metadata["weight_update_mode"] == "retract"
        if retract:
            await self.wait_at_session_gate(session)
        _check_session(session)
        if session.abort_reason in PUBLICATION_FAILURES:
            raise self.publication_error(session.abort_reason, committed=False)
        if session.abort_reason == STALENESS_ABORTED:
            raise self.version_span_error()
        if session.state not in ("OPEN", "SEALING"):
            raise ProtocolError(409, "session closed before dispatch", "BadRequestError", reason="session_closed")
        current = cast(int | None, self.admission["weight_version"])
        if self.config.weight_updates and current != served_version:
            if not retract or current is None or served_version is None or current < served_version:
                raise ProtocolError(
                    409, "weight version changed before dispatch", "BadRequestError", reason="version_error"
                )
        if retract and current is not None:
            # A sibling could have recorded older tokens while this call was preparing.
            self.check_version_span(session, current)
        # No await from this recheck through reserve. Two first calls can race the probe, never the binding.
        idx = session.generation_engine_idx
        healthy = [i for i in healthy if self.pool.urls[i] not in self.pool.suspended]
        if not healthy or (idx is not None and idx not in healthy):
            raise ProtocolError(
                503, "no qualified generation engine", "InternalServerError", reason="upstream_unavailable"
            )
        return self.pool.urls[session.reserve_generation(task_id, self._native_load, healthy)]

    def expire_registration(self, session: _LeasedSession) -> None:
        if session.lease is not None and not self._closing_registrations:
            self.in_background(self.abandon_registration(session))

    async def abandon_registration(self, session: _LeasedSession) -> None:
        # The timer, a failed send and explicit cleanup can race. Claim ownership
        # before yielding, and never discard a successfully acknowledged session.
        if session.lease is None:
            return
        session.lease.cancel()
        session.lease = None
        self.sessions.pop(session.id, None)
        with anyio.CancelScope(shield=True):
            await self.discard_session(session)

    async def confirm_registration(self, session: Session) -> JsonObject:
        if not isinstance(session, _LeasedSession) or session.state != "OPEN" or self._closing_registrations:
            raise HTTPException(409, "session registration cannot be confirmed")
        if session.lease is not None:
            # Never rely on the expiry callback running on time under event loop load.
            # A drain already counted this session, so the gate need not be open.
            admission = self.admission
            if (
                asyncio.get_running_loop().time() >= session.lease.when()
                or admission["failed"]
                or self.publication_failure is not None
                or self.publication_failure_of(admission) is not None
                or (
                    session.metadata["weight_update_mode"] != "retract"
                    and session.metadata["weight_version"] != admission["weight_version"]
                )
            ):
                await self.abandon_registration(session)
                raise HTTPException(409, "session registration expired or invalidated")
            session.lease.cancel()
            session.lease = None
            self.credentials[_credential_digest(session.access_token)] = session
        return {"state": session.state, "session_id": session.id}

    async def discard_session(self, session: Session) -> None:
        """Release an inline or abandoned session and drop its registry entries once idle."""
        # Release aborts unfinished work and waits for active calls to settle before dropping visibility.
        # Harbor keeps its terminal summary for retries; inline siblings need no retained registry entry.
        credential = _credential_digest(session.access_token)
        try:
            await session.release()
        finally:
            self._consume_direct_session_slot(session)
            self.credentials.pop(credential, None)
            self.pool.renderers.pop(session.id, None)
            self.sessions.pop(session.id, None)

    async def cancel_backend(self, request_id: str) -> None:
        async def abort(url: str) -> str | None:
            try:
                await self.abort_control.abort(url, (request_id,))
            except RuntimeError as error:
                return str(error)
            return None

        # Every engine at once: one that hangs costs one abort_timeout, not one per engine after it.
        failures = [f for f in await asyncio.gather(*map(abort, self.pool.workers.values())) if f is not None]
        if failures:
            raise RuntimeError("backend cancellation failed: " + "; ".join(failures))

    @staticmethod
    def _replay(session: Session, source: str, held: int, request: NormalizedRequest) -> Response:
        """Answer a retry with ``source``'s recorded reply, less the ``held`` parts its client already holds,
        streamed or not as the retry asks."""
        stream, record = session.replies[source], session.requests[source]
        session.replayed(source, request)
        replay = ProtocolStream(request, recover_tool_errors=stream.recover_tool_errors)
        events = replay.replay(
            stream,
            cast(int, record["prompt_tokens"]),
            len(record["output_token_ids"]),
            record["finish_reason"],
            skip=held,
        )
        if not request.stream:
            return JSONResponse(replay.response)

        async def body() -> AsyncGenerator[bytes, None]:
            for event in events:
                yield event

        return StreamingResponse(body(), media_type="text/event-stream")

    def normalize(
        self, protocol: ClientProtocol, body: JsonObject, *, headers: Mapping[str, str] | None = None
    ) -> NormalizedRequest:
        normalized = normalize_request(protocol, body, template_defaults=self.family.template_defaults, headers=headers)
        if normalized.chat["model"] != self.config.model:
            raise ValueError(f"model must be the served model {self.config.model!r}")
        return normalized

    def validate_prompt_token_ids(self, prompt_token_ids: object) -> list[int]:
        """Validate pre-tokenized single-turn prompt token IDs against the served vocabulary."""
        vocab_size = len(self.tokenizer)
        if (
            not isinstance(prompt_token_ids, list)
            or not prompt_token_ids
            or any(type(i) is not int or not 0 <= i < vocab_size for i in prompt_token_ids)
        ):
            raise InvalidRequestError("prompt_token_ids must be nonempty in-vocabulary IDs", "prompt_token_ids")
        return prompt_token_ids

    def _resolve_inference_request(
        self,
        protocol: ClientProtocol,
        body: JsonObject,
        session: Session,
        *,
        return_sample: bool,
        headers: Mapping[str, str] | None = None,
    ) -> tuple[NormalizedRequest, list[int] | None, PreparedRolloutPrompt | None]:
        """Validate single-turn prompt ownership and normalize the client payload."""
        prompt_token_ids = body.get("prompt_token_ids")
        group_prompt = None
        prompt_id = body.get("prepared_prompt_id")
        if prompt_id is not None:
            if (
                not return_sample
                or not isinstance(prompt_id, str)
                or prompt_token_ids is not None
                or session.metadata.get("prepared_prompt_id") != prompt_id
            ):
                raise ValueError("prepared prompt does not belong to this single-turn session")
            group_prompt = self.prepared_prompts.get(prompt_id)
            prompt_token_ids = group_prompt.token_ids
        elif session.metadata.get("prepared_prompt_id") is not None:
            raise ValueError("session requires its registered prompt")
        if return_sample != (session.metadata.get("agent") == SINGLE_TURN_AGENT):
            raise ValueError("single-turn samples require their own administrative session")
        if return_sample and (
            not isinstance(self.family, SingleTurn)
            or prompt_token_ids is None
            or body.get("stream", False)
            or type(session.metadata.get("sample_index")) is not int
        ):
            raise ValueError("single-turn samples require a non-streaming, tokenized SingleTurn sibling")
        if prompt_token_ids is not None:
            if protocol != "chat" or not (return_sample or session.metadata.get("agent") == "direct-generate"):
                raise InvalidRequestError("prompt_token_ids requires a direct single-turn session", "prompt_token_ids")
            if session.requests or len(session.tasks) != 1:
                raise InvalidRequestError("a tokenized direct session admits one generation", "prompt_token_ids")
            if group_prompt is None:
                prompt_token_ids = self.validate_prompt_token_ids(prompt_token_ids)
            normalized = self.normalize(
                protocol,
                {k: v for k, v in body.items() if k not in ("prompt_token_ids", "prepared_prompt_id")},
                headers=headers,
            )
        else:
            normalized = self.normalize(protocol, body, headers=headers)
        return normalized, prompt_token_ids, group_prompt

    def apply_sampling_and_budget(self, chat: JsonObject, *, purpose: str, return_sample: bool) -> tuple[bool, int]:
        """Apply service sampling defaults, purpose-specific temperatures and output token limits."""
        for key, value in self.config.sampling.items():
            chat.setdefault(key, value)
        # Harbor owns both purpose-specific temperatures (Claude Code may name 1). Recipe
        # training draws must agree with their configured sampler; held-out GRPO supplies its
        # own validation knobs and seed, as it does on the native engine.
        if purpose == "training":
            temperature = self.config.training_temperature
            requested = chat.get("temperature", temperature)
            if return_sample and (isinstance(requested, bool) or requested != temperature):
                raise InvalidRequestError(
                    f"single-turn training requires the recipe temperature {temperature!r}, got {requested!r}",
                    "temperature",
                )
            chat["temperature"] = temperature
            if not return_sample and self.config.sampling_support_replay:
                chat.update(self.config.sampling)
        elif not return_sample:
            if self.config.evaluation_sampling is not None:
                chat.update(self.config.evaluation_sampling)
            chat["temperature"] = self.config.evaluation_temperature
        explicit_max = chat.get("max_completion_tokens") is not None or chat.get("max_tokens") is not None
        requested_max = (
            chat.get("max_completion_tokens")
            if chat.get("max_completion_tokens") is not None
            else chat.get("max_tokens", self.config.max_tokens)
        )
        # Held-out single-turn generation has its own recipe budget. The offline engine
        # allows a validation draw to run longer than a training draw on the same model.
        validation_draw = return_sample and purpose == "evaluation"
        if (
            type(requested_max) is not int
            or requested_max < 1
            or (not validation_draw and requested_max > self.config.max_tokens)
        ):
            raise InvalidRequestError(
                f"max_tokens={requested_max} must be a positive integer no greater than the served "
                f"output budget {self.config.max_tokens}",
                "max_completion_tokens" if chat.get("max_completion_tokens") is not None else "max_tokens",
            )
        chat["max_tokens"] = requested_max
        if chat.get("n", 1) != 1:
            raise ValueError("agent inference requires n=1; Harbor owns evaluation repetitions")
        chat.update({"logprobs": True, "top_logprobs": 0})
        return explicit_max, requested_max

    async def infer(
        self, protocol: ClientProtocol, body: JsonObject, request: Request, *, return_sample: bool = False
    ) -> Response:
        received_at = time.time()
        session = self.authorize_session(request)
        _check_session(session)
        retract = session.metadata.get("weight_update_mode") == "retract"
        held = None
        if retract:
            if session.abort_reason in PUBLICATION_FAILURES:
                # A failed publication ended the session: a retry gets the same infrastructure error, never a 400.
                raise self.publication_error(session.abort_reason, committed=False)
            if session.abort_reason == STALENESS_ABORTED:
                raise self.version_span_error()
            held = await self.wait_at_session_gate(session)
        # Training admission stamps an integer version; fixed-weight sessions have none.
        admitted = cast(int | None, session.metadata.get("weight_version"))
        served_version = cast(int | None, self.admission["weight_version"])
        # An exact-version session generates only under the version it was admitted with; a retract session under it
        # or a later one, which its running requests also continue under.
        if self.config.weight_updates and (
            (served_version is None or admitted is None or served_version < admitted)
            if retract
            else admitted != served_version
        ):
            raise HTTPException(
                409, f"session admitted under weight version {admitted}; serving {self.admission['weight_version']}"
            )
        if retract and served_version is not None:
            # After the gate: a call held through a publication is judged against the version it will run under.
            self.check_version_span(session, served_version)
        # Retract: the publications that pause this call after it passed the gate are its ``paused_intervals``.
        gate_passed_at = time.time()
        task_id = uuid4().hex
        preparation: PreparedPrompt | None = None
        parent_request_id = None
        # Retract: a failed publication also ends the call while it waits before vLLM (earlier replies, a duplicate,
        # the render), so it answers the publication's 503 and frees the session for ``/trajectory`` at once.
        with anyio.CancelScope() as preparing:
            watcher = asyncio.ensure_future(self._cancel_on_publication_failure(preparing)) if retract else None
            try:
                session.reserve(task_id)
                # Before any history is read: a reply whose last event was just sent is recorded first.
                await session.delivered()
                _check_session(session)
                # A client resends its whole history with every request: the session keeps one copy of each long string.
                body = session.intern(body)
                normalized, prompt_token_ids, group_prompt = self._resolve_inference_request(
                    protocol, body, session, return_sample=return_sample, headers=request.headers
                )
                chat = session.intern(normalized.chat)
                if normalized.previous_response_id:
                    previous = session.tito.response(normalized.previous_response_id)
                    parent_request_id = previous.request_id
                    incoming = chat["messages"]
                    previous_input = session.inputs[previous.request_id]
                    history = copy.deepcopy(previous.history)
                    # Responses instructions are per-request. Explicit input system
                    # messages remain ordinary conversation history.
                    if previous_input["client_request"].get("instructions"):
                        history = history[1:]
                    if body.get("instructions"):
                        chat["messages"] = [incoming[0], *history, *incoming[1:]]
                    else:
                        chat["messages"] = history + incoming
                explicit_max, requested_max = self.apply_sampling_and_budget(
                    chat, purpose=session.metadata["purpose"], return_sample=return_sample
                )
                normalized = dataclasses.replace(normalized, chat=chat)
                # A client's own retry: an abandoned generation of it fails first, and a reply already
                # recorded for it is sent again instead of sampling another one the client would act on.
                await session.settle_duplicates(normalized, DUPLICATE_GRACE_SECONDS)
                _check_session(session)
                source = session.replay_source(normalized)
                if source is not None:
                    session.release_request(task_id)
                    return self._replay(session, *source, normalized)
                parser = OutputParser(normalized, self.tokenizer, self.family)
                route = _render_route(self.pool, session, generation=True)
                preparation = (
                    session.tito.prepare_single_turn(
                        chat, prompt_token_ids, group_prompt.features if group_prompt else None
                    )
                    if prompt_token_ids is not None
                    else await session.tito.prepare(route, parser.chat_request, parent_request_id)
                )
                self._sync_direct_load_after_render(session)
                _check_session(session)
                issue = session.tito.validate_prompt(preparation)
                if issue is not None:
                    offset = (
                        len(preparation.token_ids) - len(preparation.context_delta)
                        if preparation.validation_scope == "DELTA"
                        else 0
                    )
                    session.reject_request()
                    session.invalidate_vision(issue.locate(preparation.request_id, served_version, offset=offset))
                    raise _vision_error()
                prepared_at = time.time()
                remaining = self.config.max_model_len - len(preparation.token_ids)
                over_budget = (
                    explicit_max
                    and requested_max > remaining
                    and not (return_sample or self.config.clamp_output_budget)
                )
                if remaining <= 0 or over_budget:
                    # Input is never truncated; the rejection matches vLLM's own context check.
                    session.tito.abort(preparation)
                    raise _context_length_error(
                        self.config.max_model_len, requested_max if explicit_max else 0, len(preparation.token_ids)
                    )
                effective_max = min(requested_max, remaining)
                session.begin(preparation, body, normalized)
                session.requests[preparation.request_id].update(
                    received_at=received_at,
                    renders=route.renders,
                    prepare_finished_at=prepared_at,
                    held_interval=held,
                    paused_intervals=[],
                )
                formatter = ProtocolStream(normalized, recover_tool_errors=self.config.recover_tool_errors)
            except (ValueError, httpx.HTTPError, ContinuationError) as error:
                # A render that fails after a publication failed reports the publication, like the cancelled one below.
                failure = (
                    self.publication_error(self.publication_failure, committed=False)
                    if retract and self.publication_failure is not None
                    else _request_failure(
                        error,
                        training=session.metadata["purpose"] == "training",
                        direct_eval=session.metadata["purpose"] == "evaluation"
                        and session.metadata.get("agent") == "direct-generate",
                    )
                )
                if failure.status == 400 and (preparation is None or preparation.request_id not in session.requests):
                    session.reject_request()
                if preparation is not None:
                    session.tito.abort(preparation)
                session.release_request(task_id)
                raise failure from error
            except BaseException as error:
                if preparation is not None:
                    session.tito.abort(preparation)
                session.release_request(task_id)
                if isinstance(error, asyncio.CancelledError) and session.vision_issue is not None:
                    raise _vision_error() from error
                raise
            finally:
                if watcher is not None:
                    watcher.cancel()
        if preparing.cancelled_caught:
            raise self.publication_error(self.publication_failure or "publication_failed", committed=False)

        # The only preparation exit without a prompt is cancellation, handled above.
        prepared = cast(PreparedPrompt, preparation)
        started = False
        training_sample = return_sample and session.metadata["purpose"] == "training"
        replay = not return_sample and session.metadata["purpose"] == "training" and self.config.sampling_support_replay
        sampler_top_k = self.config.sampler_top_k if training_sample or replay else 0
        if replay:
            support = {"ids": [], "offsets": [0]}
            session.requests[prepared.request_id]["sampling_support_ids"] = support
        collect_routes = training_sample and self.config.routed_experts
        sample_evidence: JsonObject = {}
        ids: list[int] = []
        probabilities: list[float | None] = []
        weight_version_spans: list[JsonObject] = []
        finish_reason: str | None = None
        failure: ProtocolError | None = None
        params = dict(prepared.rendered.sampling_params)
        params.update({"logprobs": sampler_top_k, "detokenize": True, "max_tokens": effective_max})
        # Inline callers consume the completed draw. Batch the upstream deltas while keeping progress
        # during long decodes and retaining the configured idle timeout and disconnect cancellation.
        streaming = replay or not (collect_routes or sampler_top_k)
        if return_sample and streaming:
            params["stream_interval"] = self.config.single_turn_stream_interval
        # Routing replay: the Engine returns the routing of the positions from here on (`Session.routing_start`).
        routing_start = session.routing_start(prepared) if self.config.routed_experts and not return_sample else None
        if routing_start is not None:
            params["routed_experts_prompt_start"] = routing_start
        session.requests[prepared.request_id]["effective_sampling"] = params
        session.requests[prepared.request_id]["output_budget_source"] = "client" if explicit_max else "default"
        payload = {
            "request_id": prepared.request_id,
            "model": self.config.model,
            "token_ids": list(prepared.token_ids),
            "sampling_params": params,
            # The final vLLM output carries complete routed-expert and ranked-logprob arrays.
            "stream": streaming,
            "return_token_ids": True,
        }
        if routing_start is not None and isinstance(ns := session.metadata.get("tq_collection"), str):
            payload["tq_route"] = [ns, session.id]
        if prepared.features is not None:
            payload["features"] = prepared.features
        owner: str | None = None
        upstream: httpx.Response | None = None
        dispatched = False

        async def open_upstream() -> httpx.Response:
            """Send the generation and wait for vLLM's response headers; an error response is read and closed."""
            nonlocal owner, dispatched
            # Prepared media and explicitly placed text chunks have a physical owner.
            # Unassigned sessions use the router across the qualified pool.
            owner = group_prompt.worker if group_prompt is not None else None
            if session.metadata.get("rollout_replica") is not None:
                owner = self.pool.renderers[session.id]
            headers = {"X-Session-ID": session.id}
            if training_sample:
                headers["X-Posttrain-Training"] = "1"
            _check_session(session)
            session.tito.require_validated(prepared, 0)
            native = (
                session.metadata["purpose"] in self._native_purposes
                and owner is None
                and session.metadata["agent"] not in (SINGLE_TURN_AGENT, DIRECT_AGENT)
            )
            if native:
                owner = await self._reserve_native_generation(session, task_id, served_version)
            submission = self.backend.build_request(
                "POST", (owner or "") + "/inference/v1/generate", json=payload, headers=headers
            )
            if native:
                session.start_generation(task_id)
            dispatched = True
            try:
                response = await self.backend.send(submission, stream=True)
            except httpx.PoolTimeout:
                # No upstream request was sent. Avoid broadcasting a cancellation on local saturation.
                dispatched = False
                raise
            if response.is_error:
                try:
                    body = await response.aread()
                finally:
                    with anyio.CancelScope(shield=True):
                        await response.aclose()
                raise UpstreamError.from_response(response.status_code, body)
            return response

        async def fail(result: ProtocolError, *, abort_session: bool = False, refused: bool = False) -> None:
            """Record the failed generation, then close its upstream and abort it in vLLM."""
            # AnyIO may cancel again at every await after client disconnect.
            # Publish received actions before awaiting backend cancellation.
            try:
                session.requests[prepared.request_id]["paused_intervals"] = self.paused_intervals(gate_passed_at)
                session.finish(
                    prepared,
                    ids,
                    probabilities,
                    formatter.message,
                    formatter.response_id,
                    finish_reason,
                    result.message,
                    abort_session=abort_session,
                    refused=refused,
                    failure=result.fields,
                    weight_version_spans=weight_version_spans,
                )
            finally:
                with anyio.CancelScope(shield=True):
                    if upstream is not None:
                        await upstream.aclose()
                    if dispatched:
                        engine_id = session.requests[prepared.request_id].get("engine_request_id")
                        if not isinstance(engine_id, str) or not engine_id:
                            engine_id = "generate-tokens-" + prepared.request_id
                        if result.reason in PUBLICATION_FAILURES:
                            # A replica may hang inside the weight load: its abort must not delay the client's answer.
                            self.in_background(cancel(engine_id))
                        else:
                            await cancel(engine_id)

        async def cancel(engine_id: str) -> None:
            try:
                await self.cancel_backend(engine_id)
            except (RuntimeError, httpx.HTTPError) as cleanup_error:
                session.requests[prepared.request_id]["cleanup_error"] = str(cleanup_error)

        def call_failure(error: BaseException, *, committed: bool) -> ProtocolError:
            """A failed publication answers for every retract call it interrupted, whatever error that caused."""
            if session.vision_issue is not None:
                return _vision_error(committed=committed)
            reason = self.publication_failure if retract else None
            if reason is not None:
                return self.publication_error(reason, committed=committed)
            if dispatched and owner is not None and session.generation_engine_idx is not None:
                # Exclude a broken generation endpoint from new placements. A local
                # connection pool timeout says nothing about the target's health.
                transport = isinstance(error, httpx.TransportError) and not isinstance(error, httpx.PoolTimeout)
                if transport or (isinstance(error, UpstreamError) and (error.status is None or error.status >= 500)):
                    self.pool.suspend(owner, reason=type(error).__name__)
            return _generation_failure(error, committed=committed)

        async def generate() -> AsyncGenerator[bytes, None]:
            nonlocal started, upstream, finish_reason, failure
            started = True
            session.tasks[task_id] = asyncio.current_task()
            actual_prompt: list[int] | None = None
            routed: np.ndarray | RoutingRef | None = None
            recorded = False
            try:
                if upstream is None:
                    upstream = await open_upstream()
                _check_session(session)
                for event in formatter.start():
                    yield event
                last_sent = time.monotonic()
                records: AsyncGenerator[str | None, None] = _engine_records(upstream, streaming=streaming)
                if retract:
                    records = self._paced(records, keepalive=normalized.stream)
                async with contextlib.aclosing(upstream), contextlib.aclosing(records):
                    async for data in records:
                        if data is None:
                            yield KEEPALIVE
                            last_sent = time.monotonic()
                            continue
                        chunk = json.loads(data)
                        if chunk.get("error") is not None:
                            raise UpstreamError.from_record(chunk["error"])
                        if routing_start is not None and any(
                            choice.get("routed_experts") is not None for choice in chunk.get("choices", [])
                        ):
                            if routed is not None:
                                raise EvidenceError("one generation returned its routed experts more than once")
                            if "tq_route" in payload:
                                routed = _detach_routing(chunk, prepared.request_id, session)
                            else:
                                # Decode the file-mode array off the event loop.
                                routed = await asyncio.to_thread(_detach_routing, chunk, prepared.request_id, session)
                                data = None
                        session.chunk(prepared.request_id, chunk, raw=data)
                        worker = self.pool.workers.get(chunk.get("worker_id"))
                        if worker is None or (owner is not None and worker != owner):
                            raise EvidenceError(
                                "generation came from an unqualified Engine worker or the wrong rollout replica"
                            )
                        if chunk.get("prompt_token_ids") is not None:
                            actual_prompt = chunk["prompt_token_ids"]
                            if actual_prompt != list(prepared.token_ids):
                                raise EvidenceError("Engine actual prompt differs from the exact TITO submission")
                            expected_media = (prepared.features or {}).get("mm_placeholders")
                            if expected_media and chunk.get("mm_placeholders") != expected_media:
                                raise EvidenceError("Engine media positions differ from the prepared features")
                        for choice in chunk.get("choices", []):
                            if actual_prompt is None:
                                raise EvidenceError("Engine emitted output before actual prompt metadata")
                            delta_ids, ended = extract_choice_evidence(
                                choice,
                                ids,
                                probabilities,
                                weight_version_spans,
                                collect_routes=collect_routes,
                                sampler_top_k=0 if replay else sampler_top_k,
                                sample_evidence=sample_evidence,
                            )
                            if replay and delta_ids:
                                from cosmos_framework.posttrain.roles.rollout.serving.sampler_head import append_support

                                try:
                                    append_support(
                                        support,
                                        (choice.get("logprobs") or {}).get("sampler_head"),
                                        sampler_top_k,
                                        delta_ids,
                                        # extract_choice_evidence rejects missing scores in this delta.
                                        cast(list[float], probabilities[-len(delta_ids) :]),
                                    )
                                except (ValueError, RuntimeError, TypeError) as exc:
                                    raise EvidenceError(f"unusable sampling support: {exc}") from exc
                            if ended is not None:
                                finish_reason = ended
                            if self.vision is not None:
                                _check_session(session)
                                issue = session.tito.validate_generated_tokens(prepared, delta_ids)
                                if issue is not None:
                                    start = len(prepared.token_ids)
                                    session.invalidate_vision(
                                        issue.locate(
                                            prepared.request_id,
                                            served_version,
                                            offset=start + len(ids) - len(delta_ids),
                                            output_start=start,
                                            spans=weight_version_spans,
                                        )
                                    )
                                    raise _vision_error(committed=normalized.stream)
                            delta = parser.feed(choice["text"], delta_ids, actual_prompt, finished=ended is not None)
                            events = formatter.feed(delta)
                            if normalized.stream and events and delta:
                                session.first_visible(prepared.request_id)
                            for event in events:
                                yield event
                            # Parsers and protocol formatters can hold a whole tool call. Only new
                            # sampled tokens justify a heartbeat while normal generation is running.
                            if normalized.stream:
                                if events:
                                    last_sent = time.monotonic()
                                elif (
                                    delta_ids
                                    and ended is None
                                    and time.monotonic() - last_sent >= self.config.keepalive_interval
                                ):
                                    yield KEEPALIVE
                                    last_sent = time.monotonic()
                if finish_reason is None or actual_prompt is None:
                    raise UpstreamError("Engine stream ended without a terminal generation record")
                terminal = formatter.finish(len(actual_prompt), len(ids), finish_reason)
                routing = None if routing_start is None or routed is None else (routing_start, routed)
                session.check(prepared, ids, probabilities, routing, weight_version_spans=weight_version_spans)
                # Recorded only once its terminal events were sent: a client that did not receive the
                # whole reply retries it as a failed generation's. Requests wait for the record
                # (Session.delivered), since the client may send the next one on the last event.
                session.delivering.add(prepared.request_id)
                for event in terminal:
                    _check_session(session)
                    yield event
                session.requests[prepared.request_id]["paused_intervals"] = self.paused_intervals(gate_passed_at)
                session.finish(
                    prepared,
                    ids,
                    probabilities,
                    formatter.message,
                    formatter.response_id,
                    finish_reason,
                    stream=formatter,
                    routing=routing,
                    weight_version_spans=weight_version_spans,
                )
                recorded = True
            except BaseException as error:
                if not recorded:
                    # A streaming client received 200 before this generator ran; a buffered one has received nothing.
                    failure = call_failure(error, committed=normalized.stream)
                    await fail(
                        failure,
                        # Evidence, invalid tokens and publication failures are terminal. Ordinary transport
                        # failures leave the session open for the client's own retry, as vLLM would.
                        abort_session=isinstance(error, EvidenceError)
                        or session.vision_issue is not None
                        or failure.reason in PUBLICATION_FAILURES,
                        refused=isinstance(error, RefusedOutput),
                    )
                if not isinstance(error, Exception) and not (
                    isinstance(error, asyncio.CancelledError) and session.vision_issue is not None
                ):
                    raise
                if failure is not None and normalized.stream:
                    for event in formatter.error(failure.message, failure.fields):
                        yield event
            finally:
                self._consume_direct_session_slot(session)
                if normalized.stream:
                    session.release_request(task_id)

        async def cancel_on_disconnect(scope: anyio.CancelScope) -> None:
            while not await request.is_disconnected():
                await asyncio.sleep(0.1)
            scope.cancel()

        if normalized.stream:
            # Commit point: the client receives 200 only once vLLM has accepted the generation with its own 2xx
            # headers, so a failure before that keeps a real status instead of an SSE error after 200. No response
            # exists yet to notice a client that leaves during that wait, so it is watched here.
            opening: BaseException | None = None
            try:
                async with anyio.create_task_group() as watch:
                    watch.start_soon(cancel_on_disconnect, watch.cancel_scope)
                    if retract:
                        watch.start_soon(self._cancel_on_publication_failure, watch.cancel_scope)
                    try:
                        upstream = await open_upstream()
                    except Exception as error:
                        opening = error
                    finally:
                        watch.cancel_scope.cancel()
            except BaseException as error:
                # Cancelled from outside, such as a session released under the call.
                opening = error
            if upstream is None or opening is not None or session.vision_issue is not None:
                if session.vision_issue is not None:
                    failure = _vision_error()
                elif retract and self.publication_failure is not None:
                    failure = self.publication_error(self.publication_failure, committed=False)
                elif opening is None:
                    failure = ProtocolError(
                        499,
                        "client disconnected before vLLM's headers",
                        "InternalServerError",
                        reason="client_disconnected",
                    )
                else:
                    failure = call_failure(opening, committed=False)
                try:
                    await fail(
                        failure,
                        abort_session=session.vision_issue is not None or failure.reason in PUBLICATION_FAILURES,
                    )
                finally:
                    session.release_request(task_id)
                if (
                    opening is not None
                    and not isinstance(opening, Exception)
                    and not (isinstance(opening, asyncio.CancelledError) and session.vision_issue is not None)
                ):
                    raise opening
                raise failure from opening

            async def release_stream() -> None:
                try:
                    if not started:
                        # Closing an unstarted async generator does not execute its finally block.
                        await fail(
                            ProtocolError(
                                499,
                                "response closed before generation started",
                                "InternalServerError",
                                reason="client_disconnected",
                            )
                        )
                finally:
                    session.release_request(task_id)

            return _SessionStreamingResponse(generate(), release_stream)

        # Non-streaming responses do not have StreamingResponse's disconnect listener.
        # Cancel through generate() so received tokens and backend cleanup are preserved.
        # Keep the reservation through task-group exit and response serialization so concurrent
        # discard or shutdown cannot clear the completed record before its bytes are built.
        try:
            async with anyio.create_task_group() as group:
                group.start_soon(cancel_on_disconnect, group.cancel_scope)
                if retract:
                    group.start_soon(self._cancel_on_publication_failure, group.cancel_scope)
                try:
                    async for _ in generate():
                        pass
                finally:
                    group.cancel_scope.cancel()
            record = session.requests[prepared.request_id]
            if record["status"] != "completed":
                raise failure or ProtocolError(502, record["error"], "InternalServerError")
            response = JSONResponse(
                session.single_turn_sample(prepared.request_id, sample_evidence)
                if return_sample
                else formatter.response
            )
        finally:
            session.release_request(task_id)
        if return_sample:
            # An inline session owns exactly one completed call. Seal locally before handing the
            # result to its client, so releasing it requires only the idempotent discard request.
            await session.seal()
        return response

    async def abort_engine_request(self, target_url: str, request_id: str) -> bool:
        """Best-effort abort of an in-flight vLLM request on disconnect or cancellation."""
        self.single_turn_stats["aborts_sent"] += 1
        try:
            await self.abort_control.abort(target_url, (request_id, "generate-tokens-" + request_id))
            print(
                f"Single-turn abort sent: engine={target_url} request_id={request_id} "
                f"(aborts_sent={self.single_turn_stats['aborts_sent']}, "
                f"aborts_failed={self.single_turn_stats['aborts_failed']})",
                flush=True,
            )
            return True
        except RuntimeError as error:
            self.single_turn_stats["aborts_failed"] += 1
            print(
                f"Single-turn abort failed: engine={target_url} request_id={request_id} error={error!r} "
                f"(aborts_sent={self.single_turn_stats['aborts_sent']}, "
                f"aborts_failed={self.single_turn_stats['aborts_failed']})",
                flush=True,
            )
            return False

    async def stream_single_turn_stateless(self, body: JsonObject, request: Request) -> Response:
        """Delegate one-shot stateless single-turn generation to ``stateless_relay``."""
        from cosmos_framework.posttrain.roles.rollout.serving.stateless_relay import stream_single_turn_stateless

        return await stream_single_turn_stateless(self, body, request)


def create_app(
    config: ServingConfig | PolicyProxyConfig,
    process_index: int = 0,
    *,
    shared_admission: SharedAdmission | None = None,
    shared_load: SharedEngineLoad | None = None,
) -> FastAPI:
    """The agent proxy app of worker ``process_index`` of the service's ``config.processes`` (``proxy_worker``), or the
    policy proxy's app."""
    if isinstance(config, PolicyProxyConfig):
        app = FastAPI(lifespan=lambda app: policy_lifespan(app, config))
        install_policy_routes(app, config)
        return app

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        proxy = AgentProxy(config, process_index, shared_admission, shared_load)
        app.state.proxy = proxy
        try:
            await proxy.start()
            yield
        finally:
            await proxy.close()

    app = FastAPI(lifespan=lifespan)

    @app.exception_handler(ProtocolError)
    async def protocol_error(request: Request, error: ProtocolError) -> JSONResponse:
        if request.url.path.startswith("/v1/messages"):
            body = {"type": "error", "error": {"type": error.error_type, "message": error.message}}
            body["error"].update(error.fields)
        else:
            body = {
                "error": {
                    "message": error.message,
                    "type": error.error_type,
                    "param": error.param,
                    "code": error.status,
                    **error.fields,
                }
            }
        return JSONResponse(body, status_code=error.status)

    @app.get("/health")
    async def health() -> JsonObject:
        # Admission changes with every weight update; the identity (hashed by evaluation resume) does not.
        return {"status": "ok", "identity": app.state.proxy.identity, "admission": app.state.proxy.admission}

    @app.get("/v1/models")
    async def models(request: Request) -> JsonObject:
        app.state.proxy.authorize_session(request)
        return {
            "object": "list",
            "data": [
                {"id": config.model, "object": "model", "owned_by": "posttrain", "max_model_len": config.max_model_len}
            ],
        }

    @app.post("/v1/chat/completions")
    async def chat(body: JsonObject, request: Request) -> Response:
        return await app.state.proxy.infer("chat", body, request)

    @app.post(SINGLE_TURN_ENDPOINT)
    async def single_turn_sample(body: JsonObject, request: Request) -> Response:
        """Return the completed draw to the sampler on the same version-fenced request."""
        if request.headers.get(SINGLE_TURN_STREAM_HEADER.lower()) == "stream":
            return await app.state.proxy.stream_single_turn_stateless(body, request)
        return await app.state.proxy.infer("chat", body, request, return_sample=True)

    @app.post("/v1/responses")
    async def responses(body: JsonObject, request: Request) -> Response:
        return await app.state.proxy.infer("responses", body, request)

    @app.post("/v1/messages")
    async def anthropic(body: JsonObject, request: Request) -> Response:
        if "authorization" not in request.headers and request.headers.get("x-api-key"):
            request.scope["headers"].append((b"authorization", ("Bearer " + request.headers["x-api-key"]).encode()))
        return await app.state.proxy.infer("anthropic", body, request)

    @app.post("/v1/messages/count_tokens")
    async def count_tokens(body: JsonObject, request: Request) -> JsonObject:
        if "authorization" not in request.headers and request.headers.get("x-api-key"):
            request.scope["headers"].append((b"authorization", ("Bearer " + request.headers["x-api-key"]).encode()))
        session = app.state.proxy.authorize_session(request)
        _check_session(session)
        task_id = uuid4().hex
        try:
            session.reserve(task_id)
            normalized = app.state.proxy.normalize("anthropic", {"max_tokens": 1, **body})
            route = _render_route(app.state.proxy.pool, session)
            rendered = await render(route, normalized.chat)
            _check_session(session)
        except asyncio.CancelledError:
            _check_session(session)
            raise
        except (ValueError, httpx.HTTPError) as error:
            raise _request_failure(error) from error
        finally:
            session.release_request(task_id)
        return {"input_tokens": len(rendered.token_ids)}

    @app.post(SINGLE_TURN_PROMPTS)
    async def register_prompt(
        request: Request,
        replica: Annotated[int | None, Header(alias="X-Posttrain-Replica", ge=0)] = None,
        siblings: Annotated[int, Header(alias=SINGLE_TURN_SIBLINGS_HEADER, ge=1)] = 1,
    ) -> Response:
        proxy: AgentProxy = app.state.proxy
        proxy.authorize_admin(request)
        await proxy.wait_at_session_gate()
        if not isinstance(proxy.family, SingleTurn):
            raise HTTPException(400, "prepared prompts require a single-turn service")
        if request.headers.get("content-type") != "application/msgpack":
            raise HTTPException(415, "prepared prompt requires application/msgpack")
        prompt_id = request.headers.get("x-posttrain-prompt-id", "")
        try:
            async with asyncio.timeout(config.request_timeout):
                payload = await request.body()
                prompt = await proxy.prepared_prompts.register(prompt_id, payload, replica=replica, siblings=siblings)
        except TimeoutError as error:
            raise HTTPException(504, "prepared prompt upload or registration exceeded the service deadline") from error
        except httpx.HTTPStatusError as error:
            raise HTTPException(error.response.status_code, error.response.text) from error
        body: JsonObject = {"prompt_id": prompt_id, "prompt_token_ids": prompt.token_ids}
        if prompt.features and prompt.features.get("mm_placeholders") is not None:
            body["mm_placeholders"] = prompt.features["mm_placeholders"]
        return _RegistrationResponse(
            body,
            lambda: proxy.prepared_prompts.release(prompt_id, expected=prompt),
        )

    @app.delete(SINGLE_TURN_PROMPTS + "/{prompt_id}")
    async def discard_prompt(prompt_id: str, request: Request) -> Response:
        proxy: AgentProxy = app.state.proxy
        proxy.authorize_admin(request)
        await proxy.prepared_prompts.release(prompt_id)
        return Response(status_code=204)

    @app.post(DIRECT_GROUPS)
    async def register_direct_group(body: JsonObject, request: Request) -> Response:
        proxy: AgentProxy = app.state.proxy
        proxy.authorize_admin(request)
        await proxy.wait_at_session_gate()
        group_id = request.headers.get("x-posttrain-prompt-id", "")
        siblings = body.get("siblings", 1)
        engine_idx = await proxy.direct_groups.acquire(
            group_id,
            siblings=siblings,  # type: ignore[arg-type]
        )

        async def _abandon() -> None:
            proxy.direct_groups.release(group_id)

        return _RegistrationResponse(
            {"group_id": group_id, "replica": engine_idx},
            _abandon,
        )

    @app.delete(DIRECT_GROUPS + "/{group_id}")
    async def release_direct_group(group_id: str, request: Request) -> Response:
        proxy: AgentProxy = app.state.proxy
        proxy.authorize_admin(request)
        proxy.direct_groups.release(group_id)
        return Response(status_code=204)

    @app.post("/admin/sessions")
    async def create_session(body: JsonObject, request: Request) -> Response:
        proxy = app.state.proxy
        proxy.authorize_admin(request)
        for key in ("attempt_id", "agent", "task_id"):
            if not isinstance(body.get(key), str) or not body[key]:
                raise HTTPException(400, f"{key} must be a nonempty string")
        if body.get("purpose") not in SESSION_PURPOSES:
            raise HTTPException(400, f"purpose must be one of {list(SESSION_PURPOSES)}, got {body.get('purpose')!r}")
        for derived in (
            "rl_decoded_images",
            "max_weight_version_span",
            "multi_turn_session_routing",
            "multi_turn_eval_session_routing",
            "generation_engine_idx",
        ):
            if derived in body:
                raise HTTPException(400, f"the training controller sets {derived}")
        if "weight_update_mode" in body:
            raise HTTPException(400, "the proxy sets a session's weight_update_mode from its purpose")
        await proxy.wait_at_session_gate()
        admission = proxy.admission
        if not admission["open"]:
            raise HTTPException(503, "session admission is closed while rollout weights are updated")
        # The admitted version is also the serving version throughout an exact-version session, and the oldest one a
        # retract session samples under.
        update_mode = proxy.session_mode(body["purpose"])
        metadata = {
            **body,
            "resource_identity": proxy.identity,
            "weight_version": admission["weight_version"],
            "weight_update_mode": update_mode,
            **({"rl_decoded_images": True} if config.rl_decoded_images and body["purpose"] == "training" else {}),
            # The span limit a retract training session runs under, for its trace.
            **(
                {"max_weight_version_span": config.max_weight_version_span}
                if config.max_weight_version_span >= 0 and update_mode == "retract"
                else {}
            ),
        }
        replica = body.get("rollout_replica")
        if replica is not None and (
            body["agent"] not in {SINGLE_TURN_AGENT, DIRECT_AGENT}
            or body.get("prepared_prompt_id") is not None
            or type(replica) is not int
            or not 0 <= replica < len(proxy.pool.urls)
        ):
            raise HTTPException(400, "rollout_replica must identify the assigned single-turn or Direct worker")
        direct_group_id = body.get("direct_group_id")
        if direct_group_id is not None:
            if body["agent"] != DIRECT_AGENT:
                raise HTTPException(400, "direct_group_id is only supported for Direct sessions")
            try:
                validate_hex_group_id(direct_group_id, label="direct_group_id")
            except ValueError as error:
                raise HTTPException(400, str(error)) from error
            group_replica = proxy.direct_groups.replica_for(direct_group_id)
            if group_replica is None:
                raise HTTPException(404, f"unknown Direct group {direct_group_id}")
            if replica is not None and replica != group_replica:
                raise HTTPException(
                    400,
                    f"rollout_replica={replica} does not match Direct group {direct_group_id} replica={group_replica}",
                )
            replica = group_replica
            metadata["rollout_replica"] = group_replica
        pending = request.headers.get("X-Posttrain-Registration") == "pending"
        session_type = _LeasedSession if pending else Session
        session = session_type(
            metadata,
            proxy.family,
            config.model,
            routed_experts=config.routed_experts and body["agent"] != SINGLE_TURN_AGENT,
            credentials=issue(proxy.process_index, config.processes),
            call_ids=config.tool_turns_by_call_id,
            vision=proxy.vision,
        )
        if direct_group_id is not None:
            assert isinstance(replica, int)
            session.bind_direct_load(direct_group_id, replica)
        if (prompt_id := body.get("prepared_prompt_id")) is not None:
            if body["agent"] != SINGLE_TURN_AGENT or not isinstance(prompt_id, str):
                raise HTTPException(400, "prepared prompts require a single-turn session")
            try:
                proxy.pool.renderers[session.id] = proxy.prepared_prompts.get(prompt_id).worker
            except ValueError as error:
                raise HTTPException(400, str(error)) from error
        else:
            try:
                async with asyncio.timeout(config.request_timeout):
                    assigned = await proxy.pool.assign(session.id, replica=replica)
                    if not assigned and direct_group_id is not None and replica is not None:
                        # The group's pinned engine is temporarily unavailable or suspended; fall back to a
                        # healthy engine rather than failing remaining siblings with 503 while peers are healthy.
                        assigned = await proxy.pool.assign(session.id, replica=None)
            except TimeoutError as error:
                raise HTTPException(504, "session renderer assignment exceeded the service deadline") from error
            if not assigned:
                raise HTTPException(503, "no engine passes its identity check to render a new session")
        # Requalification of a renderer can yield during exact-session admission while suspend drains.
        if proxy.admission != admission or (pending and proxy._closing_registrations):
            proxy.pool.renderers.pop(session.id, None)
            raise HTTPException(503, "session admission changed during renderer assignment")
        if direct_group_id is not None:
            proxy._sync_direct_load_after_render(session)
        proxy.sessions[session.id] = session
        if isinstance(session, _LeasedSession):
            # Start the lease only once admission and renderer assignment have completed.
            session.lease = asyncio.get_running_loop().call_later(
                REGISTRATION_LEASE_SECONDS, proxy.expire_registration, session
            )
        else:
            proxy.credentials[_credential_digest(session.access_token)] = session
        return _RegistrationResponse(
            {
                "session_id": session.id,
                "access_token": session.access_token,
                "model": config.model,
                "supported_protocols": ["chat", "responses", "anthropic"],
                "weight_version": admission["weight_version"],
                # Harbor agents need the engine identity verified at service startup.
                # Keep mutable admission and the session's credentials out of the snapshot.
                **(
                    {"backend_identity": proxy.identity}
                    if body["agent"] not in (DIRECT_AGENT, SINGLE_TURN_AGENT)
                    else {}
                ),
                **({"pending_registration": True} if pending else {}),
            },
            lambda: proxy.abandon_registration(session)
            if isinstance(session, _LeasedSession)
            else proxy.discard_session(session),
        )

    @app.get("/admin/admission")
    async def admission_state(request: Request, live: bool = False) -> JsonObject:
        proxy: AgentProxy = app.state.proxy
        proxy.authorize_admin(request)
        return proxy.admission | ({"live_sessions": proxy.live_sessions()} if live else {})

    install_weight_routes(app)

    @app.get("/admin/sessions/{session_id}")
    async def get_session(session_id: str, request: Request) -> JsonObject:
        app.state.proxy.authorize_admin(request)
        session = app.state.proxy.sessions.get(session_id)
        if session is None:
            raise HTTPException(404, "unknown session")
        return session.summary()

    @app.post("/admin/sessions/{session_id}/trajectory")
    async def trajectory(session_id: str, body: JsonObject, request: Request) -> StreamingResponse:
        proxy = app.state.proxy
        proxy.authorize_admin(request)
        session = proxy.sessions.get(session_id)
        if session is None:
            raise HTTPException(404, "unknown session")
        if "prepared_prompt_id" in session.metadata:
            raise HTTPException(409, "prepared single-turn media is delivered inline")
        try:
            parts = trajectory_parts(body.get("parts"), "parts")
        except ValueError as error:
            raise HTTPException(400, str(error)) from error
        if not session.allows_archive(parts):
            raise HTTPException(409, "These archive parts are unavailable for this TQ training session")
        # Checked before the response starts; the stream rechecks under the session lock.
        if session.state not in {"SEALED", "ABORTED"}:
            raise HTTPException(400, f"session {session_id} is {session.state}; seal or abort it first")
        return StreamingResponse(session.trajectory(parts), media_type="application/x-tar")

    @app.post("/admin/sessions/{session_id}/{action}")
    async def manage(session_id: str, action: str, request: Request) -> JsonObject:
        proxy = app.state.proxy
        proxy.authorize_admin(request)
        if action in {"confirm", "cancel-registration", "abort", "release", "seal"}:
            # Read before lookup: expiry or a disconnect can revoke the ID during the read.
            await request.body()
        session = proxy.sessions.get(session_id)
        if session is None:
            if action in {"discard", "cancel-registration"}:
                return {"state": "RELEASED", "session_id": session_id}
            raise HTTPException(404, "unknown session")
        try:
            if action == "confirm":
                return await proxy.confirm_registration(session)
            if action == "cancel-registration":
                # Only an interrupted startup may have lost its confirmation reply.
                if not isinstance(session, _LeasedSession):
                    raise HTTPException(409, "session did not use provisional registration")
                if _registration_pending(session):
                    await proxy.abandon_registration(session)
                else:
                    await proxy.discard_session(session)
                return session.summary()
            if _registration_pending(session):
                if action not in {"release", "abort"}:
                    raise HTTPException(409, "session registration is pending")
                aborted = None
                if action == "abort":
                    await session.abort()
                    aborted = session.summary()
                await proxy.abandon_registration(session)
                return aborted if aborted is not None else session.summary()
            if action == "discard" or (action == "release" and session.metadata.get("agent") == SINGLE_TURN_AGENT):
                if session.metadata.get("agent") != SINGLE_TURN_AGENT:
                    raise HTTPException(400, "only a single-turn training or validation session can be discarded")
                await proxy.discard_session(session)
                return {"state": "RELEASED", "session_id": session_id}
            if action in {"seal", "abort", "release"}:
                await getattr(session, action)()
                if action in {"abort", "release"} and session.direct_load_slot is not None:
                    proxy._consume_direct_session_slot(session)
                return session.summary()
            if action == "tq-trajectory":
                parts = trajectory_parts((await request.json()).get("parts"), "parts")
                return await session.publish_tq(parts)
            if action == "tq-sft":
                await request.body()
                return await session.publish_sft()
            if action != "events":
                raise HTTPException(404, "unknown session operation")
            if session.state == "RELEASED":
                raise ValueError("released sessions cannot accept new events")
            payload = await request.json()
            events = payload.get("events")
            ids = payload.get("subagent_response_ids", [])
            if not isinstance(ids, list) or not all(isinstance(v, str) and v for v in ids):
                raise ValueError("Invalid subagent response ids")
            if not isinstance(events, list):
                raise ValueError("events must be an array")
            from harbor.models.trajectories.step import Step

            checked = [Step.model_validate(event).model_dump(mode="json", exclude_none=True) for event in events]
            await session.update_events(checked, tuple(ids))
            return session.summary()
        except ValueError as error:
            raise HTTPException(400, str(error)) from error

    return app
