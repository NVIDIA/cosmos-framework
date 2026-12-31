# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Session-owned in-memory evidence, handed to the caller and then released.

The proxy writes no trajectory files. A sealed or aborted session streams the parts its caller
selects as one tar archive; the caller stores it and releases the session, which drops the
evidence. Each request's exact prompt is published at most once as tokens (``input.json``, whose
equality to the Engine echo is checked while streaming) plus the segment prefix; ``trace.json``
records only its length.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import functools
import hashlib
import io
import json
import os
import secrets
import tarfile
import time
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar, cast
from uuid import uuid4

import anyio
import numpy as np

from cosmos_framework.posttrain.roles.rollout.serving.protocols import NormalizedRequest, reasoning_text, tool_arguments
from cosmos_framework.posttrain.roles.rollout.serving.rl_export import (
    image_occurrences,
    input_requests,
    training_input,
    training_segment,
    training_trace,
)
from cosmos_framework.posttrain.roles.rollout.serving.sft_export import (
    recorded_sft_segment,
    sft_trace,
)
from cosmos_framework.posttrain.roles.rollout.serving.tito import (
    ContinuationFamily,
    PreparedPrompt,
    Tito,
    history_matches,
)
from cosmos_framework.posttrain.roles.rollout.serving.tq_export import RoutingRef
from cosmos_framework.posttrain.roles.rollout.serving.trace_refs import externalize
from cosmos_framework.posttrain.roles.rollout.serving.types import (
    STALENESS_ABORTED,
    JsonObject,
    JsonValue,
)
from cosmos_framework.posttrain.roles.rollout.serving.versions import check_weight_version_spans
from cosmos_framework.posttrain.roles.rollout.serving.vision import INVALID_VISION_TOKENS, VisionIssue, VisionValidator
from cosmos_framework.posttrain.utils.unicode import scalar_text

if TYPE_CHECKING:
    from cosmos_framework.posttrain.roles.rollout.serving.sharding import SharedEngineLoad
    from cosmos_framework.posttrain.roles.rollout.serving.streaming import ProtocolStream

# v3: a failed generation owns no segment and leaves the session open (v2 appended it, then aborted).
# v4: each segment also carries its last request's normalized messages plus reply, and its tools.
# v5: length terminals retain partial tool evidence and cannot be continued as TITO parents.
# v6: metadata carries the weight_version admitted at session creation (None for fixed-weight serving).
# v7: processed media items and repeated media strings are stored once under media/ and referenced (trace_refs).
# v8: metadata carries the session purpose (training or evaluation); training engines record processed logprobs
#     at the service temperature (serving/sampling.py), where v7 recorded raw temperature-1 logprobs.
# v9: a session that records routing (``routed_experts``) stores each completed generation's routed experts of the
#     positions it computed as routing/<request_id>.npy, referenced from its request record and its segment.
# v10: request records carry ``weight_version_spans``, the engine weight version of each output token
#     (serving/versions.py).
# v11: a failed request record carries its ``reason``, the error code vLLM gave (``upstream_status``, else null)
#      and whether its client had received ``200`` (``committed``).
# v12: metadata carries the session's ``weight_update_mode``; request records carry ``held_interval`` (the wait at a
#      closed admission before the request was sent, or null) and ``paused_intervals`` (the publications that held
#      it after that); a terminal session carries its ``abort_reason``. An invalid vision sequence additionally
#      records ``vision_issue`` even if rejected before generation, with no request record.
TRACE_PROTOCOL = "posttrain.agent-trace.v12"
# Request records of no generation of their own: a failed generation that a later retry (received_prefix)
# replaced, kept only as that mark, and a retry answered with an already recorded reply.
RETRY_MARKERS = frozenset({"superseded", "replayed"})


def same_request(left: NormalizedRequest, right: NormalizedRequest) -> bool:
    """Whether two requests ask for the same generation from the same caller: one protocol, origin, tools and input.

    The normalized request keeps what reaches the model plus ``origin`` (caller identity, kept out of the prompt) and
    drops per-attempt transport fields such as stream options and cache keys, so a caller's own retry equals its
    original without matching an identical prompt from another agent or delegated subagent.
    """
    return (
        left.protocol == right.protocol
        and left.origin == right.origin
        and len(left.chat["messages"]) == len(right.chat["messages"])
        and left.tool_bindings == right.tool_bindings
        and left.chat == right.chat
    )


def reply_parts(reply: JsonObject) -> list[tuple[str, JsonValue]]:
    """A reply's parts in the order the model produced them: reasoning, text, then each tool call."""
    parts: list[tuple[str, JsonValue]] = []
    if reasoning := reasoning_text(reply):
        parts.append(("reasoning", reasoning))
    if reply.get("content"):
        parts.append(("content", reply["content"]))
    return parts + [("tool_call", call) for call in reply.get("tool_calls") or []]


def received_prefix(
    original: NormalizedRequest,
    reply: JsonObject,
    request: NormalizedRequest,
    family: ContinuationFamily,
    call_ids: bool = False,
) -> int | None:
    """How many of ``reply``'s parts a retry of ``original`` already holds; None when it is no retry of it.

    0 is ``original`` again. A client cut off after it completed some parts re-sends ``original`` with one
    more assistant message holding the reply's first parts (Codex keeps the output items it completed);
    that message, matched as TITO matches history (under ``family``), gives their count, always fewer than all.
    """
    if same_request(original, request):
        return 0
    before, messages = original.chat["messages"], request.chat["messages"]
    if (
        request.protocol != original.protocol
        or request.origin != original.origin
        or request.tool_bindings != original.tool_bindings
        or messages[:-1] != before
        or len(messages) != len(before) + 1
        or {**request.chat, "messages": before} != original.chat
        or messages[-1].get("role") != "assistant"
    ):
        return None
    parts = reply_parts(reply)
    for count in range(1, len(parts)):
        held: JsonObject = {"role": "assistant", "content": None}
        for kind, value in parts[:count]:
            if kind == "tool_call":
                held.setdefault("tool_calls", []).append(value)
            else:
                held[kind] = value
        if history_matches([messages[-1]], [held], family, call_ids):
            return count
    return None


class EvidenceError(ValueError):
    """The Engine's wire evidence contradicts the submission; the session cannot continue."""


def _json(value: JsonValue) -> bytes:
    return json.dumps(value, allow_nan=False).encode()


def _leading(value: JsonObject, keys: tuple[str, ...]) -> JsonObject:
    """A copy with ``keys`` first, in that order; the other keys keep their relative order."""
    return {**{key: value[key] for key in keys if key in value}, **value}


def _chat_ordered(message: JsonObject) -> JsonObject:
    """The message in Chat Completions key order (role first); values are unchanged.

    The normalized chat is vLLM's validated dump, which orders keys by whichever OpenAI or vLLM
    TypedDict matched, not as clients write them.
    """
    result = _leading(message, ("role", "name", "tool_call_id", "content", "reasoning", "tool_calls"))
    if isinstance(result.get("content"), list):
        result["content"] = [_leading(part, ("type",)) for part in result["content"]]
    if result.get("tool_calls"):
        result["tool_calls"] = [
            {
                **_leading(call, ("id", "type", "function")),
                "function": _leading(call["function"], ("name", "arguments")),
            }
            for call in result["tool_calls"]
        ]
    return result


def _segment_bytes(key: str, segment: JsonObject, chat: JsonObject, reply: JsonObject, sources: JsonObject) -> bytes:
    """The segment plus its last request's normalized messages and reply, and that request's tools.

    The messages are what the template rendered, a media string referring to its stored original
    (``trace_refs``); the token arrays remain the exact record and the messages their structured view.
    """
    segment = training_segment(segment)
    messages = [_chat_ordered(message) for message in [*chat["messages"], reply]]
    return _json({**segment, "messages": externalize(messages, sources), "tools": chat.get("tools", [])})


def _media_bytes(path: str, sha256: str) -> bytes:
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"published media differs from its processor artifact: {path}")
    return data


def _published_media(occurrence: JsonObject) -> JsonObject:
    artifacts = dict(occurrence["artifacts"])
    for key in ("original", "decoded"):
        artifacts[key] = {**artifacts[key], "path": "media/" + Path(artifacts[key]["path"]).name}
    return {**occurrence, "artifacts": artifacts}


def _published_reference(reference: JsonObject) -> JsonObject:
    return {**reference, "path": "media/" + Path(reference["path"]).name}


def _sources(media: list[JsonObject]) -> JsonObject:
    """The published original of each occurrence, by the SHA-256 of its bytes."""
    return {
        occurrence["artifacts"]["original"]["sha256"]: "media/" + Path(occurrence["artifacts"]["original"]["path"]).name
        for occurrence in media
    }


def _input_bytes(data: JsonObject) -> bytes:
    # References are relocated into the trajectory. The client request and normalized chat stay exact
    # evidence: a media string becomes a reference to its stored original that restores it byte for byte.
    sources = _sources(data["media"])
    features = data["features"]
    if features is not None and features.get("kwargs_refs") is not None:
        features = {
            **features,
            "kwargs_refs": {
                modality: [_published_reference(reference) for reference in references]
                for modality, references in features["kwargs_refs"].items()
            },
        }
    return _json(
        {
            **data,
            "client_request": externalize(data["client_request"], sources),
            "chat": externalize(data["chat"], sources),
            "features": features,
            "media": [_published_media(occurrence) for occurrence in data["media"]],
        }
    )


def _take(sink: io.BytesIO) -> bytes:
    data = sink.getvalue()
    sink.seek(0)
    sink.truncate()
    return data


_T = TypeVar("_T")


async def _off_loop(produce: Callable[[], _T]) -> _T:
    # A disconnecting caller must not unlock the session while a worker still reads its buffers.
    operation = asyncio.create_task(asyncio.to_thread(produce))
    with anyio.CancelScope(shield=True):
        try:
            await asyncio.shield(operation)
        except asyncio.CancelledError:
            await operation
            raise
    return operation.result()


def routing_npy(routing: np.ndarray) -> bytes:
    """The ``.npy`` bytes a generation's routed experts are published as."""
    sink = io.BytesIO()
    np.save(sink, routing, allow_pickle=False)
    return sink.getvalue()


def _same_json(left: JsonValue, right: JsonValue) -> bool:
    """Only share exact JSON, never the looser equivalence used to match a tool call."""
    if left is right:
        return True
    if type(left) is not type(right):
        return False
    if isinstance(left, dict) and isinstance(right, dict):
        return list(left) == list(right) and all(_same_json(v, right[k]) for k, v in left.items())
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_same_json(a, b) for a, b in zip(left, right, strict=True))
    if isinstance(left, float):
        return repr(left) == repr(right)
    return left == right


def _shared_chat(chat: JsonObject, previous: JsonValue) -> JsonObject:
    """Share unchanged messages and tools within one session, detached from caller-owned inputs."""
    old = previous if isinstance(previous, dict) else {}
    prior = old.get("messages")
    result: JsonObject = {}
    for key, value in chat.items():
        if key == "messages" and isinstance(value, list) and isinstance(prior, list):
            result[key] = [
                prior[i] if i < len(prior) and _same_json(item, prior[i]) else copy.deepcopy(item)
                for i, item in enumerate(value)
            ]
        elif key in old and _same_json(value, old[key]):
            result[key] = old[key]
        else:
            result[key] = copy.deepcopy(value)
    return result


class Session:
    def __init__(
        self,
        metadata: JsonObject,
        family: ContinuationFamily,
        model: str,
        *,
        routed_experts: bool = False,
        credentials: tuple[str, str] | None = None,
        call_ids: bool = False,
        vision: VisionValidator | None = None,
    ) -> None:
        # ``credentials``: the id and access token a proxy worker issued for itself (``sharding.issue``).
        self.id, self.access_token = (
            credentials if credentials is not None else (uuid4().hex, secrets.token_urlsafe(32))
        )
        self.metadata = copy.deepcopy(metadata)
        # Session-owned one-time SharedEngineLoad slot for Direct group affinity: (group_id_or_None, engine_idx).
        self._direct_load: tuple[str | None, int] | None = None
        # Native sessions keep their generation engine across tool calls. Each live upstream owns one slot.
        self.generation_engine_idx: int | None = None
        self._generation_load: SharedEngineLoad | None = None
        self._generation_calls: dict[str, bool] = {}  # task_id -> sent
        self._tq_receipt: JsonObject | None = None
        self._sft_receipt: JsonObject | None = None
        # A client can request the full wire archive after sealing. Only Full TQ
        # and prepared inline draws rule that out at admission.
        self._keep_wire = "prepared_prompt_id" not in metadata and self.allows_archive(("requests",))
        self._wire_bytes: dict[str, int] = {}
        self._subagent_response_ids: tuple[str, ...] = ()
        self.model = model
        self.state = "OPEN"
        self.aborted = False
        # Terminal data errors are session-local; a publication failure is service-wide.
        self.abort_reason: str | None = None
        self.vision_issue: VisionIssue | None = None
        self.tito = Tito(family, call_ids=call_ids, vision=vision)
        self.requests: dict[str, JsonObject] = {}
        self.inputs: dict[str, JsonObject] = {}
        self.chunks: dict[str, bytearray] = {}
        # Routing replay: every completed generation must hold the engine's routed experts of the positions it
        # computed, [rows, layers, top_k] from ``routing_start``. Only the file path retains .npy data.
        self.routed_experts = routed_experts
        self.routing: dict[str, bytes] = {}
        self._request_count = 0
        self._rejected_requests: int = 0
        self._received_output_tokens = 0
        self._publication_lock = asyncio.Lock()
        self._released: JsonObject | None = None
        self.segments: dict[str, JsonObject] = {}
        self.events: list[JsonValue] = []
        self.tasks: dict[str, asyncio.Task] = {}
        self.idle = asyncio.Event()
        self.idle.set()
        # Retries: the normalized request of each live or failed generation, the outcome of each
        # generation, those whose terminal events are being sent and not yet recorded, and the client
        # stream of every segment's latest reply, which a retry receives again.
        self.contents: dict[str, NormalizedRequest] = {}
        self.outcomes: dict[str, asyncio.Event] = {}
        self.delivering: set[str] = set()
        self.replies: dict[str, ProtocolStream] = {}
        # One instance of each long string the session received: a client resends its whole history, media
        # included, with every request (``intern``).
        self._strings: dict[str, str] = {}

    def intern(self, value: JsonValue) -> JsonValue:
        """``value`` with each long string replaced by the session's one instance of an equal string."""
        if isinstance(value, str):
            return self._strings.setdefault(value, value) if len(value) >= 1024 else value
        if isinstance(value, list):
            return [self.intern(item) for item in value]
        if isinstance(value, dict):
            return {key: self.intern(item) for key, item in value.items()}
        return value

    def bind_direct_load(self, group_id: str, engine_idx: int) -> None:
        """Attach one Direct group load reservation to this session for idempotent one-time consumption."""
        self._direct_load = (group_id, engine_idx)

    @property
    def direct_load_slot(self) -> tuple[str | None, int] | None:
        return self._direct_load

    def transfer_direct_load(self, new_engine_idx: int) -> None:
        """Rebind this session's still-unconsumed Direct load charge to a failover destination engine."""
        if self._direct_load is not None:
            self._direct_load = (None, new_engine_idx)

    def take_direct_load(self) -> tuple[str | None, int] | None:
        """Atomically take and clear this session's Direct load slot so retries never consume twice."""
        slot = self._direct_load
        self._direct_load = None
        return slot

    def summary(self) -> JsonObject:
        return {
            "session_id": self.id,
            "state": self.state,
            "metadata": self.metadata,
            "inflight": list(self.tasks),
            "abort_reason": self.abort_reason,
            **({"vision_issue": asdict(self.vision_issue)} if self.vision_issue is not None else {}),
            "requests": self._request_count,
            "rejected_requests": self._rejected_requests,
            "received_output_tokens": self._received_output_tokens,
            **(self._released if self._released is not None else self._statistics()),
        }

    def reject_request(self) -> None:
        """Count an input rejection without inventing a generation or trajectory record."""
        self._rejected_requests += 1

    def invalidate_vision(self, issue: VisionIssue) -> None:
        """Close admission before any await, including upstream stream shutdown. First cause wins."""
        if self.state not in {"OPEN", "SEALING"}:
            return
        self.state = "ABORTED"
        self.aborted = True
        self.abort_reason = INVALID_VISION_TOKENS
        self._unbind_generation()
        self.vision_issue = issue
        current = asyncio.current_task()
        for task in self.tasks.values():
            if task is not current:
                task.cancel(INVALID_VISION_TOKENS)

    def reserve(self, task_id: str) -> None:
        if self.state != "OPEN":
            raise ValueError(f"session {self.id} is {self.state}; new generation is refused")
        self.tasks[task_id] = asyncio.current_task()
        self.idle.clear()

    def release_request(self, task_id: str) -> None:
        sent = self._generation_calls.pop(task_id, None)
        if sent is not None:
            assert self._generation_load is not None and self.generation_engine_idx is not None
            self._generation_load.finish_generation(
                self.generation_engine_idx, started=sent, now_idle=not self._generation_calls
            )
        self.tasks.pop(task_id, None)
        if not self.tasks:
            if self.state != "OPEN":
                self._unbind_generation()
            self.idle.set()

    def reserve_generation(self, task_id: str, load: SharedEngineLoad, healthy: Sequence[int] | None) -> int:
        """Select once per session. No await between rechecking the binding and charging the request."""
        if task_id not in self.tasks or task_id in self._generation_calls:
            raise RuntimeError("Generation needs one live, uncharged request")
        engine = load.reserve_generation(
            healthy=healthy,
            replica=self.generation_engine_idx,
            was_idle=self.generation_engine_idx is not None and not self._generation_calls,
            session_id=self.id,
        )
        self.generation_engine_idx = engine
        self._generation_load = load
        self._generation_calls[task_id] = False
        return engine

    def start_generation(self, task_id: str) -> None:
        """Transition a pending reservation to active immediately before sending."""
        assert self._generation_load is not None and self.generation_engine_idx is not None
        if self._generation_calls.get(task_id) is not False:
            raise RuntimeError("Generation needs a pending reservation")
        self._generation_load.start_generation(self.generation_engine_idx)
        self._generation_calls[task_id] = True

    def _unbind_generation(self) -> None:
        # Terminal calls can still be draining. Their last release_request clears the binding.
        if not self.tasks and self.generation_engine_idx is not None:
            assert self._generation_load is not None
            self._generation_load.release_idle(self.generation_engine_idx)
            self.generation_engine_idx = None
            self._generation_load = None

    async def delivered(self) -> None:
        """Wait until no reply is between its sent terminal events and its record.

        A client may send its next request as soon as it reads a reply's last event; that request
        must find the reply recorded, both its ``previous_response_id`` and its TITO parent.
        """
        while self.delivering:
            await asyncio.gather(*(self.outcomes[request_id].wait() for request_id in list(self.delivering)))

    async def settle_duplicates(self, request: NormalizedRequest, grace: float) -> None:
        """Let a live generation of the same request end first, for at most ``grace`` seconds.

        A client retries only after abandoning its connection, which ends that generation promptly,
        so the retry then continues its segment instead of branching beside it. A generation still
        live afterwards is a concurrent request and stays one.
        """
        live = [
            self.outcomes[request_id].wait()
            for request_id, content in self.contents.items()
            if self.requests[request_id]["status"] == "running" and same_request(content, request)
        ]
        if live:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(asyncio.gather(*live), grace)

    def replay_source(self, request: NormalizedRequest) -> tuple[str, int] | None:
        """The latest reply of a segment that ``request`` retries (never a truncated one), and how many of its
        parts the retry already holds, each part one item of the reply's stream."""
        for key, stream in self.replies.items():
            held = received_prefix(stream.request, stream.message, request, self.tito.family, self.tito.call_ids)
            if held is not None and (held == 0 or len(stream.items) == len(reply_parts(stream.message))):
                return key, held
        return None

    def replayed(self, source: str, request: NormalizedRequest) -> str:
        """Record a retry answered with ``source``'s reply; it generated nothing and owns nothing."""
        request_id = uuid4().hex
        now = time.time()
        self.requests[request_id] = {
            "request_id": request_id,
            "status": "replayed",
            "replay_of": source,
            "started_at": now,
            "completed_at": now,
        }
        self._supersede(request_id, request)
        return request_id

    def _supersede(self, by: str, request: NormalizedRequest) -> None:
        # A failed generation that a retry replaced was never acted on: its generation (tokens, reply and
        # tool calls, wire chunks) is dropped and only the mark remains. A refused generation
        # (RefusedOutput) is the model's own output and stays a failure.
        for request_id, content in list(self.contents.items()):
            record = self.requests[request_id]
            if (
                record["status"] != "failed"
                or record.get("refused")
                or received_prefix(content, record["reply"], request, self.tito.family, self.tito.call_ids) is None
            ):
                continue
            self.requests[request_id] = {
                **{key: record[key] for key in ("request_id", "started_at", "completed_at", "error")},
                # Why it failed stays countable (``AgentProxy`` failure fields).
                **{key: record[key] for key in ("reason", "upstream_status", "committed") if key in record},
                "status": "superseded",
                "superseded_by": by,
            }
            del self.contents[request_id]
            self.inputs.pop(request_id, None)
            self.chunks.pop(request_id, None)
            self._wire_bytes.pop(request_id, None)

    def begin(self, prepared: PreparedPrompt, original: JsonObject, request: NormalizedRequest) -> None:
        self.contents[prepared.request_id] = request
        self.outcomes[prepared.request_id] = asyncio.Event()
        parent = self.inputs.get(prepared.parent_request_id) if prepared.parent_request_id else None
        chat = _shared_chat(prepared.chat, parent["chat"] if parent else None)
        client_request: JsonObject
        if self._keep_wire:
            client_request = _shared_chat(original, chat)
            self.chunks[prepared.request_id] = bytearray()
        else:
            # A Responses continuation only needs to know if instructions were supplied.
            client_request = {"instructions": bool(original.get("instructions"))}
            self._wire_bytes[prepared.request_id] = 0
        self.inputs[prepared.request_id] = {
            "client_request": client_request,
            "chat": chat,
            "token_ids": list(prepared.token_ids),
            "features": copy.deepcopy(prepared.features),
            "media": [asdict(m) for m in prepared.rendered.media],
        }
        self._request_count += 1
        self.requests[prepared.request_id] = {
            "request_id": prepared.request_id,
            "segment_id": prepared.segment_id,
            "parent_request_id": prepared.parent_request_id,
            "split_reason": prepared.reason,
            "status": "running",
            "prompt_token_ids": [],
            "output_token_ids": [],
            "output_logprobs": [],
            "weight_version_spans": [],
            "worker_id": None,
            "started_at": time.time(),
            "first_client_delta_at": None,
            "backend_finished_at": None,
            "media": [asdict(m) for m in prepared.rendered.media],
            "media_positions": (prepared.features or {}).get("mm_placeholders", {}),
            **({"origin": copy.deepcopy(request.origin)} if request.origin is not None else {}),
        }

    def chunk(self, request_id: str, chunk: JsonObject, raw: str | None = None) -> None:
        # Exportable sessions retain the received wire evidence, never reconstructed from final tokens.
        # Prepared single-turn inputs are inline-only. Their ranked scores or routes can span many MiB.
        if "prepared_prompt_id" not in self.metadata:
            encoded = (
                raw
                if raw is not None
                else json.dumps(chunk, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            )
            if self._keep_wire:
                self.chunks[request_id].extend(encoded.encode("utf-8") + b"\n")
            else:
                self._wire_bytes[request_id] += len(encoded.encode("utf-8")) + 1
        self._received_output_tokens += sum(len(choice.get("token_ids") or []) for choice in chunk.get("choices", []))
        record = self.requests[request_id]
        engine_id = chunk.get("request_id")
        if record.get("engine_request_id") not in (None, engine_id):
            raise EvidenceError("one generation changed its Engine request identity")
        record["engine_request_id"] = engine_id
        worker = chunk.get("worker_id")
        if record["worker_id"] is not None and worker != record["worker_id"]:
            raise EvidenceError("one generation changed its Engine worker")
        record["worker_id"] = worker
        if chunk.get("prompt_token_ids") is not None:
            record["prompt_token_ids"] = chunk["prompt_token_ids"]
        if chunk.get("finished_at") is not None:
            record["backend_finished_at"] = chunk["finished_at"]

    def first_visible(self, request_id: str) -> None:
        record = self.requests[request_id]
        if record["first_client_delta_at"] is None:
            record["first_client_delta_at"] = time.time()

    def routing_start(self, prepared: PreparedPrompt) -> int:
        """The first position whose routing this generation records: its segment's routing ends one position
        before the segment's last token (the token the previous generation sampled was never fed back), so a
        continuation starts there and a new segment at 0. Concatenated in order, a segment's generations cover
        positions ``[0, len(token_ids) - 1)``, the ``[T-1, L, K]`` record of ``schema/routing.py``."""
        segment = self.segments.get(prepared.segment_id)
        return len(segment["token_ids"]) - 1 if segment is not None else 0

    def check(
        self,
        prepared: PreparedPrompt,
        output_ids: list[int],
        logprobs: list[float | None],
        routing: tuple[int, np.ndarray | RoutingRef] | None = None,
        *,
        weight_version_spans: list[JsonObject],
    ) -> None:
        """The evidence a completed generation must hold, checked before its terminal events are sent.

        Its ``weight_version_spans`` partition its output tokens, and a session admitted under a version has every
        token sampled at that version or later, never earlier, in nondecreasing order."""
        # Rechecked at commit: another call can invalidate the session as terminal events are sent.
        if self.vision_issue is not None:
            raise ValueError(INVALID_VISION_TOKENS)
        self.tito.require_validated(prepared, len(output_ids))
        if self.routed_experts:
            start = self.routing_start(prepared)
            rows = len(prepared.token_ids) + len(output_ids) - 1 - start
            if routing is None:
                raise EvidenceError("the generation finished without the routed experts this service records")
            requested, array = routing
            # RoutingRef.parse already checked the engine's shape and integer dtype.
            native = isinstance(array, RoutingRef)
            if (
                requested != start
                or native != bool(self.metadata.get("tq_collection"))
                or (not native and (len(array.shape) != 3 or not np.issubdtype(array.dtype, np.integer)))
                or array.shape[0] != rows
            ):
                raise EvidenceError(
                    f"routed experts {array.dtype}{list(array.shape)} from position {requested} do not cover this "
                    f"generation's positions [{start}, {start + rows}) of its segment"
                )
        elif routing is not None:
            raise EvidenceError("the engine returned routed experts this service does not record")
        if len(output_ids) != len(logprobs):
            raise ValueError("received token IDs and logprobs have different lengths")
        if any(value is None for value in logprobs):
            raise EvidenceError("a complete generation cannot have missing sampled-token logprobs")
        try:
            check_weight_version_spans(weight_version_spans, len(output_ids), self.metadata.get("weight_version"))
        except ValueError as error:
            raise EvidenceError(str(error)) from error
        segment = self.segments.get(prepared.segment_id)
        expected_prefix = (segment["token_ids"] if segment is not None else []) + list(prepared.context_delta)
        actual = self.requests[prepared.request_id].get("prompt_token_ids")
        if expected_prefix != list(prepared.token_ids) or (actual and actual != list(prepared.token_ids)):
            raise EvidenceError("segment or Engine prefix differs from the exact submitted prompt")

    def finish(
        self,
        prepared: PreparedPrompt,
        output_ids: list[int],
        logprobs: list[float | None],
        reply: JsonObject,
        response_id: str,
        finish_reason: str | None,
        error: str | None = None,
        *,
        abort_session: bool = False,
        refused: bool = False,
        failure: JsonObject | None = None,
        stream: ProtocolStream | None = None,
        routing: tuple[int, np.ndarray | RoutingRef] | None = None,
        weight_version_spans: list[JsonObject],
    ) -> None:
        """Record one generation's outcome.

        An Engine terminal, including length, extends its segment with every received token, once
        its terminal events were sent (the proxy then passes its client ``stream``, which a retry receives
        again). A failed request owns no segment: its tokens stay in this record and the
        wire chunks, TITO forgets it, and the session stays open for a retry from the same history,
        whose completion then supersedes it unless the proxy ``refused`` the model's output. A length
        terminal may retain incomplete tool arguments but closes its TITO path. ``abort_session``
        ends the session instead for untrustworthy Engine evidence (``EvidenceError``), invalid vision tokens or
        a failed publication. A completed generation of a
        session that records routing passes the ``routing`` `check` admitted; a failed one keeps none, and its
        record takes the proxy's ``failure`` fields (``reason``, ``upstream_status``, ``committed``). Every
        generation records the ``weight_version_spans`` of the tokens it received; a failed one whose spans break
        `check`'s version rule also ends the session.
        """
        try:
            self._record(
                prepared,
                output_ids,
                logprobs,
                reply,
                response_id,
                finish_reason,
                error,
                abort_session,
                refused,
                failure,
                stream,
                routing,
                weight_version_spans,
            )
        finally:
            self.delivering.discard(prepared.request_id)
            self.outcomes[prepared.request_id].set()

    def _record(
        self,
        prepared: PreparedPrompt,
        output_ids: list[int],
        logprobs: list[float | None],
        reply: JsonObject,
        response_id: str,
        finish_reason: str | None,
        error: str | None,
        abort_session: bool,
        refused: bool,
        failure: JsonObject | None,
        stream: ProtocolStream | None,
        routing: tuple[int, np.ndarray | RoutingRef] | None,
        weight_version_spans: list[JsonObject],
    ) -> None:
        if error is None:
            self.check(prepared, output_ids, logprobs, routing, weight_version_spans=weight_version_spans)
        elif len(output_ids) != len(logprobs):
            raise ValueError("received token IDs and logprobs have different lengths")
        elif not abort_session:
            try:
                # A failed generation's tokens can still train (read_episode's failed rows), so they obey the same
                # version rule; contradicting it is untrustworthy evidence. Recorded, not raised: this is the error path.
                # A session already ending (an EvidenceError, such as a failed check) needs no second verdict.
                check_weight_version_spans(weight_version_spans, len(output_ids), self.metadata.get("weight_version"))
            except ValueError as version_error:
                error = f"{error}; {version_error}"
                abort_session = True
        # New containers, never edits of the stored record and segment: both change only once the update is whole.
        # Their token lists are long, and a deep copy per request would cost the event loop tens of milliseconds.
        record = dict(self.requests[prepared.request_id])
        # A successful echo has passed check(). Keep the observed length (zero
        # if absent), so retries and inline samples need no second copy of the IDs.
        record["prompt_tokens"] = len(record.pop("prompt_token_ids"))
        record.update(
            {
                "output_token_ids": list(output_ids),
                "output_logprobs": list(logprobs),
                "weight_version_spans": [dict(span) for span in weight_version_spans],
                "reply": copy.deepcopy(reply),
                "response_id": response_id,
                "finish_reason": finish_reason,
                "status": "failed" if error else "completed",
                "error": error,
                "completed_at": time.time(),
            }
        )
        if error is None and stream is not None and stream.recovered_tool_error:
            record["recovered_tool_error"] = True
        if error:
            record.update(failure or {})
            record["segment_recorded"] = False
            if refused:
                record["refused"] = True
                self.contents.pop(prepared.request_id, None)
            self.requests[prepared.request_id] = record
            self.tito.abort(prepared)
            if abort_session:
                self.state = "ABORTED"
                self.aborted = True
            return
        previous = self.segments.get(prepared.segment_id)
        segment = (
            dict(previous)
            if previous is not None
            else {
                "segment_id": prepared.segment_id,
                "parent_request_id": prepared.parent_request_id,
                "split_reason": prepared.reason,
                "token_ids": [],
                "loss_mask": [],
                "token_logprobs": [],
                "requests": [],
                "status": "open",
            }
        )
        expected_prefix = segment["token_ids"] + list(prepared.context_delta)
        segment["token_ids"] = expected_prefix + list(output_ids)
        segment["loss_mask"] = segment["loss_mask"] + [0] * len(prepared.context_delta) + [1] * len(output_ids)
        segment["token_logprobs"] = segment["token_logprobs"] + [None] * len(prepared.context_delta) + list(logprobs)
        previous_tail = cast(list[str], previous["requests"])[-1] if previous and previous["requests"] else None
        if previous_tail is not None:
            self.replies.pop(previous_tail, None)
        if "sampling_support_ids" in record:
            # Both payloads originate in append_support, which verifies every streamed row.
            part = cast(dict[str, list[int]], record["sampling_support_ids"])
            if len(part["offsets"]) != len(output_ids) + 1:
                raise EvidenceError("sampling support rows disagree with generated token count")
            prior = cast(dict[str, list[int]], segment.get("sampling_support_ids", {"ids": [], "offsets": [0]}))
            segment["sampling_support_ids"] = cast(
                JsonObject,
                {
                    "ids": prior["ids"] + part["ids"],
                    "offsets": prior["offsets"] + [len(prior["ids"]) + offset for offset in part["offsets"][1:]],
                },
            )
        segment["requests"] = [*segment["requests"], prepared.request_id]
        if routing is not None:
            start, array = routing
            if isinstance(array, RoutingRef):
                # The segment owns the only routing descriptor for this TQ request.
                piece: JsonObject = {
                    "start": start,
                    "shape": list(array.shape),
                    "dtype": array.dtype,
                    "tq": array.locator,
                }
            else:
                data = routing_npy(array)
                piece = {"start": start, "rows": int(array.shape[0]), "sha256": hashlib.sha256(data).hexdigest()}
                self.routing[prepared.request_id] = data
                record["routing"] = {
                    **piece,
                    "layers": int(array.shape[1]),
                    "top_k": int(array.shape[2]),
                    "dtype": str(array.dtype),
                }
            segment["routing"] = [*segment.get("routing", []), {"request_id": prepared.request_id, **piece}]
        record["segment_recorded"] = True
        record["output_offset"] = len(expected_prefix)
        self.segments[prepared.segment_id] = segment
        self.requests[prepared.request_id] = record
        chat = self.inputs[prepared.request_id]["chat"]
        assert isinstance(chat, dict) and isinstance(chat["messages"], list)
        self.tito.complete(
            prepared,
            reply,
            tuple(output_ids),
            response_id,
            finish_reason=finish_reason,
            owned_messages=chat["messages"],
        )
        if previous_tail is not None:
            # input_requests() keeps each segment tail and sampled failures. Earlier
            # successful prompts are exact segment prefixes, even across retries.
            self.inputs[previous_tail]["token_ids"] = None
        request = self.contents.pop(prepared.request_id)
        # A truncated reply is retried from history before it on purpose: never replayed.
        if stream is not None and finish_reason != "length":
            self.replies[prepared.request_id] = stream
        self._supersede(prepared.request_id, request)

    def single_turn_sample(self, request_id: str, evidence: JsonObject) -> JsonObject:
        """Hand the learner the completed request whose prefix, tokens and logprobs passed check()."""
        record = self.requests[request_id]
        prompt_id = self.metadata.get("prepared_prompt_id")
        return {
            "session_id": self.id,
            "task_id": self.metadata["task_id"],
            "sample_index": self.metadata["sample_index"],
            **({"prepared_prompt_id": prompt_id} if prompt_id is not None else {}),
            "request_id": request_id,
            "prompt_token_ids": self.inputs[request_id]["token_ids"] if record["prompt_tokens"] else [],
            "output_token_ids": record["output_token_ids"],
            "output_logprobs": record["output_logprobs"],
            "weight_version_spans": record["weight_version_spans"],
            **evidence,
            "completion_text": record["reply"].get("content") or "",
            "finish_reason": record["finish_reason"],
            "effective_sampling": record["effective_sampling"],
            "resource_identity": self.metadata["resource_identity"],
            "weight_version": self.metadata["weight_version"],
            "weight_update_mode": self.metadata.get("weight_update_mode", "session_drain"),
        }

    async def seal(self) -> None:
        if self.state in {"SEALED", "RELEASED", "ABORTED"}:
            await self.idle.wait()
            return
        self.state = "SEALING"
        await self.idle.wait()
        if self.state == "SEALING":
            self.state = "SEALED"
            self._unbind_generation()
            for segment in self.segments.values():
                if segment["status"] == "open":
                    segment["status"] = "completed"

    async def abort(self) -> None:
        if self.state in {"SEALED", "RELEASED"}:
            return
        # Already ABORTED, by an earlier abort or a failed publication (``abort_by_publication`` leaves its calls
        # running to answer their clients): cancel what still runs, so an explicit abort or release never waits on a
        # call stuck rendering or writing to a client that stopped reading.
        self.state = "ABORTED"
        self.aborted = True
        self._unbind_generation()
        current = asyncio.current_task()
        tasks = [task for task in self.tasks.values() if task is not current]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    def abort_by_publication(self, reason: str) -> None:
        """End a live session for a failed weight publication, an infrastructure failure: ABORTED with ``reason``,
        so training never admits it and a new call is refused. Its running calls are not cancelled: each answers its
        client with the reason itself first."""
        if self.state in {"OPEN", "SEALING"}:
            self.state = "ABORTED"
            self.aborted = True
            self.abort_reason = reason
            self._unbind_generation()

    def oldest_weight_version(self) -> int | None:
        """The oldest weight version of the output recorded so far (the trace summary's, and later the episode's,
        ``oldest_weight_version``); None before any.
        A call still running has no spans in its record yet: its tokens count once it is recorded."""
        return request_span_bounds(list(self.requests.values()), None)[0]

    def abort_for_version_span(self) -> None:
        """End a live session whose next call would pass ``serving.max_weight_version_span``: ABORTED with
        ``staleness_aborted``, so training never admits it and every new call is refused. Its running calls finish
        and are recorded as usual."""
        if self.state in {"OPEN", "SEALING"}:
            self.state = "ABORTED"
            self.aborted = True
            self.abort_reason = STALENESS_ABORTED
            self._unbind_generation()

    async def update_events(self, events: list[JsonValue], subagent_ids: tuple[str, ...] = ()) -> None:
        # Callers submit the complete native trajectory; replacing it keeps a retried
        # publication (after a crash before seal) from duplicating events.
        async with self._publication_lock:
            if self.state == "RELEASED":
                raise ValueError("released sessions cannot accept new events")
            if self._tq_receipt is not None or self._sft_receipt is not None:
                raise ValueError("Published trajectory is immutable")
            self.events = copy.deepcopy(events)
            self._subagent_response_ids = subagent_ids

    async def release(self) -> None:
        async with self._publication_lock:
            if self.state == "RELEASED":
                return
            if self.state != "SEALED":
                await self.abort()
            await self.idle.wait()
            # Counts outlive the evidence: session queries still report them after release.
            self._released = self._statistics()
            self.state = "RELEASED"
            self.access_token = ""
            self.tito.clear()
            self.contents.clear()
            self.outcomes.clear()
            self.replies.clear()
            self._strings.clear()
            self.inputs.clear()
            for buffer in self.chunks.values():
                buffer.clear()
            self.chunks.clear()
            self._wire_bytes.clear()
            self.routing.clear()
            self.requests.clear()
            self.segments.clear()
            self.events.clear()
            self._subagent_response_ids = ()

    def _observed_call_ids(self) -> set[str]:
        observed = {
            message["tool_call_id"]
            for data in self.inputs.values()
            for message in data["chat"]["messages"]
            if message["role"] == "tool"
        }
        for event in self.events:
            if isinstance(event, dict):
                results = (event.get("observation") or {}).get("results", [])
                observed.update(result["source_call_id"] for result in results if result.get("source_call_id"))
        return observed

    def _generations(self) -> list[JsonObject]:
        """The records of actual generations, without the retry markers (RETRY_MARKERS)."""
        return [record for record in self.requests.values() if record["status"] not in RETRY_MARKERS]

    def _unresolved_tool_calls(self) -> list[str]:
        calls = {
            call["id"]
            for record in self._generations()
            for call in record.get("reply", {}).get("tool_calls", [])
            if tool_arguments(call["function"]["arguments"]) is not None
        }
        return sorted(calls - self._observed_call_ids())

    def _complete(self) -> bool:
        records = self._generations()
        return (
            not self.aborted
            and bool(records)
            and all(record["status"] == "completed" for record in records)
            and all(
                tool_arguments(call["function"]["arguments"]) is not None
                for record in records
                for call in record.get("reply", {}).get("tool_calls", [])
            )
            and not self._unresolved_tool_calls()
        )

    def _statistics(self) -> JsonObject:
        records = self._generations()
        return {
            "segments": len(self.segments),
            "generated_tokens": sum(len(record["output_token_ids"]) for record in records),
            "action_tokens": sum(
                len(record["output_token_ids"]) for record in records if record.get("segment_recorded")
            ),
            "complete": self._complete(),
            # Per-request facts that establish zero generation without retaining any evidence.
            "request_outcomes": [
                {
                    "request_id": record["request_id"],
                    "status": record["status"],
                    "worker_id": record.get("worker_id"),
                    "error": record.get("error"),
                    "output_tokens": len(record.get("output_token_ids", [])),
                    "wire_bytes": self._wire_bytes.get(request_id, len(self.chunks.get(request_id, b""))),
                }
                for request_id, record in self.requests.items()
            ],
        }

    def _trace(self, *, sft: bool = False) -> JsonObject:
        requests = []
        for record in self.requests.values():
            if record["status"] in RETRY_MARKERS:
                requests.append(record)
                continue
            published = {
                key: value for key, value in record.items() if key not in {"prompt_token_ids", "prompt_tokens", "media"}
            }
            published["prompt_tokens"] = (
                record["prompt_tokens"]
                if "prompt_tokens" in record
                else len(cast(list[int], record["prompt_token_ids"]))
            )
            if self.metadata.get("tq_collection"):
                # sft_trace consumes the original digests only. RL keeps processed references in the inputs.
                published["media"] = record["media"] if sft else []
            else:
                published["media"] = [_published_media(occurrence) for occurrence in record["media"]]
            requests.append(published)
        return {
            "protocol": TRACE_PROTOCOL,
            "routed_experts": self.routed_experts,
            "session_id": self.id,
            "state": self.state,
            "abort_reason": self.abort_reason,
            **({"vision_issue": asdict(self.vision_issue)} if self.vision_issue is not None else {}),
            "metadata": self.metadata,
            "complete": self._complete(),
            "requests": requests,
            "segments": list(self.segments),
            "events": self.events,
        }

    def _media_files(self) -> dict[str, tuple[str, str]]:
        files: dict[str, tuple[str, str]] = {}
        for record in self._generations():
            features = self.inputs[record["request_id"]]["features"] or {}
            artifacts = [
                occurrence["artifacts"][key] for occurrence in record["media"] for key in ("original", "decoded")
            ]
            artifacts += [
                reference for references in (features.get("kwargs_refs") or {}).values() for reference in references
            ]
            for artifact in artifacts:
                name = Path(artifact["path"]).name
                if files.setdefault(name, (artifact["path"], artifact["sha256"]))[1] != artifact["sha256"]:
                    raise ValueError(f"two different media artifacts publish as media/{name}")
        return files

    def allows_archive(self, parts: tuple[str, ...]) -> bool:
        """SFT is a separate export. Full TQ never downloads an RL archive."""
        if not self.metadata.get("tq_collection"):
            return True
        return parts == ("sft",) and self.metadata.get("tq_sft") is True

    def _archived_input(self, request_id: str) -> bytes:
        """Restore one earlier prompt off the event loop without expanding the retained session."""
        data = self.inputs[request_id]
        if data["token_ids"] is None:
            record = self.requests[request_id]
            # Only a successful append clears the old input, after check() proved
            # that the segment through output_offset is exactly that input.
            segment = self.segments[cast(str, record["segment_id"])]
            ids = cast(list[int], segment["token_ids"])
            data = {**data, "token_ids": ids[: cast(int, record["output_offset"])]}
        return _input_bytes(data)

    def _trajectory_members(self, parts: tuple[str, ...]) -> Iterator[tuple[str, Callable[[], bytes]]]:
        minimal = "rl" in parts
        sft_only = "sft" in parts
        trace = self._trace(sft=sft_only) if (minimal or sft_only) else None
        collection = self.metadata.get("tq_collection")
        if sft_only and collection:
            assert trace is not None
            trace["metadata"] = {k: v for k, v in self.metadata.items() if k not in ("tq_collection", "tq_sft")}
        selected = input_requests(trace) if minimal else set()
        decoded_images = self.metadata.get("rl_decoded_images") is True
        if "segments" in parts or minimal or sft_only:
            # Files are numbered in creation order, the position in trace.json's segment inventory; the
            # segment_id inside remains the identity request records reference.
            for index, (key, segment) in enumerate(self.segments.items()):
                # A segment owns completed requests only; its last one carries the whole segment history.
                last = segment["requests"][-1]
                if minimal:
                    yield f"segments/{index:06d}.json", functools.partial(_json, training_segment(segment))
                    continue
                chat, reply = self.inputs[last]["chat"], self.requests[last]["reply"]
                if sft_only:
                    yield (
                        f"segments/{index:06d}.json",
                        lambda seg=segment: _json(
                            recorded_sft_segment(
                                seg,
                                self.inputs,
                                self.requests,
                                _media_bytes,
                                tq_collection=collection if isinstance(collection, str) else None,
                            )
                        ),
                    )
                    continue
                sources = _sources(self.inputs[last]["media"])
                yield (
                    f"segments/{index:06d}.json",
                    functools.partial(_segment_bytes, key, segment, chat, reply, sources),
                )
        if "atif" in parts:
            yield "atif.json", lambda: _json(self._atif())
        if "requests" in parts:
            for record in self._generations():
                request_id = cast(str, record["request_id"])
                yield f"requests/{request_id}/input.json", functools.partial(self._archived_input, request_id)
                yield f"requests/{request_id}/chunks.jsonl", functools.partial(bytes, self.chunks[request_id])
        if minimal:
            for request_id in sorted(selected):
                yield (
                    f"requests/{request_id}/input.json",
                    functools.partial(_json, training_input(self.inputs[request_id], decoded_images=decoded_images)),
                )
        if "routing" in parts:
            for request_id, data in self.routing.items():
                yield f"routing/{request_id}.npy", functools.partial(bytes, data)
        if sft_only:
            media = {}
        elif minimal:
            media = {}
            for request_id in selected:
                data = self.inputs[request_id]
                features = data["features"] or {}
                references = [ref for refs in (features.get("kwargs_refs") or {}).values() for ref in refs]
                if decoded_images:
                    references.extend(ref for _, ref in image_occurrences(data))
                for ref in references:
                    media[Path(ref["path"]).name] = (ref["path"], ref["sha256"])
        else:
            media = self._media_files()
        for name, (path, digest) in media.items():
            yield f"media/{name}", functools.partial(_media_bytes, path, digest)
        # Last: tar readers end quietly at a member boundary, so its presence proves a whole stream.
        yield (
            "trace.json",
            lambda: _json(training_trace(trace) if minimal else sft_trace(trace) if sft_only else self._trace()),
        )

    def _publish_sft(self) -> JsonObject:
        from cosmos_framework.posttrain.roles.rollout.serving.tq_export import publish_sft_snapshot

        collection = self.metadata["tq_collection"]
        assert isinstance(collection, str)
        trace = self._trace(sft=True)
        trace["metadata"] = {k: v for k, v in self.metadata.items() if k not in ("tq_collection", "tq_sft")}
        media: dict[str, dict] = {}
        segments = [
            recorded_sft_segment(segment, self.inputs, self.requests, _media_bytes, snapshot_media=media)
            for segment in self.segments.values()
        ]
        self._sft_receipt = publish_sft_snapshot(collection, sft_trace(trace), segments, media)
        return self._sft_receipt

    async def publish_sft(self) -> JsonObject:
        """Keep the same sealed evidence through retries and release only after the snapshot is visible."""
        if (
            os.environ.get("POSTTRAIN_ASYNC_PUBLICATION") != "1"
            or self.metadata.get("purpose") != "training"
            or not self.metadata.get("tq_collection")
            or self.metadata.get("tq_sft") is not True
        ):
            raise ValueError("Session does not support TQ SFT export")
        async with self._publication_lock:
            if self.state != "SEALED":
                raise ValueError("SFT publication requires a sealed session")
            await self.idle.wait()
            if self._sft_receipt is None:
                return await _off_loop(self._publish_sft)
            return self._sft_receipt

    def _publish_tq(self) -> JsonObject:
        from cosmos_framework.posttrain.roles.rollout.serving.tq_export import publish

        trace = training_trace(self._trace())
        trace["subagent_response_ids"] = list(self._subagent_response_ids)
        decoded_images = self.metadata.get("rl_decoded_images") is True
        inputs = {rid: training_input(self.inputs[rid], decoded_images=decoded_images) for rid in input_requests(trace)}
        segments = [training_segment(segment) for segment in self.segments.values()]
        uri = publish(trace, segments, inputs)
        summary = trace_summary(trace)
        payload = asdict(summary)
        # FastAPI validates JsonValue before JSON encoding. asdict preserves both tuple levels.
        payload["version_token_counts"] = [list(pair) for pair in summary.version_token_counts]
        self._tq_receipt = {
            "session_id": self.id,
            "tq_uri": uri,
            "trace_summary": payload,
            "complete": trace["state"] == "SEALED" and trace["complete"],
        }
        return self._tq_receipt

    async def publish_tq(self, parts: tuple[str, ...]) -> JsonObject:
        """Retry handover with the same immutable episode URI until the session is released."""
        if (
            not self.metadata.get("tq_collection")
            or self.metadata.get("purpose") != "training"
            or "rl" not in parts
            or ("routing" in parts) != self.routed_experts
            or set(parts) - {"rl", "routing"}
        ):
            raise ValueError("Invalid TQ training publication")
        async with self._publication_lock:
            if self.state not in {"SEALED", "ABORTED"}:
                raise ValueError("Session must be sealed or aborted before publication")
            await self.idle.wait()
            if self._tq_receipt is not None:
                return self._tq_receipt
            return await _off_loop(self._publish_tq)

    async def trajectory(self, parts: tuple[str, ...]) -> AsyncIterator[bytes]:
        """Stream the selected parts as one tar archive, holding the session lock until it ends."""
        if not self.allows_archive(parts):
            raise ValueError("A volatile trajectory must be published through TQ")
        async with self._publication_lock:
            if self.state not in {"SEALED", "ABORTED"}:
                raise ValueError(f"session {self.id} is {self.state}; only a sealed or aborted session publishes")
            await self.idle.wait()
            sink = io.BytesIO()
            with tarfile.open(fileobj=sink, mode="w|", format=tarfile.PAX_FORMAT) as archive:
                for name, produce in self._trajectory_members(parts):
                    # Serialization runs off the event loop so live generations keep streaming.
                    data = await _off_loop(produce)
                    member = tarfile.TarInfo(name)
                    member.size, member.mtime, member.mode = len(data), int(time.time()), 0o644
                    archive.addfile(member, io.BytesIO(data))
                    if sink.tell():
                        yield _take(sink)
            yield _take(sink)

    def _atif_content(self, content: JsonValue, media: list[JsonObject], message_index: int) -> JsonValue:
        if isinstance(content, str) or content is None:
            return content or ""
        parts = []
        for part_index, part in enumerate(content):
            if part.get("type") == "text":
                parts.append({"type": "text", "text": part["text"]})
                continue
            kind = part.get("type")
            if kind not in {"image_url", "video_url"}:
                raise ValueError(f"unsupported ATIF media block {kind!r}")
            occurrence = next(
                (m for m in media if m["message_index"] == message_index and m["part_index"] == part_index), None
            )
            if occurrence is None:
                raise ValueError("ATIF media has no actual processor artifact")
            artifact = occurrence["artifacts"]["original"]
            if kind == "image_url":
                from PIL import Image

                with Image.open(artifact["path"]) as image:
                    mime = Image.MIME[image.format]
                parts.append(
                    {"type": "image", "source": {"media_type": mime, "path": "media/" + Path(artifact["path"]).name}}
                )
            else:
                parts.append({"type": "text", "text": "[video artifact: media/" + Path(artifact["path"]).name + "]"})
        return parts

    def _atif(self) -> JsonObject:
        from harbor.models.trajectories.trajectory import Trajectory

        steps = []
        call_steps = {}
        observations = {}
        for record in self._generations():
            data = self.inputs[record["request_id"]]
            for message_index, message in enumerate(data["chat"]["messages"]):
                if message["role"] == "tool":
                    observations[message["tool_call_id"]] = self._atif_content(
                        message.get("content", ""), record["media"], message_index
                    )
            parent = self.requests.get(record.get("parent_request_id"))
            inherited = 0
            if parent is not None and record["split_reason"] in {"append", "branch"}:
                parent_input = self.inputs[parent["request_id"]]
                inherited = len(parent_input["chat"]["messages"]) + 1
            for message_index, message in enumerate(data["chat"]["messages"][inherited:], start=inherited):
                role = message["role"]
                if role == "tool":
                    continue
                step = {
                    "step_id": len(steps) + 1,
                    "source": "agent" if role == "assistant" else "system" if role == "developer" else role,
                    "message": self._atif_content(message.get("content", ""), record["media"], message_index),
                }
                if role == "developer":
                    step["extra"] = {"original_role": "developer"}
                if role == "assistant":
                    step["is_copied_context"] = True
                    step["extra"] = {"copied_message": message}
                steps.append(step)
            reply = record.get("reply", {})
            step = {
                "step_id": len(steps) + 1,
                "source": "agent",
                "message": reply.get("content") or "",
                "model_name": self.model,
                "llm_call_count": 1,
                "extra": {
                    "request_id": record["request_id"],
                    "segment_id": record["segment_id"],
                    "generation_status": record["status"],
                    "finish_reason": record["finish_reason"],
                },
            }
            if reply.get("reasoning"):
                step["reasoning_content"] = reply["reasoning"]
            tools = []
            for call in reply.get("tool_calls", []):
                arguments = tool_arguments(call["function"]["arguments"])
                if arguments is None:
                    if record["status"] == "completed" and record["finish_reason"] != "length":
                        raise ValueError("completed tool arguments must be a JSON object")
                    step["extra"].setdefault("partial_tool_calls", []).append(copy.deepcopy(call))
                    continue
                tools.append(
                    {"tool_call_id": call["id"], "function_name": call["function"]["name"], "arguments": arguments}
                )
                call_steps[call["id"]] = step
            if tools:
                step["tool_calls"] = tools
            steps.append(step)
        for event in self.events:
            if isinstance(event, dict):
                for result in (event.get("observation") or {}).get("results", []):
                    key = result.get("source_call_id")
                    if key:
                        # Model-observed results already reference published media.
                        # Native events supplement terminal tools not submitted again.
                        observations.setdefault(key, result.get("content", ""))
        for key, value in observations.items():
            if key in call_steps:
                call_steps[key].setdefault("observation", {"results": []})["results"].append(
                    {"source_call_id": key, "content": value}
                )
        if not steps:
            steps = [
                {"step_id": 1, "source": "system", "message": "Session ended without an observed model generation."}
            ]
        payload = {
            "schema_version": "ATIF-v1.8",
            "session_id": self.id,
            "trajectory_id": self.id,
            "agent": {
                "name": self.metadata.get("agent", "agent"),
                "version": self.metadata.get("agent_version", "unrecorded"),
                "model_name": self.model,
            },
            "steps": steps,
            "extra": {"trace": "trace.json", "unresolved_tool_calls": self._unresolved_tool_calls()},
        }
        return Trajectory.model_validate(scalar_text(payload)).model_dump(mode="json", exclude_none=True)


@dataclass(frozen=True)
class TraceSummary:
    """Lightweight metadata read from ``trace.json`` without loading segments, media, or ``torch``."""

    state: str | None = None
    abort_reason: str | None = None
    admitted_version: int | None = None
    weight_update_mode: str | None = None
    oldest_version: int | None = None
    newest_version: int | None = None
    version_token_counts: tuple[tuple[int, int], ...] = ()


def request_span_token_counts(requests: Sequence[Mapping[str, Any]]) -> dict[int, int]:
    """Aggregate output token counts per integer weight version across eligible request records."""
    counts: dict[int, int] = {}
    for record in requests:
        if record.get("status") in RETRY_MARKERS:
            continue
        if record.get("status") == "failed" and not record.get("output_token_ids"):
            continue
        spans = record.get("weight_version_spans")
        if isinstance(spans, list):
            for span in spans:
                if not isinstance(span, dict):
                    continue
                ver = span.get("weight_version")
                start, end = span.get("start"), span.get("end")
                if type(ver) is int and type(start) is int and type(end) is int and end > start:
                    counts[ver] = counts.get(ver, 0) + (end - start)
    return counts


def request_span_bounds(
    requests: Sequence[Mapping[str, Any]], admitted_version: int | None
) -> tuple[int | None, int | None]:
    """Return ``(oldest, newest)`` integer weight versions across eligible requests' spans, falling back to ``admitted_version``."""
    oldest: int | None = None
    newest: int | None = None
    for record in requests:
        if record.get("status") in RETRY_MARKERS:
            continue
        if record.get("status") == "failed" and not record.get("output_token_ids"):
            continue
        spans = record.get("weight_version_spans")
        if isinstance(spans, list):
            for span in spans:
                ver = span.get("weight_version") if isinstance(span, dict) else None
                if type(ver) is int:
                    oldest = ver if oldest is None else min(oldest, ver)
                    newest = ver if newest is None else max(newest, ver)
    if oldest is None and type(admitted_version) is int:
        oldest = admitted_version
    if newest is None and type(admitted_version) is int:
        newest = admitted_version
    return oldest, newest


def read_trace_summary(directory: str | Path | None) -> TraceSummary | None:
    """Read state, abort reason, and version bounds from ``directory/trace.json``; return ``None`` if absent/unreadable."""
    if directory is None:
        return None
    path = Path(directory) / "trace.json"
    if not path.is_file():
        return None
    try:
        trace = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(trace, dict):
        return None
    return trace_summary(trace)


def trace_summary(trace: Mapping[str, Any]) -> TraceSummary:
    """Use the same version bounds for disk receipts and a trace already in admission memory."""
    metadata = trace.get("metadata") if isinstance(trace.get("metadata"), dict) else {}
    admitted = metadata.get("weight_version")
    admitted_version = admitted if type(admitted) is int else None
    mode = metadata.get("weight_update_mode")
    weight_update_mode = mode if isinstance(mode, str) else None
    requests = trace["requests"] if isinstance(trace.get("requests"), list) else ()
    oldest, newest = request_span_bounds(requests, admitted_version)
    token_counts = tuple(sorted(request_span_token_counts(requests).items()))
    state = trace.get("state")
    abort_reason = trace.get("abort_reason")
    return TraceSummary(
        state=state if isinstance(state, str) else None,
        abort_reason=abort_reason if isinstance(abort_reason, str) else None,
        admitted_version=admitted_version,
        weight_update_mode=weight_update_mode,
        oldest_version=oldest,
        newest_version=newest,
        version_token_counts=token_counts,
    )
