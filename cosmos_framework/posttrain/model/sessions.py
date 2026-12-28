# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Replica-local episode histories with ordered, replay-safe operations.

A lost replica or expired session is an explicit error. No operation creates a
replacement history implicitly; callers must start a new episode.
"""

import asyncio
import hashlib
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

import msgpack

from cosmos_framework.posttrain.model.serving import SessionError


@dataclass
class Session:
    history: Any
    generation: str = field(default_factory=lambda: uuid4().hex)
    sequence: int = 0
    touched: float = field(default_factory=time.monotonic)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    last_digest: bytes | None = None
    last_reply: dict | None = None
    failed: bool = False
    closed: bool = False


class Sessions:
    def __init__(
        self, metadata: dict, *, history_factory: Callable[[dict], Any], capacity: int = 64, ttl: float = 1800
    ) -> None:
        if capacity < 1 or ttl <= 0:
            raise ValueError("Session capacity and TTL must be positive")
        self.metadata, self.capacity, self.ttl = metadata, capacity, ttl
        self.history_factory = history_factory
        self.incarnation = uuid4().hex
        self.sessions: dict[str, Session] = {}

    def open(self, session_id: str) -> dict:
        if not isinstance(session_id, str) or not 16 <= len(session_id) <= 128:
            raise SessionError("Use a unique episode session ID of 16 to 128 characters")
        now = time.monotonic()
        for key, value in list(self.sessions.items()):
            if not value.lock.locked() and (value.closed or now - value.touched > self.ttl):
                del self.sessions[key]
        session = self.sessions.get(session_id)
        if session is None:
            if len(self.sessions) >= self.capacity:
                raise SessionError("Session capacity reached; active histories are never evicted")
            session = self.sessions[session_id] = Session(self.history_factory(self.metadata))
        session.touched = now
        return dict(incarnation=self.incarnation, generation=session.generation, sequence=session.sequence)

    async def call(self, request: dict, predict: Callable[[Any], Awaitable[Any]]) -> dict:
        if request.get("incarnation") != self.incarnation:
            raise SessionError("Serving incarnation changed; restart the episode")
        session = self.sessions.get(request["session_id"])
        if session is None or request.get("generation") != session.generation:
            raise SessionError("Session history is missing; restart the episode")
        digest = hashlib.sha256(msgpack.packb(request, use_bin_type=True)).digest()
        async with session.lock:
            now = time.monotonic()
            if now - session.touched > self.ttl:
                raise SessionError("Session expired; restart the episode")
            sequence = request.get("sequence")
            if type(sequence) is not int or sequence < 0:
                raise SessionError("Sequence must be a nonnegative integer")
            if sequence == session.sequence - 1 and digest == session.last_digest:
                session.touched = now
                return session.last_reply
            if session.failed:
                raise SessionError("Previous operation failed; restart the episode")
            if sequence != session.sequence:
                raise SessionError("Out-of-order or conflicting session operation")
            operation = request.get("operation")
            if operation not in {"observe", "predict", "close"}:
                raise SessionError("Unsupported session operation")
            try:
                result = None
                if operation == "observe":
                    if ("observation" in request) == ("observations" in request):
                        raise ValueError("Provide exactly one of observation or observations")
                    if "observations" in request:
                        await asyncio.to_thread(session.history.observe_batch, request["observations"])
                    else:
                        await asyncio.to_thread(session.history.observe, request["observation"])
                elif operation == "predict":
                    context = request.get("context")
                    model_request = session.history.request() if context is None else session.history.request(context)
                    result = await predict(model_request)
                    session.history.committed()
                else:
                    session.failed = True
                    session.closed = True
                    session.history = self.history_factory(self.metadata)
                reply = dict(sequence=sequence, result=result)
            except BaseException:
                # Inference may have completed before cancellation. Fail closed;
                # do not advance or replay an ambiguous operation.
                session.failed = True
                raise
            session.sequence += 1
            session.last_digest, session.last_reply = digest, reply
            session.touched = time.monotonic()
            return reply

    async def release(self, request: dict) -> None:
        if request.get("incarnation") != self.incarnation:
            raise SessionError("Serving incarnation changed")
        session = self.sessions.get(request["session_id"])
        if session is None:
            return
        if request.get("generation") != session.generation:
            raise SessionError("Session generation changed")
        async with session.lock:
            session.closed = session.failed = True
            session.history = self.history_factory(self.metadata)
