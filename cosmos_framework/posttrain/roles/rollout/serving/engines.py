# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""The proxy's engine pool: identity checks and render assignment.

Every engine both renders and generates. Generation reaches engines through the router, sticky per session.
Rendering is assigned here: a new session takes the next engine in turn and keeps it, so the render work of
all sessions spreads over the pool instead of queueing on one engine. Render and generation of one session
may land on different engines; the identity check makes every engine load the same template, tokenizer and
processor (``identity.STABLE_KEYS``).
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable

import httpx

from cosmos_framework.posttrain.roles.rollout.serving.identity import EXTENSION, SINGLE_TURN_ENGINE_KEY, STABLE_KEYS
from cosmos_framework.posttrain.roles.rollout.serving.types import JsonObject


def _media_parts(request: JsonObject) -> int:
    return sum(
        1
        for message in request["messages"]
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if part.get("type") in ("image_url", "video_url")
    )


class EnginePool:
    """The qualified engines, each session's renderer among them, and the engines suspended after a timeout.

    A suspended engine takes sessions again only after it passes the identity check again.
    """

    SUSPEND_RECHECK_SECONDS: float = 30.0

    def __init__(
        self,
        client: httpx.AsyncClient,
        urls: tuple[str, ...],
        revision: str,
        render_timeout: float,
        *,
        logprobs_mode: str | None = None,
        single_turn: bool = False,
    ) -> None:
        self.client = client
        self.urls = tuple(dict.fromkeys(url.rstrip("/") for url in urls))
        self.revision = revision
        self.render_timeout = render_timeout
        # The logprobs every engine must record (training serving pins them); None leaves the engines' own mode.
        self.logprobs_mode = logprobs_mode
        self.stable_keys = (*STABLE_KEYS, SINGLE_TURN_ENGINE_KEY) if single_turn else STABLE_KEYS
        # worker_id -> URL of every qualified engine, the stable identity they share, and render assignment.
        self.workers: dict[str, str] = {}
        self.url_to_worker_id: dict[str, str] = {}
        self.identity: JsonObject = {}
        self.renderers: dict[str, str] = {}
        self.suspended: set[str] = set()
        self._suspended_at: dict[str, float] = {}
        self._turn = 0
        # Moves are rare (a render timeout); one at a time, so concurrent renders of a session move it once.
        self._moving = asyncio.Lock()

    async def _checked_identity(self, url: str) -> JsonObject:
        response = await self.client.get(url + "/v1/agent/identity", timeout=self.render_timeout)
        response.raise_for_status()
        value = response.json()
        if value.get("extension") != EXTENSION:
            raise ValueError(f"engine {url} requires {EXTENSION} for its render and media identity")
        if value.get("revision") != self.revision:
            raise ValueError(f"engine {url} revision does not match serving configuration")
        if SINGLE_TURN_ENGINE_KEY in self.stable_keys and not value.get(SINGLE_TURN_ENGINE_KEY):
            raise ValueError(f"engine {url} did not report its single-turn execution identity")
        if self.logprobs_mode is not None and value.get("logprobs_mode") != self.logprobs_mode:
            raise ValueError(
                f"engine {url} records {value.get('logprobs_mode')!r} logprobs, not {self.logprobs_mode!r}"
            )
        return value

    async def start(self) -> JsonObject:
        """Check every engine; returns the identity they share, refusing a pool whose engines differ."""
        identities = []
        for url in self.urls:
            value = await self._checked_identity(url)
            self.workers[value["worker_id"]] = url
            self.url_to_worker_id[url] = value["worker_id"]
            identities.append(value)
        if "vision_tokens" not in self.stable_keys and any("vision_tokens" in identity for identity in identities):
            self.stable_keys = (*self.stable_keys, "vision_tokens")
        baseline = {key: identities[0].get(key) for key in self.stable_keys}
        if any({key: value.get(key) for key in self.stable_keys} != baseline for value in identities[1:]):
            raise ValueError("Engine pool contains different model, template, tokenizer or processor identities")
        self.identity = baseline
        return dict(baseline)

    async def _available(self, url: str) -> bool:
        if url in self.suspended:
            try:
                current = await self._checked_identity(url)
            except (ValueError, httpx.HTTPError):
                self._suspended_at[url] = time.monotonic()
                return False
            if {key: current.get(key) for key in self.stable_keys} != self.identity or self.workers.get(
                current["worker_id"]
            ) != url:
                self._suspended_at[url] = time.monotonic()
                return False
            self.suspended.discard(url)
            self._suspended_at.pop(url, None)
        return True

    def suspend(self, url: str, *, reason: str = "") -> None:
        """Remove a failing engine from candidate dispatch until identity checks confirm recovery."""
        first = url not in self.suspended
        self.suspended.add(url)
        self._suspended_at[url] = time.monotonic()
        if first:
            detail = f" ({reason})" if reason else ""
            print(
                f"Suspending serving engine {url}{detail}; recheck after {self.SUSPEND_RECHECK_SECONDS:.0f}s",
                flush=True,
            )

    async def healthy_indices(self) -> list[int]:
        """Indices into ``self.urls`` for currently qualified, non-suspended engines.

        Suspended engines are automatically rechecked after ``SUSPEND_RECHECK_SECONDS``, or immediately
        when no healthy engines remain.
        """
        qualified = set(self.workers.values())
        if self.suspended:
            now = time.monotonic()
            for url in tuple(self.suspended):
                if url in qualified and (now - self._suspended_at.get(url, 0.0)) >= self.SUSPEND_RECHECK_SECONDS:
                    # Renew before awaiting so a concurrent wave does not stampede identity probes.
                    self._suspended_at[url] = now
                    await self._available(url)
        ready = [i for i, url in enumerate(self.urls) if url in qualified and url not in self.suspended]
        if ready:
            return ready
        recovered: list[int] = []
        for i, url in enumerate(self.urls):
            if url in qualified and await self._available(url):
                recovered.append(i)
        return recovered

    def worker_id_for_url(self, url: str) -> str | None:
        return self.url_to_worker_id.get(url) or next((wid for wid, u in self.workers.items() if u == url), None)

    async def next_renderer(self, avoid: str | None = None, *, replica: int | None = None) -> str | None:
        """The assigned replica, or the next available engine in turn when the caller has no placement."""
        if replica is not None:
            # Native chunk dispatch can assign ranges of the same prompt to different replicas.
            url = self.urls[replica]
            return url if url in self.workers.values() and await self._available(url) else None
        engines = list(self.workers.values())
        for _ in range(len(engines)):
            url = engines[self._turn % len(engines)]
            self._turn += 1
            if url != avoid and await self._available(url):
                return url
        return None

    async def assign(self, session_id: str, *, replica: int | None = None) -> bool:
        """Give a new session its renderer; False when no engine is available."""
        url = await self.next_renderer(replica=replica)
        if url is not None:
            self.renderers[session_id] = url
        return url is not None

    async def move(self, session_id: str, failed: str) -> str | None:
        """The engine to send a render to again after it timed out on ``failed``; None when none is available.

        The first timeout on the session's renderer suspends it and gives the session the next engine. A concurrent
        render of the session that timed out on the same engine takes that engine instead of moving again.
        """
        async with self._moving:
            current = self.renderers[session_id]
            if current != failed:
                return current
            self.suspend(failed, reason="render timeout")
            url = await self.next_renderer(avoid=failed)
            if url is not None:
                self.renderers[session_id] = url
            return url

    def route(self, session_id: str, guard: Callable[[], None] | None = None) -> RenderRoute:
        return RenderRoute(self, session_id, guard)


class RenderRoute:
    """One request's way to its session's renderer (``media.RenderTransport``).

    Every attempt is recorded in ``renders`` with its engine, times and the media parts sent. An attempt that
    exceeds the render timeout moves the session to the next engine (``EnginePool.move``, once for concurrent
    renders that timed out on the same engine), where the same render is sent once more. Any other failure, or a
    second timeout, is the request's.
    """

    def __init__(self, pool: EnginePool, session_id: str, guard: Callable[[], None] | None = None) -> None:
        self.guard = guard
        self.pool = pool
        self.session_id = session_id
        self.renders: list[JsonObject] = []

    async def render(self, request: JsonObject) -> JsonObject:
        url = self.pool.renderers[self.session_id]
        try:
            return await self._attempt(url, request)
        except httpx.TimeoutException:
            if self.guard is not None:
                self.guard()
            retry = await self.pool.move(self.session_id, url)
            if retry is None:
                raise
            return await self._attempt(retry, request)

    async def _attempt(self, url: str, request: JsonObject) -> JsonObject:
        if self.guard is not None:
            self.guard()
        attempt: JsonObject = {"engine": url, "started_at": time.time(), "media_parts": _media_parts(request)}
        self.renders.append(attempt)
        try:
            response = await self.pool.client.post(
                url + "/v1/chat/completions/render", json=request, timeout=self.pool.render_timeout
            )
            response.raise_for_status()
            return response.json()
        except httpx.TimeoutException:
            attempt["error"] = "timeout"
            raise
        finally:
            attempt["finished_at"] = time.time()
