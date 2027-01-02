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
import logging
import random
import time
from collections.abc import Callable

import httpx

from cosmos_framework.posttrain.roles.rollout.serving.identity import EXTENSION, SINGLE_TURN_ENGINE_KEY, STABLE_KEYS
from cosmos_framework.posttrain.roles.rollout.serving.tq_export import DECODED_HEADER, HEADER, SFT_HEADER
from cosmos_framework.posttrain.roles.rollout.serving.types import JsonObject

_LOG = logging.getLogger(__name__)
_RENDER_RETRY_DELAYS = (0.5, 1.5, 3.0)
_TRANSIENT_STATUSES = {429, 500, 502, 503, 504}
_ENGINE_TIMEOUTS = (httpx.ConnectTimeout, httpx.ReadTimeout, httpx.WriteTimeout)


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
        process_index: int = 0,
        health_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.process_index = process_index
        self.client = client
        self.health_client = health_client if health_client is not None else client
        self._probes: dict[str, asyncio.Task[None]] = {}
        self._closing = False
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
        response = await self.health_client.get(url + "/v1/agent/identity", timeout=self.render_timeout)
        response.raise_for_status()
        value = response.json()
        if not isinstance(value, dict):
            raise ValueError(f"engine {url} did not report an identity object")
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

    def _stable_identity(self, value: JsonObject) -> JsonObject:
        stable = {key: value.get(key) for key in self.stable_keys}
        for key in ("vision_tokens", "lm_head_output_dtype", "r3_optimizations", "engine_max_num_seqs"):
            if key in value:
                stable[key] = value[key]
        return stable

    async def start(self) -> JsonObject:
        """Check every engine; returns the identity they share, refusing a pool whose engines differ."""
        identities = []
        for url in self.urls:
            value = await self._checked_identity(url)
            worker_id = value.get("worker_id")
            if not isinstance(worker_id, str):
                raise ValueError(f"engine {url} did not report a worker id")
            self.workers[worker_id] = url
            self.url_to_worker_id[url] = worker_id
            identities.append(value)
        baseline = self._stable_identity(identities[0])
        if any(self._stable_identity(value) != baseline for value in identities[1:]):
            raise ValueError(
                "Engine pool contains different model, template, tokenizer or processor identities or R3 settings"
            )
        self.identity = baseline
        return dict(baseline)

    async def close(self) -> None:
        """Drain shared probes before the proxy closes its HTTP clients."""
        self._closing = True
        probes = tuple(self._probes.values())
        for probe in probes:
            probe.cancel()
        await asyncio.gather(*probes, return_exceptions=True)

    async def _recheck(self, url: str, suspended_at: float | None) -> None:
        try:
            current = await self._checked_identity(url)
            worker_id = current.get("worker_id")
            valid = (
                isinstance(worker_id, str)
                and self.workers.get(worker_id) == url
                and self._stable_identity(current) == self.identity
            )
        except httpx.PoolTimeout:
            # A local pool timeout provides no new information about a suspended engine.
            return
        except (ValueError, httpx.HTTPError):
            valid = False
        if self._suspended_at.get(url) != suspended_at:
            return  # A newer failure supersedes this probe.
        if valid:
            self.suspended.discard(url)
            self._suspended_at.pop(url, None)
        else:
            self._suspended_at[url] = time.monotonic()

    async def _available(self, url: str) -> bool:
        if self._closing:
            return False
        if url in self.suspended:
            probe = self._probes.get(url)
            if probe is None:
                probe = asyncio.create_task(self._recheck(url, self._suspended_at.get(url)))
                self._probes[url] = probe
                probe.add_done_callback(lambda _: self._probes.pop(url, None))
            # A disconnect must not cancel a probe shared by other sessions.
            await asyncio.shield(probe)
        return url not in self.suspended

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
                if (
                    url in qualified
                    and url not in self._probes
                    and now - self._suspended_at.get(url, 0.0) >= self.SUSPEND_RECHECK_SECONDS
                ):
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

    async def qualified_url(self, replica: int) -> str | None:
        """Recheck a suspended owner without assigning a different replica."""
        url = self.urls[replica]
        return url if url in self.workers.values() and await self._available(url) else None

    async def next_renderer(self, avoid: str | None = None, *, replica: int | None = None) -> str | None:
        """The assigned replica, or the next available engine in turn when the caller has no placement."""
        if replica is not None:
            # Native chunk dispatch can assign ranges of the same prompt to different replicas.
            return await self.qualified_url(replica)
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

    Retries are local to one render POST, before generation. A continuation can issue two
    such calls concurrently. Only a timeout moves the session, at most once per call.
    """

    def __init__(self, pool: EnginePool, session_id: str, guard: Callable[[], None] | None = None) -> None:
        self.guard = guard
        self.pool = pool
        self.session_id = session_id
        self.renders: list[JsonObject] = []
        self.collection: str | None = None
        self.capture_sft = False
        self.capture_decoded = False
        self.retry_transient = True

    async def render(self, request: JsonObject) -> JsonObject:
        # The two parallel renders of a continuation have independent retry budgets.
        moved = False
        retries = 0
        started = time.monotonic()
        budget = 2 * self.pool.render_timeout
        url = self.pool.renderers[self.session_id]
        try:
            async with asyncio.timeout(budget if self.retry_transient else None):
                while True:
                    try:
                        result = await self._attempt(url, request, retries)
                    except _ENGINE_TIMEOUTS:
                        if moved or retries == len(_RENDER_RETRY_DELAYS):
                            raise
                        if self.guard is not None:
                            self.guard()
                        if await self.pool.move(self.session_id, url) is None:
                            raise
                        moved = True
                    except (
                        httpx.PoolTimeout,
                        httpx.NetworkError,
                        httpx.RemoteProtocolError,
                        httpx.HTTPStatusError,
                    ) as error:
                        if not self.retry_transient or retries == len(_RENDER_RETRY_DELAYS):
                            raise
                        if (
                            isinstance(error, httpx.HTTPStatusError)
                            and error.response.status_code not in _TRANSIENT_STATUSES
                        ):
                            raise
                        delay = _RENDER_RETRY_DELAYS[retries] * random.uniform(0.8, 1.0)
                        if time.monotonic() - started + delay >= budget:
                            raise
                        await asyncio.sleep(delay)
                    else:
                        if retries:
                            _LOG.warning(
                                "Render recovered session=%s renderer=%s retries=%d",
                                self.session_id,
                                self.pool.worker_id_for_url(url),
                                retries,
                            )
                        return result
                    # Another render of this session may have moved it during backoff.
                    url = self.pool.renderers[self.session_id]
                    retries += 1
        except TimeoutError as error:
            _LOG.warning(
                "Render deadline exceeded proxy=%d session=%s renderer=%s attempt=%d elapsed_ms=%.1f",
                self.pool.process_index,
                self.session_id,
                self.pool.worker_id_for_url(url),
                retries + 1,
                (time.monotonic() - started) * 1000,
            )
            raise httpx.ReadTimeout("Render retry deadline exceeded") from error

    async def _attempt(self, url: str, request: JsonObject, retries: int) -> JsonObject:
        if self.guard is not None:
            self.guard()
        attempt: JsonObject = {"engine": url, "started_at": time.time(), "media_parts": _media_parts(request)}
        self.renders.append(attempt)
        headers = {HEADER: self.collection} if self.collection else {}
        if self.collection and self.capture_sft:
            headers[SFT_HEADER] = "1"
        if self.collection and self.capture_decoded:
            headers[DECODED_HEADER] = "1"
        started = time.monotonic()
        try:
            response = await self.pool.client.post(
                url + "/v1/chat/completions/render",
                json=request,
                timeout=self.pool.render_timeout,
                headers=headers,
            )
            response.raise_for_status()
            return response.json()
        except (httpx.HTTPError, ValueError) as error:
            attempt["error"] = "timeout" if isinstance(error, _ENGINE_TIMEOUTS) else type(error).__name__
            if isinstance(error, httpx.HTTPStatusError):
                attempt["status"] = error.response.status_code
            # Preparation failures never reach the session trace. HTTPX messages can be empty
            # or include private data, so record exception types and errno at the point of failure.
            cause: BaseException = error
            chain = [type(cause).__name__]
            while cause.__cause__ is not None and len(chain) < 5:
                cause = cause.__cause__
                chain.append(type(cause).__name__)
            _LOG.warning(
                "Render failed proxy=%d session=%s renderer=%s attempt=%d elapsed_ms=%.1f error=%s errno=%s status=%s",
                self.pool.process_index,
                self.session_id,
                self.pool.worker_id_for_url(url),
                retries + 1,
                (time.monotonic() - started) * 1000,
                "/".join(chain),
                getattr(cause, "errno", None),
                attempt.get("status"),
            )
            raise
        finally:
            attempt["finished_at"] = time.time()
