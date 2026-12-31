# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Batch vLLM cancellations per engine on a proxy worker's dedicated HTTP client."""

from __future__ import annotations

import asyncio
from collections import defaultdict, deque
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field

import httpx


@dataclass
class _Abort:
    ids: tuple[str, ...]
    queued_at: float
    result: asyncio.Future[str | None]


@dataclass
class _Engine:
    queue: deque[_Abort] = field(default_factory=deque)
    pending: dict[tuple[str, ...], _Abort] = field(default_factory=dict)
    workers: int = 0


@dataclass
class _Stats:
    submitted: int = 0
    coalesced: int = 0
    completed: int = 0
    failed: int = 0
    timeouts: int = 0
    batches: int = 0
    queued: int = 0
    inflight: int = 0
    peak_queued: int = 0
    peak_inflight: int = 0
    max_queue_ms: float = 0.0


class AbortControl:
    """Bound work per destination, including during an all-engine publication failure.

    All operations run on the owning proxy's event loop. Each caller awaits its batch's
    result. A departing caller cannot cancel another request's cleanup.
    """

    _MAX_QUEUED: int = 4096
    _CONCURRENCY: int = 4
    _BATCH_SIZE: int = 64
    _BATCH_SECONDS: float = 0.002

    def __init__(self, client: httpx.AsyncClient, timeout: float) -> None:
        self._client = client
        self._timeout = timeout
        self._engines: dict[str, _Engine] = defaultdict(_Engine)
        self._tasks: set[asyncio.Task[None]] = set()
        self._closed = False
        self._stats = _Stats()

    @property
    def stats(self) -> dict[str, int | float]:
        """Worker totals. Queue counts are logical aborts, in-flight counts are HTTP batches."""
        return asdict(self._stats)

    async def abort(self, url: str, request_ids: Sequence[str]) -> None:
        # vLLM's dev route aborts *every* live request if request_ids is empty.
        ids = tuple(dict.fromkeys(request_ids))
        if isinstance(request_ids, str) or not ids or any(not isinstance(rid, str) or not rid for rid in ids):
            raise RuntimeError(f"{url}: abort requires nonempty request IDs")
        if self._closed:
            raise RuntimeError(f"{url}: abort control closed")
        engine = self._engines[url]
        item = engine.pending.get(ids)
        if item is None:
            stats = self._stats
            stats.submitted += 1
            if len(engine.queue) >= self._MAX_QUEUED:
                stats.failed += 1
                raise RuntimeError(f"{url}: abort queue full ({self._MAX_QUEUED})")
            loop = asyncio.get_running_loop()
            item = _Abort(ids, loop.time(), loop.create_future())
            engine.pending[ids] = item
            engine.queue.append(item)
            stats.queued += 1
            stats.peak_queued = max(stats.peak_queued, stats.queued)
            if engine.workers < self._CONCURRENCY:
                engine.workers += 1
                task = asyncio.create_task(self._drain(url, engine))
                self._tasks.add(task)
                task.add_done_callback(self._tasks.discard)
        else:
            self._stats.coalesced += 1

        error = await asyncio.shield(item.result)
        if error is not None:
            raise RuntimeError(f"{url}: {error}")

    def _finish(self, engine: _Engine, item: _Abort, error: str | None) -> None:
        del engine.pending[item.ids]
        if error is None:
            self._stats.completed += 1
        else:
            self._stats.failed += 1
        item.result.set_result(error)

    async def _drain(self, url: str, engine: _Engine) -> None:
        loop = asyncio.get_running_loop()
        stats = self._stats
        try:
            while engine.queue and not self._closed:
                oldest = engine.queue[0].queued_at
                delay = oldest + min(self._BATCH_SECONDS, self._timeout / 10) - loop.time()
                if len(engine.queue) < self._BATCH_SIZE and delay > 0:
                    await asyncio.sleep(delay)
                if not engine.queue:
                    return
                now = loop.time()
                oldest = engine.queue[0].queued_at
                stats.max_queue_ms = max(stats.max_queue_ms, (now - oldest) * 1000)
                if now >= oldest + self._timeout:
                    stats.queued -= 1
                    stats.timeouts += 1
                    self._finish(engine, engine.queue.popleft(), "abort timed out in queue")
                    continue
                batch = [engine.queue.popleft() for _ in range(min(len(engine.queue), self._BATCH_SIZE))]
                ids = list(dict.fromkeys(rid for item in batch for rid in item.ids))
                stats.queued -= len(batch)
                stats.batches += 1
                stats.inflight += 1
                stats.peak_inflight = max(stats.peak_inflight, stats.inflight)
                error: str | None = "abort cancelled"
                try:
                    # The oldest deadline covers coalescing, queueing, pool wait and the HTTP exchange.
                    async with asyncio.timeout_at(oldest + self._timeout):
                        reply = await self._client.post(
                            url + "/abort_requests", json={"request_ids": ids}, timeout=self._timeout
                        )
                        reply.raise_for_status()
                        error = None
                except asyncio.CancelledError:
                    if self._closed:
                        error = "abort control closed"
                    raise
                except (TimeoutError, httpx.TimeoutException) as exc:
                    stats.timeouts += len(batch)
                    error = f"abort timed out ({type(exc).__name__})"
                except Exception as exc:
                    error = f"abort failed ({type(exc).__name__}): {exc}"
                finally:
                    stats.inflight -= 1
                    for item in batch:
                        self._finish(engine, item, error)
        finally:
            engine.workers -= 1

    async def aclose(self) -> None:
        """Stop dispatch and settle queued and interrupted calls before the owner closes the client."""
        self._closed = True
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        for engine in self._engines.values():
            engine.queue.clear()
            for item in list(engine.pending.values()):
                self._finish(engine, item, "abort control closed")
        self._stats.queued = 0
