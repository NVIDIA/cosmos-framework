# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Batch-local telemetry in the single-turn vLLM HTTP engine process."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass

from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from cosmos_framework.posttrain.roles.rollout.engine_metrics import EngineMetrics
from cosmos_framework.posttrain.roles.rollout.serving.auth import is_engine_authorized

METRICS_ROUTE = "/posttrain/rollout-metrics"


def _union(intervals: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """The wall time covered by overlapping sibling requests on this engine, as disjoint sorted intervals."""
    merged: list[tuple[float, float]] = []
    for start, stop in sorted(intervals):
        if stop <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], stop))
        else:
            merged.append((start, stop))
    return merged


def _new_time(intervals: Sequence[tuple[float, float]], reported: Sequence[tuple[float, float]]) -> float:
    """Wall time ``intervals`` cover outside the disjoint ``reported`` intervals."""
    elapsed = 0.0
    for start, stop in _union(intervals):
        covered = sum(max(0.0, min(stop, end) - max(start, begin)) for begin, end in reported)
        elapsed += stop - start - covered
    return elapsed


@dataclass(eq=False)
class _OpenRequest:
    """Phase marks of one training request whose HTTP call is still open."""

    started: float
    # None until the response headers arrive: only then is the time before them known to be preparation (a stream)
    # or generation (a final-only response, whose headers follow the last token).
    headers_at: float | None
    last_output_at: float


class ServingMetricsMiddleware:
    """Attach the existing vLLM stats callback only while a training draw is executing.

    A scrape answers 409 while training requests are open on a running engine. On a paused engine (a ``retract``
    publication keeps its requests open across the pause) nothing steps, so the scrape rotates there: each open
    request reports the phases already decided (preparation up to its headers, generation up to its last output) and
    keeps the rest open for a later scrape, because whether that time is preparation, generation or finalization
    depends on what the request sends next. Split or not, a request's phase totals are the same.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app
        self._stats = EngineMetrics()
        self._active = 0
        self._windows: list[tuple[float, float, float, float]] = []
        self._open: set[_OpenRequest] = set()
        # Per phase, the wall time earlier scrapes reported. A request's deferred time can overlap a sibling's
        # time that was already reported; it counts only once.
        self._reported: tuple[list[tuple[float, float]], ...] = ([], [], [])

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        if scope["path"] == METRICS_ROUTE and scope["method"] == "POST":
            if not is_engine_authorized(headers):
                response = JSONResponse({"detail": "invalid engine credential"}, status_code=401)
            elif self._active and not await scope["app"].state.engine_client.is_paused():
                response = JSONResponse({"detail": "training batch is still running"}, status_code=409)
            else:
                now = time.monotonic()
                windows, self._windows = self._windows, []
                for request in self._open:
                    if request.headers_at is None:
                        continue
                    windows.append(
                        (request.started, request.headers_at, request.last_output_at, request.last_output_at)
                    )
                    request.started = request.headers_at = request.last_output_at
                # Later windows start no earlier than the oldest open request's mark (or now): older reports
                # cannot overlap them.
                floor = min((request.started for request in self._open), default=now)
                phase_times = []
                for phase, reported in enumerate(self._reported):
                    intervals = [(window[phase], window[phase + 1]) for window in windows]
                    phase_times.append(_new_time(intervals, reported))
                    reported[:] = [(a, b) for a, b in _union([*reported, *intervals]) if b > floor]
                self._stats.prepare_s, self._stats.generation_s, self._stats.finalize_s = phase_times
                response = JSONResponse(self._stats.metrics())
                fresh = EngineMetrics()
                if self._active:
                    # The open requests keep the callback attached; what they generate next counts for the next batch.
                    loggers = scope["app"].state.engine_client.logger_manager.stat_loggers
                    loggers[loggers.index(self._stats)] = fresh
                self._stats = fresh
            await response(scope, receive, send)
            return
        if scope["path"] != "/inference/v1/generate" or headers.get("x-posttrain-training") != "1":
            await self.app(scope, receive, send)
            return

        engine = scope["app"].state.engine_client
        loggers = getattr(getattr(engine, "logger_manager", None), "stat_loggers", None)
        if not isinstance(loggers, list):
            raise RuntimeError("rollout.engine_metrics requires the vLLM scheduler stat logger on the serving worker")
        if self._active == 0:
            loggers.append(self._stats)
        self._active += 1
        started = time.monotonic()
        request = _OpenRequest(started, None, started)
        self._open.add(request)

        async def timed_send(message: Message) -> None:
            if message["type"] == "http.response.start":
                # A final-only response formats its headers after the engine has generated every token.
                streaming = (
                    Headers(raw=message.get("headers", [])).get("content-type", "").startswith("text/event-stream")
                )
                request.last_output_at = time.monotonic()
                request.headers_at = request.last_output_at if streaming else request.started
            elif message["type"] == "http.response.body" and message.get("body"):
                request.last_output_at = time.monotonic()
            await send(message)

        try:
            await self.app(scope, receive, timed_send)
        finally:
            self._open.discard(request)
            headers_at = request.started if request.headers_at is None else request.headers_at
            self._windows.append((request.started, headers_at, request.last_output_at, time.monotonic()))
            self._active -= 1
            if self._active == 0:
                loggers.remove(self._stats)
