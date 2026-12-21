# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Batch-local telemetry in the single-turn vLLM HTTP engine process."""

from __future__ import annotations

import time
from collections.abc import Sequence

from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from cosmos_framework.posttrain.roles.rollout.engine_metrics import EngineMetrics
from cosmos_framework.posttrain.roles.rollout.serving.auth import is_engine_authorized

METRICS_ROUTE = "/posttrain/rollout-metrics"


def _active_time(intervals: Sequence[tuple[float, float]]) -> float:
    """Wall time covered by overlapping sibling requests on this engine."""
    elapsed, end = 0.0, 0.0
    for start, stop in sorted(intervals):
        elapsed += max(0.0, stop - max(start, end))
        end = max(end, stop)
    return elapsed


class ServingMetricsMiddleware:
    """Attach the existing vLLM stats callback only while a training draw is executing."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app
        self._stats = EngineMetrics()
        self._active = 0
        self._windows: list[tuple[float, float, float, float]] = []

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        if scope["path"] == METRICS_ROUTE and scope["method"] == "POST":
            if not is_engine_authorized(headers):
                response = JSONResponse({"detail": "invalid engine credential"}, status_code=401)
            elif self._active:
                response = JSONResponse({"detail": "training batch is still running"}, status_code=409)
            else:
                windows, self._windows = self._windows, []
                self._stats.prepare_s = _active_time([(a, b) for a, b, _, _ in windows])
                self._stats.generation_s = _active_time([(b, c) for _, b, c, _ in windows])
                self._stats.finalize_s = _active_time([(c, d) for _, _, c, d in windows])
                response = JSONResponse(self._stats.metrics())
                self._stats = EngineMetrics()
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
        headers_at = last_output_at = started

        async def timed_send(message: Message) -> None:
            nonlocal headers_at, last_output_at
            if message["type"] == "http.response.start":
                # A final-only response formats its headers after the engine has generated every token.
                streaming = (
                    Headers(raw=message.get("headers", [])).get("content-type", "").startswith("text/event-stream")
                )
                last_output_at = time.monotonic()
                headers_at = last_output_at if streaming else started
            elif message["type"] == "http.response.body" and message.get("body"):
                last_output_at = time.monotonic()
            await send(message)

        try:
            await self.app(scope, receive, timed_send)
        finally:
            self._windows.append((started, headers_at, last_output_at, time.monotonic()))
            self._active -= 1
            if self._active == 0:
                loggers.remove(self._stats)
