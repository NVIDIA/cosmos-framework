# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Opt-in, ordered request admission for synchronous reward provider adapters.

Preparation runs on the caller (for example, the actor owning a GPU decoder).
Only provider-supplied evaluation runs in threads. This module owns no tensors,
wire protocols, reward groups, validation, or publication. A provider must opt
in with thread-safe evaluation and deadline-aware transport. Shutdown waits for
admitted calls; it cannot interrupt arbitrary Python code or cancel remote jobs.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from typing import Generic, TypeVar

InputT = TypeVar("InputT")
PreparedT = TypeVar("PreparedT")
ResultT = TypeVar("ResultT")


@dataclass(frozen=True)
class RequestDeadline:
    """One admitted request's absolute monotonic interval, including preparation."""

    started_monotonic: float
    expires_monotonic: float


class RequestDeadlineExceeded(TimeoutError):
    """An admitted request exceeded its deadline; its result must not be accepted."""


@dataclass
class _AdmittedRequest(Generic[PreparedT]):
    """Release a prepared payload before its executor future becomes complete."""

    payload: list[PreparedT]
    deadline: RequestDeadline

    def evaluate(
        self,
        evaluate: Callable[[PreparedT, RequestDeadline], ResultT],
        check_deadline: Callable[[RequestDeadline], None],
    ) -> ResultT:
        prepared = self.payload.pop()
        try:
            check_deadline(self.deadline)
            result = evaluate(prepared, self.deadline)
            check_deadline(self.deadline)
            return result
        finally:
            # ThreadPoolExecutor can retain its call arguments after Future.done().
            # It may retain this empty envelope, but not a successful media payload.
            del prepared


class RequestScheduler:
    """Bound active work and prepared payloads; restore input order on success.

    Waiting for admission does not consume a request's budget. Its clock starts
    before preparation, and late results are rejected even if the provider forgot
    to check its deadline. Preparation itself is not forcibly interruptible.
    Evaluation must honor the absolute deadline for bounded failure cleanup.
    Returned values must not retain prepared payloads if a provider needs the
    payload bound to cover completed results as well as in-flight requests.
    """

    def __init__(
        self,
        max_concurrency: int,
        total_deadline_s: float,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if isinstance(max_concurrency, bool) or not isinstance(max_concurrency, int) or max_concurrency < 1:
            raise ValueError("request scheduler max_concurrency must be a positive integer")
        if (
            isinstance(total_deadline_s, bool)
            or not isinstance(total_deadline_s, (int, float))
            or not math.isfinite(total_deadline_s)
            or total_deadline_s <= 0
        ):
            raise ValueError("request scheduler total_deadline_s must be finite and positive")
        self.max_concurrency: int = max_concurrency
        self.total_deadline_s: float = float(total_deadline_s)
        self.clock: Callable[[], float] = clock

    def _deadline(self) -> RequestDeadline:
        started = self.clock()
        return RequestDeadline(started, started + self.total_deadline_s)

    def _check_deadline(self, deadline: RequestDeadline) -> None:
        if self.clock() >= deadline.expires_monotonic:
            raise RequestDeadlineExceeded("reward request exceeded its absolute deadline")

    def run(
        self,
        items: Sequence[InputT],
        *,
        prepare: Callable[[InputT, RequestDeadline], PreparedT],
        evaluate: Callable[[PreparedT, RequestDeadline], ResultT],
    ) -> tuple[ResultT, ...]:
        if self.max_concurrency == 1:
            serial_results: list[ResultT] = []
            for item in items:
                deadline = self._deadline()
                self._check_deadline(deadline)
                prepared = prepare(item, deadline)
                try:
                    self._check_deadline(deadline)
                    result = evaluate(prepared, deadline)
                    self._check_deadline(deadline)
                    serial_results.append(result)
                finally:
                    del prepared
            return tuple(serial_results)

        pending: dict[Future[ResultT], int] = {}
        results: dict[int, ResultT] = {}

        def collect_completed() -> None:
            for future in tuple(pending):
                if future.done():
                    index = pending.pop(future)
                    results[index] = future.result()

        # Bound both active transport work and live prepared payloads. GPU decode
        # stays on the actor thread; only the adapter's evaluate callback is threaded.
        with ThreadPoolExecutor(max_workers=self.max_concurrency, thread_name_prefix="reward-request") as executor:
            next_index = 0
            try:
                while next_index < len(items) or pending:
                    collect_completed()
                    while next_index < len(items) and len(pending) < self.max_concurrency:
                        # Queue waiting does not consume this candidate's deadline;
                        # its own serial preparation and transport do consume it.
                        deadline = self._deadline()
                        self._check_deadline(deadline)
                        prepared = prepare(items[next_index], deadline)
                        try:
                            # Preparation can overlap a transport failure. Observe
                            # completions again before submitting the prepared item.
                            collect_completed()
                            self._check_deadline(deadline)
                            admitted = _AdmittedRequest([prepared], deadline)
                            future = executor.submit(admitted.evaluate, evaluate, self._check_deadline)
                            pending[future] = next_index
                        finally:
                            del prepared
                        next_index += 1
                        collect_completed()
                    if pending:
                        # Each evaluator checks its own acceptance deadline. The
                        # provider transport must honor it so this wait and cleanup
                        # are bounded; caller polling cannot terminate a Python call.
                        wait(pending, return_when=FIRST_COMPLETED)
            except BaseException:
                # Stop admission and cancel work that has not started. The context
                # settles every admitted local transport, including on an error;
                # this is not cancellation of work already received by the service.
                for future in pending:
                    future.cancel()
                raise
        # Input order preserves member correlation under out-of-order completion.
        return tuple(results[index] for index in range(len(items)))
