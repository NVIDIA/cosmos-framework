# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Step-local, independently paced microbatches over the existing teacher WorkerGroups."""

from __future__ import annotations

import threading
from collections.abc import Callable
from types import TracebackType
from typing import cast

import ray

from cosmos_framework.posttrain.algorithm.mopd.routing import TeacherRouter
from cosmos_framework.posttrain.roles.teacher.base import TeacherContractError
from cosmos_framework.posttrain.workers.teacher_dispatcher import TeacherDispatcher, handle_refs
from cosmos_framework.posttrain.workers.teacher_scoring import TeacherPlan, abort_scoring, partition_teachers
from cosmos_framework.posttrain.workers.teacher_signals import Report, commit_signals
from cosmos_framework.posttrain.workers.worker_group import (
    CollectiveHandle,
    Handle,
    WorkerGroup,
)


class TeacherStep:
    """Provisional scores for exactly one version. Only ``finish`` transfers the accepted batch.

    One submitter hands off fresh scoring copies. The scheduler only waits for routing
    receipts and TP acknowledgements, never payloads. Separate source and score ledgers
    keep even a failed split or partially drained round recoverable until all lanes settle.
    """

    def __init__(
        self,
        teachers: tuple[tuple[str, WorkerGroup], ...],
        router: TeacherRouter,
        version: int,
        *,
        capacity: int,
        allow_discard: bool,
        publish: Callable[[dict[str, Report] | None], None] | None,
        dispatcher: TeacherDispatcher | None = None,
    ) -> None:
        self._router = router
        self.version = version
        self._allow_discard = allow_discard
        self._publish = publish
        self._completed: dict[str, Report] | None = None
        self._owners = {sid: host for _, group in teachers for sid, host in group.connection_registry().items()}
        self._names = tuple(name for name, _ in teachers)
        self.capacity = self._remaining = capacity
        self._seen: set[str] = set()
        self.settled = threading.Event()
        self._sealed = False
        self._inputs: list[ray.ObjectRef] = []
        self.outputs: list[ray.ObjectRef] = []
        self._keys: set[tuple[str, int]] = set()
        self._leaders: list[ray.ObjectRef] = []
        self._reports: list[tuple[str, Report]] = []
        self._cancel = threading.Event()
        self._closed = False
        self._private = dispatcher is None
        self._dispatcher = dispatcher or TeacherDispatcher(teachers)

    @property
    def cancelled(self) -> bool:
        return self._cancel.is_set()

    def record_plan(self, plan: TeacherPlan) -> None:
        if self._seen.intersection(plan.order) or self._keys.intersection(plan.keys):
            raise TeacherContractError("duplicate trajectory or aliased BulkRef across scoring submissions")
        self._seen.update(plan.order)
        self._keys.update(plan.keys)

    def record_result(self, name: str, report: Report, leader: ray.ObjectRef) -> None:
        self._reports.append((name, report))
        self._leaders.append(leader)

    def __enter__(self) -> TeacherStep:
        return self

    def __exit__(self, kind: type[BaseException] | None, error: BaseException | None, tb: TracebackType | None) -> None:
        try:
            if not self._closed:
                self.abort()
            elif error is not None and self._leaders:
                # The caller may fail while validating the report or handing the batch to replay.
                self._discard()
        except BaseException as cleanup:
            if error is not None:
                raise error from cleanup
            raise
        finally:
            self._clear()

    def own(self, handle: Handle) -> None:
        """Also drain this caller-owned source if reward or admission raises before finish."""
        self._inputs.extend(handle_refs(handle))

    def check(self) -> None:
        if self._closed:
            raise RuntimeError("teacher scoring step is closed")
        self._dispatcher.check()

    def submit(self, source: Handle) -> None:
        """Accept an independently packed response/episode handle without waiting for any teacher."""
        if self._closed or self._sealed:
            raise RuntimeError("teacher scoring step is closed")
        if not isinstance(source, CollectiveHandle):
            raise TypeError("ready teacher inputs must be Ray mesh results")
        ranks = source.shape[1]
        refs = handle_refs(source)
        self._inputs.extend(refs)
        source.release()
        self.check()
        if not self._remaining:
            raise TeacherContractError("more teacher submissions than the synchronous collection budget")
        self._remaining -= 1
        parts = cast(
            list[ray.ObjectRef],
            partition_teachers.options(num_returns=len(self._names) + 1).remote(
                self._router, self._names, self.version, ranks, *refs
            ),
        )
        self._inputs.extend(parts)
        self._dispatcher.submit(self, parts)

    def _seal(self) -> None:
        if not self._sealed:
            self._dispatcher.submit(self, None)
            self._sealed = True

    def finish(self, selected: Handle, *, on_tick: Callable[[], None] | None = None) -> CollectiveHandle:
        """Flush tails and join against the original, independently packed training rows."""
        if self._closed or self._sealed:
            raise RuntimeError("teacher scoring step is closed")
        refs = handle_refs(selected)
        self._inputs.extend(refs)
        try:
            self._seal()
            while not self.settled.wait(0.05):
                self._dispatcher.check()
                if on_tick is not None:
                    on_tick()
            # Ray's type describes a single ObjectRef even with num_returns=2.
            totals, rows = cast(
                list[ray.ObjectRef],
                commit_signals.remote(
                    self._router,
                    self.version,
                    self._owners,
                    self._names,
                    self._reports,
                    self._keys,
                    self._allow_discard,
                    len(refs),
                    *refs,
                    *self._leaders,
                ),
            )
            self.outputs.extend([totals, rows])
            if on_tick is not None:
                while not ray.wait([totals], timeout=0.05)[0]:
                    on_tick()
            reports = ray.get(totals)
            if self._publish is not None:
                self._publish(reports)
            else:
                self._completed = reports
            self._closed = True
            if self._private:
                self._dispatcher.close()
            return CollectiveHandle({(0, 0): rows}, (1, 1), getter=ray.get)
        except BaseException as error:
            try:
                self.abort()
            except BaseException as cleanup:
                raise error from cleanup
            raise

    def take_reports(self) -> dict[str, Report]:
        if self._completed is None:
            raise RuntimeError("no completed teacher report for this step")
        reports, self._completed = self._completed, None
        return reports

    def _discard(self) -> None:
        try:
            ray.get(abort_scoring.remote(self._owners, [*self._inputs, *self.outputs]))
        finally:
            if self._publish is not None:
                self._publish(None)
            self._clear()

    def _clear(self) -> None:
        self._inputs.clear()
        self.outputs.clear()
        self._leaders.clear()
        self._reports.clear()
        self._seen.clear()
        self._completed = None

    def abort(self) -> None:
        """Stop dispatch, then drain all input and output claims. Safe to repeat."""
        if self._closed:
            return
        self._closed = True
        self._cancel.set()
        try:
            self._seal()
            while not self.settled.wait(0.05):
                self._dispatcher.check()
        finally:
            try:
                if self._private:
                    self._dispatcher.close()
            finally:
                self._discard()
