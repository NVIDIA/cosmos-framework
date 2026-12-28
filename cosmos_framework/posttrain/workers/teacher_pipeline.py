# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Step-local, independently paced microbatches over the existing teacher WorkerGroups."""

from __future__ import annotations

import queue
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from traceback import clear_frames
from types import TracebackType
from typing import cast

import ray

from cosmos_framework.posttrain.algorithm.mopd.routing import TeacherRouter
from cosmos_framework.posttrain.roles.teacher.base import TeacherContractError
from cosmos_framework.posttrain.schema import Trajectory
from cosmos_framework.posttrain.workers.teacher_scoring import TeacherPlan, abort_scoring, partition_teachers
from cosmos_framework.posttrain.workers.teacher_signals import Report, check_microbatch, commit_signals
from cosmos_framework.posttrain.workers.worker_group import CollectiveHandle, Handle, WorkerGroup

# One request in flight per ranked group: score and its one-shot report must stay paired.
# The oldest ready part starts the clock, not the next call into the collection loop.
_MICROBATCH_ROWS = 16
_MAX_WAIT_S = 0.025


@ray.remote(num_cpus=0)
def _slice(rows: list[Trajectory], start: int, end: int) -> list[Trajectory]:
    """Split oversized metadata parts before dispatch. Each bulk leaf has exactly one destination."""
    return rows[start:end]


@dataclass
class _Part:
    ref: ray.ObjectRef
    ids: list[str]
    ready: float
    offset: int = 0


class _TeacherQueue:
    """A logical teacher (all TP ranks), bounded by this step's collection budget."""

    def __init__(self, name: str, group: WorkerGroup, capacity: int) -> None:
        self.name = name
        self.group = group
        self.queue: deque[_Part] = deque(maxlen=capacity)
        self.rows = 0
        self.pending: ray.ObjectRef | None = None

    def enqueue(self, part: _Part) -> None:
        if len(self.queue) == self.queue.maxlen:
            raise TeacherContractError(f"teacher {self.name!r} exceeded the step collection budget")
        self.queue.append(part)
        self.rows += len(part.ids)

    def dispatch(self, *, flush: bool, owned: list[ray.ObjectRef]) -> ray.ObjectRef | None:
        if self.pending is not None or not self.queue:
            return None
        if not flush and self.rows < _MICROBATCH_ROWS and time.monotonic() - self.queue[0].ready < _MAX_WAIT_S:
            return None
        ids: list[str] = []
        refs: dict[tuple[int, int], ray.ObjectRef] = {}
        while self.queue and len(ids) < _MICROBATCH_ROWS:
            part = self.queue[0]
            stop = min(len(part.ids), part.offset + _MICROBATCH_ROWS - len(ids))
            ref = part.ref
            if part.offset or stop != len(part.ids):
                ref = _slice.remote(ref, part.offset, stop)
            refs[len(refs), 0] = ref
            ids.extend(part.ids[part.offset : stop])
            part.offset = stop
            if stop == len(part.ids):
                self.queue.popleft()
        self.rows -= len(ids)
        handle = CollectiveHandle(refs, (len(refs), 1), getter=ray.get)
        try:
            scores = self.group.score_signals(handle)
        finally:
            handle.release()
        lanes = _refs(scores)
        owned.extend(lanes)
        scores.release()
        stats = self.group.batch_stats()
        reports = _refs(stats)
        owned.extend(reports)
        stats.release()
        if len(lanes) != self.group.ranks or len(reports) != self.group.ranks:
            raise TeacherContractError(f"incomplete TP results for teacher {self.name!r}")
        self.pending = check_microbatch.remote(self.name, ids, reports, *lanes)
        owned.append(self.pending)
        return lanes[0]


def _refs(handle: Handle) -> list[ray.ObjectRef]:
    if not isinstance(handle, CollectiveHandle):
        raise TypeError("overlapped teacher scoring requires a Ray mesh result")
    return [handle.ref_at(r, k) for r in range(handle.shape[0]) for k in range(handle.shape[1])]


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
        publish: Callable[[dict[str, Report] | None], None],
    ) -> None:
        self._router = router
        self._version = version
        self._allow_discard = allow_discard
        self._publish = publish
        self._owners = {sid: host for _, group in teachers for sid, host in group.connection_registry().items()}
        self._lanes = {name: _TeacherQueue(name, group, capacity) for name, group in teachers}
        # One submission per response/episode at most, plus a reserved flush sentinel.
        self._remaining = capacity
        self._inbox: queue.Queue[list[ray.ObjectRef] | None] = queue.Queue(maxsize=capacity + 1)
        self._inputs: list[ray.ObjectRef] = []
        self._outputs: list[ray.ObjectRef] = []
        self._keys: set[tuple[str, int]] = set()
        self._leaders: list[ray.ObjectRef] = []
        self._reports: list[tuple[str, Report]] = []
        self._cancel = threading.Event()
        self._closed = False
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mopd-score")
        self._task = self._executor.submit(self._pump)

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
        self._inputs.extend(_refs(handle))

    def check(self) -> None:
        if self._closed:
            raise RuntimeError("teacher scoring step is closed")
        if self._task.done():
            self._task.result()

    def submit(self, source: Handle) -> None:
        """Accept an independently packed response/episode handle without waiting for any teacher."""
        if self._closed:
            raise RuntimeError("teacher scoring step is closed")
        if not isinstance(source, CollectiveHandle):
            raise TypeError("ready teacher inputs must be Ray mesh results")
        ranks = source.shape[1]
        refs = _refs(source)
        self._inputs.extend(refs)
        source.release()
        self.check()
        if not self._remaining:
            raise TeacherContractError("more teacher submissions than the synchronous collection budget")
        self._remaining -= 1
        parts = cast(
            list[ray.ObjectRef],
            partition_teachers.options(num_returns=len(self._lanes) + 1).remote(
                self._router, tuple(self._lanes), self._version, ranks, *refs
            ),
        )
        self._inputs.extend(parts)
        self._inbox.put_nowait(parts)

    def _pump(self) -> None:
        routing: dict[ray.ObjectRef, list[ray.ObjectRef]] = {}
        active: dict[ray.ObjectRef, tuple[_TeacherQueue, ray.ObjectRef]] = {}
        seen: set[str] = set()
        closing = False
        while not self._cancel.is_set():
            while not closing:
                try:
                    # Block when the trial pool is quiet. Otherwise wake for the next
                    # completion receipt or the nearest microbatch deadline.
                    timeout = 0.0
                    if not active and not routing:
                        timeout = min(
                            (
                                max(0.0, lane.queue[0].ready + _MAX_WAIT_S - time.monotonic())
                                for lane in self._lanes.values()
                                if lane.queue
                            ),
                            default=0.1,
                        )
                    parts = self._inbox.get(timeout=timeout)
                except queue.Empty:
                    break
                if parts is None:
                    closing = True
                else:
                    routing[parts[0]] = parts[1:]
            waiting = [*routing, *active]
            if waiting:
                ready, _ = ray.wait(waiting, num_returns=len(waiting), timeout=0.005)
                for ref in ready:
                    if ref in active:
                        lane, leader = active.pop(ref)
                        self._reports.append((lane.name, ray.get(ref)))
                        self._leaders.append(leader)
                        lane.pending = None
                        continue
                    plan: TeacherPlan = ray.get(ref)
                    if seen.intersection(plan.order) or self._keys.intersection(plan.keys):
                        raise TeacherContractError("duplicate trajectory or aliased BulkRef across scoring submissions")
                    seen.update(plan.order)
                    self._keys.update(plan.keys)
                    for lane, part in zip(self._lanes.values(), routing.pop(ref), strict=True):
                        ids = [key for key, name in plan.order.items() if name == lane.name]
                        if ids:
                            lane.enqueue(_Part(part, ids, time.monotonic()))
            if self._cancel.is_set():
                return
            flush = closing and not routing
            for lane in self._lanes.values():
                leader = lane.dispatch(flush=flush, owned=self._outputs)
                if leader is not None:
                    assert lane.pending is not None
                    active[lane.pending] = lane, leader
            if flush and not active:
                return

    def finish(self, selected: Handle) -> CollectiveHandle:
        """Flush tails and join against the original, independently packed training rows."""
        if self._closed:
            raise RuntimeError("teacher scoring step is closed")
        refs = _refs(selected)
        self._inputs.extend(refs)
        try:
            self._inbox.put_nowait(None)
            self._task.result()
            # Ray's type describes a single ObjectRef even with num_returns=2.
            totals, rows = cast(
                list[ray.ObjectRef],
                commit_signals.remote(
                    self._router,
                    self._version,
                    self._owners,
                    tuple(self._lanes),
                    self._reports,
                    self._keys,
                    self._allow_discard,
                    len(refs),
                    *refs,
                    *self._leaders,
                ),
            )
            self._outputs.extend([totals, rows])
            self._publish(ray.get(totals))
            self._closed = True
            self._executor.shutdown(wait=True)
            return CollectiveHandle({(0, 0): rows}, (1, 1), getter=ray.get)
        except BaseException as error:
            try:
                self.abort()
            except BaseException as cleanup:
                raise error from cleanup
            raise

    def _discard(self) -> None:
        try:
            ray.get(abort_scoring.remote(self._owners, [*self._inputs, *self._outputs]))
        finally:
            self._publish(None)
            self._clear()

    def _clear(self) -> None:
        self._inputs.clear()
        self._outputs.clear()
        self._leaders.clear()
        self._reports.clear()
        for lane in self._lanes.values():
            lane.queue.clear()
            lane.pending = None
        self._lanes.clear()
        self._keys.clear()
        self._owners.clear()
        while not self._inbox.empty():
            self._inbox.get_nowait()

    def abort(self) -> None:
        """Stop dispatch, then drain all input and output claims. Safe to repeat."""
        if self._closed:
            return
        self._closed = True
        self._cancel.set()
        self._executor.shutdown(wait=True)
        # A retained error must not pin the scheduler's local ObjectRefs after cleanup.
        failure = self._task.exception()
        if failure is not None and failure.__traceback__ is not None:
            clear_frames(failure.__traceback__)
        self._discard()
