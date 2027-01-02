# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""One issuing thread per pool. Physical TP lanes stay serialized across logical batches."""

from __future__ import annotations

import queue
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from traceback import clear_frames
from typing import TYPE_CHECKING

import ray

from cosmos_framework.posttrain.roles.teacher.base import TeacherContractError
from cosmos_framework.posttrain.schema import Trajectory
from cosmos_framework.posttrain.workers.teacher_scoring import TeacherPlan
from cosmos_framework.posttrain.workers.teacher_signals import check_microbatch
from cosmos_framework.posttrain.workers.worker_group import CollectiveHandle, Handle, WorkerGroup

if TYPE_CHECKING:
    from cosmos_framework.posttrain.workers.teacher_pipeline import TeacherStep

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

    def enqueue(self, part: _Part) -> None:
        if len(self.queue) == self.queue.maxlen:
            raise TeacherContractError(f"teacher {self.name!r} exceeded the step collection budget")
        self.queue.append(part)
        self.rows += len(part.ids)

    def dispatch(self, *, flush: bool, owned: list[ray.ObjectRef]) -> tuple[ray.ObjectRef, ray.ObjectRef] | None:
        if not self.queue:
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
        lanes = handle_refs(scores)
        owned.extend(lanes)
        scores.release()
        stats = self.group.batch_stats()
        reports = handle_refs(stats)
        owned.extend(reports)
        stats.release()
        if len(lanes) != self.group.ranks or len(reports) != self.group.ranks:
            raise TeacherContractError(f"incomplete TP results for teacher {self.name!r}")
        pending = check_microbatch.remote(self.name, ids, reports, *lanes)
        owned.append(pending)
        return pending, lanes[0]


def handle_refs(handle: Handle) -> list[ray.ObjectRef]:
    if not isinstance(handle, CollectiveHandle):
        raise TypeError("overlapped teacher scoring requires a Ray mesh result")
    return [handle.ref_at(r, k) for r in range(handle.shape[0]) for k in range(handle.shape[1])]


class TeacherDispatcher:
    """Share physical teacher lanes, never a microbatch or a report, between steps.

    Only the pump mutates the queues. A seal follows all submissions in the inbox.
    Cancellation stops new dispatch and waits for outstanding readers before cleanup.
    """

    def __init__(self, teachers: tuple[tuple[str, WorkerGroup], ...]) -> None:
        self._teachers = teachers
        self._inbox: queue.Queue[tuple[TeacherStep, list[ray.ObjectRef] | None] | None] = queue.Queue()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mopd-score")
        self._task = self._executor.submit(self._pump)

    def check(self) -> None:
        if self._task.done():
            self._task.result()
            raise RuntimeError("teacher dispatcher has stopped")

    def submit(self, step: TeacherStep, parts: list[ray.ObjectRef] | None) -> None:
        self.check()
        self._inbox.put_nowait((step, parts))

    def close(self) -> None:
        self._inbox.put_nowait(None)
        self._executor.shutdown(wait=True)
        # A failed pump can leave commands in the inbox and Ray refs in its traceback.
        # Each step owns a separate ledger for draining readers and retiring bulk data.
        failure = self._task.exception()
        if failure is not None:
            self._inbox = queue.Queue()
            if failure.__traceback__ is not None:
                clear_frames(failure.__traceback__)
        self._task.result()

    def _pump(self) -> None:
        # One FIFO per (step, teacher), one in-flight score/report pair per physical teacher.
        queues: dict[TeacherStep, dict[str, _TeacherQueue]] = {}
        routing: dict[ray.ObjectRef, tuple[TeacherStep, list[ray.ObjectRef]]] = {}
        active: dict[ray.ObjectRef, tuple[TeacherStep, str, ray.ObjectRef]] = {}
        sealed: set[TeacherStep] = set()

        while True:
            timeout = 0.0
            if not active and not routing:
                timeout = min(
                    (
                        max(0.0, lane.queue[0].ready + _MAX_WAIT_S - time.monotonic())
                        for lanes in queues.values()
                        for lane in lanes.values()
                        if lane.queue
                    ),
                    default=0.1,
                )
            # Bound inbox work so continuous arrivals cannot starve dispatch or completion.
            for _ in range(64):
                try:
                    command = self._inbox.get(timeout=timeout)
                except queue.Empty:
                    break
                if command is None:
                    if queues:
                        raise RuntimeError("teacher dispatcher closed with unfinished steps")
                    return
                timeout = 0.0
                step, parts = command
                if step not in queues:
                    queues[step] = {name: _TeacherQueue(name, group, step.capacity) for name, group in self._teachers}
                if parts is None:
                    sealed.add(step)
                else:
                    routing[parts[0]] = step, parts[1:]

            waiting = [*routing, *active]
            if waiting:
                ready, _ = ray.wait(waiting, num_returns=len(waiting), timeout=0.005)
                for ref in ready:
                    if ref in active:
                        step, name, leader = active.pop(ref)
                        step.record_result(name, ray.get(ref), leader)
                    else:
                        step, shards = routing.pop(ref)
                        plan: TeacherPlan = ray.get(ref)
                        step.record_plan(plan)
                        for lane, part in zip(queues[step].values(), shards, strict=True):
                            ids = [key for key, name in plan.order.items() if name == lane.name]
                            if ids:
                                lane.enqueue(_Part(part, ids, time.monotonic()))

            busy = {name for _, name, _ in active.values()}
            splitting = {owner for owner, _ in routing.values()}
            running = {owner for owner, _, _ in active.values()}
            for step in sorted(queues, key=lambda owner: owner.version):
                flush = step in sealed and step not in splitting
                lanes = queues[step]
                if not step.cancelled:
                    for name, lane in lanes.items():
                        if name in busy:
                            continue
                        issued = lane.dispatch(flush=flush, owned=step.outputs)
                        if issued is not None:
                            pending, leader = issued
                            active[pending] = step, name, leader
                            busy.add(name)
                            running.add(step)
                if flush and step not in running and (step.cancelled or not any(lane.queue for lane in lanes.values())):
                    sealed.remove(step)
                    del queues[step]
                    step.settled.set()
