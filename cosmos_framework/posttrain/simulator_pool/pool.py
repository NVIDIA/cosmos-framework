# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Pool the GPUs of all registered workers behind one entry point.

Queue requests, place each on a GPU by its requested GPU memory and on a worker by its requested host
memory, and track it until release. A request that fits nowhere now waits; it does not start.
"""

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Protocol

from cosmos_framework.posttrain.simulator_pool.client import MARGIN, RESULT_TIMEOUT, say

# What a request tells the worker about its simulator. The pool passes these on unread.
LAUNCH = ("command", "ready", "on_release", "on_release_timeout", "files")
WORKER_TIMEOUT = 120  # Seconds without a registration before an unanswered status query fails.


def check_gpu_capacity(
    gpu: int, total_mib: int | None, reservations: list[int | None], requested_mib: int | None
) -> float:
    """Return the current reserved fraction, or raise `ValueError` if the request won't fit."""
    reserved_mib = 0
    for mib in reservations:
        if mib is None:  # one simulator has the whole GPU
            raise ValueError(f"GPU {gpu} is taken whole by another simulator")
        reserved_mib += mib
    if requested_mib is None:
        if reservations:
            raise ValueError(f"GPU {gpu} is not empty: {len(reservations)} simulators hold {reserved_mib} MiB")
        return 0.0
    if total_mib is None:
        raise ValueError(f"the memory of GPU {gpu} is unknown: it takes only a simulator that wants it whole")
    available_mib = total_mib - reserved_mib
    if requested_mib > available_mib:
        raise ValueError(f"GPU {gpu} has {available_mib} MiB undeclared, not {requested_mib}")
    return reserved_mib / total_mib


def check_cpu_memory_capacity(total_mib: int | None, reservations: list[int | None], requested_mib: int | None) -> None:
    """Raise `ValueError` if the worker's CPU memory has no room for the request.

    A request that declares no CPU memory, and a worker whose CPU memory is unknown, are not checked.
    """
    if requested_mib is None or total_mib is None:
        return
    available_mib = total_mib - sum(mib or 0 for mib in reservations)
    if requested_mib > available_mib:
        raise ValueError(f"the worker has {available_mib} MiB of CPU memory undeclared, not {requested_mib}")


def check_cpu_memory_mib(value: object, name: str = "cpu_memory_mib") -> None:
    """Raise `ValueError` unless `value` is `None` or a positive whole number of MiB."""
    if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value <= 0):
        raise ValueError(f"{name} is a whole number of MiB of CPU memory; got {value!r}")


class WorkerHandle(Protocol):
    """Common interface for a local `Worker` and an HTTP `RemoteWorker`.

    `ValueError` means the worker rejected a start. `OSError` leaves the outcome unknown.
    `KeyError` means the worker has no record of the simulator.
    """

    def start(
        self, simulator_id: str, gpu: int, gpu_memory_mib: int | None, launch: dict, cpu_memory_mib: int | None = None
    ) -> dict: ...

    def view(self, simulator_id: str) -> dict: ...

    def release(self, simulator_id: str, timeout: float | None = None) -> dict: ...


@dataclass
class _WorkerState:
    """A registered worker, its per-GPU memory reservations and its CPU memory reservations."""

    name: str
    handle: WorkerHandle
    worker_group: str
    gpus: dict[int, int | None]  # each GPU's total memory in MiB; None if the worker could not read it
    seen: float
    paused: bool = False  # A dispatch error stops new assignments without changing the last heartbeat.
    # simulator ID -> GPU, GPU MiB (None: all of it), host MiB (None: not declared)
    held: dict[str, tuple[int, int | None, int | None]] = field(default_factory=dict)
    readings: dict = field(default_factory=dict)  # what the worker last measured
    cpu_memory_mib: int | None = None  # the CPU memory its simulators share; None if the worker could not read it
    start_slots: int | None = None  # how many of its simulators start at once; None: it does not say, so no limit
    starting: set[str] = field(default_factory=set)  # its simulators that are not up yet

    def reservations(self, gpu: int) -> list[int | None]:
        return [mib for assigned_gpu, mib, _ in self.held.values() if assigned_gpu == gpu]

    def cpu_memory_reservations(self) -> list[int | None]:
        return [cpu_memory_mib for _, _, cpu_memory_mib in self.held.values()]

    def can_start_one_more(self) -> bool:
        return self.start_slots is None or len(self.starting) < self.start_slots


@dataclass
class _Request:
    """Track a request from queue entry through placement and release."""

    id: str
    worker_group: str
    mib: int | None  # None: a GPU to itself
    launch: dict | None  # dropped once the request is pinned to a worker
    cpu_memory_mib: int | None = None  # CPU memory; None: not declared, so not counted
    on_release_timeout: float = RESULT_TIMEOUT  # how long its worker may take to answer a release
    worker: _WorkerState | None = None
    assigned_at: float | None = None  # when it was placed on a GPU
    dispatched: bool = False  # start returned or its reply was lost; only this worker may own it
    last_view: dict | None = None  # Last confirmed status, never a communication error.
    release_requested: bool = False
    final: dict | None = None  # its view and result, once it was released
    ended: float | None = None
    release_lock: threading.Lock = field(default_factory=threading.Lock)  # serialize retries until `final` is set

    def finish_unplaced(self, state: str, error: str | None = None) -> None:
        self.final = {**_unplaced(self.id, state), "error": error, "result": None}
        self.ended = time.monotonic()


class Pool:
    """Queue requests and track GPU reservations across workers."""

    def __init__(self, *, forget_after: float = 90, settle: float = 60, keep_ended: float = 600) -> None:
        """Configure worker and request timeouts in seconds.

        Stop assigning work after `forget_after` without a registration. Ignore conflicting
        reports for `settle` after placement because a report may predate the start request.
        Keep completed records for `keep_ended` to support late queries and repeated releases.
        """
        self.forget_after, self.settle, self.keep_ended = forget_after, settle, keep_ended
        self._lock = threading.Lock()
        self._workers: dict[str, _WorkerState] = {}  # keyed by worker URL
        self._requests: dict[str, _Request] = {}
        self._waiting: list[str] = []  # the simulators not placed yet, oldest first

    def register(
        self,
        key: str,
        handle: WorkerHandle,
        gpus: dict[int, int | None],
        *,
        worker_group: str = "",
        held: dict[str, tuple[int, int | None]] | None = None,
        readings: dict | None = None,
        cpu_memory_mib: int | None = None,
        held_cpu_memory_mib: dict[str, int] | None = None,
    ) -> dict:
        """Register a worker or reconcile its reservations with its latest report.

        `gpus` maps GPU indices to capacity in MiB. Unknown capacity allows only whole-GPU requests.
        `held` maps simulator IDs to (GPU index, requested MiB). `held_cpu_memory_mib` maps those that declared
        CPU memory to that amount; a worker from before CPU memory sends none, and the pool keeps what the
        requests it placed declared. `readings` supplies metrics for `status()`; its `start_slots` (how many
        simulators the worker starts at once) and `starting` (the IDs not up yet) keep the pool from giving a
        worker more than it can start now, so the rest waits here for any worker of the group. `cpu_memory_mib`
        is the CPU memory the worker's simulators share; `None` leaves CPU memory unchecked on this worker.
        """
        check_cpu_memory_mib(cpu_memory_mib, "a worker's cpu_memory_mib")
        now = time.monotonic()
        retry_releases: list[_Request] = []
        with self._lock:
            worker = self._workers.get(key)
            if worker is None:
                worker = _WorkerState(f"w{len(self._workers) + 1}", handle, worker_group, dict(gpus), now)
                worker.cpu_memory_mib = cpu_memory_mib
                self._workers[key] = worker
                say(
                    f"worker {worker.name} at {key} with {len(gpus)} GPUs"
                    + (f", {cpu_memory_mib} MiB of CPU memory" if cpu_memory_mib is not None else "")
                    + (f", worker group {worker_group}" if worker_group else "")
                )
            else:  # an address can come back as another run's worker, with other GPUs
                worker.handle, worker.worker_group, worker.gpus, worker.seen = handle, worker_group, dict(gpus), now
                worker.paused, worker.cpu_memory_mib = False, cpu_memory_mib
            worker.readings = readings or {}
            if held is not None:
                for simulator_id in worker.held.keys() - held.keys():
                    request = self._requests.get(simulator_id)
                    if request is not None and request.ended is None:
                        if now - (request.assigned_at or now) < self.settle:
                            continue  # The worker may have reported before receiving the request.
                        request.ended = now  # it ended at its worker without a release
                    del worker.held[simulator_id]  # the worker no longer holds it
                for simulator_id, (gpu, mib) in held.items():  # include reservations unknown to this pool
                    if held_cpu_memory_mib is None:
                        memory = worker.held.get(simulator_id, (None, None, None))[2]
                    else:
                        memory = held_cpu_memory_mib.get(simulator_id)
                    worker.held[simulator_id] = (
                        int(gpu),
                        None if mib is None else int(mib),
                        None if memory is None else int(memory),
                    )
            worker.start_slots = worker.readings.get("start_slots")
            if "starting" in worker.readings:
                # What the worker says is not up yet, and what it may not have had when it reported.
                unreported = worker.starting if held is None else worker.starting - held.keys()
                worker.starting = (set(worker.readings["starting"]) | unreported) & worker.held.keys()
            else:  # a worker that does not say: only what it still holds can still be starting
                worker.starting &= worker.held.keys()
            old = now - self.keep_ended
            for request in list(self._requests.values()):
                if request.ended is not None and request.ended < old:
                    del self._requests[request.id]
                elif (
                    request.worker is worker
                    and request.dispatched
                    and request.release_requested
                    and request.final is None
                    and not request.release_lock.locked()
                ):
                    retry_releases.append(request)
        # The caller may have left its context manager. Don't block registration on result collection.
        for request in retry_releases:
            threading.Thread(
                target=self._release, args=(request,), name=f"pool-release-{request.id}", daemon=True
            ).start()
        # Starting queued requests on this worker can take longer than the worker waits for this answer.
        threading.Thread(target=self._schedule, name="pool-schedule", daemon=True).start()
        return {"name": worker.name}

    def acquire(self, request: dict) -> dict:
        """Queue a request and return its ID immediately so the caller can cancel during startup.

        Schedule by `worker_group`, `gpu_memory_mib` and `cpu_memory_mib`, then forward launch options to the worker.
        Raise `ValueError` for unknown fields or invalid values.
        """
        unknown = sorted(set(request) - {"gpu_memory_mib", "cpu_memory_mib", "worker_group", *LAUNCH})
        if unknown:
            raise ValueError(
                f"unknown fields {unknown}; a request has gpu_memory_mib, cpu_memory_mib, worker_group, {', '.join(LAUNCH)}"
            )
        for name in ("command", "on_release"):
            words = request.get(name)
            if (name == "command" or words is not None) and not (
                isinstance(words, list) and words and all(isinstance(word, str) for word in words)
            ):
                raise ValueError(f"{name} is a list of strings: the program and its arguments; got {words!r}")
        for name in ("ready", "files", "worker_group"):
            if not isinstance(request.get(name, ""), str):
                raise ValueError(f"{name} is a string; got {request[name]!r}")
        limit = request.get("on_release_timeout")
        if limit is not None and (isinstance(limit, bool) or not isinstance(limit, (int, float)) or limit <= 0):
            raise ValueError(f"on_release_timeout is a number of seconds above 0; got {limit!r}")
        mib = request.get("gpu_memory_mib")
        if mib is not None and (isinstance(mib, bool) or not isinstance(mib, int) or mib <= 0):
            raise ValueError(f"gpu_memory_mib is a whole number of MiB, as nvidia-smi shows; got {mib!r}")
        cpu_memory_mib = request.get("cpu_memory_mib")
        check_cpu_memory_mib(cpu_memory_mib)
        pending = _Request(
            id=uuid.uuid4().hex[:12],
            worker_group=request.get("worker_group") or "",
            mib=mib,
            launch={key: request[key] for key in LAUNCH if request.get(key) is not None},
            cpu_memory_mib=cpu_memory_mib,
            on_release_timeout=limit or RESULT_TIMEOUT,
        )
        with self._lock:
            self._requests[pending.id] = pending
            self._waiting.append(pending.id)
        # the command is not logged: its arguments are the caller's and may hold what a log must not
        wants = "a whole GPU" if mib is None else f"{mib} MiB"
        wants += f" and {cpu_memory_mib} MiB of CPU memory" if cpu_memory_mib is not None else ""
        group = f", worker group {pending.worker_group}" if pending.worker_group else ""
        say(f"simulator {pending.id} asked: {wants} for {request['command'][0]}{group}")  # fmt: skip
        threading.Thread(target=self._schedule, name=f"pool-schedule-{pending.id}", daemon=True).start()
        return _unplaced(pending.id, "waiting")

    def simulator(self, simulator_id: str) -> dict:
        """Return status without the result. Raise `KeyError` for unknown or purged IDs."""
        with self._lock:
            request = self._requests[simulator_id]
            final, dispatched, released = request.final, request.dispatched, request.release_requested
        if final is not None:
            return {key: value for key, value in final.items() if key != "result"}
        if not dispatched:
            return _unplaced(simulator_id, "released" if released else "waiting")
        return self._call_worker(request)

    def release(self, simulator_id: str) -> dict:
        """Cancel a pending request or ask the worker to collect the result and stop the simulator.

        Cancellation during dispatch returns immediately with no result. Cache confirmed
        releases only. A repeat call or worker registration retries a lost reply or pending cleanup.
        """
        with self._lock:
            request = self._requests[simulator_id]
            request.release_requested = True
            if simulator_id in self._waiting:  # it was never placed
                self._waiting.remove(simulator_id)
                request.finish_unplaced("released")
            if request.final is not None:
                return request.final
            if not request.dispatched:  # `_dispatch` will release it once the start call finishes.
                return {**_unplaced(simulator_id, "released"), "result": None}
        return self._release(request)

    def status(self) -> dict:
        """Return the queue length, GPU reservations, and latest worker metrics."""
        with self._lock:
            now = time.monotonic()
            workers = []
            for key, worker in self._workers.items():
                measured = {int(gpu): reading for gpu, reading in worker.readings.get("gpus", {}).items()}
                gpus = []
                for gpu, total in sorted(worker.gpus.items()):
                    declared = worker.reservations(gpu)
                    gpus.append(
                        {
                            "gpu": gpu,
                            "simulators": len(declared),
                            "declared_mib": sum(mib for mib in declared if mib is not None),
                            "whole": None in declared,  # a simulator that declared no memory has the GPU to itself
                            "total_mib": total,
                            "used_mib": measured.get(gpu, {}).get("used_mib"),
                            "busy_percent": measured.get(gpu, {}).get("busy_percent"),
                        }
                    )
                workers.append(
                    {
                        "name": worker.name,
                        "url": key,
                        "worker_group": worker.worker_group,
                        "gpus": gpus,
                        "cpus_used": worker.readings.get("cpus_used"),
                        "cpus": worker.readings.get("cpus"),
                        "declared_cpu_memory_mib": sum(mib or 0 for mib in worker.cpu_memory_reservations()),
                        "cpu_memory_mib": worker.cpu_memory_mib,
                        "cpu_memory_used_mib": worker.readings.get("cpu_memory_used_mib"),
                        "starting": len(worker.starting),
                        "start_slots": worker.start_slots,
                        "seen_s_ago": round(now - worker.seen, 1),
                    }
                )
            return {"workers": workers, "waiting": len(self._waiting)}

    def _schedule(self) -> None:
        """Reserve GPU and CPU memory in queue order within each worker group. Dispatch outside the pool lock."""
        while True:
            with self._lock:
                now = time.monotonic()
                blocked_groups: set[str] = set()
                for simulator_id in self._waiting.copy():
                    request = self._requests[simulator_id]
                    if request.worker_group in blocked_groups:
                        continue
                    try:
                        placement = self._select_gpu(request, now)
                    except ValueError as error:
                        say(f"simulator {request.id} failed: {error}")
                        self._waiting.remove(request.id)
                        request.finish_unplaced("failed", str(error))
                        continue
                    if placement is None:
                        # Don't let smaller requests in the same worker group starve a larger one.
                        blocked_groups.add(request.worker_group)
                        continue
                    worker, gpu = placement
                    self._waiting.remove(request.id)
                    worker.held[request.id] = (gpu, request.mib, request.cpu_memory_mib)
                    worker.starting.add(request.id)
                    request.worker, request.assigned_at = worker, now
                    break
                else:
                    return
            self._dispatch(request, worker, gpu)

    def _select_gpu(self, request: _Request, now: float) -> tuple[_WorkerState, int] | None:
        """Prefer the lowest reserved fraction, then the worker with fewer simulators.

        A worker whose CPU memory has no room for the request is passed over, whatever its GPUs have. So is a
        worker that already starts as many simulators as it starts at once: the request waits in the pool, where
        a worker that registers later can take it, not in that worker's own queue.
        Return `None` to wait. Reject requests too large for any GPU, or any worker's CPU memory, in its worker group,
        and requests no single worker of the group could hold even when empty.
        """
        eligible_workers = [
            worker
            for worker in self._workers.values()
            if worker.worker_group == request.worker_group
            and not worker.paused
            and now - worker.seen < self.forget_after
        ]
        candidates: list[tuple[float, int, int, int]] = []
        for order, worker in enumerate(eligible_workers):
            if not worker.can_start_one_more():
                continue
            try:
                check_cpu_memory_capacity(
                    worker.cpu_memory_mib, worker.cpu_memory_reservations(), request.cpu_memory_mib
                )
            except ValueError:
                continue
            for gpu, total in worker.gpus.items():
                try:
                    load = check_gpu_capacity(gpu, total, worker.reservations(gpu), request.mib)
                except ValueError:
                    continue
                candidates.append((load, len(worker.held), order, gpu))
        if candidates:
            _, _, order, gpu = min(candidates)
            return eligible_workers[order], gpu
        if eligible_workers and request.mib is not None:
            largest = max((total or 0 for worker in eligible_workers for total in worker.gpus.values()), default=0)
            if not largest:
                raise ValueError(
                    "no GPU of its worker group reports its memory: only a request without gpu_memory_mib, "
                    "which takes a GPU whole, can be placed there"
                )
            if request.mib > largest:
                raise ValueError(f"{request.mib} MiB is more than any GPU of its worker group has ({largest} MiB)")
        memories = [worker.cpu_memory_mib for worker in eligible_workers]
        if (
            request.cpu_memory_mib is not None
            and memories
            and None not in memories
            and request.cpu_memory_mib > max(memories)
        ):
            raise ValueError(
                f"{request.cpu_memory_mib} MiB of CPU memory is more than any worker of its worker group has "
                f"({max(memories)} MiB)"
            )
        if request.mib is not None and request.cpu_memory_mib is not None and eligible_workers:
            if not any(
                (worker.cpu_memory_mib is None or request.cpu_memory_mib <= worker.cpu_memory_mib)
                and any((total or 0) >= request.mib for total in worker.gpus.values())
                for worker in eligible_workers
            ):
                raise ValueError(
                    f"no worker of its worker group has both a GPU of {request.mib} MiB "
                    f"and {request.cpu_memory_mib} MiB of CPU memory"
                )
        return None

    def _dispatch(self, request: _Request, worker: _WorkerState, gpu: int) -> None:
        """Start a reserved simulator and handle cancellation during the worker call."""
        try:
            assert request.launch is not None  # Cleared only once we commit to this worker.
            view = worker.handle.start(request.id, gpu, request.mib, request.launch, request.cpu_memory_mib)
        except ValueError as failure:
            # Only an explicit rejection makes reassignment safe. Refresh the stale GPU report.
            # Retry the request first unless it was cancelled during dispatch.
            say(f"worker {worker.name} did not start simulator {request.id} ({failure}); no more for it until it registers again")  # fmt: skip
            with self._lock:
                worker.held.pop(request.id, None)
                worker.starting.discard(request.id)
                worker.paused = True  # Exclude this worker until it registers again.
                request.worker, request.assigned_at = None, None
                if request.release_requested:
                    request.finish_unplaced("released")
                else:
                    self._waiting.insert(0, request.id)
            return
        except OSError as failure:
            # The worker may already be running the command. Poll and release by ID on that worker only.
            say(f"simulator {request.id}: start unconfirmed on {worker.name} ({failure})")
            with self._lock:
                worker.paused = True
            view = None
        else:
            size = "the whole" if request.mib is None else f"{request.mib} MiB of"
            say(f"simulator {request.id} given {size} GPU {gpu} of worker {worker.name}")
        with self._lock:
            request.dispatched, request.launch = True, None
            if view is not None:
                request.last_view = _public_view(request.id, worker.name, view)
                up = not _takes_start_slot(view) and request.id in worker.starting
                worker.starting.discard(request.id) if up else None
            else:
                up = False
            release_requested = request.release_requested
        if release_requested:  # The caller cancelled while the worker was accepting the request.
            self._release(request)
        elif up:  # it took no start slot: the next waiting request can have it
            threading.Thread(target=self._schedule, name="pool-schedule", daemon=True).start()

    def _release(self, request: _Request) -> dict:
        with request.release_lock:
            if request.final is not None:
                return request.final
            return self._call_worker(request, release=True)

    def _call_worker(self, request: _Request, *, release: bool = False) -> dict:
        """Release the reservation only when the worker confirms cleanup.

        Reuse the last status during a brief outage. A timeout never proves cleanup.
        """
        worker = request.worker
        assert worker is not None  # Only dispatched requests have a worker to query.
        try:
            if release:
                view = worker.handle.release(request.id, request.on_release_timeout + MARGIN)
            else:
                view = worker.handle.view(request.id)
        except KeyError:
            view = {"state": "failed", "error": "its worker does not have it any more", "address": None, "held": False}
        except OSError as failure:  # Only the worker can confirm cleanup after a connection failure.
            if not release:
                with self._lock:
                    if request.final is not None:
                        return {key: value for key, value in request.final.items() if key != "result"}
                    if request.ended is None and time.monotonic() - worker.seen < WORKER_TIMEOUT:
                        if request.last_view is not None:
                            return request.last_view.copy()
                        return {**_unplaced(request.id, "starting"), "worker": worker.name}
            response = {
                "id": request.id,
                "worker": worker.name,
                "state": "failed",
                "error": f"its worker is out of reach: {failure}",
                "address": None,
            }
            if release:
                response["result"] = None
            return response
        response = _public_view(request.id, worker.name, view)
        # A cancelled start can report "released" before the startup thread frees its GPU and start slot.
        held_freed = view.get("held") is False
        start_slot_freed = not _takes_start_slot(view)
        freed = False
        with self._lock:
            if start_slot_freed and request.id in worker.starting:
                worker.starting.discard(request.id)  # up, or failed or released and stopped: its start slot is free
                freed = True
            if held_freed:
                freed = worker.held.pop(request.id, None) is not None or freed
                request.ended = request.ended or time.monotonic()
            if release:
                response.setdefault("result", None)
                if held_freed and start_slot_freed:
                    request.final = response
            else:
                request.last_view = response.copy()
        if freed:
            threading.Thread(target=self._schedule, name="pool-schedule", daemon=True).start()
        return response


def _takes_start_slot(view: dict) -> bool:
    """Whether the simulator still takes one of its worker's starts at once.

    The worker says so until the start is over: up, or failed or released and what it left stopped. A worker
    that does not say is taken at its simulator's state.
    """
    return view.get("takes_start_slot", view.get("state") == "starting")


def _public_view(simulator_id: str, worker: str, view: dict) -> dict:
    return {**{key: value for key, value in view.items() if key != "held"}, "id": simulator_id, "worker": worker}


def _unplaced(simulator_id: str, state: str) -> dict:
    """Build a status response for a request that no worker has."""
    return {
        "id": simulator_id,
        "state": state,
        "address": None,
        "host": None,
        "port": None,
        "gpu": None,
        "gpu_memory_mib": None,
        "cpu_memory_mib": None,
        "error": None,
        "exit_code": None,
        "start_s": None,
    }
