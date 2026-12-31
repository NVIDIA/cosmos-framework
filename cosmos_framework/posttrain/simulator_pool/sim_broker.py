# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Standalone protocol-agnostic reverse-poll asyncio HTTP/1.1 broker for the Unified EAI Simulation Pool.

Workers run inside GPU simulator containers without public ingress and connect outbound via:
- ``POST /worker/register``
- ``GET /worker/poll?worker_id=<id>&wait_s=20``
- ``POST /worker/reply`` (raw binary ``SPW1`` or JSON)

Clients (CPU OpenSandbox / Slurm bridges and sandbox-side dialects such as ``eai_mcp_server.py``) use:
- ``POST /simulators`` -> immediate ``202 Accepted`` ``{id, state: "waiting"}`` (async open)
- ``GET /simulators/{id}`` -> ``{id, state, worker_id, slot, error, start_s}`` (never raw host/port)
- ``GET|POST|DELETE /simulators/{id}/http[/{subpath...}]`` -> protocol-agnostic EAI 3.0 HTTP/RCB1 data plane
- ``DELETE /simulators/{id}`` -> runs grading on the worker, frees the slot, returns ``result``
- ``GET /status`` -> pool telemetry by group, workers, active sessions, queue depth, and reaper stats
- ``GET /health`` -> unauthenticated liveness check

Zero third-party dependencies (stdlib ``asyncio`` HTTP/1.1 Keep-Alive server plus the stdlib-only ``pool``/``wire``
modules) so the broker runs in stock ``python:3.12-slim`` and handles 1,000+ concurrent sandboxes without thread
explosion.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import hmac
import json
import os
import queue
import socket
import sys
import threading
import time
import urllib.parse
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from http import HTTPStatus
from typing import Any

from cosmos_framework.posttrain.simulator_pool.pool import (
    check_cpu_memory_capacity,
    check_cpu_memory_mib,
    check_gpu_capacity,
)
from cosmos_framework.posttrain.simulator_pool.sim_broker_client import MAX_MOVE_TIMEOUT_S, RELEASE_GRADING_MARGIN_S
from cosmos_framework.posttrain.simulator_pool.wire import (
    ACTION_SEQ_HEADER,
    IMAGE_ENCODING_HEADER,
    apply_tcp_keepalive,
    decode_worker_reply,
    invalid_native_reason,
    is_safe_http_subpath,
    reply_body_bytes,
)

# Maximum inbound HTTP body accepted by the broker (64 MiB for client requests; 384 MiB for /worker/reply so
# both 256 MiB raw binary SPW1 frames and legacy base64-encoded RCB1 responses never trigger HTTP 413).
MAX_BODY_BYTES = 64 * 1024 * 1024
MAX_REPLY_BODY_BYTES = 384 * 1024 * 1024
# Idle keep-alive / header read timeout per connection; must exceed the maximum worker long-poll wait_s (60 s).
SOCKET_READ_TIMEOUT_S = 90.0
# Pure-EAI HTTP headers forwarded between client/bridge and the worker's slot simulator.
_FORWARDED_REQ_HEADERS = frozenset(
    {
        "content-type",
        "accept",
        "user-agent",
        IMAGE_ENCODING_HEADER.lower(),
        ACTION_SEQ_HEADER.lower(),
    }
)
_FORWARDED_RESP_HEADERS = frozenset(
    {
        "content-type",
        "cache-control",
        "allow",
        "x-rcb-completed",
    }
)


def _log(msg: str) -> None:
    print(f"sim-broker: {msg}", file=sys.stderr, flush=True)


@dataclass
class _PendingCmd:
    cmd_id: str
    worker_id: str
    op: str
    slot: int
    created_at: float = field(default_factory=time.monotonic)
    event: threading.Event = field(default_factory=threading.Event)
    async_waiter: tuple[asyncio.AbstractEventLoop, asyncio.Event] | None = None
    result: dict[str, Any] | None = None
    sim_id: str | None = None
    quarantined: bool = False  # timed out; its slot waits for this late reply
    call_late: bool = False  # timed-out HTTP call still running on the worker; holds inflight_calls until reply
    deadline: float = 0.0  # monotonic deadline tracked from when this command started

    def notify(self) -> None:
        self.event.set()
        waiter = self.async_waiter
        if waiter is not None:
            loop, ev = waiter
            if not loop.is_closed():
                loop.call_soon_threadsafe(ev.set)


@dataclass
class _SlotCleanup:
    """Probe schedule of one quarantined slot; lives with the quarantine, never with the session's terminal TTL."""

    marker: str  # the ``quarantined`` value this schedule belongs to
    next_at: float
    failures: int = 0
    running: bool = False


@dataclass
class _WorkerRecord:
    worker_id: str
    worker_group: str
    slot_capacity: int
    gpus: dict[int, int | None]  # gpu_idx -> total_mib (or None if unknown)
    cpu_memory_mib: int | None = None  # the CPU memory its simulators share; None if the worker could not read it
    last_seen: float = field(default_factory=time.monotonic)
    cmd_queue: queue.Queue[dict[str, Any] | None] = field(default_factory=queue.Queue)
    poll_waiters: list[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = field(default_factory=list)
    active_slots: dict[int, str] = field(default_factory=dict)  # slot -> sim_id
    gpu_held: dict[str, tuple[int, int | None]] = field(default_factory=dict)  # sim_id -> (gpu, mib; None: whole)
    cpu_held: dict[str, int] = field(default_factory=dict)  # sim_id -> declared CPU memory MiB
    quarantined: dict[int, str] = field(default_factory=dict)  # slot -> cmd_id of a timed-out open/release/close
    quarantined_sims: dict[int, str] = field(default_factory=dict)  # slot -> sim_id whose memory stays reserved
    cleanup: dict[int, _SlotCleanup] = field(default_factory=dict)  # slot -> probe schedule of its quarantine
    readings: dict[str, Any] = field(default_factory=dict)

    def reservations(self, gpu: int) -> list[int | None]:
        return [mib for g, mib in self.gpu_held.values() if g == gpu]

    def enqueue(self, item: dict[str, Any] | None) -> None:
        self.cmd_queue.put(item)
        self.wake_pollers()

    def wake_pollers(self) -> None:
        for loop, ev in list(self.poll_waiters):
            if not loop.is_closed():
                loop.call_soon_threadsafe(ev.set)


@dataclass
class _SessionRecord:
    id: str
    worker_group: str
    task_name: str
    task_archive_b64: str | None
    parameters: dict[str, Any] | None
    wall_seconds: float
    on_release_timeout: float
    gpu_memory_mib: int | None
    cpu_memory_mib: int | None = None  # declared peak RAM; None: not counted
    open_timeout_s: float | None = None  # simulator boot limit; None: the broker's
    trial_controls: dict[str, str] | None = None  # the trial's TRIAL_CONTROLS for its simulator's environment
    simulator_sha256: str | None = None
    graded_in_sandbox: bool = False
    primary_reward: str | None = None  # the task's configured primary reward.json metric, if not ``reward``
    state: str = "waiting"  # waiting | starting | ready | releasing | failed | released
    worker_id: str | None = None
    slot: int | None = None
    gpu: int | None = None
    error: str | None = None
    infra_error: bool = False
    start_s: float | None = None
    result: Any = None
    created_at: float = field(default_factory=time.monotonic)
    started_at: float | None = None
    last_activity: float = field(default_factory=time.monotonic)
    ended_at: float | None = None
    inflight_calls: int = 0
    call_deadline: float = 0.0
    simulator_disconnect: str | None = None
    simulator_call_error: str | None = None
    trial_infra_error: str | None = None
    error_code: str | None = None  # A terminal EAI error blocks any subsequent dispatch for this lease.
    last_action_seq: int = 0  # Strictly monotonic X-SimPool-Action-Seq for single-execution idempotency.
    seen_action_seqs: set[int] = field(default_factory=set)
    reconciling_calls: bool = False
    release_requested: bool = False
    open_dispatched: bool = False  # A reserved slot may still be waiting in the broker's executor.
    worker_ref: _WorkerRecord | None = None  # Exact worker incarnation holding this reservation.
    open_done: threading.Event = field(default_factory=threading.Event)
    release_lock: threading.Lock = field(default_factory=threading.Lock)

    def public_view(self) -> dict[str, Any]:
        """Client-facing status view; never exposes raw worker host or port."""
        return {
            "id": self.id,
            "state": self.state,
            "worker_id": self.worker_id,
            "slot": self.slot,
            "error": self.error,
            "start_s": self.start_s,
        }


# Measured per-slot VRAM footprints (MiB) for well-known robotics worker groups when a caller omits
# ``gpu_memory_mib`` (e.g. materialized LIBERO / RoboLab tasks whose ``task.toml`` declares ``gpus = 1``
# without ``gpu_memory_mib``). Unknown worker groups keep ``None`` (whole-GPU exclusive reservation).
DEFAULT_GROUP_GPU_MEMORY_MIB: dict[str, int] = {
    "libero_classic": 1024,
    "libero_pro": 1024,
    "libero_pro2": 1024,
    "robolab": 8192,
    "robolab_yam": 8192,
    "robouniverse": 8192,
    "robodojo": 6144,
    "simdojo": 6144,
}


def _effective_gpu_memory_mib(session: _SessionRecord) -> int | None:
    if session.gpu_memory_mib is not None:
        return session.gpu_memory_mib
    env_raw = os.environ.get("SIM_BROKER_DEFAULT_GPU_MEMORY_MIB", "").strip()
    if env_raw:
        val = int(env_raw)
        return val if val > 0 else None
    return DEFAULT_GROUP_GPU_MEMORY_MIB.get(session.worker_group)


def _cleanup_confirmed(op: str, result: dict[str, Any]) -> bool:
    """Whether ``result`` confirms the simulator on a quarantined slot is no longer running."""
    if result.get("teardown_ok") is False:
        return False
    if op == "open":
        return not result.get("ok")
    return bool(result.get("ok") or result.get("teardown_ok"))


def _is_native_payload(result: Any) -> bool:
    """Whether ``result`` is (or claims to be) the native ``finalize-sim`` payload a sandbox-graded task collects:
    any field of it, including a verdict archive alone, makes the whole payload subject to its validity check."""
    return isinstance(result, dict) and any(k in result for k in ("finalize_rc", "has_final", "artifacts_tar_xz_b64"))


def _without_verdict_artifacts(payload: dict[str, Any], reason: str) -> dict[str, Any]:
    """An invalid native payload without its archive: ``collect_from_pool`` never reads ``infra_error``/``has_final``
    and would unpack the archived ``final.json`` for the sandbox ``grade.py``, so the archive itself must go."""
    out = {**payload, "infra_error": 1, "has_final": False}
    out.setdefault("error", reason)
    if out.pop("artifacts_tar_xz_b64", None):
        out["artifacts_omitted"] = reason
    return out


_invalid_native_reason = invalid_native_reason


def _mark_result_infra_error(result: Any, reason: str, primary_reward: str | None = None) -> dict[str, Any]:
    """Stamp ``infra_error=1`` onto a release verdict before publishing when the trial had an unresolved infra error.

    No positive metric survives: ``reward``/``success``/``score`` and the task's ``primary_reward`` become 0, while
    the ``infra_error`` flag itself always stays 1.
    """
    if isinstance(result, dict):
        verifier = result.get("verifier")
        if isinstance(verifier, dict) and isinstance(verifier.get("reward.json"), dict):
            reward = dict(verifier["reward.json"])
            for k in ("success", "score", primary_reward):
                if k and k in reward:
                    reward[k] = 0.0
            reward["reward"] = 0.0
            reward["infra_error"] = 1
            meta = (
                dict(verifier.get("pool_meta.json") or {}) if isinstance(verifier.get("pool_meta.json"), dict) else {}
            )
            meta.setdefault("trial_infra_error", reason)
            return {**result, "verifier": {**verifier, "reward.json": reward, "pool_meta.json": meta}}
        if _is_native_payload(result):
            return _without_verdict_artifacts({**result, "error": reason}, reason)
    return {
        "verifier": {
            "reward.json": {"reward": 0.0, "infra_error": 1},
            "pool_meta.json": {"trial_infra_error": reason},
        },
        "verifier_files": {},
    }


class SimBroker:
    """In-memory reverse-poll broker coordinating GPU simulator workers and CPU MCP clients."""

    def __init__(
        self,
        *,
        worker_ttl_s: float = 90.0,
        session_idle_ttl_s: float = 1800.0,
        open_timeout_s: float = 900.0,
        call_timeout_s: float = 600.0,
        keep_ended_s: float = 300.0,
        reap_interval_s: float | None = None,
        cleanup_probe_s: float = 30.0,
        cleanup_max_backoff_s: float = 600.0,
    ) -> None:
        self.worker_ttl_s = float(worker_ttl_s)
        self.session_idle_ttl_s = float(session_idle_ttl_s)
        self.open_timeout_s = float(open_timeout_s)
        self.call_timeout_s = float(call_timeout_s)
        if not 0.0 < self.call_timeout_s <= MAX_MOVE_TIMEOUT_S:
            # Never truncated silently: sim_broker_client.release() only waits MAX_MOVE_TIMEOUT_S for a move to drain.
            raise ValueError(f"call_timeout_s must be in (0, {MAX_MOVE_TIMEOUT_S:.0f}] s, got {call_timeout_s!r}")
        self.keep_ended_s = float(keep_ended_s)
        # A quarantined slot is probed first after cleanup_probe_s; each failed probe or unconfirmed close doubles the
        # wait up to cleanup_max_backoff_s, so a worker back from an outage still frees it without hammering it.
        self.cleanup_probe_s = float(cleanup_probe_s)
        self.cleanup_max_backoff_s = max(self.cleanup_probe_s, float(cleanup_max_backoff_s))
        if self.cleanup_probe_s <= 0:
            raise ValueError("cleanup_probe_s must be positive")
        if reap_interval_s is None:
            reap_interval_s = max(0.05, min(5.0, self.worker_ttl_s / 4.0, self.session_idle_ttl_s / 4.0))
        self._reap_interval_s = float(reap_interval_s)

        self._lock = threading.Lock()
        self._schedule_cv = threading.Condition(self._lock)
        self._closed = threading.Event()

        self._workers: dict[str, _WorkerRecord] = {}
        self._sessions: dict[str, _SessionRecord] = {}
        # Maps client-provided idempotency_key -> (request_fingerprint, sim_id, created_at) for safe POST retries.
        self._idempotency: dict[str, tuple[str, str, float]] = {}
        self._waiting: list[str] = []
        self._pending_cmds: dict[str, _PendingCmd] = {}
        self._stats: dict[str, int] = {
            "acquired": 0,
            "ready": 0,
            "failed": 0,
            "released": 0,
            "http_calls": 0,
            "workers_reaped": 0,
            "sessions_reaped": 0,
        }

        self._open_pool = ThreadPoolExecutor(
            max_workers=max(16, int(os.environ.get("SIM_BROKER_OPEN_WORKERS", "256"))),
            thread_name_prefix="sim-broker-open",
        )
        self._scheduler_thread = threading.Thread(target=self._scheduler_loop, name="sim-broker-scheduler", daemon=True)
        self._reaper_thread = threading.Thread(target=self._reaper_loop, name="sim-broker-reaper", daemon=True)
        self._scheduler_thread.start()
        self._reaper_thread.start()

    def close(self) -> None:
        """Stop background threads and unblock any waiting worker polls or RPCs."""
        self._closed.set()
        with self._lock:
            for worker in self._workers.values():
                worker.enqueue(None)
            for pending in self._pending_cmds.values():
                if pending.result is None:
                    pending.result = {"ok": False, "error": "broker shutting down", "infra_error": True}
                pending.notify()
            self._schedule_cv.notify_all()
        self._scheduler_thread.join(timeout=2.0)
        self._reaper_thread.join(timeout=2.0)
        self._open_pool.shutdown(wait=False, cancel_futures=True)

    # ------------------------------------------------------------------
    # Worker reverse long-poll plane
    # ------------------------------------------------------------------

    def register_worker(self, body: dict[str, Any]) -> dict[str, Any]:
        worker_id = str(body.get("worker_id") or "").strip()
        if not worker_id:
            raise ValueError("worker_id is required")
        worker_group = str(body.get("worker_group") or "").strip()
        raw_cap = body.get("slot_capacity", 1)
        if isinstance(raw_cap, bool) or not isinstance(raw_cap, int) or raw_cap <= 0:
            raise ValueError(f"slot_capacity must be a positive integer, got {raw_cap!r}")
        raw_gpus = body.get("gpus") or {}
        if not isinstance(raw_gpus, dict):
            raise ValueError("gpus must be a mapping of gpu index to total MiB")
        gpus: dict[int, int | None] = {}
        for k, v in raw_gpus.items():
            idx = int(k)
            gpus[idx] = None if v is None else int(v)
        readings = body.get("readings") if isinstance(body.get("readings"), dict) else {}
        cpu_memory_mib = body.get("cpu_memory_mib")
        check_cpu_memory_mib(cpu_memory_mib, "a worker's cpu_memory_mib")

        now = time.monotonic()
        with self._lock:
            existing = self._workers.get(worker_id)
            if existing is None:
                existing = _WorkerRecord(
                    worker_id=worker_id,
                    worker_group=worker_group,
                    slot_capacity=raw_cap,
                    gpus=gpus,
                    cpu_memory_mib=cpu_memory_mib,
                    last_seen=now,
                    readings=readings,
                )
                self._workers[worker_id] = existing
                _log(
                    f"worker {worker_id} registered (group={worker_group!r}, slots={raw_cap}, gpus={gpus}, "
                    f"cpu_memory_mib={cpu_memory_mib})"
                )
            else:
                existing.worker_group = worker_group
                existing.slot_capacity = raw_cap
                existing.gpus = gpus
                existing.cpu_memory_mib = cpu_memory_mib
                existing.last_seen = now
                existing.readings = readings
            self._schedule_cv.notify_all()
        return {"ok": True, "worker_id": worker_id, "worker_group": worker_group, "slot_capacity": raw_cap}

    def poll_worker(self, worker_id: str, wait_s: float = 20.0, max_batch: int = 32) -> dict[str, Any]:
        with self._lock:
            worker = self._workers.get(worker_id)
            if worker is None:
                raise KeyError(worker_id)
            worker.last_seen = time.monotonic()
            cmd_queue = worker.cmd_queue
        clamped_wait = max(0.0, min(60.0, float(wait_s)))
        batch_limit = max(1, min(128, int(max_batch)))
        cmds: list[dict[str, Any]] = []
        if not self._closed.is_set():
            try:
                first = cmd_queue.get(timeout=clamped_wait)
                if first is not None:
                    cmds.append(first)
                    while len(cmds) < batch_limit:
                        try:
                            nxt = cmd_queue.get_nowait()
                        except queue.Empty:
                            break
                        if nxt is None:
                            break
                        cmds.append(nxt)
            except queue.Empty:
                pass
        with self._lock:
            live_worker = self._workers.get(worker_id)
            if live_worker is not worker:
                raise KeyError(worker_id)
            live_worker.last_seen = time.monotonic()
            # A timed-out command may still be in the queue. Don't start it after its caller gave up.
            cmds = [
                cmd
                for cmd in cmds
                if (pending := self._pending_cmds.get(cmd["cmd_id"])) is not None
                and pending.deadline > live_worker.last_seen
                and not pending.event.is_set()
            ]
        return {"cmd": cmds[0] if cmds else None, "cmds": cmds}

    def _drain_worker_cmds_locked(self, worker: _WorkerRecord, batch_limit: int) -> list[dict[str, Any]]:
        cmds: list[dict[str, Any]] = []
        while len(cmds) < batch_limit:
            try:
                nxt = worker.cmd_queue.get_nowait()
            except queue.Empty:
                break
            if nxt is None:
                break
            cmds.append(nxt)
        now = time.monotonic()
        worker.last_seen = now
        return [
            cmd
            for cmd in cmds
            if (pending := self._pending_cmds.get(cmd["cmd_id"])) is not None
            and pending.deadline > now
            and not pending.event.is_set()
        ]

    async def poll_worker_async(self, worker_id: str, wait_s: float = 20.0, max_batch: int = 32) -> dict[str, Any]:
        """Non-blocking coroutine variant of ``poll_worker`` (zero OS threads parked per waiting worker)."""
        clamped_wait = max(0.0, min(60.0, float(wait_s)))
        batch_limit = max(1, min(128, int(max_batch)))
        loop = asyncio.get_running_loop()
        ev = asyncio.Event()
        waiter = (loop, ev)
        with self._lock:
            worker = self._workers.get(worker_id)
            if worker is None:
                raise KeyError(worker_id)
            worker.last_seen = time.monotonic()
            cmds = self._drain_worker_cmds_locked(worker, batch_limit)
            if cmds or clamped_wait <= 0.0 or self._closed.is_set():
                return {"cmd": cmds[0] if cmds else None, "cmds": cmds}
            worker.poll_waiters.append(waiter)
        try:
            deadline = time.monotonic() + clamped_wait
            while not self._closed.is_set():
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    break
                ev.clear()
                with self._lock:
                    live_worker = self._workers.get(worker_id)
                    if live_worker is not worker:
                        raise KeyError(worker_id)
                    cmds = self._drain_worker_cmds_locked(live_worker, batch_limit)
                    if cmds:
                        return {"cmd": cmds[0], "cmds": cmds}
                try:
                    await asyncio.wait_for(ev.wait(), timeout=remaining)
                except TimeoutError:
                    break
            with self._lock:
                live_worker = self._workers.get(worker_id)
                if live_worker is not worker:
                    raise KeyError(worker_id)
                cmds = self._drain_worker_cmds_locked(live_worker, batch_limit)
            return {"cmd": cmds[0] if cmds else None, "cmds": cmds}
        finally:
            with self._lock:
                try:
                    worker.poll_waiters.remove(waiter)
                except ValueError:
                    pass

    def reply_worker(self, body: dict[str, Any]) -> dict[str, Any]:
        cmd_id = str(body.get("cmd_id") or "").strip()
        if not cmd_id:
            raise ValueError("cmd_id is required")
        result = body.get("result")
        if not isinstance(result, dict) or not isinstance(result.get("ok"), bool):
            # A malformed reply is not a failed open with confirmed cleanup. Leave it pending.
            raise ValueError("worker reply requires a boolean ok")
        with self._lock:
            pending = self._pending_cmds.get(cmd_id)
            if pending is None:
                raise KeyError(cmd_id)
            if (
                pending.op == "open"
                and result["ok"]
                and (result.get("sim_id") != pending.sim_id or result.get("slot") != pending.slot)
            ):
                raise ValueError("open reply does not match the assigned simulator and slot")
            if pending.event.is_set():
                if pending.result != result:
                    raise ValueError("conflicting duplicate worker reply")
                return {"ok": True}
            worker = self._workers.get(pending.worker_id)
            if worker is not None:
                worker.last_seen = time.monotonic()
            pending.result = result
            pending.notify()
            if pending.call_late:
                self._pending_cmds.pop(cmd_id, None)
                if pending.sim_id is not None:
                    sess = self._sessions.get(pending.sim_id)
                    if sess is not None:
                        sess.inflight_calls = max(0, sess.inflight_calls - 1)
                        if sess.state == "ready":
                            sess.last_activity = time.monotonic()
                        if sess.inflight_calls == 0 and sess.state == "releasing":
                            self._schedule_cv.notify_all()
                    # Identity comes from the command, not the session record, which may already be purged.
                    if worker is not None:
                        self._close_unconfirmed_if_idle_locked(worker, pending.slot, pending.sim_id)
            if pending.quarantined:
                self._pending_cmds.pop(cmd_id, None)
                if worker is not None and worker.quarantined.get(pending.slot) == cmd_id:
                    if pending.op == "open" and result.get("ok"):
                        self._start_close_locked(worker, pending.slot, pending.sim_id, cmd_id)
                    elif _cleanup_confirmed(pending.op, result):
                        self._clear_quarantine_locked(worker, pending.slot)
                        _log(f"worker {pending.worker_id} slot {pending.slot} reconciled ({pending.op} replied late)")
                        self._schedule_cv.notify_all()
                    else:
                        _log(
                            f"worker {pending.worker_id} slot {pending.slot} stays quarantined: "
                            f"late {pending.op} did not confirm cleanup ({result.get('error')})"
                        )
        return {"ok": True}

    def _clear_quarantine_locked(self, worker: _WorkerRecord, slot: int) -> None:
        """Clear a quarantined slot and release any GPU/CPU memory held for its timed-out simulator."""
        worker.quarantined.pop(slot, None)
        worker.cleanup.pop(slot, None)
        sim_id = worker.quarantined_sims.pop(slot, None)
        if sim_id is not None:
            worker.gpu_held.pop(sim_id, None)
            worker.cpu_held.pop(sim_id, None)

    def _late_call_ids_locked(self, worker_id: str, slot: int, sim_id: str | None) -> list[str]:
        """Unanswered EAI HTTP commands of ``sim_id`` the worker may still run on ``slot``."""
        return [
            p.cmd_id
            for p in self._pending_cmds.values()
            if p.op == "http" and p.worker_id == worker_id and p.slot == slot and (sim_id is None or p.sim_id == sim_id)
        ]

    def _close_unconfirmed_if_idle_locked(self, worker: _WorkerRecord, slot: int, sim_id: str | None) -> None:
        """Close a released trial's simulator kept by an unconfirmed release once none of its moves still runs."""
        marker = worker.quarantined.get(slot)
        if (
            sim_id is None
            or marker not in (f"unconfirmed-release-{sim_id}", f"unconfirmed-close-{sim_id}")
            or worker.quarantined_sims.get(slot) != sim_id
            or self._late_call_ids_locked(worker.worker_id, slot, sim_id)
        ):
            return
        self._start_close_locked(worker, slot, sim_id, marker)

    def _start_close_locked(self, worker: _WorkerRecord, slot: int, sim_id: str | None, marker: str) -> None:
        # A late reply and the periodic probe must never launch overlapping cleanup of the same lease.
        cleanup = worker.cleanup.get(slot)
        if sim_id is None or (cleanup and cleanup.marker == marker and cleanup.running):
            return
        worker.cleanup[slot] = _SlotCleanup(marker, time.monotonic() + self.cleanup_probe_s, running=True)
        threading.Thread(
            target=self._reconcile_late_open,
            args=(worker, slot, sim_id, marker),
            name=f"sim-broker-reconcile-move-{slot}",
            daemon=True,
        ).start()

    def _dispatch_begin(
        self,
        worker_id: str,
        op: str,
        slot: int,
        payload: dict[str, Any],
        *,
        timeout: float,
        expected_worker: _WorkerRecord | None = None,
        expected_quarantine_cmd: str | None = None,
        async_waiter: tuple[asyncio.AbstractEventLoop, asyncio.Event] | None = None,
    ) -> tuple[_PendingCmd | None, _WorkerRecord | None, dict[str, Any] | None]:
        cmd_id = uuid.uuid4().hex
        pending = _PendingCmd(
            cmd_id=cmd_id,
            worker_id=worker_id,
            op=op,
            slot=slot,
            async_waiter=async_waiter,
            sim_id=payload.get("sim_id"),
            deadline=time.monotonic() + max(0.1, float(timeout)),
        )
        with self._lock:
            worker = self._workers.get(worker_id)
            if worker is None or (expected_worker is not None and worker is not expected_worker):
                return (
                    None,
                    None,
                    {"ok": False, "error": f"worker {worker_id} is no longer registered", "infra_error": True},
                )
            if expected_quarantine_cmd is not None and worker.quarantined.get(slot) != expected_quarantine_cmd:
                return None, None, {"ok": False, "error": f"slot {slot} quarantine changed", "infra_error": True}
            if op == "open":
                # Release can reclaim an executor-queued reservation. Check ownership and commit
                # the dispatch under the same lock as enqueue so a stale open cannot reach a reused slot.
                session = self._sessions.get(pending.sim_id or "")
                if (
                    session is None
                    or session.state != "starting"
                    or session.release_requested
                    or session.worker_id != worker_id
                    or (session.worker_ref is not None and worker is not session.worker_ref)
                    or worker.active_slots.get(slot) != session.id
                    or self._closed.is_set()
                ):
                    return None, None, {"ok": False, "error": "open reservation no longer active", "infra_error": True}
                session.open_dispatched = True
            self._pending_cmds[cmd_id] = pending
            worker.enqueue({"cmd_id": cmd_id, "op": op, "slot": slot, "payload": payload})
        return pending, worker, None

    def _dispatch_finish(
        self,
        pending: _PendingCmd,
        worker: _WorkerRecord,
        replied: bool,
        *,
        timeout: float,
        expected_worker: _WorkerRecord | None = None,
        expected_quarantine_cmd: str | None = None,
    ) -> dict[str, Any]:
        worker_id, op, slot, cmd_id = pending.worker_id, pending.op, pending.slot, pending.cmd_id
        with self._lock:
            replied = replied or pending.event.is_set()  # a reply that raced the timeout still counts
            if not replied and op in ("open", "release", "close") and not self._closed.is_set():
                live = self._workers.get(worker_id)
                # Ownership must still match *after* the wait. A stale close timeout must not
                # overwrite a later trial's quarantine or charge its memory to the wrong lease.
                if live is worker and (
                    expected_quarantine_cmd is None or live.quarantined.get(slot) == expected_quarantine_cmd
                ):
                    pending.quarantined = True
                    live.quarantined[slot] = cmd_id
                    if pending.sim_id is not None:
                        live.quarantined_sims[slot] = pending.sim_id
                    _log(f"worker {worker_id} slot {slot} quarantined: {op} of {pending.sim_id} timed out")
                    self._schedule_cv.notify_all()
            if not replied and op == "http" and not self._closed.is_set():
                live = self._workers.get(worker_id)
                if live is not None and (expected_worker is None or live is expected_worker):
                    # Keep inflight_calls held until the worker finishes this slow call and replies. The agent never
                    # sees this call's result: the trial is invalid, latched before a late reply can free a release.
                    pending.call_late = True
                    sess = self._sessions.get(pending.sim_id or "")
                    if sess is not None and sess.trial_infra_error is None:
                        sess.trial_infra_error = f"worker {worker_id} did not reply to {op} within {timeout:.1f}s"
            if not pending.quarantined and not pending.call_late:
                self._pending_cmds.pop(cmd_id, None)
        if not replied:
            return {
                "ok": False,
                "error": f"worker {worker_id} did not reply to {op} within {timeout:.1f}s",
                "infra_error": True,
                "_call_late": pending.call_late,
                "_timed_out": True,
            }
        return pending.result or {"ok": False, "error": "empty worker reply", "infra_error": True}

    def _dispatch(
        self,
        worker_id: str,
        op: str,
        slot: int,
        payload: dict[str, Any],
        *,
        timeout: float,
        expected_worker: _WorkerRecord | None = None,
        expected_quarantine_cmd: str | None = None,
    ) -> dict[str, Any]:
        pending, worker, err = self._dispatch_begin(
            worker_id,
            op,
            slot,
            payload,
            timeout=timeout,
            expected_worker=expected_worker,
            expected_quarantine_cmd=expected_quarantine_cmd,
        )
        if err is not None or pending is None or worker is None:
            return err or {"ok": False, "error": "dispatch failed", "infra_error": True}
        replied = pending.event.wait(timeout=max(0.1, float(timeout)))
        return self._dispatch_finish(
            pending,
            worker,
            replied,
            timeout=timeout,
            expected_worker=expected_worker,
            expected_quarantine_cmd=expected_quarantine_cmd,
        )

    async def _dispatch_async(
        self,
        worker_id: str,
        op: str,
        slot: int,
        payload: dict[str, Any],
        *,
        timeout: float,
        expected_worker: _WorkerRecord | None = None,
        expected_quarantine_cmd: str | None = None,
    ) -> dict[str, Any]:
        loop = asyncio.get_running_loop()
        ev = asyncio.Event()
        pending, worker, err = self._dispatch_begin(
            worker_id,
            op,
            slot,
            payload,
            timeout=timeout,
            expected_worker=expected_worker,
            expected_quarantine_cmd=expected_quarantine_cmd,
            async_waiter=(loop, ev),
        )
        if err is not None or pending is None or worker is None:
            return err or {"ok": False, "error": "dispatch failed", "infra_error": True}
        try:
            await asyncio.wait_for(ev.wait(), timeout=max(0.1, float(timeout)))
            replied = True
        except TimeoutError:
            replied = False
        return self._dispatch_finish(
            pending,
            worker,
            replied,
            timeout=timeout,
            expected_worker=expected_worker,
            expected_quarantine_cmd=expected_quarantine_cmd,
        )

    def _reconcile_late_open(self, worker_ref: _WorkerRecord, slot: int, sim_id: str | None, cmd_id: str) -> None:
        """Close the simulator a timed-out open started after all, then free its quarantined slot and memory."""
        reply = self._dispatch(
            worker_ref.worker_id,
            "close",
            slot,
            {"sim_id": sim_id},
            timeout=60.0,
            expected_worker=worker_ref,
            expected_quarantine_cmd=cmd_id,
        )
        with self._lock:
            worker = self._workers.get(worker_ref.worker_id)
            if worker is not worker_ref or worker.quarantined.get(slot) != cmd_id:
                return
            if cleanup := worker.cleanup.get(slot):
                cleanup.running = False
            if _cleanup_confirmed("close", reply):
                self._clear_quarantine_locked(worker, slot)
                self._schedule_cv.notify_all()
            else:
                _log(
                    f"worker {worker_ref.worker_id} slot {slot} stays quarantined: "
                    f"reconcile close did not confirm cleanup ({reply.get('error')})"
                )

    # ------------------------------------------------------------------
    # Client simulator lifecycle & MCP plane
    # ------------------------------------------------------------------

    def create_simulator(self, body: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(body, dict):
            raise ValueError("request body must be a JSON object")
        worker_group = str(body.get("worker_group") or "").strip()
        task_name = str(body.get("task_name") or "").strip()
        task_archive_b64 = body.get("task_archive_b64")
        if task_archive_b64 is not None and not isinstance(task_archive_b64, str):
            raise ValueError("task_archive_b64 must be a base64 string when provided")
        if not task_name and not task_archive_b64:
            raise ValueError("task_name or task_archive_b64 is required")
        parameters = body.get("parameters")
        if parameters is not None and not isinstance(parameters, dict):
            raise ValueError("parameters must be a JSON object when provided")

        wall_seconds = float(body.get("wall_seconds") or 3600.0)
        on_release_timeout = float(body.get("on_release_timeout") or 600.0)
        if wall_seconds <= 0 or on_release_timeout <= 0:
            raise ValueError("wall_seconds and on_release_timeout must be positive")

        raw_mib = body.get("gpu_memory_mib")
        gpu_memory_mib: int | None
        if raw_mib is None or raw_mib == 0:
            gpu_memory_mib = None
        elif isinstance(raw_mib, bool) or not isinstance(raw_mib, int) or raw_mib < 0:
            raise ValueError(f"gpu_memory_mib must be a non-negative integer or null, got {raw_mib!r}")
        else:
            gpu_memory_mib = raw_mib
        cpu_memory_mib = body.get("cpu_memory_mib")
        check_cpu_memory_mib(cpu_memory_mib)
        open_timeout_s = body.get("open_timeout_s")
        if open_timeout_s is not None:
            open_timeout_s = float(open_timeout_s)
            if open_timeout_s <= 0:
                raise ValueError("open_timeout_s must be positive")
        trial_controls = body.get("trial_controls")
        if trial_controls is not None and not (
            isinstance(trial_controls, dict)
            and all(isinstance(k, str) and isinstance(v, str) for k, v in trial_controls.items())
        ):
            raise ValueError("trial_controls must map environment variable names to strings")
        simulator_sha = body.get("simulator_sha256")
        if simulator_sha is not None and not isinstance(simulator_sha, str):
            raise ValueError("simulator_sha256 must be a string when provided")
        graded_in_sandbox = body.get("graded_in_sandbox", False)
        if not isinstance(graded_in_sandbox, bool):
            raise ValueError("graded_in_sandbox must be a boolean")
        primary_reward = body.get("primary_reward")
        if primary_reward is not None:
            if not isinstance(primary_reward, str) or not primary_reward.strip():
                raise ValueError("primary_reward must be a non-empty string when provided")
            primary_reward = primary_reward.strip()
            if primary_reward == "infra_error":
                raise ValueError("infra_error is a validity flag, not a primary reward")

        archive_sha = (
            hashlib.sha256(task_archive_b64.encode("ascii")).hexdigest() if task_archive_b64 is not None else None
        )
        idempotency_key_raw = body.get("idempotency_key")
        idempotency_key = str(idempotency_key_raw).strip() if idempotency_key_raw is not None else ""
        fingerprint = json.dumps(
            {
                "worker_group": worker_group,
                "task_name": task_name,
                "parameters": parameters,
                "wall_seconds": wall_seconds,
                "on_release_timeout": on_release_timeout,
                "gpu_memory_mib": gpu_memory_mib,
                "cpu_memory_mib": cpu_memory_mib,
                "open_timeout_s": open_timeout_s,
                "archive_sha256": archive_sha,
                "trial_controls": trial_controls,
                "simulator_sha256": simulator_sha,
                "graded_in_sandbox": graded_in_sandbox,
                "primary_reward": primary_reward,
            },
            sort_keys=True,
            separators=(",", ":"),
        )

        session = _SessionRecord(
            id=uuid.uuid4().hex[:12],
            worker_group=worker_group,
            task_name=task_name,
            task_archive_b64=task_archive_b64,
            parameters=parameters,
            wall_seconds=wall_seconds,
            on_release_timeout=on_release_timeout,
            gpu_memory_mib=gpu_memory_mib,
            cpu_memory_mib=cpu_memory_mib,
            open_timeout_s=open_timeout_s,
            trial_controls=trial_controls or None,
            simulator_sha256=simulator_sha,
            graded_in_sandbox=graded_in_sandbox,
            primary_reward=primary_reward,
        )
        now = time.monotonic()
        with self._lock:
            if idempotency_key:
                # Prune idempotency entries older than 1 hour.
                if len(self._idempotency) > 4096:
                    cutoff = now - 3600.0
                    stale = [k for k, (_, _, ts) in self._idempotency.items() if ts < cutoff]
                    for k in stale:
                        self._idempotency.pop(k, None)
                existing = self._idempotency.get(idempotency_key)
                if existing is not None:
                    prev_fp, prev_id, _ = existing
                    if prev_fp != fingerprint:
                        raise ValueError(
                            f"idempotency_key {idempotency_key!r} reused with different request parameters"
                        )
                    prev_sess = self._sessions.get(prev_id)
                    return {"id": prev_id, "state": prev_sess.state if prev_sess is not None else "released"}
                self._idempotency[idempotency_key] = (fingerprint, session.id, now)
            self._sessions[session.id] = session
            self._waiting.append(session.id)
            self._stats["acquired"] += 1
            self._schedule_cv.notify_all()
        return {"id": session.id, "state": "waiting"}

    def get_simulator(self, sim_id: str) -> dict[str, Any]:
        with self._lock:
            session = self._sessions.get(sim_id)
            if session is None:
                raise KeyError(sim_id)
            if session.state == "ready":  # a status query is the client's heartbeat
                session.last_activity = time.monotonic()
            return session.public_view()

    def _idle_limit(self, session: _SessionRecord) -> float:
        """How long a ready session may go without a call: never less than its episode plus its boot."""
        return max(
            self.session_idle_ttl_s,
            float(session.wall_seconds or 0.0) + float(session.open_timeout_s or self.open_timeout_s or 0.0),
        )

    def _prepare_forward_http(
        self,
        sim_id: str,
        *,
        method: str,
        subpath: str,
        headers: dict[str, str],
        body: bytes,
        query: str = "",
    ) -> tuple[
        tuple[int, dict[str, str], bytes] | None,
        tuple[str, int, dict[str, Any], float] | None,
    ]:
        """Validate and admit one pure-EAI HTTP call under ``self._lock``."""
        if not is_safe_http_subpath(subpath):
            return (400, {"Content-Type": "application/json"}, b'{"error":"invalid simulator subpath"}'), None
        lower_hdrs = {k.lower(): v for k, v in headers.items()}
        action_seq: int | None = None
        raw_seq = (lower_hdrs.get(ACTION_SEQ_HEADER.lower()) or "").strip()
        if raw_seq and method.upper() == "POST" and subpath in ("/submit", "/finish"):
            try:
                action_seq = int(raw_seq)
                if action_seq <= 0:
                    raise ValueError("non-positive")
            except ValueError:
                return (
                    400,
                    {"Content-Type": "application/json"},
                    b'{"error":"X-SimPool-Action-Seq must be a positive integer"}',
                ), None

        with self._lock:
            session = self._sessions.get(sim_id)
            if session is None:
                raise KeyError(sim_id)
            if session.trial_infra_error:
                return (
                    409,
                    {"Content-Type": "application/json"},
                    json.dumps(
                        {
                            "error": "trial invalid",
                            "error_code": session.error_code or "EAI_INFRA_ERROR",
                            "infra_error": True,
                            "retryable": False,
                        }
                    ).encode("utf-8"),
                ), None
            if (
                session.release_requested
                or session.state != "ready"
                or session.worker_id is None
                or session.slot is None
            ):
                return (
                    409,
                    {"Content-Type": "application/json"},
                    json.dumps(
                        {
                            "error": f"simulator {sim_id} is not ready (state={session.state})",
                            "state": session.state,
                            "infra_error": session.infra_error,
                        }
                    ).encode("utf-8"),
                ), None
            # Single-execution idempotency guard: a timed-out mutating call retried with the same or older sequence
            # number must never issue a second cmd_id or physically re-execute a robot action.
            if action_seq is not None:
                if action_seq <= session.last_action_seq or action_seq in session.seen_action_seqs:
                    return (
                        409,
                        {"Content-Type": "application/json"},
                        json.dumps(
                            {
                                "error": f"duplicate or stale action sequence {action_seq} (last={session.last_action_seq})",
                                "error_code": "EAI_DUPLICATE_ACTION",
                                "retryable": False,
                            }
                        ).encode("utf-8"),
                    ), None
                session.last_action_seq = action_seq
                session.seen_action_seqs.add(action_seq)

            worker_id = session.worker_id
            slot = session.slot
            now_call = time.monotonic()
            session.last_activity = now_call
            session.call_deadline = max(session.call_deadline, now_call + self.call_timeout_s)
            session.inflight_calls += 1
            self._stats["http_calls"] += 1

        fwd_headers = {k: v for k, v in lower_hdrs.items() if k in _FORWARDED_REQ_HEADERS}
        payload = {
            "sim_id": sim_id,
            "method": method.upper(),
            "path": subpath,
            "query": query,
            "headers": fwd_headers,
            "body_b64": base64.b64encode(body).decode("ascii"),
        }
        return None, (worker_id, slot, payload, self.call_timeout_s)

    def _complete_forward_http(self, sim_id: str, reply: dict[str, Any]) -> tuple[int, dict[str, str], bytes]:
        error_code: str | None = None
        with self._lock:
            live = self._sessions.get(sim_id)
            if live is not None:
                # Latch an infrastructure failure under the same lock, before the decrement can let a waiting
                # release publish. Keep provisional failures separate until the official verdict arrives.
                if not reply.get("ok") and bool(reply.get("infra_error", True)) and live.trial_infra_error is None:
                    failure = str(reply.get("error") or "worker HTTP dispatch failed")
                    if reply.get("simulator_disconnect") is True:
                        live.simulator_disconnect = failure
                    elif reply.get("simulator_call_error") is True:
                        live.simulator_call_error = failure
                    else:
                        live.trial_infra_error = failure
                        if reply.get("error_code") in ("EAI_INFRA_ERROR", "EAI_PROTOCOL_ERROR"):
                            live.error_code = reply["error_code"]
                error_code = live.error_code
                if not reply.get("_call_late"):  # a late call keeps its count until it replies (reply_worker)
                    live.inflight_calls = max(0, live.inflight_calls - 1)
                    if live.state == "ready":
                        live.last_activity = time.monotonic()
                    if live.inflight_calls == 0 and live.state == "releasing":
                        self._schedule_cv.notify_all()

        if not reply.get("ok"):
            err_doc = {
                "error": str(reply.get("error") or "worker HTTP dispatch failed"),
                "infra_error": bool(reply.get("infra_error", True)),
                **({"error_code": error_code, "retryable": False} if error_code else {}),
            }
            return 502, {"Content-Type": "application/json"}, json.dumps(err_doc).encode("utf-8")
        resp_headers = {
            str(k): str(v) for k, v in (reply.get("headers") or {}).items() if str(k).lower() in _FORWARDED_RESP_HEADERS
        }
        return int(reply.get("status", 200)), resp_headers, reply_body_bytes(reply)

    def forward_http(
        self,
        sim_id: str,
        *,
        method: str,
        subpath: str,
        headers: dict[str, str],
        body: bytes,
        query: str = "",
    ) -> tuple[int, dict[str, str], bytes]:
        """Forward one pure-EAI HTTP request (``/spec``, ``/observe``, ``/submit``, etc.) to the slot's worker."""
        immediate, work = self._prepare_forward_http(
            sim_id, method=method, subpath=subpath, headers=headers, body=body, query=query
        )
        if immediate is not None or work is None:
            return immediate or (502, {"Content-Type": "application/json"}, b'{"error":"dispatch rejected"}')
        worker_id, slot, payload, timeout = work
        reply: dict[str, Any] = {}
        try:
            reply = self._dispatch(worker_id, "http", slot, payload, timeout=timeout)
        finally:
            result = self._complete_forward_http(sim_id, reply)
        return result

    async def forward_http_async(
        self,
        sim_id: str,
        *,
        method: str,
        subpath: str,
        headers: dict[str, str],
        body: bytes,
        query: str = "",
    ) -> tuple[int, dict[str, str], bytes]:
        """Non-blocking coroutine variant of ``forward_http`` (zero OS threads parked during robot calls)."""
        immediate, work = self._prepare_forward_http(
            sim_id, method=method, subpath=subpath, headers=headers, body=body, query=query
        )
        if immediate is not None or work is None:
            return immediate or (502, {"Content-Type": "application/json"}, b'{"error":"dispatch rejected"}')
        worker_id, slot, payload, timeout = work
        reply: dict[str, Any] = {}
        try:
            reply = await self._dispatch_async(worker_id, "http", slot, payload, timeout=timeout)
        finally:
            result = self._complete_forward_http(sim_id, reply)
        return result

    def release_simulator(self, sim_id: str) -> dict[str, Any]:
        with self._lock:
            session = self._sessions.get(sim_id)
            if session is None:
                raise KeyError(sim_id)
            session.release_requested = True
            if session.state == "waiting" or (session.state == "starting" and not session.open_dispatched):
                if sim_id in self._waiting:
                    self._waiting.remove(sim_id)
                # No open has reached the worker: do not wait for boot or dispatch a release.
                self._free_slot_locked(session)
                self._schedule_cv.notify_all()
                session.task_archive_b64 = None
                session.state = "released"
                session.ended_at = time.monotonic()
                session.open_done.set()
                self._stats["released"] += 1
                return {"id": session.id, "state": "released", "result": None}
            if session.state in ("released", "failed"):
                return {
                    "id": session.id,
                    "state": session.state,
                    "result": session.result,
                    "error": session.error,
                }
            was_starting = session.state == "starting"

        if was_starting:
            session.open_done.wait(timeout=(session.open_timeout_s or self.open_timeout_s) + 5.0)
            with self._lock:
                if session.state in ("released", "failed"):
                    return {
                        "id": session.id,
                        "state": session.state,
                        "result": session.result,
                        "error": session.error,
                    }

        return self._do_release(session, op="release")

    def _do_release(self, session: _SessionRecord, *, op: str, reason: str | None = None) -> dict[str, Any]:
        with session.release_lock:
            with self._lock:
                if session.state in ("released", "failed"):
                    return {
                        "id": session.id,
                        "state": session.state,
                        "result": session.result,
                        "error": session.error,
                    }
                worker_id = session.worker_id
                slot = session.slot
                worker_ref = self._workers.get(worker_id) if worker_id is not None else None
                session.state = "releasing"
                # Wait for any in-flight MCP move until its tracked deadline before starting the grading clock.
                # No separate 480s cutoff: sim_broker_client.release() allows time for both the move deadline and grading.
                last_probe_at = 0.0
                while session.inflight_calls > 0 and not self._closed.is_set():
                    if session.state in ("released", "failed"):
                        break
                    if worker_ref is not None and self._workers.get(worker_id or "") is not worker_ref:
                        break
                    now_wait = time.monotonic()
                    active_deadlines = [
                        p.deadline
                        for p in self._pending_cmds.values()
                        if p.sim_id == session.id and p.op == "http" and p.deadline > 0
                    ]
                    move_deadline = max([session.call_deadline, *active_deadlines])
                    if move_deadline <= 0:
                        move_deadline = now_wait + self.call_timeout_s
                    remaining = move_deadline - now_wait
                    if remaining <= 0:
                        break
                    if (
                        not session.reconciling_calls
                        and (now_wait - last_probe_at) >= 2.0
                        and worker_ref is not None
                        and slot is not None
                    ):
                        late_ids = [
                            p.cmd_id
                            for p in self._pending_cmds.values()
                            if p.sim_id == session.id and p.call_late and p.worker_id == worker_id
                        ]
                        if late_ids and len(late_ids) == session.inflight_calls:
                            last_probe_at = now_wait
                            session.reconciling_calls = True
                            threading.Thread(
                                target=self._reconcile_late_calls,
                                args=(worker_ref, session, slot, late_ids),
                                name=f"sim-broker-reconcile-mcp-{session.id[:8]}",
                                daemon=True,
                            ).start()
                    self._schedule_cv.wait(timeout=min(remaining, 0.5))
                if session.state in ("released", "failed"):
                    return {
                        "id": session.id,
                        "state": session.state,
                        "result": session.result,
                        "error": session.error,
                    }
                move_unresolved = session.inflight_calls > 0
                if move_unresolved and session.trial_infra_error is None:
                    session.trial_infra_error = "in-flight MCP move did not complete before its deadline"
                if worker_ref is not None and self._workers.get(worker_id or "") is not worker_ref:
                    worker_id = None
                    slot = None
                    worker_ref = None
                timeout_s = session.on_release_timeout + RELEASE_GRADING_MARGIN_S if op == "release" else 30.0
                on_release_timeout = session.on_release_timeout

            reply: dict[str, Any]
            if move_unresolved:
                # Move is still holding the worker's slot lock at its deadline: mark trial invalid immediately
                # instead of letting a blocked release eat the grading clock; quarantine slot until move replies.
                reply = {
                    "ok": False,
                    "error": session.trial_infra_error or "in-flight MCP move unresolved at deadline",
                    "infra_error": True,
                    "result": None,
                }
            elif worker_id is not None and slot is not None:
                reply = self._dispatch(
                    worker_id,
                    op,
                    slot,
                    {"sim_id": session.id, "on_release_timeout": on_release_timeout},
                    timeout=timeout_s,
                    expected_worker=worker_ref,
                )
            else:
                reply = {"ok": True, "result": None}

            now = time.monotonic()
            with self._lock:
                # If the reaper already committed a terminal state (e.g. worker lost -> failed) while _dispatch
                # waited, preserve that immutable terminal verdict instead of overwriting it.
                if session.state in ("released", "failed"):
                    self._free_slot_locked(session)
                    self._schedule_cv.notify_all()
                    return {
                        "id": session.id,
                        "state": session.state,
                        "result": session.result,
                        "error": session.error,
                    }
                if (
                    worker_ref is not None
                    and slot is not None
                    and self._workers.get(worker_id or "") is worker_ref
                    and not reply.get("_timed_out")
                    and not _cleanup_confirmed(op, reply)
                ):
                    # On-time release/close failed without confirmed teardown (or move still unresolved):
                    # quarantine slot & retain memory until worker cleanup or reap.
                    worker_ref.quarantined.setdefault(slot, f"unconfirmed-{op}-{session.id}")
                    worker_ref.quarantined_sims[slot] = session.id
                    # A late move may have replied while no lock was held above: close at once if none still runs.
                    self._close_unconfirmed_if_idle_locked(worker_ref, slot, session.id)
                self._free_slot_locked(session)
                # Separate trial validity from model performance: if an unresolved MCP infrastructure error
                # occurred during the episode, stamp infra_error=1 once before publishing the immutable verdict.
                published_result = reply.get("result")
                trial_err = session.trial_infra_error
                # A confirmed agent-call crash can surface as a disconnect or HTTP 500.
                # This must never clear a separate broker failure or a lost worker reply.
                confirmed_crash = reply.get("ok") and reply.get("sim_crashed_on_call") is True
                if not trial_err and not confirmed_crash:
                    trial_err = session.simulator_disconnect
                    if not trial_err and not (reply.get("ok") and reply.get("simulator_call_resolved") is True):
                        trial_err = session.simulator_call_error
                if trial_err and op == "release":
                    published_result = _mark_result_infra_error(published_result, trial_err, session.primary_reward)
                    session.infra_error = True
                elif _is_native_payload(published_result) and (bad := _invalid_native_reason(published_result)):
                    # The worker's own fail-closed status must also reach the sandbox grader: drop the verdict archive.
                    published_result = _without_verdict_artifacts(published_result, bad)
                session.result = published_result
                if reason:
                    session.error = reason
                elif trial_err:
                    session.error = trial_err
                elif not reply.get("ok"):
                    session.error = str(reply.get("error") or f"worker {op} failed")
                    session.infra_error = bool(reply.get("infra_error", False))
                session.state = "released"
                session.ended_at = now
                self._stats["released"] += 1
                self._schedule_cv.notify_all()
                return {
                    "id": session.id,
                    "state": session.state,
                    "result": session.result,
                    "error": session.error,
                }

    def status(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            by_group: dict[str, dict[str, int]] = {}
            workers_out: list[dict[str, Any]] = []
            for worker in self._workers.values():
                grp = by_group.setdefault(
                    worker.worker_group,
                    {"workers": 0, "slots_total": 0, "slots_used": 0, "waiting": 0},
                )
                grp["workers"] += 1
                grp["slots_total"] += worker.slot_capacity
                grp["slots_used"] += len(worker.active_slots)
                workers_out.append(
                    {
                        "worker_id": worker.worker_id,
                        "worker_group": worker.worker_group,
                        "slot_capacity": worker.slot_capacity,
                        "slots_used": len(worker.active_slots),
                        "active_slots": dict(worker.active_slots),
                        "gpus": worker.gpus,
                        "cpu_memory_mib": worker.cpu_memory_mib,
                        "declared_cpu_memory_mib": sum(worker.cpu_held.values()),
                        "seen_s_ago": round(max(0.0, now - worker.last_seen), 2),
                        "readings": worker.readings,
                    }
                )
            for sim_id in self._waiting:
                sess = self._sessions.get(sim_id)
                if sess is not None:
                    grp = by_group.setdefault(
                        sess.worker_group,
                        {"workers": 0, "slots_total": 0, "slots_used": 0, "waiting": 0},
                    )
                    grp["waiting"] += 1
            active_sessions = sum(1 for s in self._sessions.values() if s.state in ("starting", "ready", "releasing"))
            return {
                "ok": True,
                "by_group": by_group,
                "active_sessions": active_sessions,
                "waiting": len(self._waiting),
                "workers": workers_out,
                "stats": dict(self._stats),
            }

    def health(self) -> dict[str, Any]:
        with self._lock:
            active_sessions = sum(1 for s in self._sessions.values() if s.state in ("starting", "ready", "releasing"))
            return {
                "ok": True,
                "workers": len(self._workers),
                "active_sessions": active_sessions,
                "waiting": len(self._waiting),
            }

    # ------------------------------------------------------------------
    # Scheduler and reaper internals
    # ------------------------------------------------------------------

    def _free_slot_locked(self, session: _SessionRecord) -> None:
        if session.worker_id is None:
            return
        worker = self._workers.get(session.worker_id)
        if worker is not None:
            if session.slot is not None and worker.active_slots.get(session.slot) == session.id:
                del worker.active_slots[session.slot]
            if session.slot is not None and worker.quarantined_sims.get(session.slot) == session.id:
                # Keep GPU and CPU memory reserved while the timed-out simulator may still be running, until
                # its quarantined slot finishes reconciling or the worker is reaped.
                return
            worker.gpu_held.pop(session.id, None)
            worker.cpu_held.pop(session.id, None)

    def _select_placement_locked(
        self, session: _SessionRecord, now: float
    ) -> tuple[_WorkerRecord, int, int | None] | None:
        eligible = [
            w
            for w in self._workers.values()
            if w.worker_group == session.worker_group and (now - w.last_seen) <= self.worker_ttl_s
        ]
        eff_gpu_mib = _effective_gpu_memory_mib(session)
        candidates: list[tuple[float, int, str, _WorkerRecord, int, int | None]] = []
        for worker in eligible:
            free_slot = next(
                (
                    s
                    for s in range(worker.slot_capacity)
                    if s not in worker.active_slots and s not in worker.quarantined
                ),
                None,
            )
            if free_slot is None:
                continue
            try:
                check_cpu_memory_capacity(worker.cpu_memory_mib, list(worker.cpu_held.values()), session.cpu_memory_mib)
            except ValueError:
                continue
            if not worker.gpus:  # a worker without GPUs: its slots alone bound it
                load = len(worker.active_slots) / max(1, worker.slot_capacity)
                candidates.append((load, len(worker.active_slots), worker.worker_id, worker, free_slot, None))
                continue
            for gpu_idx, total_mib in sorted(worker.gpus.items()):
                try:
                    load = check_gpu_capacity(gpu_idx, total_mib, worker.reservations(gpu_idx), eff_gpu_mib)
                except ValueError:
                    continue
                candidates.append((load, len(worker.active_slots), worker.worker_id, worker, free_slot, gpu_idx))

        if candidates:
            _, _, _, worker, slot, gpu_idx = min(candidates, key=lambda c: (c[0], c[1], c[2]))
            return worker, slot, gpu_idx

        if eligible and session.cpu_memory_mib is not None:
            known_cpu = [w.cpu_memory_mib for w in eligible if w.cpu_memory_mib is not None]
            if known_cpu and len(known_cpu) == len(eligible) and session.cpu_memory_mib > max(known_cpu):
                raise ValueError(
                    f"requested cpu_memory_mib={session.cpu_memory_mib} exceeds the CPU memory of every worker "
                    f"of group {session.worker_group!r} ({max(known_cpu)} MiB)"
                )
        if eligible and eff_gpu_mib is not None and all(w.gpus for w in eligible):
            known_totals = [tot for w in eligible for tot in w.gpus.values() if tot is not None]
            if not known_totals:
                raise ValueError(
                    f"no GPU of its worker group reports its memory (effective gpu_memory_mib={eff_gpu_mib}): "
                    "only a request with effective gpu_memory_mib=None (whole-GPU) can be placed there"
                )
            if eff_gpu_mib > max(known_totals):
                raise ValueError(
                    f"requested gpu_memory_mib={eff_gpu_mib} exceeds largest GPU ({max(known_totals)} MiB)"
                )

        def _worker_can_ever_fit(worker: _WorkerRecord) -> bool:
            if session.cpu_memory_mib is not None and worker.cpu_memory_mib is not None:
                if session.cpu_memory_mib > worker.cpu_memory_mib:
                    return False
            if eff_gpu_mib is not None and worker.gpus:
                known_gpu = [tot for tot in worker.gpus.values() if tot is not None]
                if not known_gpu or eff_gpu_mib > max(known_gpu):
                    return False
            return True

        if eligible and not any(_worker_can_ever_fit(w) for w in eligible):
            raise ValueError(
                f"no single worker of group {session.worker_group!r} has enough combined capacity for "
                f"cpu_memory_mib={session.cpu_memory_mib} and gpu_memory_mib={eff_gpu_mib}"
            )
        return None

    def _scheduler_loop(self) -> None:
        while not self._closed.is_set():
            to_open: list[_SessionRecord] = []
            with self._schedule_cv:
                now = time.monotonic()
                blocked_groups: set[str] = set()
                for sim_id in list(self._waiting):
                    session = self._sessions.get(sim_id)
                    if session is None or session.state != "waiting":
                        self._waiting.remove(sim_id)
                        continue
                    try:
                        placement = self._select_placement_locked(session, now)
                        if session.worker_group in blocked_groups:
                            # FIFO within a group: a later request never overtakes a waiting one, but one that
                            # can never fit still fails at once.
                            continue
                    except ValueError as exc:
                        self._waiting.remove(sim_id)
                        session.state = "failed"
                        session.error = str(exc)
                        session.ended_at = now
                        session.open_done.set()
                        self._stats["failed"] += 1
                        continue
                    if placement is None:
                        blocked_groups.add(session.worker_group)
                        continue
                    worker, slot, gpu_idx = placement
                    self._waiting.remove(sim_id)
                    worker.active_slots[slot] = session.id
                    if gpu_idx is not None:  # unknown group with no gpu_memory_mib: whole GPU, as in the official pool
                        worker.gpu_held[session.id] = (gpu_idx, _effective_gpu_memory_mib(session))
                    if session.cpu_memory_mib is not None:
                        worker.cpu_held[session.id] = session.cpu_memory_mib
                    session.worker_id = worker.worker_id
                    session.worker_ref = worker
                    session.slot = slot
                    session.gpu = gpu_idx
                    session.state = "starting"
                    session.open_dispatched = False
                    session.started_at = now
                    session.last_activity = now
                    try:
                        # Submit under self._lock so rollback commits before any queued pool thread can enter
                        # _dispatch_begin's atomic state/slot guard (CPython enqueues before calling Thread.start).
                        self._open_pool.submit(self._open_session, session)
                        to_open.append(session)
                    except Exception as exc:  # noqa: BLE001
                        err = f"failed to dispatch session open: {type(exc).__name__}: {exc}"
                        _log(f"session {session.id}: {err}")
                        self._free_slot_locked(session)
                        session.state = "failed"
                        session.error = err
                        session.infra_error = True
                        session.error_code = "EAI_INFRA_ERROR"
                        session.result = _mark_result_infra_error(None, err, session.primary_reward)
                        session.ended_at = time.monotonic()
                        self._stats["failed"] += 1
                        session.open_done.set()
                        self._schedule_cv.notify_all()
                if not to_open and not self._closed.is_set():
                    self._schedule_cv.wait(timeout=1.0)

    def _open_session(self, session: _SessionRecord) -> None:
        assert session.worker_id is not None and session.slot is not None
        payload: dict[str, Any] = {
            "sim_id": session.id,
            "task_name": session.task_name,
            "task_archive_b64": session.task_archive_b64,
            "parameters": session.parameters,
            "wall_seconds": session.wall_seconds,
            "on_release_timeout": session.on_release_timeout,
            "gpu": session.gpu,
            "open_timeout_s": session.open_timeout_s or self.open_timeout_s,
            "trial_controls": session.trial_controls,
            "simulator_sha256": session.simulator_sha256,
            "graded_in_sandbox": session.graded_in_sandbox,
            "primary_reward": session.primary_reward,
        }
        # Drop large archive from memory once sent to the worker.
        session.task_archive_b64 = None
        need_release = False
        try:
            reply = self._dispatch(
                session.worker_id,
                "open",
                session.slot,
                payload,
                timeout=session.open_timeout_s or self.open_timeout_s,
            )
            now = time.monotonic()
            with self._lock:
                # Preserve any terminal state already committed by the reaper (e.g. worker lost during open).
                if session.state in ("released", "failed"):
                    self._free_slot_locked(session)
                    self._schedule_cv.notify_all()
                elif reply.get("ok"):
                    session.start_s = round(now - (session.started_at or now), 3)
                    session.last_activity = now
                    if session.release_requested:
                        session.state = "ready"
                        need_release = True
                    else:
                        session.state = "ready"
                        self._stats["ready"] += 1
                else:
                    worker = self._workers.get(session.worker_id)
                    if (
                        reply.get("teardown_ok") is False
                        and worker is not None
                        and worker.active_slots.get(session.slot) == session.id
                    ):
                        # A failed open is not proof that a previously occupied slot can be reused.
                        worker.quarantined[session.slot] = f"unconfirmed-open-{session.id}"
                        worker.quarantined_sims[session.slot] = session.id
                    self._free_slot_locked(session)
                    session.error = str(reply.get("error") or "worker failed to open simulator")
                    session.infra_error = bool(reply.get("infra_error", False))
                    session.state = "released" if session.release_requested else "failed"
                    session.ended_at = now
                    if session.state == "failed":
                        self._stats["failed"] += 1
                    else:
                        self._stats["released"] += 1
                    self._schedule_cv.notify_all()
        finally:
            session.open_done.set()

        if need_release:
            self._do_release(session, op="release")

    def _reaper_loop(self) -> None:
        while not self._closed.wait(self._reap_interval_s):
            now = time.monotonic()
            idle_sessions: list[_SessionRecord] = []
            with self._lock:
                # 1. Reap dead/preempted workers.
                dead_workers = [wid for wid, w in self._workers.items() if (now - w.last_seen) > self.worker_ttl_s]
                for wid in dead_workers:
                    worker = self._workers.pop(wid)
                    worker.enqueue(None)
                    self._stats["workers_reaped"] += 1
                    _log(f"reaping dead worker {wid} (last seen {now - worker.last_seen:.1f}s ago)")
                    for pending in list(self._pending_cmds.values()):
                        if pending.worker_id == wid and (pending.quarantined or pending.call_late):
                            self._pending_cmds.pop(pending.cmd_id, None)
                            if pending.call_late and pending.sim_id is not None:
                                psess = self._sessions.get(pending.sim_id)
                                if psess is not None:
                                    psess.inflight_calls = max(0, psess.inflight_calls - 1)
                        elif pending.worker_id == wid and not pending.event.is_set():
                            pending.result = {
                                "ok": False,
                                "error": f"worker {wid} timed out and was reaped",
                                "infra_error": True,
                            }
                            pending.notify()
                    for sim_id in list(worker.active_slots.values()):
                        sess = self._sessions.get(sim_id)
                        if sess is not None and sess.state not in ("released", "failed"):
                            sess.state = "failed"
                            sess.error = f"worker {wid} lost"
                            sess.infra_error = True
                            sess.ended_at = now
                            sess.open_done.set()
                            self._stats["failed"] += 1
                    self._schedule_cv.notify_all()

                # 2. Reap orphaned idle sessions (never one with an in-flight MCP call, nor before its episode and
                # boot could have ended). If an idle session only has timed-out ``call_late`` calls remaining, ask its
                # worker whether those commands are still active so a lost reply cannot wedge the slot forever.
                mcp_probes: list[tuple[_WorkerRecord, _SessionRecord, int, list[str]]] = []
                for sess in self._sessions.values():
                    if sess.state != "ready" or (now - sess.last_activity) <= self._idle_limit(sess):
                        continue
                    if sess.inflight_calls == 0:
                        sess.release_requested = True
                        idle_sessions.append(sess)
                    elif not sess.reconciling_calls and sess.worker_id is not None and sess.slot is not None:
                        worker_ref = self._workers.get(sess.worker_id)
                        late_ids = [
                            p.cmd_id
                            for p in self._pending_cmds.values()
                            if p.sim_id == sess.id and p.call_late and p.worker_id == sess.worker_id
                        ]
                        if worker_ref is not None and late_ids and len(late_ids) == sess.inflight_calls:
                            sess.reconciling_calls = True
                            mcp_probes.append((worker_ref, sess, sess.slot, late_ids))

                # 3. Purge old terminal session records to bound memory. A late MCP command of a purged session stays
                # while its slot is quarantined for that session: its quarantine cleanup (step 4) still needs it.
                cutoff = now - self.keep_ended_s
                for sim_id in [
                    sid for sid, s in self._sessions.items() if s.ended_at is not None and s.ended_at < cutoff
                ]:
                    del self._sessions[sim_id]
                    for cid, p in list(self._pending_cmds.items()):
                        owner = self._workers.get(p.worker_id)
                        if (
                            p.sim_id == sim_id
                            and p.call_late
                            and (owner is None or owner.quarantined_sims.get(p.slot) != sim_id)
                        ):
                            self._pending_cmds.pop(cid, None)

                # 4. Probe each quarantined slot of a live worker on its own schedule, independent of any session TTL.
                quarantine_probes: list[tuple[_WorkerRecord, int, str, str | None, list[str]]] = []
                for worker in self._workers.values():
                    for slot, marker in worker.quarantined.items():
                        cleanup = worker.cleanup.get(slot)
                        if cleanup is None or cleanup.marker != marker:  # a new quarantine: give its reply a chance
                            cleanup = worker.cleanup[slot] = _SlotCleanup(
                                marker=marker, next_at=now + self.cleanup_probe_s
                            )
                        if cleanup.running or now < cleanup.next_at:
                            continue
                        sim_id = worker.quarantined_sims.get(slot)
                        cmd_ids = [marker] if marker in self._pending_cmds else []
                        cmd_ids += self._late_call_ids_locked(worker.worker_id, slot, sim_id)
                        cleanup.running = True
                        quarantine_probes.append((worker, slot, marker, sim_id, cmd_ids))

            for worker_ref, slot, marker, sim_id, cmd_ids in quarantine_probes:
                threading.Thread(
                    target=self._reconcile_quarantine,
                    args=(worker_ref, slot, marker, sim_id, cmd_ids),
                    name=f"sim-broker-cleanup-{worker_ref.worker_id}-{slot}",
                    daemon=True,
                ).start()

            for worker_ref, sess, slot, late_ids in mcp_probes:
                threading.Thread(
                    target=self._reconcile_late_calls,
                    args=(worker_ref, sess, slot, late_ids),
                    name=f"sim-broker-reconcile-mcp-{sess.id[:8]}",
                    daemon=True,
                ).start()

            for sess in idle_sessions:
                with self._lock:
                    self._stats["sessions_reaped"] += 1
                _log(f"reaping idle session {sess.id} (idle > {self._idle_limit(sess):.1f}s); releasing for grading")
                threading.Thread(
                    target=self._do_release,
                    args=(sess,),
                    kwargs={"op": "release", "reason": "reaped: idle timeout"},
                    name=f"sim-broker-reap-{sess.id}",
                    daemon=True,
                ).start()

    def _reconcile_late_calls(
        self, worker_ref: _WorkerRecord, sess: _SessionRecord, slot: int, cmd_ids: list[str]
    ) -> None:
        """Confirm with ``worker_ref`` whether timed-out MCP commands are still running; clear finished ones once."""
        try:
            reply = self._dispatch(
                worker_ref.worker_id,
                "check_cmds",
                slot,
                {"sim_id": sess.id, "cmd_ids": cmd_ids},
                timeout=10.0,
                expected_worker=worker_ref,
            )
            with self._lock:
                if self._workers.get(worker_ref.worker_id) is not worker_ref:
                    return
                if not reply.get("ok") or not isinstance(reply.get("active_cmds"), list):
                    return
                slot_sim_id = reply.get("slot_sim_id")
                if slot_sim_id is not None and slot_sim_id != sess.id:
                    return
                active = {str(c) for c in reply["active_cmds"]}
                for cid in cmd_ids:
                    if cid in active:
                        continue
                    # Pop under self._lock so a racing reply_worker cannot decrement inflight_calls twice.
                    if self._pending_cmds.pop(cid, None) is not None:
                        sess.inflight_calls = max(0, sess.inflight_calls - 1)
                if sess.inflight_calls == 0 and sess.state == "releasing":
                    self._schedule_cv.notify_all()
                self._close_unconfirmed_if_idle_locked(worker_ref, slot, sess.id)
        finally:
            with self._lock:
                sess.reconciling_calls = False

    def _reconcile_quarantine(
        self, worker_ref: _WorkerRecord, slot: int, marker: str, sim_id: str | None, cmd_ids: list[str]
    ) -> None:
        """Free a quarantined slot once its worker confirms none of ``cmd_ids`` still runs and a close tears down
        ``sim_id`` there. Anything short of that confirmation keeps the slot and its memory reserved and backs off."""
        failed = True
        try:
            if sim_id is None:  # never close a slot without knowing whose simulator the close may tear down
                return
            probe = self._dispatch(
                worker_ref.worker_id,
                "check_cmds",
                slot,
                {"sim_id": sim_id, "cmd_ids": cmd_ids},
                timeout=10.0,
                expected_worker=worker_ref,
                expected_quarantine_cmd=marker,
            )
            if not probe.get("ok") or not isinstance(probe.get("active_cmds"), list):
                return
            with self._lock:
                if (
                    self._workers.get(worker_ref.worker_id) is not worker_ref
                    or worker_ref.quarantined.get(slot) != marker
                ):
                    failed = False  # resolved or re-quarantined meanwhile
                    return
                still_awaited = [
                    cid
                    for cid in cmd_ids
                    if (p := self._pending_cmds.get(cid)) is not None and p.op == "http" and not p.call_late
                ]
                if still_awaited or {str(c) for c in probe["active_cmds"]} & set(cmd_ids):
                    failed = False  # the worker still runs (or queues) one of them: wait for it, no failure
                    return
                for cid in cmd_ids:  # finished with its reply lost: retire it once, under the lock
                    pending = self._pending_cmds.pop(cid, None)
                    if pending is not None and pending.call_late and (sess := self._sessions.get(pending.sim_id or "")):
                        sess.inflight_calls = max(0, sess.inflight_calls - 1)
            close = self._dispatch(
                worker_ref.worker_id,
                "close",
                slot,
                {"sim_id": sim_id},
                timeout=60.0,
                expected_worker=worker_ref,
                expected_quarantine_cmd=marker,
            )
            with self._lock:
                if (
                    self._workers.get(worker_ref.worker_id) is not worker_ref
                    or worker_ref.quarantined.get(slot) != marker
                ):
                    failed = False  # e.g. the close timed out and re-quarantined the slot under its own command
                    return
                if _cleanup_confirmed("close", close):
                    self._clear_quarantine_locked(worker_ref, slot)
                    _log(f"worker {worker_ref.worker_id} slot {slot} reconciled by cleanup probe ({marker})")
                    self._schedule_cv.notify_all()
                    failed = False
        finally:
            with self._lock:
                cleanup = worker_ref.cleanup.get(slot)
                if cleanup is not None and cleanup.marker == marker:
                    cleanup.running = False
                    cleanup.failures = cleanup.failures + 1 if failed else 0
                    backoff = self.cleanup_probe_s * (2 ** min(cleanup.failures, 16))
                    cleanup.next_at = time.monotonic() + min(self.cleanup_max_backoff_s, backoff)
                    if failed:
                        _log(
                            f"worker {worker_ref.worker_id} slot {slot} stays quarantined: cleanup attempt "
                            f"{cleanup.failures} unconfirmed; next probe in {cleanup.next_at - time.monotonic():.0f}s"
                        )


def _status_phrase(code: int) -> str:
    try:
        return HTTPStatus(code).phrase
    except ValueError:
        return "OK"


class _AsyncHTTPBrokerServer:
    """Zero-dependency stdlib ``asyncio`` HTTP/1.1 Keep-Alive server exposing the same lifecycle API as
    ``ThreadingHTTPServer`` (``.server_address``, ``.serve_forever()``, ``.shutdown()``, ``.server_close()``).

    Handles 1,000+ concurrent sandboxes and worker long-polls on a single event loop with HTTP/1.1 persistent
    connections, TCP keepalive, ``backlog=4096``, and raw binary ``SPW1`` worker replies.
    """

    def __init__(
        self,
        broker: SimBroker,
        *,
        host: str = "0.0.0.0",
        port: int = 8099,
        token: str | None = None,
        backlog: int = 4096,
    ) -> None:
        self._broker = broker
        self._expected_token = token if token else None
        self._backlog = backlog
        self._loop = asyncio.new_event_loop()
        self._stop_event: asyncio.Event | None = None
        self._closed = threading.Event()
        self._started = threading.Event()
        self._stopped = threading.Event()
        self._tasks: set[asyncio.Task[Any]] = set()
        self._sock = self._bind_socket(host, port, backlog)
        # DELETE can wait through boot, an in-flight move and grading. Keep it off asyncio's small
        # default pool and the open executor whose work it can be waiting for.
        self._release_pool = ThreadPoolExecutor(max_workers=256, thread_name_prefix="sim-broker-release")
        sockname = self._sock.getsockname()
        self.server_address: tuple[str, int] = (str(sockname[0]), int(sockname[1]))

    @staticmethod
    def _bind_socket(host: str, port: int, backlog: int) -> socket.socket:
        family = socket.AF_INET6 if ":" in host else socket.AF_INET
        sock = socket.socket(family, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, port))
        sock.listen(backlog)
        sock.setblocking(False)
        return sock

    def _authorized(self, headers: dict[str, str]) -> bool:
        if self._expected_token is None:
            return True
        auth = headers.get("authorization") or ""
        scheme, _, provided = auth.partition(" ")
        return scheme == "Bearer" and hmac.compare_digest(
            provided.encode("utf-8"), self._expected_token.encode("utf-8")
        )

    @staticmethod
    async def _write_response(
        writer: asyncio.StreamWriter,
        code: int,
        headers: dict[str, str],
        body: bytes,
        *,
        keep_alive: bool,
    ) -> None:
        lines = [f"HTTP/1.1 {code} {_status_phrase(code)}"]
        for k, v in headers.items():
            if k.lower() in ("content-length", "transfer-encoding", "connection"):
                continue
            lines.append(f"{k}: {v}")
        lines.append(f"Content-Length: {len(body)}")
        lines.append("Connection: keep-alive" if keep_alive else "Connection: close")
        head = ("\r\n".join(lines) + "\r\n\r\n").encode("latin-1")
        writer.write(head)
        if body:
            writer.write(body)
        await writer.drain()

    async def _write_json(
        self, writer: asyncio.StreamWriter, code: int, body: dict[str, Any], *, keep_alive: bool
    ) -> None:
        raw = json.dumps(body, separators=(",", ":")).encode("utf-8")
        await self._write_response(writer, code, {"Content-Type": "application/json"}, raw, keep_alive=keep_alive)

    async def _handle_connection(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        sock = writer.get_extra_info("socket")
        apply_tcp_keepalive(sock)
        task = asyncio.current_task()
        if task is not None:
            self._tasks.add(task)
        try:
            while not self._closed.is_set():
                try:
                    raw_head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=SOCKET_READ_TIMEOUT_S)
                except (asyncio.IncompleteReadError, TimeoutError, ConnectionError, OSError):
                    return
                except asyncio.LimitOverrunError:
                    await self._write_json(writer, 431, {"error": "request headers too large"}, keep_alive=False)
                    return

                head_lines = raw_head[:-4].decode("latin-1", errors="replace").split("\r\n")
                if not head_lines or not head_lines[0]:
                    return
                req_parts = head_lines[0].split(" ", 2)
                if len(req_parts) != 3:
                    await self._write_json(writer, 400, {"error": "malformed request line"}, keep_alive=False)
                    return
                method, target, version = req_parts[0].upper(), req_parts[1], req_parts[2].upper()
                headers: dict[str, str] = {}
                for line in head_lines[1:]:
                    k, sep, v = line.partition(":")
                    if sep:
                        headers[k.strip().lower()] = v.strip()

                conn_hdr = headers.get("connection", "").lower()
                keep_alive = (version == "HTTP/1.1" and "close" not in conn_hdr) or (
                    version == "HTTP/1.0" and "keep-alive" in conn_hdr
                )

                if headers.get("expect", "").lower() == "100-continue":
                    writer.write(b"HTTP/1.1 100 Continue\r\n\r\n")
                    await writer.drain()

                parsed = urllib.parse.urlsplit(target)
                parts = [p for p in parsed.path.split("/") if p]
                max_body = (
                    MAX_REPLY_BODY_BYTES if (method == "POST" and parts == ["worker", "reply"]) else MAX_BODY_BYTES
                )

                try:
                    length = int(headers.get("content-length") or "0")
                    if length < 0:
                        raise ValueError("negative")
                except ValueError:
                    await self._write_json(writer, 400, {"error": "invalid Content-Length"}, keep_alive=False)
                    return
                if length > max_body:
                    await self._write_json(
                        writer, 413, {"error": f"request body exceeds {max_body} bytes"}, keep_alive=False
                    )
                    return
                if length > 0:
                    try:
                        raw_body = await asyncio.wait_for(reader.readexactly(length), timeout=300.0)
                    except (asyncio.IncompleteReadError, TimeoutError, ConnectionError, OSError):
                        return
                else:
                    raw_body = b""

                if method == "GET" and parts == ["health"]:
                    await self._write_json(writer, 200, self._broker.health(), keep_alive=keep_alive)
                    if not keep_alive:
                        return
                    continue

                if not self._authorized(headers):
                    await self._write_json(writer, 401, {"error": "unauthorized"}, keep_alive=keep_alive)
                    if not keep_alive:
                        return
                    continue

                # Unified pure-EAI HTTP data plane: GET|POST|DELETE /simulators/{id}/http[/{subpath...}]
                if len(parts) >= 3 and parts[0] == "simulators" and parts[2] == "http":
                    sim_id = parts[1]
                    prefix = f"/simulators/{sim_id}/http"
                    if parsed.path != prefix and not parsed.path.startswith(prefix + "/"):
                        await self._write_json(
                            writer, 400, {"error": "invalid simulator HTTP path"}, keep_alive=keep_alive
                        )
                    else:
                        subpath = parsed.path[len(prefix) :] or "/"
                        try:
                            status, resp_hdrs, resp_body = await self._broker.forward_http_async(
                                sim_id,
                                method=method,
                                subpath=subpath,
                                headers=headers,
                                body=raw_body,
                                query=parsed.query,
                            )
                            await self._write_response(writer, status, resp_hdrs, resp_body, keep_alive=keep_alive)
                        except KeyError:
                            await self._write_json(
                                writer, 404, {"error": f"no such simulator: {sim_id}"}, keep_alive=keep_alive
                            )
                    if not keep_alive:
                        return
                    continue

                try:
                    if method == "GET" and parts == ["status"]:
                        await self._write_json(writer, 200, self._broker.status(), keep_alive=keep_alive)
                    elif method == "GET" and parts == ["worker", "poll"]:
                        qs = urllib.parse.parse_qs(parsed.query)
                        worker_id = (qs.get("worker_id") or [""])[0].strip()
                        wait_s = float((qs.get("wait_s") or ["20"])[0])
                        if not worker_id:
                            await self._write_json(
                                writer, 400, {"error": "worker_id query parameter is required"}, keep_alive=keep_alive
                            )
                        else:
                            max_batch = int((qs.get("max_batch") or ["32"])[0])
                            poll_res = await self._broker.poll_worker_async(
                                worker_id, wait_s=wait_s, max_batch=max_batch
                            )
                            await self._write_json(writer, 200, poll_res, keep_alive=keep_alive)
                    elif method == "POST" and parts == ["worker", "register"]:
                        data = json.loads(raw_body or b"{}")
                        await self._write_json(writer, 200, self._broker.register_worker(data), keep_alive=keep_alive)
                    elif method == "POST" and parts == ["worker", "reply"]:
                        cmd_id, result = decode_worker_reply(headers.get("content-type", ""), raw_body)
                        reply_ack = self._broker.reply_worker({"cmd_id": cmd_id, "result": result})
                        await self._write_json(writer, 200, reply_ack, keep_alive=keep_alive)
                    elif method == "POST" and parts == ["simulators"]:
                        data = json.loads(raw_body or b"{}")
                        await self._write_json(writer, 202, self._broker.create_simulator(data), keep_alive=keep_alive)
                    elif method == "GET" and len(parts) == 2 and parts[0] == "simulators":
                        await self._write_json(writer, 200, self._broker.get_simulator(parts[1]), keep_alive=keep_alive)
                    elif method == "DELETE" and len(parts) == 2 and parts[0] == "simulators":
                        res = await self._loop.run_in_executor(
                            self._release_pool, self._broker.release_simulator, parts[1]
                        )
                        await self._write_json(writer, 200, res, keep_alive=keep_alive)
                    else:
                        await self._write_json(
                            writer, 404, {"error": f"no such route: {method} {parsed.path}"}, keep_alive=keep_alive
                        )
                except KeyError as exc:
                    await self._write_json(writer, 404, {"error": f"not found: {exc}"}, keep_alive=keep_alive)
                except (ValueError, json.JSONDecodeError) as exc:
                    await self._write_json(writer, 400, {"error": str(exc)}, keep_alive=keep_alive)
                except Exception as exc:  # noqa: BLE001
                    _log(f"internal error on {method} {parsed.path}: {exc!r}")
                    await self._write_json(
                        writer, 500, {"error": f"internal error: {type(exc).__name__}"}, keep_alive=keep_alive
                    )

                if not keep_alive:
                    return
        except (ConnectionError, OSError, asyncio.CancelledError):
            pass
        finally:
            if task is not None:
                self._tasks.discard(task)
            try:
                writer.close()
            except Exception:  # noqa: BLE001
                pass

    async def _serve_async(self) -> None:
        self._stop_event = asyncio.Event()
        if self._closed.is_set():
            self._stop_event.set()
        srv = await asyncio.start_server(
            self._handle_connection,
            sock=self._sock,
            backlog=self._backlog,
            limit=64 * 1024,
        )
        self._started.set()
        try:
            await self._stop_event.wait()
        finally:
            srv.close()
            for t in list(self._tasks):
                t.cancel()
            if self._tasks:
                await asyncio.gather(*self._tasks, return_exceptions=True)
            await srv.wait_closed()

    def serve_forever(self) -> None:
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._serve_async())
        finally:
            self._closed.set()
            self._stopped.set()

    def shutdown(self) -> None:
        self._closed.set()
        ev = self._stop_event
        if ev is not None and not self._loop.is_closed():
            try:
                self._loop.call_soon_threadsafe(ev.set)
            except RuntimeError:
                pass
        if self._started.is_set() and threading.current_thread() is not None:
            self._stopped.wait(timeout=5.0)

    def server_close(self) -> None:
        self.shutdown()
        self._release_pool.shutdown(wait=False, cancel_futures=True)
        if not self._started.is_set():
            try:
                self._sock.close()
            except OSError:
                pass
        if not self._loop.is_closed() and not self._loop.is_running():
            try:
                self._loop.close()
            except RuntimeError:
                pass


def create_broker_server(
    broker: SimBroker,
    *,
    host: str = "0.0.0.0",
    port: int = 8099,
    token: str | None = None,
) -> _AsyncHTTPBrokerServer:
    """Build a zero-dependency stdlib ``asyncio`` HTTP/1.1 Keep-Alive server serving ``broker``."""
    return _AsyncHTTPBrokerServer(broker, host=host, port=port, token=token)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reverse-poll MCP Simulation Pool Broker")
    parser.add_argument("--host", default=os.environ.get("SIM_BROKER_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("SIM_BROKER_PORT", "8099")))
    parser.add_argument("--token", default=os.environ.get("SIM_BROKER_TOKEN") or None)
    parser.add_argument("--worker-ttl-s", type=float, default=float(os.environ.get("SIM_BROKER_WORKER_TTL_S", "90")))
    parser.add_argument(
        "--session-idle-ttl-s", type=float, default=float(os.environ.get("SIM_BROKER_SESSION_IDLE_TTL_S", "1800"))
    )
    parser.add_argument(
        "--open-timeout-s", type=float, default=float(os.environ.get("SIM_BROKER_OPEN_TIMEOUT_S", "900"))
    )
    parser.add_argument(
        "--call-timeout-s", type=float, default=float(os.environ.get("SIM_BROKER_MCP_TIMEOUT_S", "600"))
    )
    args = parser.parse_args(argv)

    broker = SimBroker(
        worker_ttl_s=args.worker_ttl_s,
        session_idle_ttl_s=args.session_idle_ttl_s,
        open_timeout_s=args.open_timeout_s,
        call_timeout_s=args.call_timeout_s,
    )
    server = create_broker_server(broker, host=args.host, port=args.port, token=args.token)
    _log(
        f"listening on {args.host}:{args.port} "
        f"(auth={'bearer' if args.token else 'disabled'}, "
        f"worker_ttl_s={args.worker_ttl_s}, session_idle_ttl_s={args.session_idle_ttl_s})"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        broker.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
