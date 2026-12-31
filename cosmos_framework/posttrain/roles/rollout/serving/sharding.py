# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Which proxy worker process owns a session, when one service runs its proxy as several processes behind the
forwarder (``processes.run_node``, ``forwarder``).

The owner is a function of the session id alone and of its access token alone, so the forwarder routes any request
without a table, and a worker issues only ids and tokens that name itself. Ids and tokens keep their usual form.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import random
import re
import secrets
import struct
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

from cosmos_framework.posttrain.roles.rollout.serving.generation_load import (
    EngineMetricsSample,
    GenerationLoad,
    report_generation_load,
)


def session_owner(session_id: str, processes: int) -> int:
    """The worker of a session id; a malformed id goes to worker 0, which does not know it."""
    try:
        return int(session_id, 16) % processes
    except ValueError:
        return 0


def token_owner(token: str, processes: int) -> int:
    """The worker of a session credential."""
    return int.from_bytes(hashlib.sha256(token.encode()).digest()[:8], "big") % processes


def issue(index: int, processes: int) -> tuple[str, str]:
    """A new session id and access token that worker ``index`` of ``processes`` owns: drawn until they name it,
    ``processes`` draws each on average."""
    if not 0 <= index < processes:
        raise ValueError(f"worker {index} is not one of {processes} proxy processes")
    session_id = uuid4().hex
    while session_owner(session_id, processes) != index:
        session_id = uuid4().hex
    token = secrets.token_urlsafe(32)
    while token_owner(token, processes) != index:
        token = secrets.token_urlsafe(32)
    return session_id, token


def admission_state(
    opened: bool, weight_version: int | None, *, failed: bool = False, closed_at: float | None = None
) -> dict:
    """The session admission every proxy worker reads: ``open`` with the committed ``weight_version`` it serves.
    Closed, it may also record ``closed_at``, the ``time.monotonic`` from which a ``retract`` publication holds calls
    (until then a closed admission holds nothing), and ``failed``, a publication that will never reopen it."""
    return {"open": opened, "weight_version": weight_version, "failed": failed, "closed_at": closed_at}


class SharedAdmission:
    """One node-local shared memory descriptor for the training gate and loopback worker ports.

    The node passes the descriptor to each worker. Worker zero alone publishes, and process-scoped
    record locks give every worker a consistent state (``admission_state``). Reads never contact the
    coordinator or the run filesystem in the inference path.
    """

    # open, weight_version (-1: none), failed, closed_at (``time.monotonic``, node-local; NaN: none)
    _state = struct.Struct("!?q?d")
    # Leading zero uint16 cannot be a bound TCP port, unambiguously distinguishing UDS paths from legacy ports.
    _uds_magic = b"\x00\x00UDS\x00"

    def __init__(self, fd: int) -> None:
        self.fd = fd

    def _load(self) -> dict:
        opened, version, failed, closed_at = self._state.unpack(os.pread(self.fd, self._state.size, 0))
        return admission_state(
            opened,
            None if version == -1 else version,
            failed=failed,
            closed_at=None if math.isnan(closed_at) else closed_at,
        )

    def _store(self, state: dict) -> None:
        version, closed_at = state["weight_version"], state["closed_at"]
        packed = self._state.pack(
            state["open"],
            -1 if version is None else version,
            state["failed"],
            float("nan") if closed_at is None else closed_at,
        )
        os.pwrite(self.fd, packed, 0)

    def read(self) -> dict:
        fcntl.lockf(self.fd, fcntl.LOCK_SH)
        try:
            return self._load()
        finally:
            fcntl.lockf(self.fd, fcntl.LOCK_UN)

    def write(self, opened: bool, version: int | None, *, failed: bool = False, closed_at: float | None = None) -> None:
        fcntl.lockf(self.fd, fcntl.LOCK_EX)
        try:
            self._store(admission_state(opened, version, failed=failed, closed_at=closed_at))
        finally:
            fcntl.lockf(self.fd, fcntl.LOCK_UN)

    def update(self, change: Callable[[dict], dict | None]) -> dict:
        """The admission after ``change`` (None keeps it), read and written as one step under the exclusive lock, so
        workers deciding on it (worker 0 reopening, any worker seeing a publication's deadline pass) never act on each
        other's stale copies."""
        fcntl.lockf(self.fd, fcntl.LOCK_EX)
        try:
            state = self._load()
            changed = change(state)
            if changed is not None:
                self._store(changed)
                state = changed
            return state
        finally:
            fcntl.lockf(self.fd, fcntl.LOCK_UN)

    def set_ports(self, ports: list[int]) -> None:
        # Written once before the node exposes its forwarder, after every worker starts.
        os.pwrite(self.fd, struct.pack(f"!{len(ports)}H", *ports), self._state.size)

    def ports(self, count: int) -> tuple[int, ...]:
        return struct.unpack(f"!{count}H", os.pread(self.fd, 2 * count, self._state.size))

    def set_sockets(self, sockets: Sequence[str | Path]) -> None:
        """Record Unix domain socket paths for every proxy worker after startup."""
        encoded = json.dumps([str(path) for path in sockets]).encode("utf-8")
        payload = self._uds_magic + struct.pack("!I", len(encoded)) + encoded
        os.pwrite(self.fd, payload, self._state.size)

    def endpoints(self, count: int) -> tuple[int | str, ...]:
        """Return worker endpoints: UDS paths when ``set_sockets`` was used, else loopback TCP ports."""
        prefix = os.pread(self.fd, len(self._uds_magic) + 4, self._state.size)
        if prefix.startswith(self._uds_magic):
            (length,) = struct.unpack("!I", prefix[len(self._uds_magic) :])
            raw = os.pread(self.fd, length, self._state.size + len(self._uds_magic) + 4)
            paths = tuple(json.loads(raw.decode("utf-8")))
            if len(paths) != count:
                raise ValueError(f"expected {count} worker sockets in shared admission, found {len(paths)}")
            return paths
        return self.ports(count)


class SharedEngineLoad:
    """Real-time per-engine load table shared across all proxy workers on node 0 (or in-memory when single-process).

    Tracks exact in-flight sequences (text + reserved VL siblings) in ``/dev/shm`` with zero polling lag,
    plus a soft KV-cache pressure penalty refreshed asynchronously from engine ``/metrics`` by worker 0:

        score[e] = in_flight[e] / max_num_seqs + kv_penalty(kv[e])
        kv_penalty(k) = 0 if k <= 0.70 else ((k - 0.70) / 0.30)

    When KV metrics are unavailable or older than ``KV_STALE_MS``, ``kv_penalty`` degrades cleanly to 0.
    """

    KV_PENALTY_THRESHOLD = 0.70
    KV_PENALTY_WEIGHT = 1.0
    KV_STALE_MS = 5000

    _header = struct.Struct("!IIq")  # (num_engines, max_num_seqs, kv_updated_monotonic_ms)
    _slot = struct.Struct("!iHH")  # (in_flight: int32, kv_milli: uint16, flags: uint16)
    # Native calls are separate from Direct's up-front group reservations. Each row follows the legacy table.
    _counts = struct.Struct("!iii")  # active calls, unsent calls, idle sessions
    _gauges = struct.Struct("!qiid")  # monotonic ms, running, waiting, KV fraction (-1 for missing values)
    _generation_size = _counts.size + _gauges.size

    def __init__(self, fd: int | None, num_engines: int, max_num_seqs: int = 128) -> None:
        if num_engines < 1:
            raise ValueError("SharedEngineLoad requires at least one engine")
        if max_num_seqs < 1:
            raise ValueError("SharedEngineLoad requires positive max_num_seqs")
        self.fd = fd
        self.num_engines = num_engines
        self.max_num_seqs = max_num_seqs
        self.generation_capacity = max_num_seqs
        self._in_flight: list[int] = [0] * num_engines
        self._kv_milli: list[int] = [0] * num_engines
        self._kv_valid: list[bool] = [False] * num_engines
        self._kv_updated_ms: int = 0
        self._generation_offset = self._header.size + self._slot.size * num_engines
        self._generation = bytearray(self._generation_size * num_engines) if fd is None else bytearray()
        self._previous_metrics: dict[int, tuple[int, EngineMetricsSample]] = {}

    @contextmanager
    def _locked(self, *, exclusive: bool = True) -> Iterator[None]:
        if self.fd is None:
            yield
            return
        fcntl.lockf(self.fd, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        try:
            yield
        finally:
            fcntl.lockf(self.fd, fcntl.LOCK_UN)

    @classmethod
    def initialize(cls, fd: int, num_engines: int, max_num_seqs: int = 128) -> SharedEngineLoad:
        """Zero-initialize a fresh ``/dev/shm`` file descriptor before spawning worker processes."""
        table = cls(fd, num_engines, max_num_seqs)
        blob = cls._header.pack(num_engines, max_num_seqs, 0) + cls._slot.pack(0, 0, 0) * num_engines
        blob += bytes(cls._generation_size * num_engines)
        with table._locked():
            os.pwrite(fd, blob, 0)
        return table

    @staticmethod
    def _now_ms() -> int:
        return int(time.monotonic() * 1000)

    def _read_all_unlocked(self) -> tuple[int, list[int], list[int], list[bool]]:
        if self.fd is None:
            return self._kv_updated_ms, list(self._in_flight), list(self._kv_milli), list(self._kv_valid)
        total = self._header.size + self._slot.size * self.num_engines
        raw = os.pread(self.fd, total, 0)
        _, _, updated_ms = self._header.unpack_from(raw, 0)
        in_flight: list[int] = []
        kv_milli: list[int] = []
        kv_valid: list[bool] = []
        offset = self._header.size
        for _ in range(self.num_engines):
            active, kv, flags = self._slot.unpack_from(raw, offset)
            in_flight.append(active)
            kv_milli.append(kv)
            kv_valid.append(bool(flags & 1))
            offset += self._slot.size
        return updated_ms, in_flight, kv_milli, kv_valid

    def _write_in_flight_unlocked(self, engine_idx: int, value: int) -> None:
        if self.fd is None:
            self._in_flight[engine_idx] = value
            return
        offset = self._header.size + engine_idx * self._slot.size
        os.pwrite(self.fd, struct.pack("!i", value), offset)

    def _score(self, active: int, kv_milli: float, *, kv_fresh: bool, capacity: int | None = None) -> float:
        seq_ratio = active / (capacity or self.max_num_seqs)
        if not kv_fresh:
            return seq_ratio
        kv = kv_milli / 1000.0
        if kv <= self.KV_PENALTY_THRESHOLD:
            return seq_ratio
        return seq_ratio + self.KV_PENALTY_WEIGHT * (
            (kv - self.KV_PENALTY_THRESHOLD) / (1.0 - self.KV_PENALTY_THRESHOLD)
        )

    def acquire(
        self,
        weight: int = 1,
        *,
        healthy: Sequence[int] | None = None,
        replica: int | None = None,
    ) -> int:
        """Select the least-loaded healthy engine (or explicit ``replica``) and atomically reserve ``weight``."""
        if weight < 1:
            raise ValueError("acquire weight must be a positive integer")
        if replica is not None and not 0 <= replica < self.num_engines:
            raise ValueError(f"replica {replica} out of range for {self.num_engines} engines")
        candidates = (
            [replica]
            if replica is not None
            else (
                list(range(self.num_engines)) if healthy is None else [i for i in healthy if 0 <= i < self.num_engines]
            )
        )
        if not candidates:
            raise RuntimeError("no healthy engines available for load-balanced dispatch")
        now_ms = self._now_ms()
        with self._locked():
            updated_ms, in_flight, kv_milli, kv_valid = self._read_all_unlocked()
            if len(candidates) == 1:
                chosen = candidates[0]
            else:
                kv_fresh = updated_ms > 0 and (now_ms - updated_ms) <= self.KV_STALE_MS
                best_score = float("inf")
                tied: list[int] = []
                for idx in candidates:
                    score = self._score(in_flight[idx], kv_milli[idx], kv_fresh=kv_fresh and kv_valid[idx])
                    if score < best_score - 1e-9:
                        best_score = score
                        tied = [idx]
                    elif abs(score - best_score) <= 1e-9:
                        tied.append(idx)
                chosen = tied[0] if len(tied) == 1 else random.choice(tied)
            self._write_in_flight_unlocked(chosen, in_flight[chosen] + weight)
            return chosen

    def release(self, engine_idx: int, weight: int = 1) -> None:
        """Release ``weight`` reserved/active slots on ``engine_idx``, clamping cleanly at zero."""
        if weight <= 0 or not 0 <= engine_idx < self.num_engines:
            return
        with self._locked():
            if self.fd is None:
                self._in_flight[engine_idx] = max(0, self._in_flight[engine_idx] - weight)
            else:
                offset = self._header.size + engine_idx * self._slot.size
                (current,) = struct.unpack("!i", os.pread(self.fd, 4, offset))
                os.pwrite(self.fd, struct.pack("!i", max(0, current - weight)), offset)

    def update_kv(self, kv_fractions: Sequence[float | None]) -> None:
        """Refresh per-engine KV-cache utilization fractions (``0.0..1.0``) from worker 0's background probe."""
        if len(kv_fractions) != self.num_engines:
            raise ValueError(f"expected {self.num_engines} KV readings, got {len(kv_fractions)}")
        now_ms = self._now_ms()
        with self._locked():
            if self.fd is None:
                for i, value in enumerate(kv_fractions):
                    if value is not None:
                        self._kv_milli[i] = max(0, min(1000, int(round(value * 1000.0))))
                        self._kv_valid[i] = True
                    else:
                        self._kv_milli[i] = 0
                        self._kv_valid[i] = False
                self._kv_updated_ms = now_ms
            else:
                os.pwrite(self.fd, struct.pack("!q", now_ms), 8)
                for i, value in enumerate(kv_fractions):
                    offset = self._header.size + i * self._slot.size + 4
                    if value is not None:
                        clamped = max(0, min(1000, int(round(value * 1000.0))))
                        os.pwrite(self.fd, struct.pack("!HH", clamped, 1), offset)
                    else:
                        os.pwrite(self.fd, struct.pack("!HH", 0, 0), offset)

    def snapshot(self) -> tuple[list[int], list[float], bool]:
        """Return ``(in_flight, kv_ratios, kv_fresh)`` for diagnostics and tests."""
        now_ms = self._now_ms()
        with self._locked(exclusive=False):
            updated_ms, in_flight, kv_milli, kv_valid = self._read_all_unlocked()
            kv_fresh = updated_ms > 0 and (now_ms - updated_ms) <= self.KV_STALE_MS
            return in_flight, [v / 1000.0 if ok else 0.0 for v, ok in zip(kv_milli, kv_valid)], kv_fresh

    def _generation_read(self, idx: int, size: int) -> bytes | bytearray:
        offset = idx * self._generation_size
        if self.fd is None:
            return self._generation[offset : offset + size]
        return os.pread(self.fd, size, self._generation_offset + offset)

    def _generation_write(self, idx: int, data: bytes, offset: int = 0) -> None:
        start = idx * self._generation_size + offset
        if self.fd is None:
            self._generation[start : start + len(data)] = data
        else:
            os.pwrite(self.fd, data, self._generation_offset + start)

    def _check_generation_index(self, idx: int) -> None:
        if not 0 <= idx < self.num_engines:
            raise ValueError(f"replica {idx} out of range for {self.num_engines} engines")

    def update_engine_metrics(self, idx: int, sample: EngineMetricsSample | None) -> None:
        """Called by the polling worker when each scrape completes. Preserve the live request counters."""
        self._check_generation_index(idx)
        now = self._now_ms()
        previous = self._previous_metrics.get(idx)
        if sample is None:
            self._previous_metrics.pop(idx, None)
            gauges = self._gauges.pack(0, -1, -1, -1)
        else:
            self._previous_metrics[idx] = (now, sample)
            gauges = self._gauges.pack(
                now,
                sample.running if sample.running is not None else -1,
                sample.waiting if sample.waiting is not None else -1,
                sample.kv if sample.kv is not None else -1,
            )
        with self._locked():
            self._generation_write(idx, gauges, self._counts.size)
        window = {}
        if previous is not None and sample is not None and 0 < now - previous[0] <= self.KV_STALE_MS:
            window = sample.window(previous[1], (now - previous[0]) / 1000)
        report_generation_load(
            "generation_metrics",
            engine_idx=idx,
            monotonic_ms=now,
            window=window,
            **asdict(self.generation_snapshot()[idx]),
        )

    def _generation_snapshot_unlocked(self) -> list[GenerationLoad]:
        now = self._now_ms()
        data = self._generation_read(0, self._generation_size * self.num_engines)
        rows = []
        for offset in range(0, len(data), self._generation_size):
            active, pending, idle = self._counts.unpack_from(data, offset)
            timestamp, running, waiting, kv = self._gauges.unpack_from(data, offset + self._counts.size)
            age = now - timestamp if timestamp else None
            fresh = age is not None and 0 <= age <= self.KV_STALE_MS
            # An in-flight call can already be running or queued in vLLM. Unsent reservations cannot.
            observed = max(active, running + waiting) if fresh and min(running, waiting) >= 0 else active
            score = self._score(
                observed + pending + 1, kv * 1000, kv_fresh=fresh and kv >= 0, capacity=self.generation_capacity
            )
            rows.append(
                GenerationLoad(
                    active,
                    pending,
                    idle,
                    running if fresh and running >= 0 else None,
                    waiting if fresh and waiting >= 0 else None,
                    kv if fresh and kv >= 0 else None,
                    age,
                    score,
                )
            )
        return rows

    def generation_snapshot(self) -> list[GenerationLoad]:
        """The per-engine load and placement score, in engine index order."""
        with self._locked(exclusive=False):
            return self._generation_snapshot_unlocked()

    def _change_generation_unlocked(self, idx: int, active: int = 0, pending: int = 0, idle: int = 0) -> None:
        self._check_generation_index(idx)
        a, p, i = self._counts.unpack(self._generation_read(idx, self._counts.size))
        counts = (a + active, p + pending, i + idle)
        if min(counts) < 0:
            raise RuntimeError(f"Native generation accounting underflow for engine {idx}: {counts}")
        self._generation_write(idx, self._counts.pack(*counts))

    def reserve_generation(
        self,
        *,
        healthy: Sequence[int] | None = None,
        replica: int | None = None,
        was_idle: bool = False,
        session_id: str | None = None,
    ) -> int:
        """Reserve one model call, choosing the session's first engine under the same lock."""
        if replica is not None:
            with self._locked():
                self._change_generation_unlocked(replica, pending=1, idle=-int(was_idle))
            return replica
        if was_idle:
            raise ValueError("an idle session must have a bound replica")
        candidates = list(range(self.num_engines)) if healthy is None else list(healthy)
        if not candidates:
            raise RuntimeError("no healthy engines available for Native generation")
        for idx in candidates:
            self._check_generation_index(idx)
        with self._locked():
            rows = self._generation_snapshot_unlocked()
            best = min(rows[i].score for i in candidates)
            tied = [i for i in candidates if rows[i].score <= best + 1e-9]
            fewest_idle = min(rows[i].idle for i in tied)
            chosen = random.choice([i for i in tied if rows[i].idle == fewest_idle])
            self._change_generation_unlocked(chosen, pending=1)
        report_generation_load(
            "generation_placement",
            session_id=session_id,
            engine_idx=chosen,
            candidates=candidates,
            load=[asdict(row) for row in rows],
        )
        return chosen

    def start_generation(self, idx: int) -> None:
        """Transfer a reservation to active before sending a request."""
        with self._locked():
            self._change_generation_unlocked(idx, active=1, pending=-1)

    def finish_generation(self, idx: int, *, started: bool, now_idle: bool = False) -> None:
        """Release one request. Only the last request can transition a still-bound session to idle."""
        with self._locked():
            self._change_generation_unlocked(idx, active=-int(started), pending=-int(not started), idle=int(now_idle))

    def release_idle(self, idx: int) -> None:
        """Forget one idle session at termination."""
        with self._locked():
            self._change_generation_unlocked(idx, idle=-1)


HEX_GROUP_ID_RE = re.compile(r"^[0-9a-f]{32}$")


def validate_hex_group_id(group_id: object, *, label: str) -> str:
    if not isinstance(group_id, str) or not HEX_GROUP_ID_RE.fullmatch(group_id):
        raise ValueError(f"{label} requires a 32-character lowercase hex ID")
    return group_id


def validate_positive_siblings(siblings: object, *, label: str) -> int:
    if type(siblings) is not int or siblings < 1:
        raise ValueError(f"{label} siblings must be a positive integer")
    return siblings


class EngineLoadReservation:
    """Shared upfront ``SharedEngineLoad`` balance for a group of sibling draws (``PreparedPromptPool`` / ``DirectGroupPool``)."""

    __slots__ = ("load_tracker", "engine_idx", "reserved_remaining")

    def __init__(self, load_tracker: SharedEngineLoad | None, engine_idx: int, siblings: int) -> None:
        self.load_tracker = load_tracker
        self.engine_idx = engine_idx
        self.reserved_remaining = siblings

    def consume_one(self) -> bool:
        """Release one reserved sibling slot back to ``SharedEngineLoad`` if any balance remains."""
        if self.reserved_remaining <= 0:
            return False
        self.reserved_remaining -= 1
        if self.load_tracker is not None:
            self.load_tracker.release(self.engine_idx, 1)
        return True

    def transfer_one(self, new_engine_idx: int) -> bool:
        """Move one reserved sibling slot from ``self.engine_idx`` to ``new_engine_idx`` on engine failover."""
        if new_engine_idx == self.engine_idx or self.reserved_remaining <= 0:
            return False
        self.reserved_remaining -= 1
        if self.load_tracker is not None:
            self.load_tracker.release(self.engine_idx, 1)
            self.load_tracker.acquire(weight=1, replica=new_engine_idx)
        return True

    def release_remaining(self) -> int:
        """Idempotently release every remaining reserved slot back to ``SharedEngineLoad``."""
        remaining = self.reserved_remaining
        if remaining <= 0:
            return 0
        self.reserved_remaining = 0
        if self.load_tracker is not None:
            self.load_tracker.release(self.engine_idx, remaining)
        return remaining
