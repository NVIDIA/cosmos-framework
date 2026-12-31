# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Stack dumps for a data-loading stall (diagnostics only: no behaviour of the loader changes).

Seen on the 5-radar surround DiT runs (19 of 29 ``FAILED_BATCH_TIMEOUT`` failures in a week): a stalled rank died with
``TimeoutError: Timed out waiting for async batch building ...; producer_alive=True`` and nothing else, no record of
where the producer, or the DataLoader worker it waits on, was stuck. Two hooks, each with its own coverage:

* :func:`dump_all_stacks` (training process): every thread's Python stack (``sys._current_frames``; a dump never
  raises, and works on a stderr without a file descriptor such as ``io.StringIO``). ``_AsyncBatchBuilder.get_batch``
  (so only runs with ``enable_async_batch_building``; a run without it gets no batch dump) calls it once the wait passes :func:`async_stall_dump_after_s`, then again every that many seconds and right before the
  terminal timeout (``0`` disables all of these). It runs on a helper thread and the caller waits at most
  ``DUMP_MAX_WAIT_S`` for it, so a stderr nobody drains cannot hang the stalled rank before its timeout.
* :class:`SampleStallWatch` (installed in ``lance/augment_timing.py``, so it covers DataLoader workers of the Lance
  sample path only; the WebDataset sample path has no watch): a process-wide Python
  watchdog thread dumps the worker's stacks once one raw sample has run longer than the threshold (then again every
  threshold), and the watch logs the clip key and per-step times of any sample slower than the threshold once it does
  finish. Watches are independent, so nested or overlapping ones (``num_workers=0``) and scripts that use their own
  ``faulthandler`` timer do not interfere; the watchdog never holds its lock while dumping, so a full stderr blocks only
  the watchdog thread, never a sample. (The ``SLOW_SAMPLE`` line a finished sample reports is handed to a separate daemon
  thread through a bounded queue, and lines are dropped once the queue is full or no thread can be started. The watchdog starts the ``lance-progress`` thread first, so on a nearly
  exhausted thread limit the diagnostics give way rather than the loader's own progress reporting. Thresholds below 1 s
  are for tests: a tiny value makes the watchdog dump back to back.) It is a Python thread, so the dump needs the GIL: a C extension that holds the
  GIL for the whole stall would delay it (``faulthandler``'s C timer would not, but it blocks on a full stderr while
  holding the GIL and cannot be cancelled then). A forked child starts its own watchdog.
A retry of a hung Lance media fetch is deliberately not part of this module: it needs its own reviewed change.

Volume: each process (trainer rank or DataLoader worker) writes at most one repeated dump per
``COSMOS3_STALL_DUMP_MIN_INTERVAL_S`` (default 30 min; ``0`` removes the cap). The first dump of every stall (the first
fire of each sample watch, the first slice of each trainer wait) and the terminal dump before a ``TimeoutError`` are always
written, even when an earlier, different stall dumped a minute ago; only the 2nd and later fires of a stall are skipped
inside the interval. A first dump needs its sample or wait to have run a whole threshold, so one process writes at most one
per threshold: a storage outage does not make thousands of processes write every thread's stack to ``job.err`` every few
minutes.

A dump is built from ``sys._current_frames`` and ``traceback.format_stack``: it keeps every thread's frames alive while it is
written and reads source lines through ``linecache``, so on a hung shared filesystem the dump itself can block. That only
ever stalls the dump's own helper thread or the watchdog thread (never a sample or the trainer's wait, see above), and nothing
on the data path calls into it.

Dumps and ``SLOW_SAMPLE`` lines go to stderr (``job.err``) through :func:`_emit`, never through ``sys.stderr``'s
buffer or the logger: a write blocked on a full pipe would hold the buffer's lock (and hang interpreter shutdown, which
flushes it) or Loguru's handler lock (and hang every later log call and the next DataLoader fork, which takes that lock).
:func:`_emit` writes the raw file descriptor, non-blocking for a pipe or terminal, and gives up after a bounded wait. Thresholds come from the environment so a running arm can change them at its next
resubmit without a code change; ``0`` disables a hook; a negative, non-numeric, non-finite or absurdly large (> 7 days) value queues a warning (once per bad
value) and falls back to the default (it never crashes a worker). The warning is written by the next stack dump or
``SLOW_SAMPLE`` line (a diagnostic thread, bounded like them), never by the logger or a new thread, because it can be
raised on the trainer thread before the terminal timeout and must not take a thread slot from the batch producer.
"""

from __future__ import annotations

import math
import os
import queue
import select
import stat
import sys
import threading
import time
import traceback
from types import TracebackType
from typing import Any

from cosmos_framework.datasets.generator.lance import progress_logging

ASYNC_STALL_DUMP_ENV = "COSMOS3_ASYNC_BATCH_STALL_DUMP_S"
SAMPLE_STALL_DUMP_ENV = "COSMOS3_SAMPLE_STALL_DUMP_S"
DEFAULT_ASYNC_STALL_DUMP_S = 300.0
DEFAULT_SAMPLE_STALL_DUMP_S = 300.0
MIN_DUMP_INTERVAL_ENV = "COSMOS3_STALL_DUMP_MIN_INTERVAL_S"
DEFAULT_MIN_DUMP_INTERVAL_S = 1800.0
MAX_ENV_SECONDS = 7 * 24 * 3600.0  # above this a value overflows the C timers: treated as invalid
DUMP_MAX_WAIT_S = 5.0  # a caller never waits longer than this for a dump (a stderr nobody drains blocks writes)
_EMIT_CHUNK_BYTES = 65536


_WARNED_ENV: set[tuple[str, str]] = set()
_PENDING_ENV_WARNINGS: list[str] = []


def _warn_bad_env_once(name: str, raw: str, message: str) -> None:
    """Queue ``message`` once per (variable, value); :func:`_flush_env_warnings` writes it. Never blocks, starts no thread."""
    try:
        if (name, raw) in _WARNED_ENV:
            return
        _WARNED_ENV.add((name, raw))
        _PENDING_ENV_WARNINGS.append(message)
    except Exception:  # noqa: BLE001 - a diagnostic must never take down the loader or block its cleanup
        pass


def _flush_env_warnings() -> None:
    """Write the queued bad-env warnings to stderr (bounded, via :func:`_emit`); called only from diagnostic threads."""
    try:
        while _PENDING_ENV_WARNINGS:
            _emit(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} WARNING {_PENDING_ENV_WARNINGS.pop(0)}\n")
    except Exception:  # noqa: BLE001 - a diagnostic must never take down the loader or block its cleanup
        pass


def _env_seconds(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if not math.isfinite(value) or value < 0 or value > MAX_ENV_SECONDS:
        # Never log.warning here: this runs on the trainer thread (and in loader workers), and a warning written to a full
        # stdout pipe would block it before the terminal timeout. Starting a thread here is no option either (it could take
        # the last thread slot from the batch producer). The line is queued once per distinct bad value and written by a
        # thread that exists anyway: the next stack dump or SLOW_SAMPLE line.
        _warn_bad_env_once(
            name,
            raw,
            f"{name}={raw!r} is not a number of seconds in [0, 7 days] (0 disables); using the default {default:g}",
        )
        return default
    return value


def async_stall_dump_after_s() -> float:
    """Seconds the trainer waits on one async batch before dumping every thread's stack (0 = never)."""
    return _env_seconds(ASYNC_STALL_DUMP_ENV, DEFAULT_ASYNC_STALL_DUMP_S)


def sample_stall_dump_after_s() -> float:
    """Seconds one raw sample may take in a loader process before that process dumps its stacks (0 = never)."""
    return _env_seconds(SAMPLE_STALL_DUMP_ENV, DEFAULT_SAMPLE_STALL_DUMP_S)


def min_dump_interval_s() -> float:
    """Seconds a process waits between repeated dumps (0 = no cap). The first dump of a stall and the terminal dump ignore it."""
    return _env_seconds(MIN_DUMP_INTERVAL_ENV, DEFAULT_MIN_DUMP_INTERVAL_S)


class _DumpGate:
    """Per-process cap on repeated dumps.

    ``force`` marks a dump that must be written whatever happened before in this process: the first dump of a stall (a
    sample watch's first fire, a trainer wait's first slice) and the terminal one. Only a repeat (``force=False``) of an
    ongoing stall is skipped when any dump was written less than ``min_dump_interval_s()`` ago. The first dumps are not
    capped by this gate: a first dump needs its sample or wait to have run a whole threshold first, so one process
    writes at most one per threshold, and a storage outage cannot make it write more often than that.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._last: float | None = None

    def allow(self, force: bool = False) -> bool:
        interval = min_dump_interval_s()
        now = time.monotonic()
        with self._lock:
            if not force and interval > 0 and self._last is not None and now - self._last < interval:
                return False
            self._last = now
            return True


_DUMP_GATE = _DumpGate()


def _stderr_target() -> tuple[int, bool] | Any | None:
    """Where :func:`_emit` writes: ``(fd, owned)``, a stream without a file descriptor, or ``None`` (drop).

    A regular file is written through stderr's own descriptor (a file write does not wait on a reader). A pipe or
    terminal is reopened through ``/proc/self/fd`` as a new, non-blocking open file description, so stderr's own
    descriptor, shared with every other writer, stays blocking. A descriptor that cannot be reopened that way (a socket)
    is dropped rather than written blocking.
    """
    stream = sys.stderr
    if stream is None:
        return None
    try:
        fd = stream.fileno()
    except (AttributeError, OSError, ValueError):
        return stream  # e.g. io.StringIO in tests: an in-memory write cannot wait on a reader
    try:
        if stat.S_ISREG(os.fstat(fd).st_mode):
            return fd, False
        return os.open(f"/proc/self/fd/{fd}", os.O_WRONLY | os.O_NONBLOCK | os.O_CLOEXEC), True
    except OSError:
        return None


def _emit(text: str, timeout_s: float = DUMP_MAX_WAIT_S) -> bool:
    """Write ``text`` to stderr within ``timeout_s``; True when all of it was written. Never raises, never holds a lock.

    On a pipe nobody drains the write stops at the deadline (the rest is dropped), so neither the calling thread nor
    interpreter shutdown nor a fork can wait on it.
    """
    try:
        target = _stderr_target()
        if target is None:
            return False
        if not isinstance(target, tuple):
            target.write(text)
            return True
        fd, owned = target
        try:
            view = memoryview(text.encode("utf-8", "replace"))
            deadline = time.monotonic() + timeout_s
            while view:
                try:
                    written = os.write(fd, view[:_EMIT_CHUNK_BYTES])
                except (BlockingIOError, InterruptedError):
                    written = 0
                if written:
                    view = view[written:]
                    continue
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                select.select([], [fd], [], min(remaining, 0.1))
            return True
        finally:
            if owned:
                os.close(fd)
    except Exception:  # noqa: BLE001 - a diagnostic must never take down the loader or block its cleanup
        return False


def _format_all_stacks() -> str:
    """Every thread's stack through ``sys._current_frames`` (pure Python)."""
    names = {thread.ident: thread.name for thread in threading.enumerate()}
    parts: list[str] = []
    for ident, frame in sys._current_frames().items():
        parts.append(f"Thread {ident} ({names.get(ident, '?')}):\n")
        parts.append("".join(traceback.format_stack(frame)))
        parts.append("\n")
    return "".join(parts)


def _write_dump(reason: str) -> None:
    # Through _emit, never sys.stderr's buffer or the logger: their locks, held by a write blocked on a full sink,
    # would hang shutdown, the trainer, a sample or a fork.
    try:
        _flush_env_warnings()
        _emit(
            f"===== STALL_DUMP pid={os.getpid()} {time.strftime('%Y-%m-%dT%H:%M:%S')} {reason} =====\n"
            + _format_all_stacks()
            + f"===== END STALL_DUMP pid={os.getpid()} =====\n"
        )
    except Exception:  # noqa: BLE001 - a diagnostic must never take down the loader or block its cleanup
        pass


_DUMP_LOCK = threading.Lock()
_DUMP_THREAD: threading.Thread | None = None


def dump_all_stacks(reason: str, force: bool = False) -> None:
    """Log ``reason`` and write every thread's Python stack of this process to stderr. Never raises.

    ``force`` marks the first dump of a stall and the terminal dump: it is always written. A repeat (``force=False``)
    is skipped when another dump was written less than ``min_dump_interval_s()`` ago.

    The write runs on a short-lived daemon thread and the caller waits at most ``DUMP_MAX_WAIT_S`` for it: if the log
    collector stopped draining stderr (a full pipe), the dump stays blocked on that thread (the blocked write releases the
    GIL), and the trainer still reaches its terminal ``TimeoutError`` and its cleanup.
    """
    global _DUMP_THREAD
    try:
        if not _DUMP_GATE.allow(force):
            return
        with _DUMP_LOCK:
            if _DUMP_THREAD is not None and _DUMP_THREAD.is_alive():
                return  # an earlier dump is still blocked on a stderr nobody drains: do not pile up helpers
            thread = threading.Thread(target=_write_dump, args=(reason,), name="stall-dump", daemon=True)
            thread.start()
            _DUMP_THREAD = thread
        thread.join(DUMP_MAX_WAIT_S)
    except Exception:  # noqa: BLE001 - e.g. no thread can be started: skip the dump, never write inline (it could block)
        pass


class _Watchdog:
    """One daemon thread per process that fires the dump of every watch whose sample has run past its threshold.

    It holds its lock only to read or change the list of active watches, never while dumping, so a dump blocked on a
    full stderr never blocks a sample from finishing (``SampleStallWatch.__exit__`` only takes the lock).
    """

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._watches: dict[int, SampleStallWatch] = {}
        self._thread: threading.Thread | None = None

    def add(self, watch: SampleStallWatch) -> bool:
        """Register ``watch``; False (and no watch) when the watchdog thread cannot be started.

        Raises only what ``progress_logging.ensure_watchdog_started`` raises (once, as on main) when this call is the one
        that has to start ``lance-progress``: that failure belongs to the loader, so it must not be swallowed here, or
        the later ``watch_operation`` calls would reuse a progress watchdog with no thread and drop its reports silently.
        """
        with self._cond:
            if self._thread is None:
                # lance-progress is the loader's own thread: it takes its slot before the diagnostics do, so a
                # nearly exhausted thread limit costs the diagnostics, never the loader.
                progress_logging.ensure_watchdog_started()
                try:
                    thread = threading.Thread(target=self._run, name="sample-stall-watchdog", daemon=True)
                    thread.start()
                except Exception:  # noqa: BLE001 - e.g. the process's thread limit
                    return False
                self._thread = thread
            watch.next_fire = time.monotonic() + watch.after_s
            wake = not self._watches or watch.next_fire < min(w.next_fire for w in self._watches.values())
            self._watches[id(watch)] = watch
            if wake:  # the watchdog only needs waking for an earlier deadline than the one it waits for
                self._cond.notify()
            return True

    def remove(self, watch: SampleStallWatch) -> None:
        with self._cond:
            self._watches.pop(id(watch), None)

    def _run(self) -> None:
        while True:
            with self._cond:
                now = time.monotonic()
                due: list[str] = []  # snapshots: a watch object is reused for the next sample
                first_fire = False
                soonest: float | None = None
                for watch in self._watches.values():
                    if watch.next_fire <= now:
                        due.append(watch.describe())
                        first_fire = first_fire or watch.fires == 0
                        watch.fires += 1
                        watch.next_fire = now + watch.after_s  # repeat while the sample keeps running
                    if soonest is None or watch.next_fire < soonest:
                        soonest = watch.next_fire
                if not due:
                    self._cond.wait(None if soonest is None else max(0.0, soonest - now))
                    continue
            try:
                # Stderr only (no logger): a logger lock held by a write blocked on a full sink would stall the samples.
                # The first fire of a sample is never skipped (a new stall always gets its stack); only later fires of
                # the same sample are repeats.
                if not _DUMP_GATE.allow(force=first_fire):
                    continue
                _write_dump("sample stalled: " + "; ".join(due))
            except Exception:  # noqa: BLE001 - never let the watchdog die
                pass


_WATCHDOG = _Watchdog()


class _LineWriter:
    """Writes diagnostic lines to stderr (:func:`_emit`) from its own daemon thread, so a full pipe never blocks the
    caller. Not the logger: a blocked Loguru sink holds the handler lock that every log call and every fork takes."""

    MAX_PENDING = 64

    def __init__(self) -> None:
        self._lines: queue.Queue[str] = queue.Queue(maxsize=self.MAX_PENDING)
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def warn(self, line: str) -> None:
        """Queue ``line`` for stderr; never blocks and never raises (dropped when full or no thread starts)."""
        try:
            with self._lock:
                if self._thread is None:
                    thread = threading.Thread(target=self._run, name="stall-diagnostics-log", daemon=True)
                    thread.start()
                    self._thread = thread
            self._lines.put_nowait(line)
        except Exception:  # noqa: BLE001 - queue.Full, or the process's thread limit
            pass

    def _run(self) -> None:
        while True:
            line = self._lines.get()
            try:
                _flush_env_warnings()
                _emit(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} WARNING {line}\n")
            except Exception:  # noqa: BLE001 - a diagnostic line must never kill its thread
                pass


_LINE_WRITER = _LineWriter()


def _reset_after_fork() -> None:
    """A forked DataLoader child has none of the parent's threads: it needs its own watchdog (and a fresh lock)."""
    global _WATCHDOG, _DUMP_LOCK, _DUMP_THREAD, _LINE_WRITER, _DUMP_GATE
    _DUMP_GATE = _DumpGate()  # the child is its own process: its first dump is not a repeat of the parent's
    _WATCHDOG = _Watchdog()
    _LINE_WRITER = _LineWriter()
    _DUMP_LOCK = threading.Lock()  # another thread may have been starting a dump when the fork happened
    _DUMP_THREAD = None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_after_fork)


class SampleStallWatch:
    """Per-sample watchdog for a loader process; use as ``with watch as active: ...`` around one raw sample attempt (``active.note`` records the key and step).

    A process-wide watchdog thread (Python, not ``faulthandler``: its C timer is one per process, and a dump to a full
    stderr blocks while holding the GIL and blocks ``cancel_dump_traceback_later``) dumps this process's stacks once the
    sample has run longer than ``after_s``, then again every ``after_s``. Watches are independent: nested or overlapping
    ones (``num_workers=0``, several loaders in one process) each fire on their own clock, and nothing else's
    ``faulthandler`` timer is touched. ``note(key, step)`` records what the sample is doing; it is logged with the
    stall and with the slow-sample warning.
    """

    def __init__(self, after_s: float | None = None, name: str = "sample") -> None:
        self.after_s = sample_stall_dump_after_s() if after_s is None else float(after_s)
        self.name = name
        self.key: str | None = None
        self.step: str | None = None
        self.step_times: dict[str, float] = {}
        self.next_fire = 0.0
        self.fires = 0  # watchdog fires for the current sample: the first one is never skipped by the repeat cap
        self._start = 0.0
        self._registered: bool = False

    def sample(self) -> SampleStallWatch:
        return self

    def note(self, key: Any = None, step: str | None = None) -> None:
        if key is not None:
            self.key = str(key)
        if step is not None:
            self.step = step

    def describe(self) -> str:
        """The clip and step this watch is on, as a snapshot (called by the watchdog under its lock)."""
        return f"{self.name} {time.monotonic() - self._start:.0f}s on key={self.key!r} step={self.step!r}"

    def __enter__(self) -> SampleStallWatch:
        self.key, self.step, self.step_times = None, None, {}
        self.fires = 0
        self._start = time.monotonic()
        if self.after_s > 0:
            self._registered = _WATCHDOG.add(self)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self.after_s > 0:
            if self._registered:
                self._registered = False
                _WATCHDOG.remove(self)
            elapsed = time.monotonic() - self._start
            if elapsed > self.after_s:
                slow = {step: round(seconds, 1) for step, seconds in self.step_times.items() if seconds > 1.0}
                _LINE_WRITER.warn(
                    f"SLOW_SAMPLE pid={os.getpid()} {self.name}: {elapsed:.0f}s key={self.key!r} last_step={self.step!r} "
                    f"steps={slow} outcome={'error ' + exc_type.__name__ if exc_type else 'done'}"
                )
