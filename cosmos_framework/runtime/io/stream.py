# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import atexit
import io
import json
import os
import sys
import threading
import time
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from cosmos_framework.runtime.io.backends import BaseStorageBackend
from cosmos_framework.runtime.io.transient_retry import RETRYABLE_EXCEPTIONS, is_retryable_exception
from cosmos_framework.runtime.logging import log

# Public API - only these should be imported from this module
__all__ = [
    "RetryingStream",  # Main class for S3 streaming with retries
    "ENABLE_RETRY_STATS",  # Flag to enable/disable statistics (used in tests/benchmarks)
    "RETRY_STATS_LOG_INTERVAL",  # Interval in seconds between periodic statistics logs
    "ENABLE_THROUGHPUT_STATS",  # Flag to enable/disable throughput statistics
    "THROUGHPUT_STATS_LOG_INTERVAL",  # Interval between periodic throughput statistics logs
    "ENABLE_STREAM_WANDB",  # Flag to enable/disable IPC file writes for wandb metrics
    "WATCHDOG_ENABLED",  # Enable/disable watchdog reconnects
    "WATCHDOG_MIN_THROUGHPUT_MBPS",  # Minimum throughput (MB/s) before watchdog reconnects
    "RETRYABLE_EXCEPTIONS",  # Tuple of exceptions that trigger retries
    "collect_throughput_ipc_stats",  # Main-process reader for worker throughput IPC files, for wandb logging
    "record_external_read",  # Recorder for non-WebDataset data paths (e.g. Lance) to feed stream_throughput metrics
]

# Flag to enable/disable statistics gathering (for performance testing)
# Set to False to disable all statistics overhead for maximum performance.
# When disabled, no thread-local tracking occurs and no logs are generated.
#
# Usage for benchmarking:
#   import imaginaire.datasets.webdataset.utils.stream as stream_module
#   stream_module.ENABLE_RETRY_STATS = False  # Disable stats
#   # ... run benchmark ...
#   stream_module.ENABLE_RETRY_STATS = True   # Re-enable
ENABLE_RETRY_STATS = False

# Interval in seconds between periodic retry statistics logs
# Default is 300 seconds (5 minutes). Set to a lower value for more frequent logging
# or a higher value to reduce log verbosity.
#
# Usage:
#   import imaginaire.datasets.webdataset.utils.stream as stream_module
#   stream_module.RETRY_STATS_LOG_INTERVAL = 600  # Log every 10 minutes
RETRY_STATS_LOG_INTERVAL = 300.0  # 5 minutes

# Flag to enable/disable throughput log messages (verbose per-worker logs).
# Does NOT affect IPC file writes (controlled by ENABLE_STREAM_WANDB).
#
# Usage:
#   import imaginaire.datasets.webdataset.utils.stream as stream_module
#   stream_module.ENABLE_THROUGHPUT_STATS = False
ENABLE_THROUGHPUT_STATS = False

# Interval in seconds between periodic throughput statistics logs.
# Independent from retry stats log interval.
#
# Usage:
#   import imaginaire.datasets.webdataset.utils.stream as stream_module
#   stream_module.THROUGHPUT_STATS_LOG_INTERVAL = 600  # Log every 10 minutes
THROUGHPUT_STATS_LOG_INTERVAL = 300.0  # 5 minutes

# Enable/disable IPC file writes for cross-worker metrics aggregation (wandb).
# This controls whether workers write cumulative stats to /tmp/throughput_stats/
# for the main process to collect and log to wandb. Independent from verbose
# log messages (ENABLE_THROUGHPUT_STATS).
#
# Env var: export ENABLE_STREAM_WANDB=0  (to disable; default enabled)
ENABLE_STREAM_WANDB = os.environ.get("ENABLE_STREAM_WANDB", "1") != "0"


# Enable/disable the throughput watchdog (reconnects on sustained low throughput).
# Default: True (enabled)
#
# Env var: export RETRYING_STREAM_WATCHDOG=0
# Python:  import imaginaire.datasets.webdataset.utils.stream as stream_module
#          stream_module.WATCHDOG_ENABLED = False
WATCHDOG_ENABLED = os.environ.get("RETRYING_STREAM_WATCHDOG", "1") != "0"

# Minimum throughput (MB/s) before the watchdog triggers a reconnect.
# Default: 10.0 MB/s
#
# Env var: export RETRYING_STREAM_WATCHDOG_MIN_MBPS=50.0
# Python:  import imaginaire.datasets.webdataset.utils.stream as stream_module
#          stream_module.WATCHDOG_MIN_THROUGHPUT_MBPS = 50.0
WATCHDOG_MIN_THROUGHPUT_MBPS = float(os.environ.get("RETRYING_STREAM_WATCHDOG_MIN_MBPS", "50.0"))


@dataclass
class GlobalRetryStatistics:
    """Per-process statistics aggregator for S3 retry operations.

    Aggregates statistics across all threads within this process (e.g., a DataLoader worker).
    Each process maintains its own independent statistics - no cross-process communication.
    In distributed training with DataLoader workers:
    - Each rank's main process has its own _global_retry_stats instance
    - Each DataLoader worker process (spawned via multiprocessing) has its own instance
    - Statistics are isolated per-process, ensuring accurate tracking without interference

    Uses WeakSet to track active instances - automatically handles cleanup
    even if threads die or exceptions occur during construction.

    Tracks both per-thread and cumulative statistics:
    - registered_threads: Per-thread counters (including PID and thread ID) for detailed breakdown
    - cumulative_*: Process-local cumulative counters (never reset, for atexit log)

    Statistics terminology:
    - operations_started: Number of S3 operations initiated (read/get_length/get_stream calls)
    - failed_operations: Operations that failed at least once and required retry
    - total_attempts: Sum of all attempts (initial + retries)

    Note: operations_started counts how many operations we started (each gets 1 initial attempt).
          total_attempts >= operations_started because failed operations retry multiple times.

    Thread safety:
    - Per-thread counters are lock-free (threading.local() ensures isolation)
    - Cumulative counters use a lock because += is not atomic in Python
    - Lock overhead is negligible (< 0.1% from benchmarks)
    - Single-threaded case: Lock acquisition is uncontended (instant, no blocking)
    - Multi-threaded case: Lock contention is minimal (only during retries, which are rare)
    """

    registered_threads: dict[int, dict[str, int]] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)  # Protects cumulative counters
    last_log_time: float = field(default_factory=time.time)
    active_instances: weakref.WeakSet = field(default_factory=weakref.WeakSet)  # Tracks active RetryingStream instances
    rank: int | None = None  # Lazily initialized rank ID (None = not yet initialized)
    pid: int | None = None  # Lazily initialized process ID (None = not yet initialized, cached to avoid OS calls)
    registered_pids: set[int] = field(
        default_factory=set
    )  # PIDs that have registered atexit handlers (for multiprocessing support)

    # Cumulative counters (never reset, for atexit final log)
    # These require the lock because += is not atomic (3 bytecode operations: LOAD, ADD, STORE)
    # Without the lock, concurrent increments can cause lost updates
    cumulative_operations_started: int = 0  # Number of operations initiated
    cumulative_failed_operations: int = 0  # Operations that failed and required retry
    cumulative_attempts: int = 0  # Sum of all attempts (initial + retries)

    def get_rank(self) -> int:
        """Get rank with lazy initialization.

        Rank is captured on first access, not at module import time.
        This ensures torch.distributed is initialized before we try to read it.

        Falls back to RANK environment variable if torch.distributed is not initialized.
        This handles DataLoader worker processes which inherit RANK from parent but
        don't have torch.distributed initialized.

        Returns:
            The rank ID (0 if distributed not available/initialized and no RANK env var)
        """
        if self.rank is None:
            try:
                import torch.distributed as dist

                if dist.is_available() and dist.is_initialized():
                    self.rank = dist.get_rank()
                else:
                    # Fallback to RANK environment variable (for DataLoader workers)
                    self.rank = int(os.environ.get("RANK", "0"))
            except Exception:
                self.rank = 0  # Fallback if distributed not available
        return self.rank

    def get_pid(self) -> int:
        """Get process ID with lazy caching (avoids repeated OS calls).

        Returns:
            The current process ID (cached after first call)
        """
        if self.pid is None:
            self.pid = os.getpid()
        return self.pid


# Conditionally create per-process statistics objects only if stats are enabled
# Each process maintains independent statistics (no cross-process communication)
if ENABLE_RETRY_STATS:
    _global_retry_stats = GlobalRetryStatistics()
    _thread_local_stats = threading.local()

    # Rank is lazily initialized on first access via get_rank()
    # This ensures torch.distributed is initialized before we try to read it

    # Note: atexit handler registration is now done lazily per-process in _get_thread_stats()
    # This ensures each DataLoader worker process (spawned via multiprocessing) automatically
    # registers its own atexit handler, making multiprocessing support transparent
else:
    _global_retry_stats = None  # type: ignore
    _thread_local_stats = None  # type: ignore


@dataclass
class GlobalThroughputStatistics:
    """Per-process statistics aggregator for shard throughput and watchdog events.

    Same aggregation pattern as GlobalRetryStatistics: each DataLoader worker process
    maintains its own independent instance. No cross-process communication.

    Periodic logs show interval values (delta since last log). The atexit final
    log shows lifetime cumulative totals. IPC files carry cumulative snapshots
    (deltas computed in collect_throughput_ipc_stats).

    Thread safety: Same lock pattern as GlobalRetryStatistics
    """

    lock: threading.Lock = field(default_factory=threading.Lock)
    last_log_time: float = field(default_factory=time.time)
    rank: int | None = None
    pid: int | None = None
    registered_pids: set[int] = field(default_factory=set)

    cumulative_bytes_read: int = 0  # log.warning + wandb (via IPC)
    cumulative_total_read_time: float = 0.0  # log.warning + wandb (via IPC)
    cumulative_watchdog_reconnects: int = 0  # log.warning + wandb (via IPC)

    _prev_bytes: int = 0
    _prev_read_time: float = 0.0
    _prev_watchdog: int = 0

    def get_rank(self) -> int:
        """Get rank with lazy initialization (same logic as GlobalRetryStatistics.get_rank)."""
        if self.rank is None:
            try:
                import torch.distributed as dist

                if dist.is_available() and dist.is_initialized():
                    self.rank = dist.get_rank()
                else:
                    self.rank = int(os.environ.get("RANK", "0"))
            except Exception:
                self.rank = 0
        return self.rank

    def get_pid(self) -> int:
        """Get process ID with lazy caching (avoids repeated OS calls)."""
        if self.pid is None:
            self.pid = os.getpid()
        return self.pid


if ENABLE_THROUGHPUT_STATS or ENABLE_STREAM_WANDB:
    _global_throughput_stats = GlobalThroughputStatistics()
else:
    _global_throughput_stats = None  # type: ignore


def _get_thread_stats() -> dict[str, int]:
    """Get or initialize thread-local statistics (lock-free).

    Lazily registers atexit handler on first call per process, making multiprocessing
    support transparent (each DataLoader worker process automatically gets its own handler).

    Performance optimizations:
    - PID cached in GlobalRetryStatistics.pid (avoids repeated os.getpid() syscalls)
    - Thread ID cached in thread-local counters (constant per thread lifetime)
    - Rank cached in GlobalRetryStatistics.rank (avoids repeated torch.distributed calls)

    Returns:
        Dictionary with thread-local counters for operations and retries.
        Returns empty dict if statistics are disabled.
    """
    # No-op if statistics are disabled (for performance)
    if not ENABLE_RETRY_STATS or _thread_local_stats is None:
        return {}  # Return empty dict as no-op

    if not hasattr(_thread_local_stats, "counters"):
        # Cache PID and thread ID (constant for the lifetime of this thread)
        pid = _global_retry_stats.get_pid()  # Cached to avoid repeated os.getpid() syscalls
        thread_id = threading.get_ident()  # Already fast, but cached for consistency

        counters = {
            "pid": pid,  # Process ID (distinguishes DataLoader workers)
            "thread_id": thread_id,  # Thread ID within this process
            "operations_started": 0,  # Number of S3 operations initiated (read/get_length/get_stream)
            "failed_operations": 0,  # Operations that failed at least once and required retry
            "total_attempts": 0,  # Sum of all attempts (initial + retries)
        }
        _thread_local_stats.counters = counters

        # Register this thread's stats for aggregation (only once per thread)
        with _global_retry_stats.lock:
            _global_retry_stats.registered_threads[thread_id] = counters

            # Lazily register atexit handler once per process (not per thread)
            # This provides best-effort final statistics logging when processes exit normally.
            # Note: atexit is unreliable in multiprocessing.Process (known Python limitation),
            # so tests/critical paths should explicitly call _log_retry_stats_internal(force=True).
            if pid not in _global_retry_stats.registered_pids:
                _global_retry_stats.registered_pids.add(pid)

                # Register atexit handler with proper error handling
                def _atexit_handler():
                    try:
                        if _global_retry_stats:
                            _log_retry_stats_internal(force=True)
                            # Flush output to ensure atexit logs are captured
                            try:
                                sys.stdout.flush()
                                sys.stderr.flush()
                            except Exception:
                                pass
                    except Exception as e:
                        # Fallback: try to print error if logging infrastructure is torn down
                        try:
                            print(f"[PID {os.getpid()}] atexit handler error: {e}", flush=True)
                        except Exception:
                            pass  # Silently fail if stdout is closed

                atexit.register(_atexit_handler)

    return _thread_local_stats.counters


def _log_retry_stats_internal(force: bool = False) -> None:
    """Internal function to log retry statistics with per-thread breakdown and process-local totals.

    Statistics are aggregated across all threads within this process only.
    Each process logs independently - no cross-process communication for zero overhead.

    Args:
        force: If True, log cumulative lifetime stats (for atexit).
               If False, log periodic snapshot of current stats (counters keep accumulating).
    """
    # No-op if statistics are disabled (for performance)
    if not ENABLE_RETRY_STATS or _global_retry_stats is None:
        return

    current_time = time.time()

    # Quick check without lock (small race condition is acceptable here)
    if not force and current_time - _global_retry_stats.last_log_time < RETRY_STATS_LOG_INTERVAL:
        return

    # Now acquire lock to read stats
    with _global_retry_stats.lock:
        # Double-check pattern for periodic logs (skip if time hasn't elapsed)
        if not force and current_time - _global_retry_stats.last_log_time < RETRY_STATS_LOG_INTERVAL:
            return

        # Get cumulative stats (for final log) or aggregate per-thread stats (for periodic)
        if force:
            # Final log: use cumulative counters (guaranteed monotonic)
            total_ops = _global_retry_stats.cumulative_operations_started
            failed_ops = _global_retry_stats.cumulative_failed_operations
            total_attempts = _global_retry_stats.cumulative_attempts
            per_thread_stats = None  # Not needed for final log
        else:
            # Periodic log: aggregate per-thread stats (snapshot, not cumulative)
            # Note: We track per-thread stats internally for correctness (handles rare multi-threaded
            # cases and ensures accurate aggregation), but only log the per-process cumulative totals.
            # In typical usage, each DataLoader worker process has a single thread doing I/O.
            per_thread_stats = {}
            total_ops = 0  # Total operations started across all threads
            failed_ops = 0  # Failed operations across all threads
            total_attempts = 0  # Total attempts across all threads

            for thread_id, thread_stats in _global_retry_stats.registered_threads.items():
                pid = thread_stats["pid"]  # Process ID (identifies DataLoader worker)
                ops = thread_stats["operations_started"]  # S3 operations started in this thread
                failed = thread_stats["failed_operations"]  # Operations that failed in this thread
                attempts = thread_stats["total_attempts"]  # All attempts (initial + retries) in this thread

                per_thread_stats[thread_id] = {
                    "pid": pid,
                    "thread_id": thread_id,
                    "operations_started": ops,
                    "failed_operations": failed,
                    "total_attempts": attempts,
                }

                # Aggregate across all threads
                total_ops += ops
                failed_ops += failed
                total_attempts += attempts

        if total_ops > 0:
            failure_percentage = (failed_ops / total_ops) * 100
            avg_attempts_per_op = total_attempts / total_ops

            prefix = "[RetryingStream Stats - Final]" if force else "[RetryingStream Stats]"
            # Include rank and PID in message (lazily cached to avoid repeated OS calls)
            rank = _global_retry_stats.get_rank()
            pid = _global_retry_stats.get_pid()
            message = (
                f"{prefix} [Rank {rank}] [PID {pid}] PROCESS-LOCAL: {total_ops} total operations, "
                f"{failed_ops} failed operations ({failure_percentage:.1f}%), "
                f"avg {avg_attempts_per_op:.2f} attempts/operation"
            )

            # Always use logging infrastructure (with fallback for atexit edge cases)
            try:
                # Only log the cumulative per-process summary
                # (Per-thread stats are still tracked internally for accuracy, just not printed)
                log.warning(message, rank0_only=False)
            except Exception:
                # Fallback to print if logging is torn down (rare edge case during atexit)
                try:
                    print(f"WARNING: {message}", flush=True)
                except Exception:
                    pass  # Silently fail if stdout is also closed (multiprocessing edge case)

            # Update last log time (only for periodic logs, not final)
            if not force:
                _global_retry_stats.last_log_time = current_time


def _maybe_log_retry_stats() -> None:
    """Log process-local retry statistics if RETRY_STATS_LOG_INTERVAL seconds have elapsed since last log.

    Each process logs independently - no cross-process communication.
    The log interval is configurable via the RETRY_STATS_LOG_INTERVAL module variable (default: 300 seconds).
    """
    if not ENABLE_RETRY_STATS:
        return
    _log_retry_stats_internal(force=False)


# Throughput statistics helpers (mirrors the retry statistics helpers above)


def _register_throughput_atexit() -> None:
    """Lazily register atexit handler once per process for final throughput log and IPC flush."""
    if _global_throughput_stats is None:
        return

    pid = _global_throughput_stats.get_pid()
    with _global_throughput_stats.lock:
        if pid not in _global_throughput_stats.registered_pids:
            _global_throughput_stats.registered_pids.add(pid)

            def _atexit_handler() -> None:
                try:
                    if _global_throughput_stats:
                        _log_throughput_stats_internal(force=True)
                        try:
                            sys.stdout.flush()
                            sys.stderr.flush()
                        except Exception:
                            pass
                except Exception as e:
                    try:
                        print(f"[PID {os.getpid()}] throughput atexit error: {e}", flush=True)
                    except Exception:
                        pass

            atexit.register(_atexit_handler)


def _log_throughput_stats_internal(force: bool = False) -> None:
    """Log throughput statistics with process-local totals and write IPC files.

    - force=False: periodic log (if ENABLE_THROUGHPUT_STATS) + IPC write (if ENABLE_STREAM_WANDB)
    - force=True: cumulative lifetime stats for atexit + final IPC write
    """
    if _global_throughput_stats is None:
        return

    current_time = time.time()

    if not force and current_time - _global_throughput_stats.last_log_time < THROUGHPUT_STATS_LOG_INTERVAL:
        return

    with _global_throughput_stats.lock:
        if not force and current_time - _global_throughput_stats.last_log_time < THROUGHPUT_STATS_LOG_INTERVAL:
            return

        s = _global_throughput_stats
        if force:
            bytes_read = s.cumulative_bytes_read
            read_time = s.cumulative_total_read_time
            watchdog = s.cumulative_watchdog_reconnects
        else:
            bytes_read = s.cumulative_bytes_read - s._prev_bytes
            read_time = s.cumulative_total_read_time - s._prev_read_time
            watchdog = s.cumulative_watchdog_reconnects - s._prev_watchdog

            s._prev_bytes = s.cumulative_bytes_read
            s._prev_read_time = s.cumulative_total_read_time
            s._prev_watchdog = s.cumulative_watchdog_reconnects

        if bytes_read > 0:
            if ENABLE_THROUGHPUT_STATS:
                mb_read = bytes_read / (1024**2)
                avg_mbps = mb_read / read_time if read_time > 0 else 0

                prefix = "[Throughput Stats - Final]" if force else "[Throughput Stats]"
                rank = _global_throughput_stats.get_rank()
                pid = _global_throughput_stats.get_pid()
                watchdog_part = f", {watchdog} watchdog reconnects" if WATCHDOG_ENABLED else ""
                message = (
                    f"{prefix} [Rank {rank}] [PID {pid}] PROCESS-LOCAL: "
                    f"{mb_read:.2f}MB in {read_time:.3f}s "
                    f"({avg_mbps:.1f}MB/s avg){watchdog_part}"
                )

                try:
                    log.warning(message, rank0_only=False)
                except Exception:
                    try:
                        print(f"WARNING: {message}", flush=True)
                    except Exception:
                        pass

            if ENABLE_STREAM_WANDB:
                _write_throughput_ipc()

            if not force:
                _global_throughput_stats.last_log_time = current_time


def _maybe_log_throughput_stats() -> None:
    """Log process-local throughput statistics and/or write IPC files if interval has elapsed."""
    if not ENABLE_THROUGHPUT_STATS and not ENABLE_STREAM_WANDB:
        return
    _log_throughput_stats_internal(force=False)


def record_external_read(num_bytes: int, read_time_s: float) -> None:
    """Record bytes read by a non-``RetryingStream`` data path into the shared throughput stats.

    Data sources that fetch media outside the WebDataset S3 stream reader (e.g. the
    Lance providers, which download via their own client) call this to feed the same
    per-worker throughput accounting used for the ``stream_throughput/*`` wandb metrics.
    Bytes accumulate into the process-local :class:`GlobalThroughputStatistics` and are
    flushed to the per-worker IPC file on the usual interval, so the main process's
    :func:`collect_throughput_ipc_stats` reader picks them up unchanged.

    Mirrors the increment-then-maybe-flush pattern of ``RetryingStream.read``. No-op when
    throughput accounting is disabled (``_global_throughput_stats`` is ``None`` unless
    ``ENABLE_THROUGHPUT_STATS`` or ``ENABLE_STREAM_WANDB`` is set).

    Args:
        num_bytes: Number of bytes read in this operation.
        read_time_s: Wall-clock seconds spent reading them.
    """
    if _global_throughput_stats is None or num_bytes <= 0:
        return
    with _global_throughput_stats.lock:
        _global_throughput_stats.cumulative_bytes_read += int(num_bytes)
        _global_throughput_stats.cumulative_total_read_time += max(0.0, read_time_s)
    _maybe_log_throughput_stats()


def _write_throughput_ipc() -> None:
    """Write cumulative throughput snapshot to a per-worker IPC file (for wandb logging)."""
    if _global_throughput_stats is None:
        return
    try:
        s = _global_throughput_stats
        rank = s.get_rank()
        ipc_dir = Path(f"/tmp/throughput_stats/rank_{rank}")
        ipc_dir.mkdir(parents=True, exist_ok=True)
        filepath = ipc_dir / f"worker_{os.getpid()}.json"
        tmp = filepath.with_suffix(".tmp")
        with open(tmp, "w") as f:
            json.dump(
                {
                    "bytes": s.cumulative_bytes_read,
                    "read_time": s.cumulative_total_read_time,
                    "watchdog": s.cumulative_watchdog_reconnects,
                    "ts": time.time(),
                },
                f,
            )
        tmp.rename(filepath)
    except Exception:
        pass


def _is_pid_alive(pid: int) -> bool:
    """Check if a process with the given PID is still running (zero-cost signal 0)."""
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


_ipc_prev_per_file: dict[str, dict[str, float]] = {}


def collect_throughput_ipc_stats(rank: int | None = None) -> dict[str, float]:
    """Read per-worker IPC files and return accurate interval deltas for wandb.

    Deltas are tracked per file so that workers appearing (spawn) or
    disappearing (death/respawn with persistent_workers=False) never corrupt
    other workers' accounting.

    Dead-worker files are read first (to capture their final cumulative delta),
    then deleted. Workers do NOT delete their own files on exit — they only
    write a final flush via atexit. This avoids losing the last interval's data.

    Returns {"MBps": ..., "watchdog_reconnects": ...} if ENABLE_STREAM_WANDB is True, otherwise {}.

    Called by DataloadingMonitor callback once per logging window.
    """
    if rank is None:
        rank = int(os.environ.get("RANK", "0"))
    ipc_dir = Path(f"/tmp/throughput_stats/rank_{rank}")
    if not ipc_dir.exists():
        return {}

    total_d_bytes = 0
    total_d_time = 0.0
    total_d_watchdog = 0
    seen: set[str] = set()

    for filepath in ipc_dir.glob("worker_*.json"):
        try:
            pid = int(filepath.stem.split("_", 1)[1])
        except (ValueError, IndexError):
            continue

        alive = _is_pid_alive(pid)

        try:
            with open(filepath) as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError):
            if not alive:
                try:
                    filepath.unlink(missing_ok=True)
                except OSError:
                    pass
            continue

        fname = filepath.name
        seen.add(fname)

        cur = {
            "bytes": data.get("bytes", 0),
            "read_time": data.get("read_time", 0.0),
            "watchdog": data.get("watchdog", 0),
        }
        prev = _ipc_prev_per_file.get(fname, {"bytes": 0, "read_time": 0.0, "watchdog": 0})

        d_b = cur["bytes"] - prev["bytes"]
        d_t = cur["read_time"] - prev["read_time"]
        d_w = cur["watchdog"] - prev["watchdog"]

        if d_b < 0 or d_t < 0 or d_w < 0:
            log.info(
                f"[Stream IPC] PID reuse detected for {fname}, treating as fresh worker",
                rank0_only=False,
            )
            d_b, d_t, d_w = cur["bytes"], cur["read_time"], cur["watchdog"]

        total_d_bytes += d_b
        total_d_time += d_t
        total_d_watchdog += d_w
        _ipc_prev_per_file[fname] = cur

        if not alive:
            try:
                filepath.unlink(missing_ok=True)
                log.info(
                    f"[Stream IPC] Read final stats and removed file for dead worker PID {pid}: {fname}",
                    rank0_only=False,
                )
            except OSError:
                pass

    for fname in list(_ipc_prev_per_file):
        if fname not in seen:
            log.info(f"[Stream IPC] Purging stale tracking entry: {fname}", rank0_only=False)
            del _ipc_prev_per_file[fname]

    result: dict[str, float] = {
        "MBps": (total_d_bytes / (1024**2)) / total_d_time if total_d_time > 0 else 0,
    }
    if WATCHDOG_ENABLED:
        result["watchdog_reconnects"] = float(total_d_watchdog)
    return result


class UnbufferedRetryingStream(io.RawIOBase):
    """
    Class for loading data in an **unbuffered** streaming fashion from an object store.

    **In most cases, ``RetryingStream`` should be used instead for better performance.**

    This is because ``RetryingStream`` can read and buffer larger chunks to absorb small reads which may be slow.
    """

    easy_io_backend: BaseStorageBackend
    filepath: str
    retries: int
    content_size: int
    _amount_read: int
    name: str

    # Stats flags.
    _enable_retry_stats: bool
    _enable_throughput_stats: bool
    _enable_tracking: bool

    # Stats.
    _read_count: int

    def __init__(self, easy_io_backend: BaseStorageBackend, bucket: str, key: str, retries: int):  # type: ignore
        """Initialize an instance.

        Args:
            easy_io_backend (BaseStorageBackend): easy_io backend, must support 's3://' URLs
            bucket (str): Bucket where data is stored
            key (str): Key to read
            retries (int): Number of retries
        """
        self.easy_io_backend = easy_io_backend
        self.filepath = f"s3://{bucket}/{key}"
        self.retries = retries
        self.content_size = self.easy_io_backend.size(filepath=self.filepath)
        self._amount_read = 0
        self.name = f"{bucket}/{key}"

        # Cache stats flags as instance variable to avoid module lookup overhead.
        self._enable_retry_stats = ENABLE_RETRY_STATS
        self._enable_throughput_stats = ENABLE_THROUGHPUT_STATS
        self._enable_tracking = ENABLE_THROUGHPUT_STATS or ENABLE_STREAM_WANDB
        if self._enable_retry_stats:
            with _global_retry_stats.lock:
                _global_retry_stats.active_instances.add(self)
        if self._enable_tracking:
            _register_throughput_atexit()

        # Stats.
        self._read_count = 0

    @staticmethod
    def _exponential_backoff_sleep(attempt: int) -> None:
        """Sleep with exponential backoff based on attempt number.

        Args:
            attempt: Zero-indexed attempt number (0 for first retry)
        """
        time.sleep(0.5 * 2**attempt)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return False

    def writable(self) -> bool:
        return False

    def read(self, size: int = -1, /) -> bytes:
        # Track this operation in both thread-local and cumulative statistics.
        stats: Optional[dict[str, int]] = None
        if self._enable_retry_stats:
            _maybe_log_retry_stats()  # Check if periodic log is due.

            # Track this read operation (lock-free thread-local counters).
            stats = _get_thread_stats()
            stats["operations_started"] += 1  # Count this ``read()`` call being started.
            stats["total_attempts"] += 1  # Count the initial attempt.

            # Also update cumulative counters (requires lock because += is not atomic).
            # Lock overhead is negligible: uncontended in single-threaded case, minimal contention in multi-threaded.
            with _global_retry_stats.lock:
                _global_retry_stats.cumulative_operations_started += 1
                _global_retry_stats.cumulative_attempts += 1

        amount_unread: int = self.content_size - self._amount_read

        # Restrict size to [0, amount_unread].
        if size < -1:
            raise ValueError(f"invalid read size of {size}")
        elif size == -1:
            size = amount_unread
        else:
            size = min(size, amount_unread)

        chunk: bytes = b""

        # Empty read. Short circuit to avoid network call.
        if size == 0:
            return chunk
        else:
            # Track if this ``read()`` failed at least once.
            operation_had_retry = False
            for cur_retry_idx in range(self.retries):
                try:
                    t_read_start = time.monotonic()
                    # Avoid ranged read if possible for parallel download.
                    #
                    # Some S3-compatible object stores also don't like `Range: bytes=0-{size - 1}` (e.g. GCS XML API).
                    if size == self.content_size:
                        chunk = self.easy_io_backend.get(filepath=self.filepath)
                    else:
                        chunk = self.easy_io_backend.get(
                            filepath=self.filepath,
                            offset=self._amount_read,
                            size=size,
                        )
                    # Some S3-compatible backends may ignore the requested range size.
                    # Enforce RawIOBase.read() semantics before advancing the stream offset.
                    if len(chunk) > size:
                        chunk = chunk[:size]
                    if len(chunk) < size:
                        raise IOError(
                            f"Short object-store read for {self.filepath}: "
                            f"expected {size} bytes at offset {self._amount_read}, got {len(chunk)}"
                        )
                    read_dur = time.monotonic() - t_read_start
                    if self._enable_tracking:
                        with _global_throughput_stats.lock:
                            _global_throughput_stats.cumulative_bytes_read += len(chunk)
                            _global_throughput_stats.cumulative_total_read_time += read_dur
                    self._read_count += 1
                    break
                except Exception as e:
                    # Retry transient transport errors -- including ones an object-store client
                    # re-wrapped in an opaque exception (see is_retryable_exception). Anything
                    # genuinely non-retryable is re-raised immediately, unchanged.
                    if not is_retryable_exception(e):
                        raise
                    # Track retry statistics.
                    if stats is not None:
                        # Mark this operation as failed (only once per operation, lock-free).
                        if not operation_had_retry:
                            # This operation failed at least once.
                            stats["failed_operations"] += 1
                            operation_had_retry = True
                            # Also update cumulative counter (lock needed because += is not atomic).
                            with _global_retry_stats.lock:
                                _global_retry_stats.cumulative_failed_operations += 1

                        # Count this retry attempt (lock-free).
                        stats["total_attempts"] += 1  # Each retry is an additional attempt.

                        # Also update cumulative counter (lock needed because += is not atomic).
                        with _global_retry_stats.lock:
                            _global_retry_stats.cumulative_attempts += 1

                    # Only log retries after the first one (cur_retry_idx >= 1).
                    if cur_retry_idx >= 1:
                        log.warning(
                            f"[read] {type(e).__name__}: {e} {self.name} retry: {cur_retry_idx + 1}/{self.retries}",
                            rank0_only=False,
                        )

                    if cur_retry_idx == self.retries - 1:
                        # Re-raise the last exception if all retries fail.
                        raise
                    else:
                        self._exponential_backoff_sleep(cur_retry_idx)

            if len(chunk) == 0 and self._amount_read != self.content_size:
                raise IOError("Premature end of stream detected.")
            else:
                self._amount_read += len(chunk)
                if self._enable_tracking:
                    _maybe_log_throughput_stats()
                return chunk

    def readall(self) -> bytes:
        return self.read()

    def readinto(self, b: bytearray | memoryview, /) -> int:
        chunk = self.read(len(b))
        b[: len(chunk)] = chunk
        return len(chunk)


class RetryingStream(io.BufferedReader):
    def __init__(
        self,
        easy_io_backend: BaseStorageBackend,
        bucket: str,
        key: str,
        retries: int = 10,
        buffer_size: int = 10_000_000,
    ) -> None:
        """
        Class for loading data in a **buffered** streaming fashion from an object store.

        Args:
            easy_io_backend (BaseStorageBackend): easy_io backend, must support 's3://' URLs
            bucket (str): Bucket where data is stored
            key (str): Key to read
            retries (int, optional): Number of retries (default: 10)
            buffer_size (int, optional): Buffer size in bytes (default: 10 MB)
        """
        super().__init__(
            raw=UnbufferedRetryingStream(
                easy_io_backend=easy_io_backend,
                bucket=bucket,
                key=key,
                retries=retries,
            ),
            buffer_size=buffer_size,
        )
