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

"""Pattern-based multi-task dataloader.

Provides PatternDataloader for mixing multiple dataloaders according to a pattern.
Compatible with LazyCall configuration.
"""

import hashlib
import json
import logging
import math
import os
import random
import re
import signal
import threading
import time
from collections import OrderedDict
from collections.abc import Collection, Iterator, Sequence
from contextlib import contextmanager
from typing import Any, cast

from torch.utils.data import DataLoader
from torch.utils.data._utils import MP_STATUS_CHECK_INTERVAL
from torch.utils.data._utils.signal_handling import _error_if_any_worker_fails, _set_SIGCHLD_handler

from cosmos_framework.data.tokenizer.visual.distributors import (
    NO_REPLACE_NEXT_WORKER_ID_KEY,
    NO_REPLACE_PREFER_WDS_START_INDEX_ENV,
    NO_REPLACE_RECOVERY_SKIP_ENV,
    NO_REPLACE_STATE_ENV,
    NO_REPLACE_STATE_NAMESPACE_ATTR,
)
from cosmos_framework.data.tokenizer.visual.task_types import get_task_family

_MULTISOURCE_TASK_NAMESPACE = "cosmos3_tokenizer_multisource_task_v1"
_COLLATE_SAMPLE_COUNT_KEYS = ("collate_raw_samples", "collate_used_samples")
_EXACT_RESUME_BATCH_KEYS = (
    "sample_worker_id",
    "sample_resume_anchor_epoch",
    "sample_resume_anchor_index",
    "sample_resume_anchor_sample_offset",
    "sample_index",
    "sample_stream_name",
    "sample_topology_fingerprint",
)
_DATALOADER_TIMEOUT_MESSAGE = re.compile(r"DataLoader timed out after (?:\d+(?:\.\d*)?|\.\d+) seconds?\.?\Z")
_DATALOADER_TIMEOUT_WORDING = re.compile(r"\b(?:timed out|timeout)\b", flags=re.IGNORECASE)
_DATALOADER_WORKER_PID_WORDING = re.compile(
    r"\bpid(?:\(s\)|s)?\s*[:=]?\s*\[?([0-9][0-9, ]*)\]?",
    flags=re.IGNORECASE,
)
_TORCH_DATALOADER_MODULE = "torch.utils.data.dataloader"
_RECOVERABLE_NATIVE_WORKER_SIGNALS = frozenset({signal.SIGABRT, signal.SIGBUS, signal.SIGILL, signal.SIGSEGV})
_MAX_DEFERRED_WORKER_FAILURES = 256
PatternEntry = str | dict[str, float]
logger = logging.getLogger(__name__)

_sigchld_guard_count = 0
_sigchld_guard_previous_handler: Any = None
_sigchld_worker_exit_pending = False
_sigchld_safe_fetch_depth = 0
_sigchld_recovery_in_progress = False


class _DeferredWorkerFailurePollTimeout(RuntimeError):
    """Wake the outer loader after a transaction-safe child poll boundary."""


class _ChildFetchTransaction:
    """State retained while one logical child fetch crosses nested recovery."""

    def __init__(self, *, use_recovery_timeout: bool) -> None:
        self.overall_fetch_started_at: float = time.monotonic()
        self.timeout_rebuilds: int = 0
        self.exhausted_rebuilds: int = 0
        self.use_recovery_timeout: bool = use_recovery_timeout
        self.build_with_steady_timeout: bool = False
        self.iterator: Iterator[Any] | None = None
        self.queue_timeout_seconds: float | None = None
        self.deadline: float | None = None


def _deferred_dataloader_sigchld_handler(_signal_number: int, _frame: Any) -> None:
    """Latch a child exit without raising through stateful DataLoader code."""
    global _sigchld_worker_exit_pending

    _sigchld_worker_exit_pending = True


@contextmanager
def _safe_dataloader_fetch_boundary() -> Iterator[None]:
    """Track nested fetch ownership while SIGCHLD remains latch-only."""
    global _sigchld_safe_fetch_depth

    _sigchld_safe_fetch_depth += 1
    try:
        yield
    finally:
        _sigchld_safe_fetch_depth -= 1


def _acquire_dataloader_sigchld_guard() -> None:
    """Install the deferred guard before any recoverable worker is spawned."""
    global _sigchld_guard_count
    global _sigchld_guard_previous_handler

    if not hasattr(signal, "SIGCHLD"):
        return
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("DataLoader SIGCHLD recovery must be initialized from the main thread.")
    if _sigchld_guard_count == 0:
        # PyTorch normally installs this raising handler during the first
        # multiprocess iterator construction. Install it deliberately first so
        # its one-time guard prevents that construction from overwriting our
        # deferred handler. This avoids per-thread signal masks and leaves
        # forked workers with the process's original signal mask.
        _set_SIGCHLD_handler()
        _sigchld_guard_previous_handler = signal.getsignal(signal.SIGCHLD)
        signal.signal(signal.SIGCHLD, _deferred_dataloader_sigchld_handler)
    _sigchld_guard_count += 1


def _release_dataloader_sigchld_guard() -> None:
    """Restore the process SIGCHLD handler after all recoverable pools close."""
    global _sigchld_guard_count
    global _sigchld_guard_previous_handler
    global _sigchld_worker_exit_pending

    if not hasattr(signal, "SIGCHLD") or _sigchld_guard_count == 0:
        return
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("DataLoader SIGCHLD recovery must be released from the main thread.")
    _sigchld_guard_count -= 1
    if _sigchld_guard_count == 0:
        signal.signal(signal.SIGCHLD, _sigchld_guard_previous_handler)
        _sigchld_guard_previous_handler = None
        _sigchld_worker_exit_pending = False


def _drain_deferred_dataloader_worker_failures() -> list[RuntimeError]:
    """Invoke the displaced handler safely until all worker failures are drained."""
    failures: list[RuntimeError] = []
    for _ in range(_MAX_DEFERRED_WORKER_FAILURES):
        try:
            if callable(_sigchld_guard_previous_handler):
                _sigchld_guard_previous_handler(signal.SIGCHLD, None)
            else:
                _error_if_any_worker_fails()
        except RuntimeError as error:
            failures.append(error)
            continue
        return failures
    raise RuntimeError(f"DataLoader reported more than {_MAX_DEFERRED_WORKER_FAILURES} deferred worker-failure groups.")


def _stable_cycle_seed(namespace: str, seed: int, cycle_index: int) -> int:
    """Return a process-stable random seed for one shuffled bucket cycle."""
    digest = hashlib.blake2s(
        f"{namespace}:{seed}:{cycle_index}".encode("utf-8"),
        digest_size=8,
    ).digest()
    return int.from_bytes(digest, "big") % (2**31 - 1) + 1


def _shutdown_dataloader_iterator(dataloader: DataLoader, iterator: Iterator[Any]) -> None:
    """Tear down one dataloader iterator if it owns worker processes."""
    shutdown_workers = getattr(iterator, "_shutdown_workers", None)
    if callable(shutdown_workers):
        shutdown_workers()

    dataloader_iterator = getattr(dataloader, "_iterator", None)
    if dataloader_iterator is iterator:
        dataloader._iterator = None


@contextmanager
def _temporary_dataloader_timeout(
    dataloader: DataLoader,
    timeout_override_seconds: float | None,
) -> Iterator[None]:
    """Temporarily override the timeout captured by a new DataLoader iterator."""
    if timeout_override_seconds is None or not hasattr(dataloader, "timeout"):
        yield
        return

    original_timeout = dataloader.timeout
    dataloader.timeout = max(float(original_timeout), timeout_override_seconds)
    try:
        yield
    finally:
        dataloader.timeout = original_timeout


@contextmanager
def _temporary_iterator_timeout(iterator: Iterator[Any], timeout_seconds: float | None) -> Iterator[None]:
    """Temporarily shorten one PyTorch queue wait without changing iterator state."""
    if timeout_seconds is None:
        yield
        return
    original_timeout = getattr(iterator, "_timeout", None)
    if isinstance(original_timeout, bool) or not isinstance(original_timeout, (int, float)):
        raise RuntimeError(
            "Unsupported PyTorch DataLoader iterator: expected a real-valued captured timeout for polling, "
            f"got {original_timeout!r}."
        )
    setattr(iterator, "_timeout", timeout_seconds)
    try:
        yield
    finally:
        setattr(iterator, "_timeout", original_timeout)


def _worker_failure_queue_timeout(iterator: Iterator[Any] | None) -> float | None:
    """Return the queue-wait timeout captured by one guarded worker pool."""
    if _sigchld_guard_count == 0 or iterator is None:
        return None
    workers = getattr(iterator, "_workers", None)
    if not isinstance(workers, (list, tuple)) or len(workers) == 0:
        return None
    captured_timeout = getattr(iterator, "_timeout", None)
    if isinstance(captured_timeout, bool) or not isinstance(captured_timeout, (int, float)):
        raise RuntimeError(
            "Unsupported PyTorch DataLoader iterator: expected a real-valued captured timeout for worker polling, "
            f"got {captured_timeout!r}."
        )
    return float(captured_timeout)


def _worker_failure_poll_timeout(
    iterator: Iterator[Any] | None,
    remaining_attempt_seconds: float | None = None,
) -> float | None:
    """Return one bounded worker-liveness poll within the current pool deadline."""
    captured_timeout = _worker_failure_queue_timeout(iterator)
    if captured_timeout is None:
        return None
    poll_timeout = (
        min(captured_timeout, float(MP_STATUS_CHECK_INTERVAL))
        if captured_timeout > 0
        else float(MP_STATUS_CHECK_INTERVAL)
    )
    if remaining_attempt_seconds is None:
        return poll_timeout
    if (
        isinstance(remaining_attempt_seconds, bool)
        or not isinstance(remaining_attempt_seconds, (int, float))
        or not math.isfinite(remaining_attempt_seconds)
        or remaining_attempt_seconds <= 0
    ):
        raise RuntimeError(
            "Worker-failure polling requires a finite positive remaining attempt timeout, "
            f"got {remaining_attempt_seconds!r}."
        )
    return min(poll_timeout, float(remaining_attempt_seconds))


def _restore_iterator_steady_timeout(dataloader: DataLoader, iterator: Iterator[Any] | None) -> None:
    """Restore a recovered PyTorch iterator to its leaf loader's steady timeout.

    PyTorch captures ``DataLoader.timeout`` in a private iterator field and
    exposes no public live-iterator setter. Fail closed if that compatibility
    contract changes so a recovered pool cannot silently retain its cold-start
    timeout for the rest of training.
    """
    if iterator is None:
        raise RuntimeError("Cannot restore the steady DataLoader timeout because the recovered iterator is missing.")
    if not hasattr(dataloader, "timeout"):
        raise RuntimeError("Cannot restore the steady DataLoader timeout because the leaf loader has no timeout.")
    try:
        current_timeout = getattr(iterator, "_timeout")
    except AttributeError as error:
        raise RuntimeError(
            "Unsupported PyTorch DataLoader iterator: expected the captured timeout field '_timeout'."
        ) from error
    if isinstance(current_timeout, bool) or not isinstance(current_timeout, (int, float)):
        raise RuntimeError(
            f"Unsupported PyTorch DataLoader iterator timeout value: expected a real number, got {current_timeout!r}."
        )

    steady_timeout = float(dataloader.timeout)
    setattr(iterator, "_timeout", steady_timeout)
    restored_timeout = getattr(iterator, "_timeout", None)
    if restored_timeout != steady_timeout:
        raise RuntimeError(
            "Failed to restore the recovered PyTorch DataLoader iterator timeout: "
            f"expected {steady_timeout}, got {restored_timeout!r}."
        )


def _read_collate_consumed_samples(batch: Any) -> int | None:
    """Return collate-reported raw sample count when a batch exposes it."""
    if not isinstance(batch, dict):
        return None

    for key in _COLLATE_SAMPLE_COUNT_KEYS:
        consumed = batch.get(key)
        if consumed is None:
            continue
        if hasattr(consumed, "item"):
            return int(consumed.item())
        return int(consumed)
    return None


def _is_dataloader_timeout(error: RuntimeError) -> bool:
    """Return whether ``error`` is PyTorch's parent-side DataLoader timeout."""
    message = str(error)
    traceback = error.__traceback__
    while traceback is not None:
        frame = traceback.tb_frame
        if frame.f_globals.get("__name__") == _TORCH_DATALOADER_MODULE and frame.f_code.co_name == "_get_data":
            return _DATALOADER_TIMEOUT_WORDING.search(message) is not None
        traceback = traceback.tb_next
    return _DATALOADER_TIMEOUT_MESSAGE.fullmatch(message) is not None


def _worker_pid(worker: Any) -> int | None:
    """Return one multiprocessing worker PID when available."""
    pid = getattr(worker, "pid", None)
    return pid if isinstance(pid, int) and not isinstance(pid, bool) and pid > 0 else None


def _worker_exitcode(worker: Any) -> int | None:
    """Return one multiprocessing worker's public exit-code state."""
    exitcode = getattr(worker, "exitcode", None)
    return exitcode if isinstance(exitcode, int) and not isinstance(exitcode, bool) else None


def _worker_pids_from_error(error: RuntimeError) -> set[int]:
    """Return every worker PID explicitly reported by one DataLoader error."""
    pid_match = _DATALOADER_WORKER_PID_WORDING.search(str(error))
    if pid_match is None:
        return set()
    return {int(pid) for pid in re.findall(r"\d+", pid_match.group(1))}


def _recoverable_failed_worker_ids(iterator: Iterator[Any] | None, error: RuntimeError | None = None) -> list[int]:
    """Return worker IDs that exited under a recoverable native fatal signal."""
    if iterator is None:
        return []
    workers = getattr(iterator, "_workers", None)
    if not isinstance(workers, (list, tuple)):
        return []

    message_pids = set() if error is None else _worker_pids_from_error(error)

    failed_worker_ids: list[int] = []
    for worker_id, worker in enumerate(workers):
        pid = _worker_pid(worker)
        exitcode = _worker_exitcode(worker)
        if message_pids and pid not in message_pids:
            continue
        if exitcode is None or exitcode >= 0:
            continue
        if -exitcode in _RECOVERABLE_NATIVE_WORKER_SIGNALS:
            failed_worker_ids.append(worker_id)
    return failed_worker_ids


def _unrecoverable_failed_workers(iterator: Iterator[Any] | None) -> list[tuple[int, int | None, int]]:
    """Return dead workers whose exit signal is unsafe to quarantine automatically."""
    if iterator is None:
        return []
    workers = getattr(iterator, "_workers", None)
    if not isinstance(workers, (list, tuple)):
        return []
    failures: list[tuple[int, int | None, int]] = []
    for worker_id, worker in enumerate(workers):
        exitcode = _worker_exitcode(worker)
        if exitcode is None or exitcode == 0:
            continue
        if exitcode < 0 and -exitcode in _RECOVERABLE_NATIVE_WORKER_SIGNALS:
            continue
        failures.append((worker_id, _worker_pid(worker), exitcode))
    return failures


def _read_batch_metadata_list(batch: dict[str, Any], key: str) -> list[Any] | None:
    """Return one collated metadata vector as a host-side list."""
    value = batch.get(key)
    if isinstance(value, list | tuple):
        return list(value)
    detach = getattr(value, "detach", None)
    if not callable(detach):
        return None
    detached = cast(Any, detach())  # [N]
    converted = detached.cpu().tolist()  # [N]
    return converted if isinstance(converted, list) else None


def _flatten_bounded_metadata(value: Any, *, limit: int = 32) -> list[Any]:
    """Return a bounded flattened view of nested host-side batch metadata."""
    flattened: list[Any] = []
    pending: list[Any] = [value]
    while pending and len(flattened) < limit:
        current = pending.pop()
        if isinstance(current, list | tuple):
            remaining_capacity = limit - len(flattened) - len(pending)
            if remaining_capacity > 0:
                pending.extend(reversed(current[:remaining_capacity]))
            continue
        flattened.append(current)
    return flattened


def _bounded_unique_strings(values: list[Any], *, limit: int = 8) -> list[str]:
    """Return bounded unique non-empty strings without serializing arbitrary objects."""
    output: list[str] = []
    seen: set[str] = set()
    for value in values:
        if not isinstance(value, str) or not value:
            continue
        bounded = value[:160]
        if bounded in seen:
            continue
        seen.add(bounded)
        output.append(bounded)
        if len(output) == limit:
            break
    return output


def _slow_fetch_source_identity(batch: Any) -> tuple[list[str], list[str], list[str], list[str]]:
    """Return bounded source names and privacy-safe shard/sample fingerprints."""
    if not isinstance(batch, dict):
        return [], [], [], []

    dataset_names = _bounded_unique_strings(
        _flatten_bounded_metadata(batch.get("packed_dataset_names", [])),
    )
    source_names: list[str] = []
    shard_fingerprints: list[str] = []
    seen_source_names: set[str] = set()
    seen_shard_fingerprints: set[str] = set()
    for source_url in _flatten_bounded_metadata(batch.get("packed_source_urls", [])):
        source_meta = getattr(source_url, "meta", None)
        source_name = getattr(source_meta, "source", None)
        if isinstance(source_name, str) and source_name and source_name not in seen_source_names:
            seen_source_names.add(source_name)
            source_names.append(source_name[:160])
        root = getattr(source_url, "root", None)
        path = getattr(source_url, "path", None)
        if isinstance(root, str) and isinstance(path, str):
            fingerprint = hashlib.blake2s(
                f"{root}\0{path}".encode("utf-8"),
                digest_size=8,
            ).hexdigest()
            if fingerprint not in seen_shard_fingerprints:
                seen_shard_fingerprints.add(fingerprint)
                shard_fingerprints.append(fingerprint)
        if len(source_names) >= 8 and len(shard_fingerprints) >= 8:
            break

    sample_fingerprints: list[str] = []
    seen_sample_fingerprints: set[str] = set()
    for sample_key in _flatten_bounded_metadata(batch.get("packed_sample_keys", [])):
        if not isinstance(sample_key, str) or not sample_key:
            continue
        fingerprint = hashlib.blake2s(sample_key.encode("utf-8"), digest_size=8).hexdigest()
        if fingerprint in seen_sample_fingerprints:
            continue
        seen_sample_fingerprints.add(fingerprint)
        sample_fingerprints.append(fingerprint)
        if len(sample_fingerprints) == 8:
            break
    return dataset_names, source_names[:8], shard_fingerprints[:8], sample_fingerprints


def _slow_fetch_worker_ids(batch: Any) -> list[int]:
    """Return bounded integer worker IDs without trusting arbitrary metadata conversions."""
    if not isinstance(batch, dict):
        return []
    worker_ids = _read_batch_metadata_list(batch, "sample_worker_id")
    if worker_ids is None:
        return []
    output: set[int] = set()
    for worker_id in worker_ids[:32]:
        if isinstance(worker_id, bool) or not isinstance(worker_id, int):
            continue
        output.add(worker_id)
    return sorted(output)


def _slow_fetch_worker_timing(batch: Any) -> str:
    """Return bounded finite worker timing metadata as deterministic JSON."""
    if not isinstance(batch, dict):
        return "{}"

    timing: dict[str, float | dict[str, float]] = {}
    scalar_keys = {
        "batch_seconds": "_worker_batch_time",
        "augmentation_seconds": "_worker_aug_time",
        "io_seconds": "_worker_io_time",
    }
    for output_key, batch_key in scalar_keys.items():
        raw_value = batch.get(batch_key)
        if isinstance(raw_value, bool) or not isinstance(raw_value, int | float):
            continue
        value = float(raw_value)
        if math.isfinite(value):
            timing[output_key] = value

    raw_steps = batch.get("_worker_aug_step_times")
    if isinstance(raw_steps, dict):
        steps: dict[str, float] = {}
        for raw_name, raw_seconds in sorted(raw_steps.items(), key=lambda item: str(item[0])):
            if len(steps) == 16:
                break
            if not isinstance(raw_name, str) or not raw_name:
                continue
            if isinstance(raw_seconds, bool) or not isinstance(raw_seconds, int | float):
                continue
            seconds = float(raw_seconds)
            if math.isfinite(seconds):
                steps[raw_name[:160]] = seconds
        if steps:
            timing["augmentation_steps_seconds"] = steps

    return json.dumps(timing, allow_nan=False, separators=(",", ":"), sort_keys=True)


def _iterator_timeout_diagnostics(iterator: Iterator[Any] | None) -> str:
    """Return bounded parent-side diagnostics for a timed-out DataLoader iterator."""
    if iterator is None:
        return "iterator=missing"

    diagnostics: list[str] = []
    receive_index = getattr(iterator, "_rcvd_idx", None)
    send_index = getattr(iterator, "_send_idx", None)
    outstanding = getattr(iterator, "_tasks_outstanding", None)
    if receive_index is not None:
        diagnostics.append(f"receive_index={receive_index!r}")
    if send_index is not None:
        diagnostics.append(f"send_index={send_index!r}")
    if outstanding is not None:
        diagnostics.append(f"tasks_outstanding={outstanding!r}")

    worker_id: int | None = None
    task_info = getattr(iterator, "_task_info", None)
    if isinstance(task_info, dict) and receive_index in task_info:
        task_state = task_info[receive_index]
        if isinstance(task_state, tuple) and len(task_state) > 0 and isinstance(task_state[0], int):
            worker_id = task_state[0]
            diagnostics.append(f"expected_worker_id={worker_id}")

    workers = getattr(iterator, "_workers", None)
    if worker_id is not None and isinstance(workers, (list, tuple)) and 0 <= worker_id < len(workers):
        worker = workers[worker_id]
        diagnostics.append(f"worker_pid={getattr(worker, 'pid', None)!r}")
        diagnostics.append(f"worker_exitcode={_worker_exitcode(worker)!r}")

    return " ".join(diagnostics) if diagnostics else f"iterator_type={type(iterator).__name__}"


def _collect_no_replace_state_namespaces(
    dataloaders: dict[str, Any],
    prefix: str = "",
) -> list[tuple[str, str]]:
    """Return ``(state_namespace, child_path)`` for no-replace leaf loaders."""
    namespaces: list[tuple[str, str]] = []
    for child_name, dataloader in dataloaders.items():
        child_path = f"{prefix}.{child_name}" if prefix else child_name
        nested_dataloaders = getattr(dataloader, "dataloaders", None)
        if isinstance(nested_dataloaders, dict):
            namespaces.extend(_collect_no_replace_state_namespaces(nested_dataloaders, child_path))
            continue

        state_namespace = _leaf_no_replace_state_namespace(dataloader)
        if state_namespace is not None:
            namespaces.append((state_namespace, child_path))
    return namespaces


def _validate_unique_no_replace_state_namespaces(owner_name: str, dataloaders: dict[str, Any]) -> None:
    """Fail fast when two child streams would share one no-replace resume key."""
    seen: dict[str, str] = {}
    for state_namespace, child_path in _collect_no_replace_state_namespaces(dataloaders):
        previous_path = seen.get(state_namespace)
        if previous_path is not None:
            raise ValueError(
                f"{owner_name} no_replace state_namespace {state_namespace!r} is used by both "
                f"{previous_path!r} and {child_path!r}. Each no_replace child dataloader must use a "
                "unique state namespace for checkpoint resume."
            )
        seen[state_namespace] = child_path


def _leaf_no_replace_state_namespace(dataloader: Any) -> str | None:
    """Return one leaf DataLoader's exact-resume namespace, when configured."""
    if isinstance(getattr(dataloader, "dataloaders", None), dict):
        return None
    dataset = getattr(dataloader, "dataset", None)
    state_namespace = getattr(dataset, NO_REPLACE_STATE_NAMESPACE_ATTR, None)
    if state_namespace is None:
        dataset_config = getattr(dataset, "config", None)
        distributor = getattr(dataset_config, "distributor", None)
        state_namespace = getattr(distributor, "state_namespace", None)
    if state_namespace is None:
        return None
    if not isinstance(state_namespace, str) or not state_namespace:
        raise RuntimeError(f"Invalid no-replace state namespace {state_namespace!r}.")
    return state_namespace


def _leaf_dataloader_in_order(dataloader: Any) -> bool:
    """Return whether one leaf DataLoader enforces FIFO worker results."""
    in_order = getattr(dataloader, "in_order", True)
    if not isinstance(in_order, bool):
        raise RuntimeError(f"Invalid DataLoader in_order setting {in_order!r}.")
    return in_order


@contextmanager
def _temporary_no_replace_worker_phase(
    dataloader: Any,
    consumed_batches: int,
    next_worker_id: int | None = None,
) -> Iterator[None]:
    """Install the deterministic next logical worker while spawning one resumed leaf iterator."""
    if isinstance(consumed_batches, bool) or not isinstance(consumed_batches, int) or consumed_batches < 0:
        raise RuntimeError(f"Invalid consumed batch count {consumed_batches!r}.")
    state_namespace = _leaf_no_replace_state_namespace(dataloader)
    num_workers = getattr(dataloader, "num_workers", 0)
    if isinstance(num_workers, bool) or not isinstance(num_workers, int) or num_workers < 0:
        raise RuntimeError(f"Invalid DataLoader worker count {num_workers!r}.")
    payload_raw = os.environ.get(NO_REPLACE_STATE_ENV)
    if state_namespace is None or num_workers == 0 or payload_raw is None:
        yield
        return
    if next_worker_id is not None and (
        isinstance(next_worker_id, bool) or not isinstance(next_worker_id, int) or not 0 <= next_worker_id < num_workers
    ):
        raise RuntimeError(f"Invalid next DataLoader worker ID {next_worker_id!r} for {num_workers} workers.")
    try:
        payload = json.loads(payload_raw)
    except json.JSONDecodeError as error:
        raise RuntimeError(f"Invalid {NO_REPLACE_STATE_ENV} payload.") from error
    if not isinstance(payload, dict):
        raise RuntimeError(f"Invalid {NO_REPLACE_STATE_ENV} payload: expected a dictionary.")
    stream_payload = payload.get(state_namespace)
    if not isinstance(stream_payload, dict):
        raise RuntimeError(f"Missing exact resume state for stream {state_namespace!r}.")
    stream_payload[NO_REPLACE_NEXT_WORKER_ID_KEY] = (
        consumed_batches % num_workers if next_worker_id is None else next_worker_id
    )
    os.environ[NO_REPLACE_STATE_ENV] = json.dumps(payload, sort_keys=True)
    try:
        yield
    finally:
        os.environ[NO_REPLACE_STATE_ENV] = payload_raw


@contextmanager
def _temporary_no_replace_exact_state(
    dataloader: Any,
    worker_states: dict[str, dict[str, Any]] | None,
) -> Iterator[None]:
    """Merge exact live worker cursors while spawning one replacement iterator."""
    state_namespace = _leaf_no_replace_state_namespace(dataloader)
    if state_namespace is None or not worker_states:
        yield
        return
    payload_raw = os.environ.get(NO_REPLACE_STATE_ENV)
    if payload_raw is None:
        payload: dict[str, Any] = {}
    else:
        try:
            payload = json.loads(payload_raw)
        except json.JSONDecodeError as error:
            raise RuntimeError(f"Invalid {NO_REPLACE_STATE_ENV} payload.") from error
        if not isinstance(payload, dict):
            raise RuntimeError(f"Invalid {NO_REPLACE_STATE_ENV} payload: expected a dictionary.")
    stream_payload = payload.setdefault(state_namespace, {})
    if not isinstance(stream_payload, dict):
        raise RuntimeError(f"Invalid resume state for stream {state_namespace!r}: expected a dictionary.")
    stream_payload.update(worker_states)
    os.environ[NO_REPLACE_STATE_ENV] = json.dumps(payload, sort_keys=True)
    try:
        yield
    finally:
        if payload_raw is None:
            os.environ.pop(NO_REPLACE_STATE_ENV, None)
        else:
            os.environ[NO_REPLACE_STATE_ENV] = payload_raw


@contextmanager
def _temporary_no_replace_recovery_skip(
    dataloader: Any,
    worker_skip_outputs: dict[int, int],
) -> Iterator[None]:
    """Install per-worker post-cursor skips while spawning one replacement pool."""
    state_namespace = _leaf_no_replace_state_namespace(dataloader)
    if state_namespace is None or not worker_skip_outputs:
        yield
        return
    payload_raw = os.environ.get(NO_REPLACE_RECOVERY_SKIP_ENV)
    if payload_raw is None:
        payload: dict[str, Any] = {}
    else:
        try:
            payload = json.loads(payload_raw)
        except json.JSONDecodeError as error:
            raise RuntimeError(f"Invalid {NO_REPLACE_RECOVERY_SKIP_ENV} payload.") from error
        if not isinstance(payload, dict):
            raise RuntimeError(f"Invalid {NO_REPLACE_RECOVERY_SKIP_ENV} payload: expected a dictionary.")
    stream_payload = payload.setdefault(state_namespace, {})
    if not isinstance(stream_payload, dict):
        raise RuntimeError(f"Invalid recovery skip state for stream {state_namespace!r}: expected a dictionary.")
    for worker_id, skip_outputs in worker_skip_outputs.items():
        stream_payload[str(worker_id)] = skip_outputs
    os.environ[NO_REPLACE_RECOVERY_SKIP_ENV] = json.dumps(payload, sort_keys=True)
    try:
        yield
    finally:
        if payload_raw is None:
            os.environ.pop(NO_REPLACE_RECOVERY_SKIP_ENV, None)
        else:
            os.environ[NO_REPLACE_RECOVERY_SKIP_ENV] = payload_raw


@contextmanager
def _temporary_wds_start_index(start_index: int, *, prefer_wds_start_index: bool = False) -> Iterator[None]:
    """Temporarily override ``WDS_START_INDEX`` while building an iterator."""
    previous_value = os.environ.get("WDS_START_INDEX")
    previous_prefer_value = os.environ.get(NO_REPLACE_PREFER_WDS_START_INDEX_ENV)
    os.environ["WDS_START_INDEX"] = str(start_index)
    if prefer_wds_start_index:
        os.environ[NO_REPLACE_PREFER_WDS_START_INDEX_ENV] = "1"
    else:
        os.environ.pop(NO_REPLACE_PREFER_WDS_START_INDEX_ENV, None)
    try:
        yield
    finally:
        if previous_value is None:
            os.environ.pop("WDS_START_INDEX", None)
        else:
            os.environ["WDS_START_INDEX"] = previous_value
        if previous_prefer_value is None:
            os.environ.pop(NO_REPLACE_PREFER_WDS_START_INDEX_ENV, None)
        else:
            os.environ[NO_REPLACE_PREFER_WDS_START_INDEX_ENV] = previous_prefer_value


class _LazyChildIteratorMixin:
    """Shared lazy child-iterator management for tokenizer multitask loaders."""

    dataloaders: dict[str, DataLoader]
    max_active_iterators: int | None
    child_timeout_retries: int
    child_timeout_recovery_timeout_seconds: float | None
    child_worker_failure_retries: int
    child_worker_failure_quarantine_outputs: int
    child_slow_fetch_warning_seconds: float | None
    iterators: dict[str, Iterator[Any] | None]
    _pending_start_indices: dict[str, int]
    _pending_batch_counts: dict[str, int]
    _live_returned_batches: dict[str, int]
    _exact_resume_states: dict[str, dict[str, dict[str, Any]] | None]
    _exact_next_worker_ids: dict[str, int | None]
    _exact_resume_unavailable_reasons: dict[str, str | None]
    _child_iterator_built_once: set[str]
    _worker_failure_recovery_counts: dict[str, int]
    _worker_failure_pending_skips: dict[str, dict[int, int]]
    _worker_failure_recovery_timeout_children: set[str]
    _active_fetch_transactions: dict[str, _ChildFetchTransaction | None]
    _sigchld_guard_acquired: bool
    _iterators_initialized: bool
    _iterator_lru: OrderedDict[str, None]
    batch_size: int

    def _init_lazy_child_iterators(
        self,
        max_active_iterators: int | None,
        child_timeout_retries: int,
        child_timeout_recovery_timeout_seconds: float | None,
        child_worker_failure_retries: int,
        child_worker_failure_quarantine_outputs: int,
        child_slow_fetch_warning_seconds: float | None,
    ) -> None:
        """Initialize shared iterator state after ``self.dataloaders`` is set."""
        if len(self.dataloaders) == 0:
            raise ValueError(f"{type(self).__name__} requires at least one child dataloader.")
        if max_active_iterators is not None and max_active_iterators <= 0:
            raise ValueError(f"max_active_iterators must be positive when provided, got {max_active_iterators}")
        if (
            isinstance(child_timeout_retries, bool)
            or not isinstance(child_timeout_retries, int)
            or child_timeout_retries < 0
        ):
            raise ValueError(f"child_timeout_retries must be a non-negative integer, got {child_timeout_retries!r}.")
        if child_timeout_recovery_timeout_seconds is not None and (
            isinstance(child_timeout_recovery_timeout_seconds, bool)
            or not isinstance(child_timeout_recovery_timeout_seconds, (int, float))
            or not math.isfinite(child_timeout_recovery_timeout_seconds)
            or child_timeout_recovery_timeout_seconds <= 0
        ):
            raise ValueError(
                "child_timeout_recovery_timeout_seconds must be finite and positive when provided, "
                f"got {child_timeout_recovery_timeout_seconds!r}."
            )
        if child_slow_fetch_warning_seconds is not None and (
            isinstance(child_slow_fetch_warning_seconds, bool)
            or not isinstance(child_slow_fetch_warning_seconds, (int, float))
            or not math.isfinite(child_slow_fetch_warning_seconds)
            or child_slow_fetch_warning_seconds <= 0
        ):
            raise ValueError(
                "child_slow_fetch_warning_seconds must be finite and positive when provided, "
                f"got {child_slow_fetch_warning_seconds!r}."
            )
        if (
            isinstance(child_worker_failure_retries, bool)
            or not isinstance(child_worker_failure_retries, int)
            or child_worker_failure_retries < 0
        ):
            raise ValueError(
                f"child_worker_failure_retries must be a non-negative integer, got {child_worker_failure_retries!r}."
            )
        if (
            isinstance(child_worker_failure_quarantine_outputs, bool)
            or not isinstance(child_worker_failure_quarantine_outputs, int)
            or child_worker_failure_quarantine_outputs < 0
        ):
            raise ValueError(
                "child_worker_failure_quarantine_outputs must be a non-negative integer, "
                f"got {child_worker_failure_quarantine_outputs!r}."
            )
        _validate_unique_no_replace_state_namespaces(type(self).__name__, self.dataloaders)
        self.max_active_iterators = max_active_iterators
        self.child_timeout_retries = child_timeout_retries
        self.child_timeout_recovery_timeout_seconds = (
            None if child_timeout_recovery_timeout_seconds is None else float(child_timeout_recovery_timeout_seconds)
        )
        self.child_worker_failure_retries = child_worker_failure_retries
        self.child_worker_failure_quarantine_outputs = child_worker_failure_quarantine_outputs
        self.child_slow_fetch_warning_seconds = (
            None if child_slow_fetch_warning_seconds is None else float(child_slow_fetch_warning_seconds)
        )
        self.iterators = {name: None for name in self.dataloaders}
        self._pending_start_indices = {name: 0 for name in self.dataloaders}
        self._pending_batch_counts = {name: 0 for name in self.dataloaders}
        self._live_returned_batches = {name: 0 for name in self.dataloaders}
        self._exact_resume_states = {name: {} for name in self.dataloaders}
        self._exact_next_worker_ids = {name: None for name in self.dataloaders}
        self._exact_resume_unavailable_reasons = {name: None for name in self.dataloaders}
        self._child_iterator_built_once = set()
        self._worker_failure_recovery_counts = {name: 0 for name in self.dataloaders}
        self._worker_failure_pending_skips = {name: {} for name in self.dataloaders}
        self._worker_failure_recovery_timeout_children = set()
        self._active_fetch_transactions = {name: None for name in self.dataloaders}
        self._sigchld_guard_acquired = False
        self._iterators_initialized = False
        self._iterator_lru = OrderedDict()
        batch_sizes = [getattr(dataloader, "batch_size", None) for dataloader in self.dataloaders.values()]
        validated_batch_sizes: list[int] = []
        for batch_size in batch_sizes:
            if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
                raise ValueError(
                    f"{type(self).__name__} child dataloaders must expose positive integer batch_size values, "
                    f"got {batch_sizes}."
                )
            validated_batch_sizes.append(batch_size)
        self.batch_size = min(validated_batch_sizes)

    def _build_iterator(
        self,
        child_name: str,
        timeout_override_seconds: float | None = None,
    ) -> Iterator[Any]:
        """Create an iterator for one child dataloader with its pending resume offset.

        An in-process rebuild uses exact live per-worker cursors whenever the
        collated raw rows expose them. The aggregate ``WDS_START_INDEX`` path is
        retained only for loaders whose worker/sample mapping is provably exact.
        On the first build after checkpoint resume, authoritative per-worker
        ``NSL_STATE_JSON`` state wins over the aggregate offset.
        """
        start_index = self._pending_start_indices.get(child_name, 0)
        consumed_batches = self._pending_batch_counts.get(child_name, 0)
        is_in_process_rebuild = child_name in self._child_iterator_built_once
        live_returned_batches = self._live_returned_batches.get(child_name, 0)
        exact_resume_states = self._exact_resume_states.get(child_name)
        use_exact_live_state = (
            is_in_process_rebuild
            and live_returned_batches > 0
            and exact_resume_states is not None
            and len(exact_resume_states) > 0
        )
        if (
            is_in_process_rebuild
            and live_returned_batches > 0
            and not use_exact_live_state
            and not self._timeout_recovery_is_sample_exact(child_name)
        ):
            unavailable_reason = self._exact_resume_unavailable_reasons[child_name]
            raise RuntimeError(
                f"Refusing to rebuild child {child_name!r} without an exact live cursor: "
                f"{unavailable_reason or 'no exact no-replace cursor metadata was returned'}."
            )
        effective_start_index = 0 if use_exact_live_state else start_index
        prefer_wds_start_index = start_index > 0 and is_in_process_rebuild and live_returned_batches > 0
        if use_exact_live_state:
            prefer_wds_start_index = False
        next_worker_id = self._exact_next_worker_ids[child_name] if use_exact_live_state else None
        # Unordered loaders can resume every logical worker from its own exact
        # cursor, but their next ready worker is intentionally timing-dependent.
        # Keep physical/logical worker identity fixed instead of applying the
        # FIFO rotation used by ordered loaders.
        if not _leaf_dataloader_in_order(self.dataloaders[child_name]):
            next_worker_id = 0
        dataloader = self.dataloaders[child_name]
        num_workers = getattr(dataloader, "num_workers", 0)
        child_uses_worker_processes = (
            isinstance(num_workers, int) and not isinstance(num_workers, bool) and num_workers > 0
        )
        acquired_guard_for_build = (
            self.child_worker_failure_retries > 0 and not self._sigchld_guard_acquired and child_uses_worker_processes
        )
        if acquired_guard_for_build:
            _acquire_dataloader_sigchld_guard()
            self._sigchld_guard_acquired = True
        try:
            with (
                _temporary_no_replace_exact_state(
                    dataloader,
                    exact_resume_states if use_exact_live_state else None,
                ),
                _temporary_no_replace_recovery_skip(
                    dataloader,
                    self._worker_failure_pending_skips[child_name],
                ),
                _temporary_wds_start_index(
                    effective_start_index,
                    prefer_wds_start_index=prefer_wds_start_index,
                ),
                _temporary_no_replace_worker_phase(
                    dataloader,
                    consumed_batches,
                    next_worker_id,
                ),
                _temporary_dataloader_timeout(
                    dataloader,
                    timeout_override_seconds,
                ),
            ):
                iterator = iter(dataloader)
        except BaseException:
            if acquired_guard_for_build:
                self._release_sigchld_guard()
            raise
        self._child_iterator_built_once.add(child_name)
        return iterator

    def _recover_before_iterator_shutdown(self) -> None:
        """Preserve pool ownership until a latched worker exit is attributed."""
        if not _sigchld_worker_exit_pending:
            return
        if _sigchld_recovery_in_progress:
            # The current pass has already attributed the pool being closed.
            # Keep a newly delivered SIGCHLD latched for the next outer scan
            # instead of recursively charging the same dead iterator twice.
            return
        if _sigchld_safe_fetch_depth > 0:
            raise _DeferredWorkerFailurePollTimeout(
                "A tokenizer worker exit must be attributed before an active child iterator can be closed."
            )
        self._recover_pending_worker_failures()

    def _shutdown_task_iterator(self, child_name: str, *, preserve_pending_failure: bool = True) -> None:
        """Release one cached child iterator, optionally attributing a pending worker exit first."""
        if preserve_pending_failure:
            self._recover_before_iterator_shutdown()
        iterator = self.iterators.get(child_name)
        if iterator is None:
            return
        _shutdown_dataloader_iterator(self.dataloaders[child_name], iterator)
        self.iterators[child_name] = None
        self._iterator_lru.pop(child_name, None)

    def _shutdown_classified_failed_task_iterator(self, child_name: str) -> None:
        """Release an already-classified failed pool without consuming a newer SIGCHLD latch."""
        # PyTorch's queue-timeout polling can report a dead worker before the
        # OS delivers SIGCHLD. If that signal arrives here, rescanning the
        # still-registered iterator would charge the same physical crash twice.
        # Keep the latch for the next transaction-safe global ownership scan.
        self._shutdown_task_iterator(child_name, preserve_pending_failure=False)

    def _shutdown_all_task_iterators(self, *, preserve_pending_failure: bool = True) -> None:
        """Release every cached child iterator."""
        for child_name in list(self.iterators.keys()):
            self._shutdown_task_iterator(child_name, preserve_pending_failure=preserve_pending_failure)

    def _release_sigchld_guard(self) -> None:
        """Release this wrapper's process-level worker-exit guard."""
        if not self._sigchld_guard_acquired:
            return
        _release_dataloader_sigchld_guard()
        self._sigchld_guard_acquired = False

    def shutdown_worker_pools(self) -> None:
        """Recursively release every live worker pool at terminal shutdown.

        Unlike validation-time recycling, terminal shutdown never rebuilds a
        stream, so it does not require an exact live resume cursor.
        """
        for child_dataloader in self.dataloaders.values():
            shutdown_nested_workers = getattr(child_dataloader, "shutdown_worker_pools", None)
            if callable(shutdown_nested_workers):
                shutdown_nested_workers()
        self._shutdown_all_task_iterators(preserve_pending_failure=False)
        self._active_fetch_transactions = {name: None for name in self.dataloaders}
        self._release_sigchld_guard()

    def recycle_worker_pools(self, child_names: Collection[str] | None = None) -> None:
        """Release selected worker pools without advancing or resetting stream cursors.

        Long validation pauses can leave object-store streams idle inside
        persistent workers. Rebuilding from the last returned batch avoids
        resuming those stale connections while preserving the exact per-worker
        no-replace cursors already tracked by this wrapper.
        """
        selected_child_names = tuple(self.dataloaders) if child_names is None else tuple(child_names)
        unknown_child_names = set(selected_child_names) - set(self.dataloaders)
        if unknown_child_names:
            raise ValueError(f"Cannot recycle unknown {type(self).__name__} children {sorted(unknown_child_names)}.")
        if len(set(selected_child_names)) != len(selected_child_names):
            raise ValueError(f"Cannot recycle duplicate {type(self).__name__} children {selected_child_names!r}.")
        self._recover_before_iterator_shutdown()

        for child_name in selected_child_names:
            child_dataloader = self.dataloaders[child_name]
            if self.iterators.get(child_name) is None:
                continue
            if not self._timeout_recovery_is_sample_exact(child_name):
                unavailable_reason = self._exact_resume_unavailable_reasons[child_name]
                raise RuntimeError(
                    f"Refusing to recycle child {child_name!r} without an exact live cursor: "
                    f"{unavailable_reason or 'no exact no-replace cursor metadata was returned'}."
                )
            recycle_nested_workers = getattr(child_dataloader, "recycle_worker_pools", None)
            if callable(recycle_nested_workers):
                recycle_nested_workers()

        for child_name in selected_child_names:
            self._shutdown_task_iterator(child_name)
            self._active_fetch_transactions[child_name] = None

    def _enforce_iterator_limit(self, next_child: str) -> None:
        """Evict inactive iterators until the live-iterator cap is satisfied."""
        if self.max_active_iterators is None or self.max_active_iterators >= len(self.dataloaders):
            return
        if self.iterators.get(next_child) is not None:
            return

        live_iterators = sum(iterator is not None for iterator in self.iterators.values())
        while live_iterators >= self.max_active_iterators and len(self._iterator_lru) > 0:
            evict_child = next(iter(self._iterator_lru))
            self._shutdown_task_iterator(evict_child)
            live_iterators -= 1

    def _mark_iterator_used(self, child_name: str) -> None:
        """Record LRU usage for one live child iterator."""
        if self.iterators.get(child_name) is None:
            return
        self._iterator_lru.pop(child_name, None)
        self._iterator_lru[child_name] = None

    def _ensure_iterators_initialized(self) -> None:
        """Record that iteration has started without spawning all child workers."""
        if self._iterators_initialized:
            return
        self._iterators_initialized = True

    def _get_task_batch_size(self, child_name: str) -> int:
        """Return the batch size for one child dataloader."""
        dataloader = self.dataloaders[child_name]
        dataset = getattr(dataloader, "dataset", None)
        logical_raw_batch_size = getattr(dataset, "_tokenizer_logical_raw_batch_size", None)
        batch_size = (
            logical_raw_batch_size if logical_raw_batch_size is not None else getattr(dataloader, "batch_size", None)
        )
        if batch_size is None:
            raise AttributeError(f"Dataloader '{child_name}' does not expose batch_size for resume accounting.")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError(f"Dataloader '{child_name}' exposes invalid logical batch_size {batch_size!r}.")
        return int(batch_size)

    def _get_consumed_samples(self, child_name: str, batch: Any) -> int:
        """Infer how many raw samples a child dataloader consumed for one batch."""
        consumed_samples = _read_collate_consumed_samples(batch)
        if consumed_samples is not None:
            return consumed_samples
        return self._get_task_batch_size(child_name)

    def _invalidate_exact_resume_state(self, child_name: str, reason: str) -> None:
        """Record why this child cannot be rebuilt from exact live cursors."""
        self._exact_resume_states[child_name] = None
        self._exact_next_worker_ids[child_name] = None
        self._exact_resume_unavailable_reasons[child_name] = reason

    def _record_exact_resume_state(self, child_name: str, batch: Any) -> None:
        """Capture the final consumed cursor for the worker that returned one raw batch."""
        state_namespace = _leaf_no_replace_state_namespace(self.dataloaders[child_name])
        if state_namespace is None or self._exact_resume_states[child_name] is None:
            return
        if not isinstance(batch, dict):
            self._invalidate_exact_resume_state(child_name, "returned batch is not a dictionary")
            return
        metadata = {key: _read_batch_metadata_list(batch, key) for key in _EXACT_RESUME_BATCH_KEYS}
        missing_keys = [key for key, values in metadata.items() if values is None]
        if missing_keys:
            self._invalidate_exact_resume_state(
                child_name,
                f"returned batch is missing exact cursor metadata {missing_keys}",
            )
            return
        values_by_key = {key: values for key, values in metadata.items() if values is not None}
        raw_sample_count = _read_collate_consumed_samples(batch)
        vector_lengths = {len(values) for values in values_by_key.values()}
        if raw_sample_count is None or vector_lengths != {raw_sample_count} or raw_sample_count <= 0:
            self._invalidate_exact_resume_state(
                child_name,
                f"exact cursor vector lengths {sorted(vector_lengths)} do not match raw sample count {raw_sample_count!r}",
            )
            return

        worker_ids = [int(value) for value in values_by_key["sample_worker_id"]]
        anchor_epochs = [int(value) for value in values_by_key["sample_resume_anchor_epoch"]]
        anchor_indices = [int(value) for value in values_by_key["sample_resume_anchor_index"]]
        anchor_sample_offsets = [int(value) for value in values_by_key["sample_resume_anchor_sample_offset"]]
        sample_indices = [int(value) for value in values_by_key["sample_index"]]
        stream_names = [str(value) for value in values_by_key["sample_stream_name"]]
        topology_fingerprints = [str(value) for value in values_by_key["sample_topology_fingerprint"]]
        identity_vectors = {
            "sample_worker_id": worker_ids,
            "sample_stream_name": stream_names,
            "sample_topology_fingerprint": topology_fingerprints,
        }
        mixed_identity_keys = [key for key, values in identity_vectors.items() if len(set(values)) != 1]
        if mixed_identity_keys:
            self._invalidate_exact_resume_state(
                child_name,
                f"one raw batch contains mixed exact cursor identities {mixed_identity_keys}",
            )
            return
        if stream_names[0] != state_namespace:
            self._invalidate_exact_resume_state(
                child_name,
                f"batch stream {stream_names[0]!r} does not match child stream {state_namespace!r}",
            )
            return

        seen_anchors: set[tuple[int, int, int]] = set()
        previous_anchor: tuple[int, int, int] | None = None
        previous_sample_index = 0
        cursor_rows = zip(
            anchor_epochs,
            anchor_indices,
            anchor_sample_offsets,
            sample_indices,
            strict=True,
        )
        for row_index, (anchor_epoch, anchor_index, anchor_sample_offset, sample_index) in enumerate(cursor_rows):
            anchor = (anchor_epoch, anchor_index, anchor_sample_offset)
            if any(value < 0 for value in anchor) or sample_index <= 0:
                self._invalidate_exact_resume_state(
                    child_name,
                    f"one raw batch contains an invalid exact cursor position at row {row_index}",
                )
                return
            if anchor != previous_anchor:
                if anchor in seen_anchors:
                    self._invalidate_exact_resume_state(
                        child_name,
                        f"one raw batch returns to an earlier exact cursor anchor at row {row_index}",
                    )
                    return
                seen_anchors.add(anchor)
                previous_anchor = anchor
                previous_sample_index = 0
            if sample_index <= previous_sample_index:
                self._invalidate_exact_resume_state(
                    child_name,
                    f"sample offsets are not strictly increasing within one cursor anchor at row {row_index}",
                )
                return
            previous_sample_index = sample_index

        worker_id = worker_ids[0]
        num_workers = getattr(self.dataloaders[child_name], "num_workers", 0)
        if not isinstance(num_workers, int) or isinstance(num_workers, bool) or not 0 <= worker_id < num_workers:
            self._invalidate_exact_resume_state(
                child_name,
                f"batch worker {worker_id!r} is invalid for {num_workers!r} workers",
            )
            return
        exact_resume_states = self._exact_resume_states[child_name]
        assert exact_resume_states is not None
        exact_resume_states[str(worker_id)] = {
            "epoch": anchor_epochs[-1],
            "anchor_epoch": anchor_epochs[-1],
            "anchor_index": anchor_indices[-1],
            "anchor_sample_offset": anchor_sample_offsets[-1],
            "sample_offset": sample_indices[-1],
            "topology_fingerprint": topology_fingerprints[0],
        }
        self._exact_next_worker_ids[child_name] = (
            (worker_id + 1) % num_workers if _leaf_dataloader_in_order(self.dataloaders[child_name]) else 0
        )

    def _reset_child_live_resume_state(self, child_name: str) -> None:
        """Reset live exact-cursor tracking at a fresh child-stream boundary."""
        self._live_returned_batches[child_name] = 0
        self._exact_resume_states[child_name] = {}
        self._exact_next_worker_ids[child_name] = None
        self._exact_resume_unavailable_reasons[child_name] = None

    def _timeout_recovery_is_sample_exact(self, child_name: str) -> bool:
        """Return whether coarse or live-cursor accounting identifies the exact next sample."""
        dataloader = self.dataloaders[child_name]
        num_workers = getattr(dataloader, "num_workers", 0)
        if isinstance(num_workers, bool) or not isinstance(num_workers, int) or num_workers < 0:
            raise RuntimeError(f"Invalid DataLoader worker count {num_workers!r} for child {child_name!r}.")
        coarse_resume_is_exact = num_workers <= 1 or self._get_task_batch_size(child_name) == 1
        exact_live_state_is_available = self._live_returned_batches[child_name] == 0 or (
            self._exact_resume_states[child_name] is not None and len(self._exact_resume_states[child_name] or {}) > 0
        )
        return coarse_resume_is_exact or exact_live_state_is_available

    def _reset_lazy_child_iterators(
        self,
        pending_start_indices: dict[str, int] | None = None,
        pending_batch_counts: dict[str, int] | None = None,
    ) -> None:
        """Reset cached iterators and pending child offsets."""
        self._shutdown_all_task_iterators()
        self._release_sigchld_guard()
        self.iterators = {name: None for name in self.dataloaders}
        self._pending_start_indices = (
            {name: 0 for name in self.dataloaders} if pending_start_indices is None else pending_start_indices
        )
        self._pending_batch_counts = (
            {name: 0 for name in self.dataloaders} if pending_batch_counts is None else pending_batch_counts
        )
        for child_name in self.dataloaders:
            self._reset_child_live_resume_state(child_name)
            self._worker_failure_recovery_counts[child_name] = 0
            self._worker_failure_pending_skips[child_name] = {}
        self._worker_failure_recovery_timeout_children = set()
        self._active_fetch_transactions = {name: None for name in self.dataloaders}
        # A reset marks a fresh resume boundary: the next build of each child is
        # a "first build" again, so the authoritative NSL_STATE_JSON state wins
        # over the coarse WDS_START_INDEX override (see _build_iterator).
        self._child_iterator_built_once = set()
        self._iterators_initialized = False
        self._iterator_lru.clear()

    def _get_or_build_child_iterator(
        self,
        child_name: str,
        timeout_override_seconds: float | None = None,
    ) -> Iterator[Any]:
        """Return one live child iterator, constructing it lazily when needed."""
        iterator = self.iterators[child_name]
        if iterator is None:
            self._enforce_iterator_limit(child_name)
            iterator = self._build_iterator(child_name, timeout_override_seconds)
            self.iterators[child_name] = iterator
            self._mark_iterator_used(child_name)
        return iterator

    def _child_timeout_context(
        self,
        child_name: str,
        iterator: Iterator[Any] | None,
    ) -> str:
        """Describe one timed-out child without logging sample payloads."""
        dataloader = self.dataloaders[child_name]
        state_namespace = _leaf_no_replace_state_namespace(dataloader)
        rank = os.environ.get("RANK", os.environ.get("SLURM_PROCID", "unknown"))
        host = os.uname().nodename
        dataset = getattr(dataloader, "dataset", None)
        configured_timeout_seconds = getattr(dataloader, "timeout", None)
        effective_timeout_seconds = getattr(iterator, "_timeout", configured_timeout_seconds)
        return (
            f"owner={type(self).__name__} child={child_name!r} rank={rank} host={host} "
            f"dataset_type={type(dataset).__name__} state_namespace={state_namespace!r} "
            f"pending_batches={self._pending_batch_counts[child_name]} "
            f"pending_samples={self._pending_start_indices[child_name]} "
            f"configured_timeout_seconds={configured_timeout_seconds!r} "
            f"effective_timeout_seconds={effective_timeout_seconds!r} "
            f"recovery_timeout_seconds={self.child_timeout_recovery_timeout_seconds!r} "
            f"{_iterator_timeout_diagnostics(iterator)}"
        )

    def _child_supports_native_failure_quarantine(self, child_name: str) -> bool:
        """Return whether a child can skip post-shuffle outputs from an exact cursor."""
        dataloader = self.dataloaders[child_name]
        if _leaf_no_replace_state_namespace(dataloader) is None:
            return False
        dataset = getattr(dataloader, "dataset", None)
        dataset_config = getattr(dataset, "config", None)
        return bool(getattr(dataset_config, "no_replace_resumable_shuffle", False)) and not _leaf_dataloader_in_order(
            dataloader
        )

    def _recover_native_worker_failure(
        self,
        child_name: str,
        failed_worker_ids: list[int],
        *,
        error: RuntimeError | None = None,
    ) -> None:
        """Rebuild one natively crashed pool and quarantine its pending output region."""
        if not failed_worker_ids:
            raise RuntimeError(f"Native worker recovery for child {child_name!r} received no failed worker IDs.")
        iterator = self.iterators.get(child_name)
        context = self._child_timeout_context(child_name, iterator)
        workers = getattr(iterator, "_workers", None)
        worker_failures: list[tuple[int, int | None, int | None]] = []
        if isinstance(workers, (list, tuple)):
            for worker_id in failed_worker_ids:
                worker = workers[worker_id]
                worker_failures.append((worker_id, _worker_pid(worker), _worker_exitcode(worker)))

        next_recovery_count = self._worker_failure_recovery_counts[child_name] + 1
        if next_recovery_count > self.child_worker_failure_retries:
            self._shutdown_classified_failed_task_iterator(child_name)
            raise RuntimeError(
                f"Child DataLoader native worker recovery exhausted after "
                f"{self._worker_failure_recovery_counts[child_name]}/{self.child_worker_failure_retries} rebuilds; "
                f"failures={worker_failures}; {context}."
            ) from error
        quarantine_outputs = self.child_worker_failure_quarantine_outputs
        if quarantine_outputs > 0 and not self._child_supports_native_failure_quarantine(child_name):
            self._shutdown_classified_failed_task_iterator(child_name)
            raise RuntimeError(
                "Child DataLoader native worker recovery requires a ready-first resumable no-replace shuffle so "
                f"the failed physical worker has the same logical cursor and its crashing output region can be "
                f"skipped exactly; failures={worker_failures}; {context}."
            ) from error

        exact_resume_states = self._exact_resume_states[child_name]
        missing_worker_states = []
        if quarantine_outputs > 0:
            missing_worker_states = [
                worker_id
                for worker_id in failed_worker_ids
                if exact_resume_states is None or str(worker_id) not in exact_resume_states
            ]
        if missing_worker_states:
            self._shutdown_classified_failed_task_iterator(child_name)
            raise RuntimeError(
                "Child DataLoader native worker recovery refused because the failed workers have no last-returned "
                f"exact cursor; missing_worker_states={missing_worker_states}, failures={worker_failures}; {context}."
            ) from error

        pending_skips = self._worker_failure_pending_skips[child_name]
        for worker_id in failed_worker_ids:
            pending_skips[worker_id] = pending_skips.get(worker_id, 0) + quarantine_outputs
        self._worker_failure_recovery_counts[child_name] = next_recovery_count
        self._worker_failure_recovery_timeout_children.add(child_name)
        self._shutdown_classified_failed_task_iterator(child_name)
        logger.warning(
            "Child DataLoader worker exited under a recoverable native signal; rebuilding its worker pool from "
            "the last returned exact cursor and quarantining post-shuffle outputs; owner=%s child=%r "
            "recovery=%d/%d quarantine_outputs=%d pending_worker_skips=%s failures=%s %s",
            type(self).__name__,
            child_name,
            next_recovery_count,
            self.child_worker_failure_retries,
            quarantine_outputs,
            dict(sorted(pending_skips.items())),
            worker_failures,
            context,
        )

    def _recover_dead_worker_pools(self) -> set[int]:
        """Recover crashed descendants and return every recovered physical PID."""
        recovered_worker_pids: set[int] = set()
        for child_dataloader in self.dataloaders.values():
            recover_nested_workers = getattr(child_dataloader, "_recover_dead_worker_pools", None)
            if callable(recover_nested_workers):
                nested_recovered_worker_pids = recover_nested_workers()
                if not isinstance(nested_recovered_worker_pids, set) or any(
                    isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0
                    for pid in nested_recovered_worker_pids
                ):
                    raise RuntimeError(
                        "Nested tokenizer dataloader returned invalid recovered worker PIDs: "
                        f"{nested_recovered_worker_pids!r}."
                    )
                recovered_worker_pids.update(nested_recovered_worker_pids)

        for child_name, iterator in tuple(self.iterators.items()):
            if iterator is None:
                continue
            unrecoverable_failures = _unrecoverable_failed_workers(iterator)
            if unrecoverable_failures:
                context = self._child_timeout_context(child_name, iterator)
                self._shutdown_classified_failed_task_iterator(child_name)
                raise RuntimeError(
                    "Child DataLoader worker exited with a signal or status that is unsafe to quarantine "
                    f"automatically; failures={unrecoverable_failures}; {context}."
                )
            failed_worker_ids = _recoverable_failed_worker_ids(iterator)
            if failed_worker_ids:
                workers = getattr(iterator, "_workers", None)
                if isinstance(workers, (list, tuple)):
                    recovered_worker_pids.update(
                        pid for worker_id in failed_worker_ids if (pid := _worker_pid(workers[worker_id])) is not None
                    )
                self._recover_native_worker_failure(child_name, failed_worker_ids)
                continue
        return recovered_worker_pids

    def _recover_pending_worker_failures(self) -> set[int]:
        """Let the outermost active fetch associate deferred SIGCHLD state globally."""
        global _sigchld_recovery_in_progress
        global _sigchld_worker_exit_pending

        if not _sigchld_worker_exit_pending:
            return set()
        if _sigchld_safe_fetch_depth > 0:
            return set()
        if _sigchld_recovery_in_progress:
            return set()
        _sigchld_recovery_in_progress = True
        try:
            # Clear the event before inspection so a SIGCHLD that arrives
            # during recovery remains latched for the next safe boundary.
            _sigchld_worker_exit_pending = False
            deferred_failures = _drain_deferred_dataloader_worker_failures()
            # Every nonterminal iterator shutdown first enters this method, so
            # a DataLoader pool cannot disappear from the ownership tree
            # between the latch and this scan. An empty displaced-handler
            # result is therefore safe only when this independent public-
            # exitcode scan is also empty; that case is an unrelated SIGCHLD.
            recovered_worker_pids = self._recover_dead_worker_pools()
            deferred_failure_pids = [_worker_pids_from_error(error) for error in deferred_failures]
            failures_without_pids = [
                str(error)
                for error, reported_pids in zip(deferred_failures, deferred_failure_pids, strict=True)
                if not reported_pids
            ]
            unknown_worker_pids = set().union(*deferred_failure_pids) - recovered_worker_pids
            if failures_without_pids or unknown_worker_pids:
                raise RuntimeError(
                    "Deferred DataLoader worker failures were not fully associated with recoverable active tokenizer "
                    f"worker pools; unknown_worker_pids={sorted(unknown_worker_pids)} "
                    f"failures_without_pids={failures_without_pids} "
                    f"recovered_worker_pids={sorted(recovered_worker_pids)}."
                ) from deferred_failures[0]
            return recovered_worker_pids
        finally:
            _sigchld_recovery_in_progress = False

    def _acknowledge_native_worker_recovery(self, child_name: str, batch: Any) -> None:
        """Clear served quarantines without replenishing the stream retry budget."""
        pending_skips = self._worker_failure_pending_skips[child_name]
        if not pending_skips:
            return
        for worker_id in _slow_fetch_worker_ids(batch):
            pending_skips.pop(worker_id, None)

    def _next_child_batch(self, child_name: str) -> Any:
        """Fetch one batch, rebuilding timed-out or natively crashed worker pools safely."""
        transaction = self._active_fetch_transactions[child_name]
        if transaction is None:
            transaction = _ChildFetchTransaction(
                use_recovery_timeout=child_name in self._worker_failure_recovery_timeout_children
            )
            self._active_fetch_transactions[child_name] = transaction
        try:
            batch = self._next_child_batch_in_transaction(child_name, transaction)
        except _DeferredWorkerFailurePollTimeout:
            # The outer wrapper owns the process-global sibling recovery. Keep
            # this logical fetch's deadline and rebuild counters for its retry.
            raise
        except BaseException:
            self._active_fetch_transactions[child_name] = None
            raise
        self._active_fetch_transactions[child_name] = None
        return batch

    def _next_child_batch_in_transaction(
        self,
        child_name: str,
        transaction: _ChildFetchTransaction,
    ) -> Any:
        """Continue one logical child fetch across any deferred nested retries."""
        # Overall latency includes pool construction for diagnostics, while the
        # queue-wait deadline starts only after each individual pool is ready.
        while True:
            timeout_override_seconds = None
            if transaction.use_recovery_timeout and not transaction.build_with_steady_timeout:
                timeout_override_seconds = self.child_timeout_recovery_timeout_seconds
            iterator = self.iterators.get(child_name)
            poll_timeout: float | None = None
            try:
                with _safe_dataloader_fetch_boundary():
                    iterator = self._get_or_build_child_iterator(child_name, timeout_override_seconds)
                    transaction.build_with_steady_timeout = False
                    if iterator is not transaction.iterator:
                        transaction.iterator = iterator
                        transaction.queue_timeout_seconds = _worker_failure_queue_timeout(iterator)
                        transaction.deadline = (
                            None
                            if transaction.queue_timeout_seconds is None or transaction.queue_timeout_seconds <= 0
                            else time.monotonic() + transaction.queue_timeout_seconds
                        )
                    remaining_attempt_seconds = (
                        None if transaction.deadline is None else transaction.deadline - time.monotonic()
                    )
                    if remaining_attempt_seconds is not None and remaining_attempt_seconds <= 0:
                        poll_timeout = _worker_failure_poll_timeout(iterator)
                        raise RuntimeError(f"DataLoader timed out after {transaction.queue_timeout_seconds} seconds")
                    poll_timeout = _worker_failure_poll_timeout(iterator, remaining_attempt_seconds)
                    with _temporary_iterator_timeout(iterator, poll_timeout):
                        batch = next(iterator)
            except StopIteration as exhausted_error:
                if transaction.exhausted_rebuilds >= 1:
                    self._shutdown_task_iterator(child_name)
                    raise RuntimeError(
                        f"Child DataLoader {child_name!r} remained exhausted after one iterator rebuild; "
                        "refusing to end the mixed training stream because that would silently omit this task. "
                        "Inspect the child shard manifest, filters, and worker assignment for an empty iterable."
                    ) from exhausted_error
                self._pending_start_indices[child_name] = 0
                self._pending_batch_counts[child_name] = 0
                self._reset_child_live_resume_state(child_name)
                self._shutdown_task_iterator(child_name)
                transaction.exhausted_rebuilds += 1
                transaction.build_with_steady_timeout = True
                transaction.iterator = None
                transaction.queue_timeout_seconds = None
                transaction.deadline = None
                continue
            except RuntimeError as error:
                is_poll_timeout = poll_timeout is not None and _is_dataloader_timeout(error)
                is_deferred_poll_timeout = isinstance(error, _DeferredWorkerFailurePollTimeout)
                if _sigchld_worker_exit_pending:
                    recovered_worker_pids = self._recover_pending_worker_failures()
                    if _sigchld_safe_fetch_depth > 0:
                        if is_poll_timeout:
                            raise _DeferredWorkerFailurePollTimeout(
                                "A tokenizer child fetch reached a worker-failure poll boundary."
                            ) from error
                        raise
                    if recovered_worker_pids:
                        reported_worker_pids = _worker_pids_from_error(error)
                        unknown_worker_pids = reported_worker_pids - recovered_worker_pids
                        if unknown_worker_pids:
                            raise RuntimeError(
                                "A DataLoader worker error interrupted a tokenizer fetch but was not fully "
                                "associated with the centrally recovered pools; "
                                f"reported_worker_pids={sorted(reported_worker_pids)} "
                                f"unknown_worker_pids={sorted(unknown_worker_pids)} "
                                f"recovered_worker_pids={sorted(recovered_worker_pids)}."
                            ) from error
                        if not reported_worker_pids and not is_poll_timeout and not is_deferred_poll_timeout:
                            raise
                        current_child_rebuilt = self.iterators.get(child_name) is not iterator
                        transaction.use_recovery_timeout = transaction.use_recovery_timeout or current_child_rebuilt
                        logger.warning(
                            "Associated a process-global DataLoader worker failure with active tokenizer pools; "
                            "retrying the interrupted fetch after centralized recovery; owner=%s child=%r "
                            "recovered_worker_pids=%s current_child_rebuilt=%s",
                            type(self).__name__,
                            child_name,
                            sorted(recovered_worker_pids),
                            current_child_rebuilt,
                        )
                        continue
                    if is_deferred_poll_timeout:
                        continue
                if is_poll_timeout:
                    if transaction.deadline is None or time.monotonic() < transaction.deadline:
                        continue
                unrecoverable_failures = _unrecoverable_failed_workers(iterator)
                if unrecoverable_failures:
                    context = self._child_timeout_context(child_name, iterator)
                    self._shutdown_classified_failed_task_iterator(child_name)
                    raise RuntimeError(
                        "Child DataLoader worker exited with a signal or status that is unsafe to quarantine "
                        f"automatically; failures={unrecoverable_failures}; {context}."
                    ) from error
                failed_worker_ids = _recoverable_failed_worker_ids(iterator, error)
                if failed_worker_ids:
                    self._recover_native_worker_failure(child_name, failed_worker_ids, error=error)
                    transaction.use_recovery_timeout = True
                    continue
                if not _is_dataloader_timeout(error):
                    raise
                context = self._child_timeout_context(child_name, iterator)
                self._shutdown_task_iterator(child_name)
                if not self._timeout_recovery_is_sample_exact(child_name):
                    dataloader = self.dataloaders[child_name]
                    unavailable_reason = self._exact_resume_unavailable_reasons[child_name]
                    raise RuntimeError(
                        "Child DataLoader timeout recovery refused because aggregate returned-sample accounting "
                        "cannot reconstruct the exact next sample for a multiworker loader with batch_size > 1; "
                        f"num_workers={dataloader.num_workers} batch_size={dataloader.batch_size} "
                        f"exact_cursor_error={unavailable_reason!r}; {context}. "
                        "The worker pool was shut down without retrying to prevent sample identity drift."
                    ) from error
                if transaction.timeout_rebuilds >= self.child_timeout_retries:
                    raise RuntimeError(
                        f"Child DataLoader timeout recovery exhausted after "
                        f"{transaction.timeout_rebuilds}/{self.child_timeout_retries} rebuilds; "
                        f"{context}. The worker pool was rebuilt from the last returned-batch offset after each "
                        "earlier timeout."
                    ) from error
                transaction.timeout_rebuilds += 1
                logger.warning(
                    "Child DataLoader timed out; rebuilding its worker pool from the last returned-batch offset "
                    "before rebuild %d/%d; %s",
                    transaction.timeout_rebuilds,
                    self.child_timeout_retries,
                    context,
                )
                transaction.use_recovery_timeout = True
                continue

            if timeout_override_seconds is not None:
                _restore_iterator_steady_timeout(
                    self.dataloaders[child_name],
                    self.iterators.get(child_name),
                )
            self._worker_failure_recovery_timeout_children.discard(child_name)
            self._record_exact_resume_state(child_name, batch)
            self._acknowledge_native_worker_recovery(child_name, batch)
            self._pending_start_indices[child_name] += self._get_consumed_samples(child_name, batch)
            self._pending_batch_counts[child_name] += 1
            self._live_returned_batches[child_name] += 1
            self._mark_iterator_used(child_name)
            fetch_seconds = time.monotonic() - transaction.overall_fetch_started_at
            warning_threshold = self.child_slow_fetch_warning_seconds
            if warning_threshold is not None and fetch_seconds >= warning_threshold:
                try:
                    dataset_names, source_names, shard_fingerprints, sample_fingerprints = _slow_fetch_source_identity(
                        batch
                    )
                    worker_ids = _slow_fetch_worker_ids(batch)
                    worker_timing = _slow_fetch_worker_timing(batch)
                    logger.warning(
                        "Slow child DataLoader fetch completed; owner=%s child=%r rank=%s host=%s "
                        "fetch_seconds=%.3f warning_threshold_seconds=%.3f returned_batch=%d worker_ids=%s "
                        "worker_timing=%s dataset_names=%s source_names=%s shard_fingerprints=%s "
                        "sample_fingerprints=%s",
                        type(self).__name__,
                        child_name,
                        os.environ.get("RANK", os.environ.get("SLURM_PROCID", "unknown")),
                        os.uname().nodename,
                        fetch_seconds,
                        warning_threshold,
                        self._live_returned_batches[child_name],
                        worker_ids,
                        worker_timing,
                        dataset_names,
                        source_names,
                        shard_fingerprints,
                        sample_fingerprints,
                    )
                except Exception:
                    logger.exception(
                        "Slow child DataLoader fetch completed but source attribution failed; "
                        "owner=%s child=%r rank=%s host=%s fetch_seconds=%.3f "
                        "warning_threshold_seconds=%.3f returned_batch=%d",
                        type(self).__name__,
                        child_name,
                        os.environ.get("RANK", os.environ.get("SLURM_PROCID", "unknown")),
                        os.uname().nodename,
                        fetch_seconds,
                        warning_threshold,
                        self._live_returned_batches[child_name],
                    )
            return batch

    def get_batch_size(self) -> int:
        """Get minimum batch size across all child dataloaders."""
        return self.batch_size


class MultiSourceTaskDataloader(_LazyChildIteratorMixin):
    """Collapse bucket-specific child loaders behind one logical task name.

    Each call advances a wrapper-local occurrence counter and chooses a bucket
    from a deterministically shuffled weighted cycle. This keeps exact
    per-cycle bucket counts while avoiding global RNG state or optimizer-step
    coupling, so resume only needs the number of prior calls to this wrapper.
    """

    def __init__(
        self,
        dataloaders: dict[str, DataLoader],
        weights: dict[str, int],
        task_type: str,
        resolved_task_types: dict[str, str] | None = None,
        bucket_key: str = "bucket_kind",
        seed: int = 0,
        namespace: str = _MULTISOURCE_TASK_NAMESPACE,
        max_active_iterators: int | None = None,
        child_timeout_retries: int = 0,
        child_timeout_recovery_timeout_seconds: float | None = None,
        child_worker_failure_retries: int = 0,
        child_worker_failure_quarantine_outputs: int = 0,
        reset_on_iter: bool = False,
        child_slow_fetch_warning_seconds: float | None = None,
    ) -> None:
        """Initialize the logical-task wrapper.

        Args:
            dataloaders: Child dataloaders keyed by bucket name.
            weights: Positive integer bucket counts in each shuffled cycle.
            task_type: Logical task name exposed to model logging/losses.
            resolved_task_types: Optional mapping from bucket name to the
                concrete task name used by runtime-override lookups.
            bucket_key: Batch metadata key that stores the selected bucket.
            seed: Recipe seed used for deterministic cycle shuffling.
            namespace: Stable seed namespace. Changing it reshuffles all cycles.
            max_active_iterators: Optional cap on live child iterators.
            child_timeout_retries: Number of worker-pool rebuilds after a
                PyTorch DataLoader timeout.
            child_timeout_recovery_timeout_seconds: Optional timeout captured
                only by rebuilt child worker pools after a timeout.
            child_worker_failure_retries: Number of failed worker-pool rebuilds
                allowed after recoverable native fatal signals before the next
                explicit stream reset/resume boundary.
            child_worker_failure_quarantine_outputs: Number of post-shuffle
                outputs skipped for each failed logical worker on every rebuild.
            reset_on_iter: Whether each ``iter(loader)`` call resets the
                wrapper-local occurrence and child iterators. Keep disabled for
                training/resume streams; enable for fixed validation slices.
            child_slow_fetch_warning_seconds: Optional completed-fetch duration
                that emits privacy-safe source attribution without changing order.
        """
        if len(dataloaders) == 0:
            raise ValueError("MultiSourceTaskDataloader requires at least one child dataloader.")
        if not isinstance(task_type, str) or not task_type:
            raise ValueError("MultiSourceTaskDataloader task_type must be one non-empty string.")
        get_task_family(task_type)
        missing_weights = set(dataloaders) - set(weights)
        unknown_weights = set(weights) - set(dataloaders)
        if missing_weights or unknown_weights:
            raise ValueError(
                "MultiSourceTaskDataloader weights must match dataloader keys; "
                f"missing={sorted(missing_weights)}, unknown={sorted(unknown_weights)}"
            )
        for bucket_name, count in weights.items():
            if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
                raise ValueError(f"Bucket weight for '{bucket_name}' must be positive, got {count}.")
        if resolved_task_types is not None:
            unknown_resolved_tasks = set(resolved_task_types) - set(dataloaders)
            if unknown_resolved_tasks:
                raise ValueError(
                    "MultiSourceTaskDataloader resolved_task_types contains unknown buckets: "
                    f"{sorted(unknown_resolved_tasks)}"
                )
            invalid_resolved_tasks = {
                bucket_name: resolved_task_type
                for bucket_name, resolved_task_type in resolved_task_types.items()
                if not isinstance(resolved_task_type, str) or not resolved_task_type
            }
            if invalid_resolved_tasks:
                raise ValueError(
                    "MultiSourceTaskDataloader resolved task names must be non-empty strings, "
                    f"got {invalid_resolved_tasks}."
                )
            for resolved_task_type in resolved_task_types.values():
                get_task_family(resolved_task_type)

        self.dataloaders = dataloaders
        self.weights = dict(weights)
        self.task_type = task_type
        self.resolved_task_types = dict(resolved_task_types or {name: name for name in dataloaders})
        self.bucket_key = bucket_key
        self.seed = seed
        self.namespace = namespace
        self.reset_on_iter = reset_on_iter
        self._cycle_pattern = [name for name, count in self.weights.items() for _ in range(count)]
        self._cycle_counts = dict(self.weights)
        self._current_cycle_index: int | None = None
        self._current_cycle: list[str] = []
        self._occurrence = 0
        self._init_lazy_child_iterators(
            max_active_iterators,
            child_timeout_retries,
            child_timeout_recovery_timeout_seconds,
            child_worker_failure_retries,
            child_worker_failure_quarantine_outputs,
            child_slow_fetch_warning_seconds,
        )
        first_dl = next(iter(self.dataloaders.values()))
        self.dataset = first_dl.dataset if hasattr(first_dl, "dataset") else first_dl

    def __iter__(self) -> "MultiSourceTaskDataloader":
        """Return self, optionally resetting for fixed validation slices."""
        if self.reset_on_iter:
            self.reset()
        return self

    def _cycle_for_index(self, cycle_index: int) -> list[str]:
        """Return the deterministic shuffled cycle for one cycle index."""
        if self._current_cycle_index == cycle_index:
            return self._current_cycle

        cycle = list(self._cycle_pattern)
        cycle_rng = random.Random(_stable_cycle_seed(self.namespace, self.seed, cycle_index))
        cycle_rng.shuffle(cycle)
        self._current_cycle_index = cycle_index
        self._current_cycle = cycle
        return cycle

    def _select_bucket(self, occurrence: int) -> str:
        """Select the bucket for one wrapper occurrence."""
        cycle_index, index_in_cycle = divmod(occurrence, len(self._cycle_pattern))
        return self._cycle_for_index(cycle_index)[index_in_cycle]

    def _count_buckets_before(self, occurrence_count: int) -> dict[str, int]:
        """Count how many batches each child consumed before an occurrence."""
        full_cycles, tail = divmod(occurrence_count, len(self._cycle_pattern))
        counts = {name: self._cycle_counts[name] * full_cycles for name in self.dataloaders}
        if tail > 0:
            partial_cycle = self._cycle_for_index(full_cycles)
            for bucket_name in partial_cycle[:tail]:
                counts[bucket_name] += 1
        return counts

    def set_start_iteration(self, start_iteration: int) -> None:
        """Resume the logical task from a wrapper-local occurrence count."""
        if start_iteration < 0:
            raise ValueError(f"start_iteration must be non-negative, got {start_iteration}")
        self._recover_before_iterator_shutdown()
        self._occurrence = start_iteration
        bucket_batch_counts = self._count_buckets_before(start_iteration)

        pending_start_indices = {}
        for bucket_name in self.dataloaders:
            child_loader = self.dataloaders[bucket_name]
            child_count = bucket_batch_counts[bucket_name]
            child_set_start_iteration = getattr(child_loader, "set_start_iteration", None)
            if callable(child_set_start_iteration):
                child_set_start_iteration(child_count)
                pending_start_indices[bucket_name] = 0
            else:
                pending_start_indices[bucket_name] = child_count * self._get_task_batch_size(bucket_name)
        self._reset_lazy_child_iterators(pending_start_indices, bucket_batch_counts)

    def __next__(self) -> dict[str, Any]:
        """Fetch the next bucket batch and stamp logical/resolved task metadata."""
        self._ensure_iterators_initialized()
        self._recover_pending_worker_failures()
        bucket_name = self._select_bucket(self._occurrence)
        batch = self._next_child_batch(bucket_name)
        self._occurrence += 1
        self._recover_pending_worker_failures()

        resolved_task_type = self.resolved_task_types.get(bucket_name, bucket_name)
        if isinstance(batch, dict):
            batch["task_type"] = self.task_type
            batch["resolved_task_type"] = resolved_task_type
            batch[self.bucket_key] = bucket_name
            return batch
        return {
            "task_type": self.task_type,
            "resolved_task_type": resolved_task_type,
            self.bucket_key: bucket_name,
            "data": batch,
        }

    def reset(self) -> None:
        """Reset bucket iterators and occurrence state."""
        self._occurrence = 0
        self._current_cycle_index = None
        self._current_cycle = []
        self._reset_lazy_child_iterators()


class PatternDataloader(_LazyChildIteratorMixin):
    """Multi-task dataloader with pattern-based mixing.

    Cycles through multiple dataloaders according to a specified pattern,
    allowing fine-grained control over task mixing ratios or an explicit
    ordered task schedule.

    Example usage with LazyCall:
        ```python
        from imaginaire.lazy_config import LazyCall as L

        train_dataloader = L(PatternDataloader)(
            dataloaders=dict(
                image_text=L(DataLoader)(dataset=..., batch_size=64),
                image_rec=L(DataLoader)(dataset=..., batch_size=8),
            ),
            pattern=dict(image_text=2, image_rec=1),  # 2:1 ratio
        )
        ```

    Args:
        dataloaders: Dictionary mapping task names to DataLoader instances.
        pattern: Either a dictionary mapping task names to repetition counts,
                 or an explicit ordered list of task names. For dictionaries,
                 e.g., {"image_text": 2, "image_rec": 1} means image_text
                 appears twice as often as image_rec before deterministic
                 shuffling. Lists are consumed in the provided order.
        interleave_task: Optional task name to insert between main tasks.
        seed: Random seed for pattern shuffling. Default: 0.

    Yields:
        Batches from the selected dataloader with "task_type" field added.
    """

    def __init__(
        self,
        dataloaders: dict[str, DataLoader],
        pattern: dict[str, int] | list[PatternEntry],
        interleave_task: str | None = None,
        seed: int = 0,
        max_active_iterators: int | None = None,
        child_timeout_retries: int = 0,
        child_timeout_recovery_timeout_seconds: float | None = None,
        child_worker_failure_retries: int = 0,
        child_worker_failure_quarantine_outputs: int = 0,
        recycle_task_names_before_validation: Sequence[str] = (),
        child_slow_fetch_warning_seconds: float | None = None,
    ) -> None:
        """Initialize pattern dataloader.

        Args:
            dataloaders: Dict mapping task names to DataLoader instances.
            pattern: Dict mapping task names to repetition counts, or an
                explicit ordered list of task names.
            interleave_task: Optional task to insert between main tasks.
            seed: Random seed for reproducible pattern shuffling.
            max_active_iterators: Optional cap on the number of live child
                iterators. When set, least-recently-used inactive iterators are
                torn down before a new one is spawned to bound worker residency.
            child_timeout_retries: Number of worker-pool rebuilds after a
                PyTorch DataLoader timeout.
            child_timeout_recovery_timeout_seconds: Optional timeout captured
                only by rebuilt child worker pools after a timeout.
            child_worker_failure_retries: Number of failed worker-pool rebuilds
                allowed after recoverable native fatal signals before the next
                explicit stream reset/resume boundary.
            child_worker_failure_quarantine_outputs: Number of post-shuffle
                outputs skipped for each failed logical worker on every rebuild.
            recycle_task_names_before_validation: Concrete task names whose
                persistent child workers the tokenizer trainer should close
                before periodic validation and rebuild from exact live cursors
                afterwards.
            child_slow_fetch_warning_seconds: Optional completed-fetch duration
                that emits privacy-safe source attribution without changing order.
        """
        if len(dataloaders) == 0:
            raise ValueError("PatternDataloader requires at least one child dataloader.")
        if (
            not isinstance(recycle_task_names_before_validation, Sequence)
            or isinstance(recycle_task_names_before_validation, (str, bytes))
            or any(
                not isinstance(task_name, str) or not task_name for task_name in recycle_task_names_before_validation
            )
        ):
            raise TypeError(
                "recycle_task_names_before_validation must be a non-string sequence of non-empty task names, "
                f"got {recycle_task_names_before_validation!r}."
            )
        normalized_recycle_task_names = tuple(recycle_task_names_before_validation)
        self.dataloaders = dataloaders
        unknown_recycle_tasks = set(normalized_recycle_task_names) - set(dataloaders)
        if unknown_recycle_tasks:
            raise ValueError(
                f"recycle_task_names_before_validation references unknown tasks {sorted(unknown_recycle_tasks)}."
            )
        if len(set(normalized_recycle_task_names)) != len(normalized_recycle_task_names):
            raise ValueError(
                "recycle_task_names_before_validation must not contain duplicate task names, "
                f"got {recycle_task_names_before_validation!r}."
            )
        self.recycle_task_names_before_validation = normalized_recycle_task_names

        shuffled: list[PatternEntry]
        if isinstance(pattern, dict):
            # Expand pattern: {"task_a": 2, "task_b": 1} -> ["task_a", "task_a", "task_b"]
            expanded: list[str] = []
            for task, count in pattern.items():
                if task not in dataloaders:
                    raise ValueError(f"PatternDataloader pattern references unknown task {task!r}.")
                if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                    raise ValueError(f"Pattern count for {task!r} must be a non-negative integer, got {count!r}.")
                expanded.extend([task] * count)

            # Shuffle with fixed seed for reproducibility
            pattern_rng = random.Random(seed)
            shuffled = list(expanded)
            pattern_rng.shuffle(shuffled)
        else:
            shuffled = list(pattern)

        if len(shuffled) == 0:
            raise ValueError("PatternDataloader requires a non-empty pattern.")
        for entry in shuffled:
            if isinstance(entry, str):
                if entry not in dataloaders:
                    raise ValueError(f"PatternDataloader pattern references unknown task {entry!r}.")
                continue
            if not isinstance(entry, dict) or len(entry) == 0:
                raise TypeError(f"Pattern entries must be task names or non-empty task-weight mappings, got {entry!r}.")
            unknown_tasks = set(entry) - set(dataloaders)
            if unknown_tasks:
                raise ValueError(f"PatternDataloader pattern references unknown tasks {sorted(unknown_tasks)}.")
            for task, weight in entry.items():
                if (
                    isinstance(weight, bool)
                    or not isinstance(weight, (int, float))
                    or not math.isfinite(weight)
                    or weight < 0
                ):
                    raise ValueError(f"Pattern weight for {task!r} must be finite and non-negative, got {weight!r}.")
            if sum(entry.values()) <= 0:
                raise ValueError(f"Pattern task weights must have a positive total, got {entry!r}.")

        # Optionally interleave another task
        if interleave_task is not None:
            if interleave_task not in dataloaders:
                raise ValueError(f"PatternDataloader interleave_task references unknown task {interleave_task!r}.")
            interleaved: list[PatternEntry] = []
            for task in shuffled:
                interleaved.append(task)
                interleaved.append(interleave_task)
            self.pattern = interleaved
        else:
            self.pattern = shuffled

        self.pattern_idx = 0
        self._pending_task_name: str | None = None
        self._init_lazy_child_iterators(
            max_active_iterators,
            child_timeout_retries,
            child_timeout_recovery_timeout_seconds,
            child_worker_failure_retries,
            child_worker_failure_quarantine_outputs,
            child_slow_fetch_warning_seconds,
        )

        # Store first dataloader's dataset for compatibility
        first_dl = next(iter(self.dataloaders.values()))
        self.dataset = first_dl.dataset if hasattr(first_dl, "dataset") else first_dl

    def set_start_iteration(self, start_iteration: int) -> None:
        """Resume the mixed dataloader from a global micro-step index.

        The trainer passes the number of already-consumed mixed batches. We map
        that into:
        - the next pattern position to use, and
        - per-task sample offsets for the child loaders.
        """
        if start_iteration < 0:
            raise ValueError(f"start_iteration must be non-negative, got {start_iteration}")
        if len(self.pattern) == 0:
            raise ValueError("PatternDataloader requires a non-empty pattern.")
        self._recover_before_iterator_shutdown()

        task_batch_counts: dict[str, int] = {name: 0 for name in self.dataloaders}
        for batch_idx in range(start_iteration):
            task_name = self.pattern[batch_idx % len(self.pattern)]
            if not isinstance(task_name, str):
                raise NotImplementedError("Resume is only supported for deterministic string task patterns.")
            task_batch_counts[task_name] += 1

        self.pattern_idx = start_iteration % len(self.pattern)
        self._pending_task_name = None
        pending_start_indices = {}
        for task_name in self.dataloaders:
            child_loader = self.dataloaders[task_name]
            child_set_start_iteration = getattr(child_loader, "set_start_iteration", None)
            if callable(child_set_start_iteration):
                child_set_start_iteration(task_batch_counts[task_name])
                pending_start_indices[task_name] = 0
            else:
                pending_start_indices[task_name] = task_batch_counts[task_name] * self._get_task_batch_size(task_name)
        self._reset_lazy_child_iterators(pending_start_indices, task_batch_counts)

    def __iter__(self) -> "PatternDataloader":
        """Return self as iterator."""
        return self

    def __next__(self) -> dict[str, Any]:
        """Get next batch according to pattern.

        Returns:
            Batch dictionary with "task_type" field indicating the source task.

        Raises:
            RuntimeError: A child remains empty after its one automatic iterator rebuild.
        """
        self._ensure_iterators_initialized()
        self._recover_pending_worker_failures()

        if self._pending_task_name is None:
            task_name = self.pattern[self.pattern_idx]
            if isinstance(task_name, dict):
                task_name = random.choices(
                    list(task_name.keys()),
                    list(task_name.values()),
                )[0]
            self._pending_task_name = task_name
        task_name = self._pending_task_name

        batch = self._next_child_batch(task_name)
        self.pattern_idx = (self.pattern_idx + 1) % len(self.pattern)
        self._pending_task_name = None
        self._recover_pending_worker_failures()

        # Add task type to batch
        if isinstance(batch, dict):
            batch.setdefault("task_type", task_name)
            return batch
        else:
            return {"task_type": task_name, "data": batch}

    def reset(self) -> None:
        """Reset all iterators and pattern index."""
        self.pattern_idx = 0
        self._pending_task_name = None
        self._reset_lazy_child_iterators()


class RatioDataloader(_LazyChildIteratorMixin):
    """Multi-task dataloader with ratio-based random sampling.

    Unlike PatternDataloader which follows a fixed pattern, RatioDataloader
    randomly samples tasks according to specified ratios on each step.

    Args:
        dataloaders: Dictionary mapping task names to DataLoader instances.
        ratios: Dictionary mapping task names to sampling probabilities.
                Probabilities are normalized automatically.
        seed: Random seed for task sampling.

    Example:
        ```python
        train_dataloader = L(RatioDataloader)(
            dataloaders=dict(
                image_text=L(DataLoader)(...),
                image_rec=L(DataLoader)(...),
            ),
            ratios=dict(image_text=0.7, image_rec=0.3),
        )
        ```
    """

    def __init__(
        self,
        dataloaders: dict[str, DataLoader],
        ratios: dict[str, float],
        seed: int | None = None,
        max_active_iterators: int | None = None,
        child_timeout_retries: int = 0,
        child_timeout_recovery_timeout_seconds: float | None = None,
        child_worker_failure_retries: int = 0,
        child_worker_failure_quarantine_outputs: int = 0,
        child_slow_fetch_warning_seconds: float | None = None,
    ) -> None:
        """Initialize ratio dataloader.

        Args:
            dataloaders: Dict mapping task names to DataLoader instances.
            ratios: Dict mapping task names to sampling probabilities.
            seed: Optional random seed for reproducibility.
            max_active_iterators: Optional cap on the number of live child
                iterators. When set, least-recently-used inactive iterators are
                torn down before a new one is spawned to bound worker residency.
            child_timeout_retries: Number of worker-pool rebuilds after a
                PyTorch DataLoader timeout.
            child_timeout_recovery_timeout_seconds: Optional timeout captured
                only by rebuilt child worker pools after a timeout.
            child_worker_failure_retries: Number of failed worker-pool rebuilds
                allowed after recoverable native fatal signals before the next
                explicit stream reset/resume boundary.
            child_worker_failure_quarantine_outputs: Number of post-shuffle
                outputs skipped for each failed logical worker on every rebuild.
            child_slow_fetch_warning_seconds: Optional completed-fetch duration
                that emits privacy-safe source attribution without changing order.
        """
        if len(dataloaders) == 0:
            raise ValueError("RatioDataloader requires at least one child dataloader.")
        missing_ratios = set(dataloaders) - set(ratios)
        unknown_ratios = set(ratios) - set(dataloaders)
        if missing_ratios or unknown_ratios:
            raise ValueError(
                "RatioDataloader ratios must match dataloader keys; "
                f"missing={sorted(missing_ratios)}, unknown={sorted(unknown_ratios)}"
            )
        for task_name, ratio in ratios.items():
            if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not math.isfinite(ratio) or ratio < 0:
                raise ValueError(f"Ratio for {task_name!r} must be finite and non-negative, got {ratio!r}.")

        self.dataloaders = dataloaders
        self._seed = seed
        self._rng = random.Random(seed)
        self._pending_task_name: str | None = None
        self.task_names = list(ratios.keys())

        # Normalize ratios to probabilities
        total = sum(ratios.values())
        if total <= 0:
            raise ValueError("RatioDataloader ratios must have a positive total.")
        self.probabilities = [ratios[name] / total for name in self.task_names]
        self._init_lazy_child_iterators(
            max_active_iterators,
            child_timeout_retries,
            child_timeout_recovery_timeout_seconds,
            child_worker_failure_retries,
            child_worker_failure_quarantine_outputs,
            child_slow_fetch_warning_seconds,
        )

    def __iter__(self) -> "RatioDataloader":
        """Return self as iterator."""
        return self

    def set_start_iteration(self, start_iteration: int) -> None:
        """Resume ratio sampling from a global micro-step index.

        Exact replay requires a fixed seed so the task-sampling RNG can be
        advanced to the same point as the original run.
        """
        if start_iteration < 0:
            raise ValueError(f"start_iteration must be non-negative, got {start_iteration}")
        if self._seed is None:
            raise ValueError("RatioDataloader resume requires an explicit seed for exact task replay.")
        self._recover_before_iterator_shutdown()

        resume_rng = random.Random(self._seed)
        task_batch_counts: dict[str, int] = {name: 0 for name in self.dataloaders}
        for _ in range(start_iteration):
            task_name = resume_rng.choices(self.task_names, self.probabilities)[0]
            task_batch_counts[task_name] += 1

        self._rng = resume_rng
        self._pending_task_name = None
        pending_start_indices = {}
        for task_name in self.dataloaders:
            child_loader = self.dataloaders[task_name]
            child_set_start_iteration = getattr(child_loader, "set_start_iteration", None)
            if callable(child_set_start_iteration):
                child_set_start_iteration(task_batch_counts[task_name])
                pending_start_indices[task_name] = 0
            else:
                pending_start_indices[task_name] = task_batch_counts[task_name] * self._get_task_batch_size(task_name)
        self._reset_lazy_child_iterators(pending_start_indices, task_batch_counts)

    def __next__(self) -> dict[str, Any]:
        """Get next batch by randomly sampling a task.

        Returns:
            Batch dictionary with "task_type" field.
        """
        self._ensure_iterators_initialized()
        self._recover_pending_worker_failures()

        if self._pending_task_name is None:
            self._pending_task_name = self._rng.choices(self.task_names, self.probabilities)[0]
        task_name = self._pending_task_name

        batch = self._next_child_batch(task_name)
        self._pending_task_name = None
        self._recover_pending_worker_failures()

        # Add task type to batch
        if isinstance(batch, dict):
            batch.setdefault("task_type", task_name)
            return batch
        else:
            return {"task_type": task_name, "data": batch}

    def reset(self) -> None:
        """Reset all iterators."""
        self._rng = random.Random(self._seed)
        self._pending_task_name = None
        self._reset_lazy_child_iterators()
