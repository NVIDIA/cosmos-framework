# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Node-local materialization for balanced Lance row-index sharding.

This module scans the ordered, filtered row-index sequence once per node and
retains only the contiguous range owned by the node's global worker slots. Global
slot ``k`` of ``S`` owns rows ``[k*N/S, (k+1)*N/S)`` of the ``N`` filtered rows
(a divmod split: the first ``N % S`` slots receive one extra row), so a node's
slots own one contiguous range and each worker's rows are a contiguous slice of
the ordered cache. Fetch blocks formed inside a worker slice therefore touch the
fewest possible source fragments. Workers read their slice from the shared
memory-mapped sequence, avoiding duplicate remote scans.
When there are fewer than 32 rows per worker, each modulo assignment expands to
consecutive rows so every worker receives at least 32 distinct rows (or all rows
if fewer exist). These assignments may overlap between workers. Source-position
readers instead request copies (``copy_small_partitions``): the rows repeated in
order, and the copies div-sharded, as ``copied_slot_positions`` lays them out.

The first worker acquires a POSIX file lock and publishes the data and manifest
atomically. Spawned workers do not use a Torch distributed barrier because they
do not inherit the training process group.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import random
import shutil
import socket
import tempfile
import time
import uuid
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import pyarrow as pa

from cosmos_framework.datasets.generator.distributor.no_replace import (
    no_replace_worker_bounds,
    shuffle_no_replace_epoch,
    split_no_replace_items,
    weighted_no_replace_parts,
)
from cosmos_framework.datasets.generator.source_positions import slot_copies
from cosmos_framework.runtime.logging import log

NODE_LOCAL_ROW_INDEX_CACHE_ENV = "COSMOS3_LANCE_NODE_CACHE_DIR"
NODE_LOCAL_ROW_INDEX_CACHE_RUN_ID_ENV = "COSMOS3_LANCE_NODE_CACHE_RUN_ID"

_CACHE_FORMAT_VERSION = 1
_MIN_ROWS_PER_PARTITION = 32
# Which rows each worker slot owns. Cache identities and the training-resume identities of readers that
# depend on the order (tokenizers) include it, so a saved position is never reused across a change.
# 4: contiguous div sharding replaced modulo striding for non-amplified ownership.
PARTITION_POLICY_VERSION = 4
_DEFAULT_CACHE_ROOT_PREFIX = "/tmp/cosmos3-lance-row-index-cache"
_DEFAULT_LOCK_TIMEOUT_SECONDS = 3600.0
_FAILURE_RETRY_SECONDS = 600.0
_MIN_FREE_SPACE_RESERVE_BYTES = 64 * 1024 * 1024
# A scan that cannot know its output size in advance re-checks free space after this many written bytes.
_SCAN_DISK_CHECK_INTERVAL_BYTES = 256 * 1024 * 1024
_ROW_ID_COLUMN = "row_id"
_ROW_ID_DTYPE = np.dtype("<u8")
_GROUP_ROW_IDS_COLUMN = "row_ids"
_GROUPED_CACHE_KIND = "conversation_grouped_arrow_v3"

NodeLocalBatchFilter = Callable[[Any], np.ndarray]
_CacheType = TypeVar("_CacheType")


class NodeLocalRowIndexCacheUnavailable(RuntimeError):
    """Raised when the node-local cache cannot be prepared safely."""


@dataclass(frozen=True)
class NodeLocalRowIndexCache:
    """Validated node-local row-id materialization."""

    data_path: Path
    num_rows: int
    global_num_rows: int
    total_slots: int
    node_slot_start: int
    node_slot_count: int
    amplify_partitions: bool = True
    copy_small_partitions: bool = False


@dataclass(frozen=True)
class NodeLocalGroupedRowIndexCache:
    """Validated node-local Arrow materialization of conversation groups."""

    data_path: Path
    num_groups: int
    num_row_ids: int
    row_index_version: str | None
    row_index_metadata: dict[str, str]
    columns: tuple[str, ...]


def _node_name() -> str:
    """Return a stable node name shared by local training ranks."""
    return os.environ.get("SLURMD_NODENAME") or socket.gethostname()


def _cache_root(cache_root: str | Path | None) -> Path:
    """Resolve the configurable node-local cache root."""
    configured = cache_root if cache_root is not None else os.environ.get(NODE_LOCAL_ROW_INDEX_CACHE_ENV)
    if configured:
        return Path(configured)
    cache_owner = str(os.getuid())
    return Path(f"{_DEFAULT_CACHE_ROOT_PREFIX}-{cache_owner}")


def _cache_identity(
    *,
    uri: str,
    dataset_version: object,
    dataset_metadata: dict[str, str],
    filter_sql: str | None,
    columns: list[str],
    post_filter_signature: str | None,
    total_slots: int,
    node_slot_start: int,
    node_slot_count: int,
    amplify_partitions: bool = True,
    copy_small_partitions: bool = False,
) -> dict[str, object]:
    """Build the versioned identity of one filtered row-id sequence."""
    identity: dict[str, object] = {
        "format_version": _CACHE_FORMAT_VERSION,
        # Bump PARTITION_POLICY_VERSION when row ownership changes, even if the on-disk format does not.
        "partition_policy_version": PARTITION_POLICY_VERSION,
        "min_rows_per_partition": _MIN_ROWS_PER_PARTITION,
        "amplify_partitions": amplify_partitions,
        "unversioned_run": _run_token() if dataset_version is None else None,
        "row_index_uri": uri,
        "row_index_version": None if dataset_version is None else str(dataset_version),
        "row_index_metadata": dataset_metadata,
        "filter_sql": filter_sql,
        "columns": list(columns),
        "post_filter_signature": post_filter_signature,
        "total_slots": total_slots,
        "node_slot_start": node_slot_start,
        "node_slot_count": node_slot_count,
    }
    if copy_small_partitions:
        # Only in that layout, so the identities, and so the caches, of every other layout stay as they were.
        identity["copy_small_partitions"] = True
    return identity


def _identity_digest(identity: dict[str, object]) -> str:
    """Return a filesystem-safe digest for a cache identity."""
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _slot_row_start(num_rows: int, slot: int, total_slots: int) -> int:
    """Return the first filtered position owned by ``slot``; ``slot == total_slots`` yields ``num_rows``."""
    rows_per_slot, remainder = divmod(num_rows, total_slots)
    return slot * rows_per_slot + min(slot, remainder)


def _slot_row_range(num_rows: int, slot: int, total_slots: int) -> tuple[int, int]:
    """Return the half-open filtered-position range owned by one global slot."""
    return _slot_row_start(num_rows, slot, total_slots), _slot_row_start(num_rows, slot + 1, total_slots)


def _node_row_range(num_rows: int, total_slots: int, node_slot_start: int, node_slot_count: int) -> tuple[int, int]:
    """Return the contiguous filtered-position range owned by a node's slots (the union of its slot ranges)."""
    return (
        _slot_row_start(num_rows, node_slot_start, total_slots),
        _slot_row_start(num_rows, node_slot_start + node_slot_count, total_slots),
    )


def _is_amplified(num_rows: int, total_slots: int, amplify_partitions: bool) -> bool:
    """Whether a population is small enough that worker partitions expand to consecutive rows."""
    return amplify_partitions and num_rows < total_slots * _MIN_ROWS_PER_PARTITION


def amplified_worker_positions(num_rows: int, total_slots: int, slot: int) -> np.ndarray:
    """Expand each modulo-assigned position to consecutive rows, without duplicates."""
    if num_rows == 0:
        return np.empty(0, dtype=np.int64)
    if num_rows >= total_slots * _MIN_ROWS_PER_PARTITION:
        return np.arange(slot, num_rows, total_slots, dtype=np.int64)
    target = min(num_rows, _MIN_ROWS_PER_PARTITION)
    smallest_partition = max(1, num_rows // total_slots)
    # Expanded ranges can overlap when X exceeds the stride. Account for both
    # the number of entries and the span of their union to guarantee distinct rows.
    amplification = max(
        math.ceil(target / smallest_partition),
        target - (smallest_partition - 1) * total_slots,
    )
    # Workers beyond the population start at a wrapped position rather than empty.
    original = np.arange(slot % num_rows, num_rows, total_slots, dtype=np.int64)
    expanded = ((original[:, None] + np.arange(amplification)) % num_rows).reshape(-1)
    _, first_occurrence = np.unique(expanded, return_index=True)
    return expanded[np.sort(first_occurrence)]


def _layout_copies(num_rows: int, total_slots: int, copy_small_partitions: bool) -> int:
    """How many copies of the population a cache divides among the slots: ``slot_copies`` when it copies."""
    return slot_copies(num_rows, total_slots) if copy_small_partitions and num_rows > 0 else 1


def _amplified_node_positions(
    num_rows: int,
    total_slots: int,
    node_slot_start: int,
    node_slot_count: int,
    amplify_partitions: bool = True,
    copy_small_partitions: bool = False,
) -> np.ndarray | None:
    """Store expanded modulo assignments, or copies, in worker order; None selects contiguous div sharding."""
    copies = _layout_copies(num_rows, total_slots, copy_small_partitions)
    if copies > 1:
        # The population repeated ``copies`` times and div-sharded, as ``copied_slot_positions`` lays it out, so a
        # node's slots own one contiguous run of the copies.
        start, stop = _node_row_range(num_rows * copies, total_slots, node_slot_start, node_slot_count)
        return np.arange(start, stop, dtype=np.int64) % num_rows
    if not _is_amplified(num_rows, total_slots, amplify_partitions):
        return None
    return np.concatenate(
        [
            amplified_worker_positions(num_rows, total_slots, slot)
            for slot in range(node_slot_start, node_slot_start + node_slot_count)
        ]
    )


def _node_row_count(
    num_rows: int,
    *,
    total_slots: int,
    node_slot_start: int,
    node_slot_count: int,
    amplify_partitions: bool = True,
    copy_small_partitions: bool = False,
) -> int:
    """Return the exact number of filtered rows assigned to one node slot range."""
    copies = _layout_copies(num_rows, total_slots, copy_small_partitions)
    if copies > 1:
        node_start, node_stop = _node_row_range(num_rows * copies, total_slots, node_slot_start, node_slot_count)
        return node_stop - node_start
    if _is_amplified(num_rows, total_slots, amplify_partitions):
        return sum(
            len(amplified_worker_positions(num_rows, total_slots, slot))
            for slot in range(node_slot_start, node_slot_start + node_slot_count)
        )
    node_start, node_stop = _node_row_range(num_rows, total_slots, node_slot_start, node_slot_count)
    return node_stop - node_start


def _run_token() -> str:
    """Return an execution-scoped identifier shared by workers in one run.

    Scope failure notifications and prewarm coordination to one execution.
    Versioned materializations are shared across executions; unversioned
    inputs remain isolated. Outside a managed launcher, an explicit run ID
    preserves coordination across processes.
    """
    explicit_run_id = os.environ.get(NODE_LOCAL_ROW_INDEX_CACHE_RUN_ID_ENV)
    if explicit_run_id:
        return f"explicit:{explicit_run_id}"

    slurm_job_id = os.environ.get("SLURM_JOB_ID")
    if slurm_job_id:
        slurm_step_id = os.environ.get("SLURM_STEP_ID", "batch")
        slurm_restart_count = os.environ.get("SLURM_RESTART_COUNT", "0")
        slurm_array_task_id = os.environ.get("SLURM_ARRAY_TASK_ID", "none")
        return f"slurm:{slurm_job_id}:{slurm_step_id}:{slurm_restart_count}:{slurm_array_task_id}"

    torchelastic_run_id = os.environ.get("TORCHELASTIC_RUN_ID")
    if torchelastic_run_id and torchelastic_run_id != "none":
        return f"torchelastic:{torchelastic_run_id}"

    return f"process:{os.getpid()}"


def _read_active_failure(entry_dir: Path) -> str | None:
    """Return the current run's recent materialization failure, if any."""
    run_token = _run_token()
    failure_path = entry_dir / "failure.json"
    if not failure_path.is_file():
        return None
    try:
        with failure_path.open("r", encoding="utf-8") as failure_file:
            failure = json.load(failure_file)
        if not isinstance(failure, dict) or failure.get("run_token") != run_token:
            return None
        failed_at = failure.get("failed_at")
        message = failure.get("message")
        if not isinstance(failed_at, (int, float)) or not isinstance(message, str):
            return None
        if time.time() - failed_at > _FAILURE_RETRY_SECONDS:
            return None
        return message
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return None


def _write_failure(entry_dir: Path, message: str) -> None:
    """Publish one run-scoped failure marker so lock waiters do not retry the scan."""
    run_token = _run_token()
    failure_path = entry_dir / "failure.json"
    temporary_path = failure_path.with_name(f".{failure_path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary_path.open("w", encoding="utf-8") as failure_file:
            json.dump(
                {"run_token": run_token, "failed_at": time.time(), "message": message},
                failure_file,
                sort_keys=True,
            )
            failure_file.flush()
            os.fsync(failure_file.fileno())
        os.replace(temporary_path, failure_path)
    except OSError:
        # The original cache failure remains the actionable error. A failure to
        # publish the optional retry-suppression marker must not replace it.
        pass
    finally:
        temporary_path.unlink(missing_ok=True)


@contextmanager
def _exclusive_lock(lock_path: Path, timeout_seconds: float, description: str) -> Iterator[None]:
    """Acquire one bounded POSIX lock shared by node-local worker processes."""
    with lock_path.open("a+") as lock_file:
        deadline = time.monotonic() + timeout_seconds
        while True:
            try:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise NodeLocalRowIndexCacheUnavailable(f"Timed out waiting for {description} {lock_path}.")
                time.sleep(0.2)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _ensure_disk_space(entry_dir: Path, required_bytes: int, *, estimate: bool = False) -> None:
    """Fail before materialization when the node-local artifact cannot fit."""
    free_bytes = shutil.disk_usage(entry_dir).free
    reserve_bytes = max(_MIN_FREE_SPACE_RESERVE_BYTES, required_bytes // 20)
    if free_bytes < required_bytes + reserve_bytes:
        qualifier = "at most " if estimate else ""
        raise NodeLocalRowIndexCacheUnavailable(
            f"Insufficient node-local space under {entry_dir}: need {qualifier}"
            f"{required_bytes + reserve_bytes:,} bytes including reserve, have {free_bytes:,}."
        )


def _prepare_cache_entry(
    entry_dir: Path,
    *,
    read_cached: Callable[[], _CacheType | None],
    build: Callable[[], _CacheType],
    lock_timeout_seconds: float,
    description: str,
) -> _CacheType:
    """Reuse or atomically build one entry with the shared cache lifecycle."""
    try:
        entry_dir.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise NodeLocalRowIndexCacheUnavailable(
            f"Cannot create node-local {description} directory {entry_dir}: {error}"
        ) from error

    cached = read_cached()
    if cached is not None:
        return cached
    active_failure = _read_active_failure(entry_dir)
    if active_failure is not None:
        raise NodeLocalRowIndexCacheUnavailable(active_failure)

    try:
        with _exclusive_lock(entry_dir / "materialize.lock", lock_timeout_seconds, f"node-local {description} lock"):
            cached = read_cached()
            if cached is not None:
                return cached
            active_failure = _read_active_failure(entry_dir)
            if active_failure is not None:
                raise NodeLocalRowIndexCacheUnavailable(active_failure)

            # No other builder can own this entry while the lock is held.
            for temporary_path in entry_dir.glob(".*.tmp"):
                temporary_path.unlink(missing_ok=True)
            try:
                materialized = build()
            except Exception as error:
                message = f"Node-local {description} materialization failed under {entry_dir}: {error}"
                _write_failure(entry_dir, message)
                raise NodeLocalRowIndexCacheUnavailable(message) from error
            (entry_dir / "failure.json").unlink(missing_ok=True)
            return materialized
    except NodeLocalRowIndexCacheUnavailable:
        raise
    except OSError as error:
        raise NodeLocalRowIndexCacheUnavailable(
            f"Cannot prepare node-local {description} under {entry_dir}: {error}"
        ) from error


def _raw_num_rows(dataset: Any) -> int | None:
    """Read the row-index population size from schema metadata when available."""
    schema = getattr(dataset, "schema", None)
    metadata = getattr(schema, "metadata", None) or {}
    raw_num_rows = metadata.get(b"num_rows", metadata.get("num_rows"))
    if isinstance(raw_num_rows, bytes):
        raw_num_rows = raw_num_rows.decode()
    try:
        num_rows = int(raw_num_rows)
    except (TypeError, ValueError):
        return None
    return num_rows if num_rows >= 0 else None


def _schema_metadata_identity(dataset: Any) -> dict[str, str]:
    """Normalize row-index schema metadata for cache invalidation."""
    schema = getattr(dataset, "schema", None)
    metadata = getattr(schema, "metadata", None) or {}
    return {
        key.decode() if isinstance(key, bytes) else str(key): value.decode() if isinstance(value, bytes) else str(value)
        for key, value in metadata.items()
    }


def _read_valid_cache(
    entry_dir: Path,
    identity: dict[str, object],
) -> NodeLocalRowIndexCache | None:
    """Return the completed cache when its manifest and data size are valid."""
    data_path = entry_dir / "row_ids.u64"
    manifest_path = entry_dir / "manifest.json"
    if not data_path.is_file() or not manifest_path.is_file():
        return None

    try:
        with manifest_path.open("r", encoding="utf-8") as manifest_file:
            manifest = json.load(manifest_file)
        if not isinstance(manifest, dict) or manifest.get("identity") != identity:
            return None
        if manifest.get("dtype") != _ROW_ID_DTYPE.str:
            return None
        num_rows = manifest.get("num_rows")
        if not isinstance(num_rows, int) or isinstance(num_rows, bool) or num_rows < 0:
            return None
        global_num_rows = manifest.get("global_num_rows")
        if not isinstance(global_num_rows, int) or isinstance(global_num_rows, bool) or global_num_rows < 0:
            return None
        total_slots = identity["total_slots"]
        node_slot_start = identity["node_slot_start"]
        node_slot_count = identity["node_slot_count"]
        if not all(
            isinstance(value, int) and not isinstance(value, bool)
            for value in (total_slots, node_slot_start, node_slot_count)
        ):
            return None
        if num_rows != _node_row_count(
            global_num_rows,
            total_slots=total_slots,
            node_slot_start=node_slot_start,
            node_slot_count=node_slot_count,
            amplify_partitions=bool(identity["amplify_partitions"]),
            copy_small_partitions=bool(identity.get("copy_small_partitions", False)),
        ):
            return None
        expected_size = num_rows * _ROW_ID_DTYPE.itemsize
        if manifest.get("data_size") != expected_size or data_path.stat().st_size != expected_size:
            return None
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return None

    return NodeLocalRowIndexCache(
        data_path=data_path,
        num_rows=num_rows,
        global_num_rows=global_num_rows,
        total_slots=total_slots,
        node_slot_start=node_slot_start,
        node_slot_count=node_slot_count,
        amplify_partitions=bool(identity["amplify_partitions"]),
        copy_small_partitions=bool(identity.get("copy_small_partitions", False)),
    )


def _write_manifest(
    manifest_path: Path,
    *,
    identity: dict[str, object],
    num_rows: int,
    global_num_rows: int,
    data_size: int,
) -> None:
    """Publish a completion manifest atomically after the data is durable."""
    temporary_path = manifest_path.with_name(f".{manifest_path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    payload = {
        "identity": identity,
        "dtype": _ROW_ID_DTYPE.str,
        "num_rows": num_rows,
        "global_num_rows": global_num_rows,
        "data_size": data_size,
    }
    try:
        with temporary_path.open("w", encoding="utf-8") as manifest_file:
            json.dump(payload, manifest_file, sort_keys=True)
            manifest_file.flush()
            os.fsync(manifest_file.fileno())
        os.replace(temporary_path, manifest_path)
    finally:
        temporary_path.unlink(missing_ok=True)


class WeightedEpochSchedule:
    """Node-shared finite weighted epochs over source-prefix global group IDs.

    Each source starts in local group order. Weight expansion shuffles it once
    with ``seed``; each epoch shuffles the same expanded base with ``seed + epoch``.
    Source identities must include the source cache metadata and version.
    Empty expanded schedules fail before creating any node-local cache files.
    """

    fingerprint: str
    expanded_counts: list[int]
    split_populations: list[int]
    expanded_size: int
    offsets: np.ndarray
    _populations: tuple[int, ...]
    _weights: tuple[float, ...]
    _split: str
    _val_split_ratio: float
    _seed: int
    _identity: dict[str, object]
    _entry_dir: Path
    _epoch_number: int | None
    _epoch_values: np.memmap | None

    def __init__(
        self,
        *,
        populations: list[int],
        weights: list[float],
        seed: int,
        source_identities: list[dict],
        cache_root: Path | str | None = None,
        split: str = "train",
        val_split_ratio: float = 0.0,
    ) -> None:
        if split not in ("train", "val") or not 0 <= val_split_ratio <= 1:
            raise ValueError("Require split='train' or 'val' and val_split_ratio in [0, 1]")
        if not (len(populations) == len(weights) == len(source_identities)):
            raise ValueError("populations, weights and source_identities must have equal lengths.")
        if any(not isinstance(population, int) or population < 0 for population in populations):
            raise ValueError("populations must contain non-negative integers.")
        if any(not math.isfinite(weight) or weight < 0 for weight in weights):
            raise ValueError("weights must be finite and non-negative.")
        if sum(populations) > np.iinfo(_ROW_ID_DTYPE).max:
            raise ValueError("Source prefix boundaries exceed uint64 capacity.")
        self._populations = tuple(populations)
        self._weights = tuple(float(weight) for weight in weights)
        self._seed = seed
        self._split = split
        self._val_split_ratio = val_split_ratio
        self.split_populations = [
            population - int(population * val_split_ratio) if split == "train" else int(population * val_split_ratio)
            for population in self._populations
        ]
        self.expanded_counts = []
        for population, weight in zip(self.split_populations, self._weights, strict=True):
            whole, decimal = divmod(weight, 1)
            self.expanded_counts.append(int(whole) * population + int(decimal * population))
        self.expanded_size = sum(self.expanded_counts)
        no_replace_worker_bounds(self.expanded_size, 0, 1)
        self.offsets = np.empty(len(populations) + 1, dtype=_ROW_ID_DTYPE)
        self.offsets[0] = 0
        np.cumsum(populations, dtype=_ROW_ID_DTYPE, out=self.offsets[1:])
        self.offsets.flags.writeable = False
        self._identity = {
            "format_version": _CACHE_FORMAT_VERSION,
            "cache_kind": "weighted_epoch_schedule_v1",
            "amplify_partitions": False,
            "populations": list(self._populations),
            "weights": list(self._weights),
            "seed": seed,
            "source_identities": json.loads(json.dumps(source_identities, sort_keys=True)),
            "expanded_size": self.expanded_size,
            "total_slots": 1,
            "node_slot_start": 0,
            "node_slot_count": 1,
        }
        if val_split_ratio or split != "train":
            self._identity.update(split=split, val_split_ratio=val_split_ratio, split_seed=2014)
        self.fingerprint = _identity_digest(self._identity)
        self._entry_dir = _cache_root(cache_root) / _node_name() / self.fingerprint
        self._epoch_number = None
        self._epoch_values = None

    def epoch(self, epoch: int) -> np.memmap:
        """Return the immutable node-shared global group sequence for one epoch."""
        if epoch < 0:
            raise ValueError(f"epoch must be non-negative, got {epoch}.")
        if self._epoch_number != epoch or self._epoch_values is None:
            self._entry_dir.mkdir(parents=True, exist_ok=True)
            with _exclusive_lock(
                self._entry_dir / "epochs.lock", _DEFAULT_LOCK_TIMEOUT_SECONDS, "epoch open/cleanup lock"
            ):
                self._prune_epochs()
                self._epoch_values = self._prepare(epoch)
                self._epoch_number = epoch
                self._prune_epochs()
        return self._epoch_values

    def _prune_epochs(self) -> None:
        """Retain the two newest epoch files; open mmap views survive POSIX unlink."""
        epochs = sorted(
            (int(path.name.removeprefix("epoch-")), path)
            for path in self._entry_dir.glob("epoch-*")
            if path.name.removeprefix("epoch-").isdigit() and path.is_dir()
        )
        for _, path in epochs[:-2]:
            shutil.rmtree(path)

    def worker_slice(self, epoch: int, slot: int, total_slots: int) -> np.ndarray:
        """Return a read-only view with WDS's equal partition/global-tail policy."""
        start, stop = no_replace_worker_bounds(self.expanded_size, slot, total_slots)
        return self.epoch(epoch)[start:stop]

    def resolve(self, global_id: int) -> tuple[int, int]:
        """Resolve a global group ID to its source and unweighted local group ID."""
        if global_id < 0 or global_id >= int(self.offsets[-1]):
            raise ValueError(f"global_id is outside the source populations: {global_id}.")
        source_index = int(np.searchsorted(self.offsets, np.uint64(global_id), side="right")) - 1
        return source_index, int(global_id) - int(self.offsets[source_index])

    def _prepare(self, epoch: int | None) -> np.memmap:
        """Publish a base or epoch using the existing raw uint64 cache lifecycle."""
        entry_dir = self._entry_dir / ("base" if epoch is None else f"epoch-{epoch}")
        identity = {**self._identity, "epoch": epoch}
        storage_size = self.expanded_size

        def read_cached() -> NodeLocalRowIndexCache | None:
            cached = _read_valid_cache(entry_dir, identity)
            return cached if cached is not None and cached.num_rows == storage_size else None

        def build() -> NodeLocalRowIndexCache:
            base = self._prepare(None) if epoch is not None else None
            data_size = storage_size * _ROW_ID_DTYPE.itemsize
            _ensure_disk_space(entry_dir, data_size)
            data_path = entry_dir / "row_ids.u64"
            manifest_path = entry_dir / "manifest.json"
            temporary_path = data_path.with_name(f".{data_path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
            manifest_path.unlink(missing_ok=True)
            try:
                if base is not None and epoch is not None:
                    shutil.copyfile(str(base.filename), temporary_path)
                    values = np.memmap(temporary_path, dtype=_ROW_ID_DTYPE, mode="r+", shape=(storage_size,))
                    shuffle_no_replace_epoch(np.asarray(values), self._seed, epoch)
                else:
                    values = np.memmap(temporary_path, dtype=_ROW_ID_DTYPE, mode="w+", shape=(storage_size,))
                    position = 0
                    for source_index, (population, weight) in enumerate(
                        zip(self._populations, self._weights, strict=True)
                    ):
                        if self.expanded_counts[source_index] == 0:
                            continue
                        source_start = int(self.offsets[source_index])
                        scratch = np.arange(source_start, source_start + population, dtype=_ROW_ID_DTYPE)
                        if self._val_split_ratio or self._split != "train":
                            scratch = split_no_replace_items(scratch, self._val_split_ratio, self._split)
                        for part in weighted_no_replace_parts(scratch, weight, self._seed):
                            stop = position + len(part)
                            values[position:stop] = part
                            position = stop
                        del part, scratch
                values.flush()
                del values
                with temporary_path.open("rb") as data_file:
                    os.fsync(data_file.fileno())
                os.replace(temporary_path, data_path)
                _write_manifest(
                    manifest_path,
                    identity=identity,
                    num_rows=storage_size,
                    global_num_rows=storage_size,
                    data_size=data_size,
                )
            finally:
                temporary_path.unlink(missing_ok=True)
            return NodeLocalRowIndexCache(
                data_path=data_path,
                num_rows=storage_size,
                global_num_rows=storage_size,
                total_slots=1,
                node_slot_start=0,
                node_slot_count=1,
                amplify_partitions=False,
            )

        cached = _prepare_cache_entry(
            entry_dir,
            read_cached=read_cached,
            build=build,
            lock_timeout_seconds=_DEFAULT_LOCK_TIMEOUT_SECONDS,
            description="weighted epoch schedule",
        )
        return np.memmap(cached.data_path, dtype=_ROW_ID_DTYPE, mode="r", shape=(self.expanded_size,))


def _exact_row_count(dataset: Any, filter_sql: str | None, post_filter: NodeLocalBatchFilter | None) -> int | None:
    """Return the filtered population when it is known without scanning, else None.

    Only an unfiltered scan qualifies: ``count_rows()`` comes from fragment metadata and
    already accounts for deleted rows. The schema ``num_rows`` is not used here because
    some writers record other counts in it (the Action grouped caches record groups).
    """
    count_rows = getattr(dataset, "count_rows", None)
    if filter_sql is not None or post_filter is not None or count_rows is None:
        return None
    return int(count_rows())


def _scan_node_rows(
    scanner: Any,
    post_filter: NodeLocalBatchFilter | None,
    output_file: Any,
    keep_range: tuple[int, int] | None,
    entry_dir: Path,
) -> int:
    """Scan once, writing the filtered rows at positions ``keep_range`` (None keeps all) to ``output_file``.

    Returns the filtered population ``N``, which is only known once the scan ends. The output size is not
    known up front for a filtered scan, so free space under ``entry_dir`` is re-checked as the output grows.
    """
    global_num_rows = 0
    written_since_check = 0
    for batch in scanner.to_batches():
        row_ids = batch.column(_ROW_ID_COLUMN)
        if row_ids.null_count:
            raise ValueError("Node-local row-index materialization does not support null row_id values.")
        if post_filter is None:
            values = np.asarray(row_ids.to_numpy(zero_copy_only=False), dtype=_ROW_ID_DTYPE)
        else:
            values = np.asarray(post_filter(batch), dtype=_ROW_ID_DTYPE)

        batch_num_rows = len(values)
        if keep_range is not None:
            begin = max(keep_range[0] - global_num_rows, 0)
            stop = min(keep_range[1] - global_num_rows, batch_num_rows)
            values = values[begin : max(stop, begin)]
        np.ascontiguousarray(values, dtype=_ROW_ID_DTYPE).tofile(output_file)
        global_num_rows += batch_num_rows
        written_since_check += values.nbytes
        if written_since_check >= _SCAN_DISK_CHECK_INTERVAL_BYTES:
            _ensure_disk_space(entry_dir, 0)
            written_since_check = 0
    return global_num_rows


def _materialize_row_ids(
    dataset: Any,
    entry_dir: Path,
    identity: dict[str, object],
    *,
    filter_sql: str | None,
    columns: list[str],
    post_filter: NodeLocalBatchFilter | None,
    batch_size: int,
    total_slots: int,
    node_slot_start: int,
    node_slot_count: int,
) -> NodeLocalRowIndexCache:
    """Scan once and publish this node's contiguous div-sharded range, amplified modulo assignments or copies."""
    data_path = entry_dir / "row_ids.u64"
    manifest_path = entry_dir / "manifest.json"
    temporary_path = data_path.with_name(f".{data_path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    started_at = time.monotonic()
    num_rows = 0
    global_num_rows = 0
    amplify_partitions = bool(identity["amplify_partitions"])
    copy_small_partitions = bool(identity.get("copy_small_partitions", False))
    amplified_positions: np.ndarray | None = None

    # The manifest is the ready marker. Removing an invalid one before rebuilding
    # ensures lock-free readers never accept the old data file as complete.
    manifest_path.unlink(missing_ok=True)
    log.info(
        f"[LanceNodeLocalRowIndex] Materializing filtered row ids at {data_path} "
        f"(node={_node_name()}, pid={os.getpid()}, slots={node_slot_start}:"
        f"{node_slot_start + node_slot_count}/{total_slots}).",
        rank0_only=False,
    )
    try:
        scanner = dataset.scanner(
            columns=columns,
            filter=filter_sql,
            batch_size=batch_size,
            scan_in_order=True,
        )
        # Div sharding needs the filtered population N before any row's owner is known.
        # When N is known up front (unfiltered scan) and no amplification applies, only
        # this node's range is written while scanning. Otherwise every surviving row is
        # spooled to a temporary file (N * 8 bytes: small when amplified or copied, since N is
        # below total_slots * 32, but as large as the table for filtered scans) and the node's
        # rows are sliced out once the scan reveals N.
        known_rows = _exact_row_count(dataset, filter_sql, post_filter)
        streaming_range = None
        if (
            known_rows is not None
            and not _is_amplified(known_rows, total_slots, amplify_partitions)
            and _layout_copies(known_rows, total_slots, copy_small_partitions) == 1
        ):
            streaming_range = _node_row_range(known_rows, total_slots, node_slot_start, node_slot_count)
        with temporary_path.open("xb") as data_file, tempfile.TemporaryFile(dir=entry_dir) as spool_file:
            global_num_rows = _scan_node_rows(
                scanner,
                post_filter,
                data_file if streaming_range is not None else spool_file,
                streaming_range,
                entry_dir,
            )
            if known_rows is not None and global_num_rows != known_rows:
                raise RuntimeError(
                    f"Row-index metadata reports {known_rows} rows but the scan produced {global_num_rows}."
                )
            amplified_positions = _amplified_node_positions(
                global_num_rows,
                total_slots,
                node_slot_start,
                node_slot_count,
                amplify_partitions,
                copy_small_partitions,
            )
            if streaming_range is not None:
                num_rows = streaming_range[1] - streaming_range[0]
            elif amplified_positions is not None:
                num_rows = len(amplified_positions)
            else:
                node_start, node_stop = _node_row_range(global_num_rows, total_slots, node_slot_start, node_slot_count)
                num_rows = node_stop - node_start
            if streaming_range is None and global_num_rows:
                # The spool is still on disk while this node's share is written; the in-scan check does not cover that copy.
                _ensure_disk_space(entry_dir, num_rows * _ROW_ID_DTYPE.itemsize)
                spool_file.flush()
                all_rows = np.memmap(spool_file, dtype=_ROW_ID_DTYPE, mode="r", shape=(global_num_rows,))
                if amplified_positions is not None:
                    all_rows[amplified_positions].tofile(data_file)
                else:
                    all_rows[node_start:node_stop].tofile(data_file)
                del all_rows
            data_file.flush()
            os.fsync(data_file.fileno())

        expected_node_rows = _node_row_count(
            global_num_rows,
            total_slots=total_slots,
            node_slot_start=node_slot_start,
            node_slot_count=node_slot_count,
            amplify_partitions=amplify_partitions,
            copy_small_partitions=copy_small_partitions,
        )
        if num_rows != expected_node_rows:
            raise RuntimeError(
                f"Node-local row-index ownership mismatch: expected {expected_node_rows}, materialized {num_rows}."
            )
        data_size = num_rows * _ROW_ID_DTYPE.itemsize
        if temporary_path.stat().st_size != data_size:
            raise OSError(
                f"Node-local row-index data size mismatch: expected {data_size}, got {temporary_path.stat().st_size}."
            )
        os.replace(temporary_path, data_path)
        _write_manifest(
            manifest_path,
            identity=identity,
            num_rows=num_rows,
            global_num_rows=global_num_rows,
            data_size=data_size,
        )
    finally:
        temporary_path.unlink(missing_ok=True)

    digest = hashlib.sha256()
    with data_path.open("rb") as file:
        for chunk in iter(lambda: file.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    log.info(
        f"[LanceNodeLocalRowIndex] Materialized {num_rows:,}/{global_num_rows:,} filtered row ids "
        f"({num_rows * _ROW_ID_DTYPE.itemsize / (1024**3):.2f} GiB) in "
        f"{time.monotonic() - started_at:.1f}s at {data_path}. "
        f"uri={identity['row_index_uri']} slots={node_slot_start}:"
        f"{node_slot_start + node_slot_count}/{total_slots} "
        f"amplified={amplified_positions is not None} min_rows_per_partition={_MIN_ROWS_PER_PARTITION} "
        f"copies={_layout_copies(global_num_rows, total_slots, copy_small_partitions)} "
        f"sha256={digest.hexdigest()}",
        rank0_only=False,
    )
    return NodeLocalRowIndexCache(
        data_path=data_path,
        num_rows=num_rows,
        global_num_rows=global_num_rows,
        total_slots=total_slots,
        node_slot_start=node_slot_start,
        node_slot_count=node_slot_count,
        amplify_partitions=amplify_partitions,
        copy_small_partitions=copy_small_partitions,
    )


def prepare_node_local_row_index_cache(
    dataset: Any,
    *,
    uri: str,
    filter_sql: str | None,
    columns: list[str],
    post_filter: NodeLocalBatchFilter | None,
    post_filter_signature: str | None,
    batch_size: int,
    slot: int,
    total_slots: int,
    node_slot_start: int,
    node_slot_count: int,
    amplify_partitions: bool = True,
    copy_small_partitions: bool = False,
    cache_root: str | Path | None = None,
    lock_timeout_seconds: float = _DEFAULT_LOCK_TIMEOUT_SECONDS,
) -> NodeLocalRowIndexCache:
    """Materialize and return a deterministic filtered row-id sequence once per node.

    ``copy_small_partitions`` lays a population with fewer than 32 rows per slot out as copies
    (``slot_copies``), for readers that need every slot's rows distinct; it excludes ``amplify_partitions``.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size}.")
    if lock_timeout_seconds <= 0:
        raise ValueError(f"lock_timeout_seconds must be positive, got {lock_timeout_seconds}.")
    if not columns or columns[0] != _ROW_ID_COLUMN or len(columns) != len(set(columns)):
        raise ValueError(f"columns must contain {_ROW_ID_COLUMN!r} first with no duplicates, got {columns!r}.")
    if (post_filter is None) != (post_filter_signature is None):
        raise ValueError("post_filter and post_filter_signature must either both be set or both be None.")
    if total_slots < 1:
        raise ValueError(f"total_slots must be at least 1, got {total_slots}.")
    if slot < 0 or slot >= total_slots:
        raise ValueError(f"slot must satisfy 0 <= slot < total_slots, got slot={slot}, total_slots={total_slots}.")
    if node_slot_count < 1:
        raise ValueError(f"node_slot_count must be at least 1, got {node_slot_count}.")
    if node_slot_start < 0 or node_slot_start + node_slot_count > total_slots:
        raise ValueError(
            "node slot range must be contained in the global slot range, got "
            f"start={node_slot_start}, count={node_slot_count}, total_slots={total_slots}."
        )
    if slot < node_slot_start or slot >= node_slot_start + node_slot_count:
        raise ValueError(
            f"slot={slot} is outside node slot range [{node_slot_start}, {node_slot_start + node_slot_count})."
        )
    if copy_small_partitions and amplify_partitions:
        raise ValueError("copy_small_partitions requires amplify_partitions=False.")

    identity = _cache_identity(
        uri=uri,
        dataset_version=getattr(dataset, "version", None),
        dataset_metadata=_schema_metadata_identity(dataset),
        filter_sql=filter_sql,
        columns=columns,
        post_filter_signature=post_filter_signature,
        total_slots=total_slots,
        node_slot_start=node_slot_start,
        node_slot_count=node_slot_count,
        amplify_partitions=amplify_partitions,
        copy_small_partitions=copy_small_partitions,
    )
    digest = _identity_digest(identity)
    entry_dir = _cache_root(cache_root) / _node_name() / digest

    def _build() -> NodeLocalRowIndexCache:
        # Only this node's range is budgeted here. A scan without an exact count also spools every
        # surviving row once, but that size is unknown (a selective filter keeps few of the schema
        # ``num_rows``), so the scan itself re-checks free space as the spool grows.
        exact_rows = _exact_row_count(dataset, filter_sql, post_filter)
        estimated_rows = exact_rows if exact_rows is not None else _raw_num_rows(dataset)
        if estimated_rows is not None:
            maximum_node_rows = _node_row_count(
                estimated_rows,
                total_slots=total_slots,
                node_slot_start=node_slot_start,
                node_slot_count=node_slot_count,
                amplify_partitions=amplify_partitions,
                copy_small_partitions=copy_small_partitions,
            )
            _ensure_disk_space(entry_dir, maximum_node_rows * _ROW_ID_DTYPE.itemsize, estimate=True)

        scanner_lock_path = entry_dir.parent / "scanner.lock"
        with _exclusive_lock(scanner_lock_path, lock_timeout_seconds, "node-wide Lance scanner lock"):
            return _materialize_row_ids(
                dataset,
                entry_dir,
                identity,
                filter_sql=filter_sql,
                columns=columns,
                post_filter=post_filter,
                batch_size=batch_size,
                total_slots=total_slots,
                node_slot_start=node_slot_start,
                node_slot_count=node_slot_count,
            )

    return _prepare_cache_entry(
        entry_dir,
        read_cached=lambda: _read_valid_cache(entry_dir, identity),
        build=_build,
        lock_timeout_seconds=lock_timeout_seconds,
        description="row-index cache",
    )


def _read_valid_grouped_cache(
    entry_dir: Path,
    entry_identity: dict[str, object],
) -> NodeLocalGroupedRowIndexCache | None:
    """Return a completed grouped Arrow cache matching the verified source identity."""
    data_path = entry_dir / "groups.arrow"
    manifest_path = entry_dir / "manifest.json"
    if not data_path.is_file() or not manifest_path.is_file():
        return None
    try:
        with manifest_path.open("r", encoding="utf-8") as manifest_file:
            manifest = json.load(manifest_file)
        if not isinstance(manifest, dict) or manifest.get("identity") != entry_identity:
            return None
        source_identity = manifest.get("source_identity")
        if not isinstance(source_identity, dict):
            return None
        row_index_version = source_identity.get("row_index_version")
        row_index_metadata = source_identity.get("row_index_metadata")
        columns = source_identity.get("columns")
        num_groups = manifest.get("num_rows")
        num_row_ids = manifest.get("global_num_rows")
        expected_columns = [_GROUP_ROW_IDS_COLUMN]
        if (
            (row_index_version is not None and not isinstance(row_index_version, str))
            or not isinstance(row_index_metadata, dict)
            or not all(isinstance(key, str) and isinstance(value, str) for key, value in row_index_metadata.items())
            or columns != expected_columns
            or manifest.get("dtype") != _ROW_ID_DTYPE.str
            or not isinstance(num_groups, int)
            or isinstance(num_groups, bool)
            or num_groups < 0
            or not isinstance(num_row_ids, int)
            or isinstance(num_row_ids, bool)
            or num_row_ids < 0
            or manifest.get("data_size") != data_path.stat().st_size
        ):
            return None
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return None
    return NodeLocalGroupedRowIndexCache(
        data_path=data_path,
        num_groups=num_groups,
        num_row_ids=num_row_ids,
        row_index_version=row_index_version,
        row_index_metadata=dict(row_index_metadata),
        columns=tuple(columns),
    )


def _write_grouped_manifest(
    manifest_path: Path,
    *,
    entry_identity: dict[str, object],
    source_identity: dict[str, object],
    num_groups: int,
    num_row_ids: int,
    data_size: int,
) -> None:
    """Publish grouped-cache provenance and completion atomically."""
    temporary_path = manifest_path.with_name(f".{manifest_path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    payload = {
        "identity": entry_identity,
        "source_identity": source_identity,
        "dtype": _ROW_ID_DTYPE.str,
        "num_rows": num_groups,
        "global_num_rows": num_row_ids,
        "data_size": data_size,
    }
    try:
        with temporary_path.open("w", encoding="utf-8") as manifest_file:
            json.dump(payload, manifest_file, sort_keys=True)
            manifest_file.flush()
            os.fsync(manifest_file.fileno())
        os.replace(temporary_path, manifest_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _materialize_grouped_cache(
    dataset: Any,
    entry_dir: Path,
    entry_identity: dict[str, object],
    source_identity: dict[str, object],
    *,
    batch_size: int,
) -> NodeLocalGroupedRowIndexCache:
    """Publish the grouped row-id lists as one memory-mappable Arrow file."""
    data_path = entry_dir / "groups.arrow"
    manifest_path = entry_dir / "manifest.json"
    temporary_path = data_path.with_name(f".{data_path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    started_at = time.monotonic()
    manifest_path.unlink(missing_ok=True)
    try:
        columns = source_identity["columns"]
        if not isinstance(columns, list) or not all(isinstance(column, str) for column in columns):
            raise TypeError("Grouped cache source columns were not normalized.")
        table = dataset.scanner(
            columns=columns,
            batch_size=batch_size,
            scan_in_order=True,
        ).to_table()
        grouped_row_ids = table.column(_GROUP_ROW_IDS_COLUMN).combine_chunks()
        if grouped_row_ids.null_count or grouped_row_ids.values.null_count:
            raise ValueError("Grouped row-index cache does not support null row-id lists or values.")
        offsets = grouped_row_ids.offsets.to_numpy(zero_copy_only=False)
        group_sizes = np.diff(offsets)
        if np.any(group_sizes < 1):
            raise ValueError("Every grouped row-index entry must contain at least one row id.")
        if columns != [_GROUP_ROW_IDS_COLUMN]:
            raise ValueError("Grouped cache must contain only row_ids; rebuild older caches")
        local_columns: dict[str, pa.Array | pa.ChunkedArray] = {_GROUP_ROW_IDS_COLUMN: grouped_row_ids}
        num_groups = len(grouped_row_ids)
        num_row_ids = len(grouped_row_ids.values)
        row_index_metadata = source_identity["row_index_metadata"]
        if not isinstance(row_index_metadata, dict):
            raise TypeError("Grouped cache row-index metadata was not normalized.")
        expected_num_groups = int(row_index_metadata["num_rows"])
        expected_num_row_ids = int(row_index_metadata["num_indexed_rows"])
        if num_groups != expected_num_groups or num_row_ids != expected_num_row_ids:
            raise ValueError(
                "Grouped row-index population metadata does not match the materialized Arrow rows: "
                f"expected {expected_num_groups:,} groups/{expected_num_row_ids:,} row ids, "
                f"got {num_groups:,}/{num_row_ids:,}."
            )
        local_table = pa.table(local_columns)
        with pa.OSFile(str(temporary_path), "wb") as output:
            with pa.ipc.new_file(output, local_table.schema) as writer:
                writer.write_table(local_table)
        with temporary_path.open("rb") as output_file:
            os.fsync(output_file.fileno())
        os.replace(temporary_path, data_path)
        _write_grouped_manifest(
            manifest_path,
            entry_identity=entry_identity,
            source_identity=source_identity,
            num_groups=num_groups,
            num_row_ids=num_row_ids,
            data_size=data_path.stat().st_size,
        )
    finally:
        temporary_path.unlink(missing_ok=True)
    log.info(
        f"[LanceNodeLocalRowIndex] Materialized {num_groups:,} conversation groups with "
        f"{num_row_ids:,} candidate rows in {time.monotonic() - started_at:.1f}s at {data_path}.",
        rank0_only=False,
    )
    row_index_version = source_identity.get("row_index_version")
    row_index_metadata = source_identity["row_index_metadata"]
    columns = source_identity["columns"]
    if (
        (row_index_version is not None and not isinstance(row_index_version, str))
        or not isinstance(row_index_metadata, dict)
        or not isinstance(columns, list)
        or not all(isinstance(column, str) for column in columns)
    ):
        raise TypeError("Grouped cache source identity was not normalized.")
    return NodeLocalGroupedRowIndexCache(
        data_path=data_path,
        num_groups=num_groups,
        num_row_ids=num_row_ids,
        row_index_version=row_index_version,
        row_index_metadata=dict(row_index_metadata),
        columns=tuple(columns),
    )


def prepare_node_local_grouped_row_index_cache(
    *,
    uri: str,
    dataset_factory: Callable[[], Any],
    batch_size: int,
    cache_root: str | Path | None = None,
    lock_timeout_seconds: float = _DEFAULT_LOCK_TIMEOUT_SECONDS,
) -> NodeLocalGroupedRowIndexCache:
    """Verify the source snapshot and reuse matching grouped row IDs across runs."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size}.")
    if lock_timeout_seconds <= 0:
        raise ValueError(f"lock_timeout_seconds must be positive, got {lock_timeout_seconds}.")
    dataset = dataset_factory()
    columns = list(dataset.schema.names)
    metadata = _schema_metadata_identity(dataset)
    source_identity = _cache_identity(
        uri=uri,
        dataset_version=getattr(dataset, "version", None),
        dataset_metadata=metadata,
        filter_sql=None,
        columns=columns,
        post_filter_signature=_GROUPED_CACHE_KIND,
        total_slots=1,
        node_slot_start=0,
        node_slot_count=1,
    )
    entry_identity = {**source_identity, "cache_kind": _GROUPED_CACHE_KIND}
    entry_dir = _cache_root(cache_root) / _node_name() / _identity_digest(entry_identity)

    def _build() -> NodeLocalGroupedRowIndexCache:
        expected_schema = pa.schema(
            [
                pa.field(_GROUP_ROW_IDS_COLUMN, pa.list_(pa.uint64())),
            ]
        )
        actual_schema = dataset.schema.remove_metadata()
        if actual_schema != expected_schema:
            raise NodeLocalRowIndexCacheUnavailable(
                f"Grouped row-index cache {uri!r} must have schema {expected_schema}, got {actual_schema}."
            )
        try:
            num_groups = int(metadata["num_rows"])
            num_row_ids = int(metadata["num_indexed_rows"])
        except (KeyError, ValueError) as error:
            raise NodeLocalRowIndexCacheUnavailable(
                f"Grouped row-index cache {uri!r} has invalid population metadata."
            ) from error
        if num_groups < 0 or num_row_ids < 0:
            raise NodeLocalRowIndexCacheUnavailable(
                f"Grouped row-index cache {uri!r} has negative population metadata."
            )
        # The IPC payload contains uint64 row IDs, int32 list offsets, and one
        # uint32 selected-conversation index per group. Reserve a small fixed
        # allowance for the Arrow schema and record-batch framing as well.
        payload_bytes = num_row_ids * _ROW_ID_DTYPE.itemsize + (num_groups + 1) * np.dtype("<i4").itemsize
        _ensure_disk_space(entry_dir, payload_bytes + 64 * 1024, estimate=True)
        return _materialize_grouped_cache(
            dataset,
            entry_dir,
            entry_identity,
            source_identity,
            batch_size=batch_size,
        )

    return _prepare_cache_entry(
        entry_dir,
        read_cached=lambda: _read_valid_grouped_cache(entry_dir, entry_identity),
        build=_build,
        lock_timeout_seconds=lock_timeout_seconds,
        description="grouped row-index cache",
    )


def prewarm_node_local_grouped_row_index_caches(
    builders: dict[str, Callable[[], NodeLocalGroupedRowIndexCache]],
    *,
    concurrency: int,
    lock_timeout_seconds: float = _DEFAULT_LOCK_TIMEOUT_SECONDS,
) -> None:
    """Use one node leader to prepare grouped caches with bounded concurrency."""
    if not builders:
        return
    if concurrency < 1:
        raise ValueError(f"concurrency must be at least 1, got {concurrency}.")
    if lock_timeout_seconds <= 0:
        raise ValueError(f"lock_timeout_seconds must be positive, got {lock_timeout_seconds}.")

    node_cache_dir = _cache_root(None) / _node_name()
    try:
        node_cache_dir.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise NodeLocalRowIndexCacheUnavailable(
            f"Cannot create node-local grouped prewarm directory {node_cache_dir}: {error}"
        ) from error

    prewarm_identity = {
        "run_token": _run_token(),
        "row_index_uris": sorted(builders),
    }
    prewarm_dir = node_cache_dir / f"grouped-prewarm-{_identity_digest(prewarm_identity)}"
    try:
        prewarm_dir.mkdir(parents=True, exist_ok=True)
        with _exclusive_lock(
            prewarm_dir / "lock",
            lock_timeout_seconds,
            "node-local grouped prewarm lock",
        ):
            complete_path = prewarm_dir / "complete"
            if complete_path.is_file():
                return
            started_at = time.monotonic()
            worker_count = min(concurrency, len(builders))
            log.info(
                f"[LanceNodeLocalRowIndex] Prewarming {len(builders)} grouped caches with "
                f"concurrency={worker_count} on node {_node_name()}.",
                rank0_only=False,
            )
            with ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix="lance-cache-prewarm") as pool:
                futures = [pool.submit(builder) for builder in builders.values()]
                for future in futures:
                    future.result()
            complete_path.touch()
            log.info(
                f"[LanceNodeLocalRowIndex] Prewarmed {len(builders)} grouped caches in "
                f"{time.monotonic() - started_at:.1f}s on node {_node_name()}.",
                rank0_only=False,
            )
    except NodeLocalRowIndexCacheUnavailable:
        raise
    except OSError as error:
        raise NodeLocalRowIndexCacheUnavailable(
            f"Cannot prewarm node-local grouped caches under {node_cache_dir}: {error}"
        ) from error
    except Exception as error:
        raise NodeLocalRowIndexCacheUnavailable(
            f"Node-local grouped cache prewarm failed under {node_cache_dir}: {error}"
        ) from error


def iter_replay_block_ranges(
    *,
    start: int,
    stop: int,
    block_size: int,
    block_shuffle_seed: int | None = None,
) -> Iterator[tuple[int, int]]:
    """Yield deterministic replay block ranges, optionally in shuffled order."""
    if start < 0:
        raise ValueError(f"start must be non-negative, got {start}.")
    if stop < start:
        raise ValueError(f"stop must be at least start, got start={start}, stop={stop}.")
    if block_size < 1:
        raise ValueError(f"block_size must be at least 1, got {block_size}.")

    block_starts: range | list[int] = range(start, stop, block_size)
    if block_shuffle_seed is not None:
        block_starts = list(block_starts)
        random.Random(block_shuffle_seed).shuffle(block_starts)
    for block_start in block_starts:
        yield block_start, min(block_start + block_size, stop)


def node_local_slot_rows(cache: NodeLocalRowIndexCache, *, slot: int, total_slots: int) -> np.ndarray:
    """Return one worker's contiguous div-sharded row ids from a non-amplified node cache.

    The result is a read-only memory-mapped view; rows are disjoint across slots and empty when the
    population has fewer rows than slots. A cache of copies (``copy_small_partitions``) div-shards the copies
    instead: every slot then holds ``min(32, N)`` or more rows, none twice, and a row can be in several slots.
    """
    if total_slots != cache.total_slots:
        raise ValueError(f"total_slots={total_slots} does not match cached topology {cache.total_slots}.")
    if slot < cache.node_slot_start or slot >= cache.node_slot_start + cache.node_slot_count:
        raise ValueError(
            f"slot={slot} is outside cached node slot range "
            f"[{cache.node_slot_start}, {cache.node_slot_start + cache.node_slot_count})."
        )
    if _is_amplified(cache.global_num_rows, total_slots, cache.amplify_partitions):
        raise ValueError("node_local_slot_rows requires a cache built with amplify_partitions=False.")
    laid_out_rows = cache.global_num_rows * _layout_copies(
        cache.global_num_rows, total_slots, cache.copy_small_partitions
    )
    slot_start, slot_stop = _slot_row_range(laid_out_rows, slot, total_slots)
    if slot_stop == slot_start:
        # A node may own no rows at all, and an empty file cannot be memory-mapped.
        return np.empty(0, dtype=_ROW_ID_DTYPE)
    owned_start = slot_start - _slot_row_start(laid_out_rows, cache.node_slot_start, total_slots)
    row_ids = np.memmap(cache.data_path, dtype=_ROW_ID_DTYPE, mode="r", shape=(cache.num_rows,))
    return row_ids[owned_start : owned_start + slot_stop - slot_start]


def iter_node_local_batches(
    cache: NodeLocalRowIndexCache,
    *,
    slot: int,
    total_slots: int,
    batch_size: int,
    block_size: int | None = None,
    block_shuffle_seed: int | None = None,
) -> Iterator[list[int]]:
    """Yield the worker's div-sharded slot range, optionally in shuffled local blocks.

    Normally the materialized node cache owns the contiguous union of the global
    slot ranges assigned to the node, and this iterator returns the worker's own
    global slot range inside it. Amplified caches instead store expanded modulo
    assignments in worker order, without duplicates within a worker.
    When ``block_size`` is provided, block indices are optionally permuted without replacement while
    rows within every block retain their order in the physical cache.
    """
    if total_slots < 1:
        raise ValueError(f"total_slots must be at least 1, got {total_slots}.")
    if slot < 0 or slot >= total_slots:
        raise ValueError(f"slot must satisfy 0 <= slot < total_slots, got slot={slot}, total_slots={total_slots}.")
    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size}.")
    if block_size is not None and block_size < 1:
        raise ValueError(f"block_size must be at least 1, got {block_size}.")
    if block_shuffle_seed is not None and block_size is None:
        raise ValueError("block_shuffle_seed requires block_size.")
    if total_slots != cache.total_slots:
        raise ValueError(f"total_slots={total_slots} does not match cached topology {cache.total_slots}.")
    if slot < cache.node_slot_start or slot >= cache.node_slot_start + cache.node_slot_count:
        raise ValueError(
            f"slot={slot} is outside cached node slot range "
            f"[{cache.node_slot_start}, {cache.node_slot_start + cache.node_slot_count})."
        )

    local_slot = slot - cache.node_slot_start
    if _is_amplified(cache.global_num_rows, total_slots, cache.amplify_partitions):
        worker_counts = [
            len(amplified_worker_positions(cache.global_num_rows, total_slots, worker_slot))
            for worker_slot in range(cache.node_slot_start, cache.node_slot_start + cache.node_slot_count)
        ]
        owned_rows = worker_counts[local_slot]
        owned_start = sum(worker_counts[:local_slot])
    else:
        slot_start, slot_stop = _slot_row_range(cache.global_num_rows, slot, total_slots)
        owned_start = slot_start - _slot_row_start(cache.global_num_rows, cache.node_slot_start, total_slots)
        owned_rows = slot_stop - slot_start
    if owned_rows == 0:
        return

    owned_end = owned_start + owned_rows
    row_ids = np.memmap(cache.data_path, dtype=_ROW_ID_DTYPE, mode="r", shape=(cache.num_rows,))
    replay_size = block_size if block_size is not None else batch_size
    for start, end in iter_replay_block_ranges(
        start=owned_start,
        stop=owned_end,
        block_size=replay_size,
        block_shuffle_seed=block_shuffle_seed,
    ):
        yield row_ids[start:end].tolist()
