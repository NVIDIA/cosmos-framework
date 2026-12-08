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

"""Opt-in per-rank local SSD cache helpers for dataloader buffers and Action indices.

When enabled via ``ssd_cache_dir`` in the dataloader config, each node-local rank uses
``<ssd_cache_dir>/rank_<local_rank>`` (e.g. ``/tmp/cosmos3_dataloader_ssd_cache/rank_0``), and each
DataLoader worker uses ``<ssd_cache_dir>/rank_<local_rank>/worker_<pid>`` for its own indices.
Worker-output spill files instead live in trainer-owned ``buffers/worker_queue_*`` directories,
so they remain readable after the producing worker exits.

Crash & OOM-kill safety:
- Action index ``np.memmap`` files are unlinked immediately after ``mmap`` creation so
  the Linux kernel automatically reclaims their disk blocks if the process is killed
  with ``SIGKILL`` (e.g. by the kernel OOM killer).
- The trainer process holds a non-blocking ``fcntl.flock`` on ``rank_<local_rank>.lock`` and wipes its
  rank directory on first use, removing whatever an earlier, killed run of that rank left behind. When
  another live process holds the lock, the directory is left alone and startup fails.
  An ``atexit`` hook removes the directory on normal exits. Forked children close inherited lock handles,
  so a child that outlives its trainer does not keep the rank locked.
- Backing filesystems are checked against ``/proc/mounts`` so ``tmpfs`` / ``ramfs``
  mounts are rejected rather than writing spill files into host RAM.

A configured cache directory that cannot be locked, created, or is RAM-backed raises at dataloader
construction instead of silently keeping everything in RAM. Per-sample spill and per-array offload
failures during training (e.g. low free disk space) still keep that item in RAM with a warning.
"""

from __future__ import annotations

import atexit
import fcntl
import inspect
import itertools
import math
import os
import re
import shutil
import threading
import types
import weakref
from collections import deque
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from multiprocessing.reduction import ForkingPickler
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cosmos_framework.runtime.logging import log

SSD_MIN_TENSOR_BYTES_ENV: str = "COSMOS3_DATALOADER_SSD_MIN_TENSOR_BYTES"
SSD_ALLOW_TMPFS_ENV: str = "COSMOS3_DATALOADER_SSD_ALLOW_TMPFS"
DEFAULT_SSD_CACHE_DIR: str = "/tmp/cosmos3_dataloader_ssd_cache"
# Retain the public option/environment name for compatibility; the threshold applies to a whole sample.
DEFAULT_SSD_BUFFER_MIN_TENSOR_BYTES: int = 8 * 1024 * 1024
_MIN_SPILL_TENSOR_BYTES: int = 64 * 1024
_MIN_FREE_DISK_RESERVE_BYTES: int = 64 * 1024 * 1024
_STRING_CHUNK_WRITE_BYTES: int = 4 * 1024 * 1024
_ENABLED_ENV_VALUES: frozenset[str] = frozenset({"1", "true", "yes", "on"})
_RAM_BACKED_FSTYPES: frozenset[str] = frozenset({"tmpfs", "ramfs"})
_SAFE_NAME_PATTERN = re.compile(r"[^A-Za-z0-9_.-]+")
_DISABLE_HINT: str = (
    "Point ssd_cache_dir at a writable, node-local, flock-capable directory, or set ssd_cache_dir=None "
    "to keep dataloader buffers and Action indices in RAM."
)

_INIT_LOCK = threading.RLock()
_WARN_LOCK = threading.Lock()
_INITIALIZED_PROCESS_DIRS: dict[Path, int] = {}
_ACTIVE_LOCK_FILES: dict[Path, Any] = {}
_ATEXIT_REGISTERED_PIDS: set[int] = set()
_WARNED_FALLBACK_KEYS: set[tuple[int, str]] = set()
_COUNTER_LOCK = threading.Lock()
_SEQUENCE_COUNTER = itertools.count()


def _next_sequence_id() -> int:
    """Return a process-unique monotonically increasing integer."""
    with _COUNTER_LOCK:
        return next(_SEQUENCE_COUNTER)


def _sanitize_name(name: str) -> str:
    """Return a filesystem-safe token for directory or file prefixes."""
    cleaned = _SAFE_NAME_PATTERN.sub("_", name.strip()).strip("._")
    return cleaned or "item"


def _unlink_quietly(path: Path) -> None:
    """Remove a file if present, ignoring filesystem teardown races."""
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def _close_quietly(file_obj: Any) -> None:
    """Close a file object if open, ignoring errors."""
    if file_obj is None:
        return
    try:
        file_obj.close()
    except OSError:
        pass


def _warn_fallback_once(key: str, message: str) -> None:
    """Emit a fallback warning at most once per process and key."""
    pid = os.getpid()
    token = (pid, key)
    with _WARN_LOCK:
        if token in _WARNED_FALLBACK_KEYS:
            return
        _WARNED_FALLBACK_KEYS.add(token)
    log.warning(message, rank0_only=False)


def _flush_and_advise_dontneed(file_obj: Any, num_bytes: int) -> None:
    """Flush dirty pages to disk with ``os.fsync`` so ``POSIX_FADV_DONTNEED`` drops them immediately."""
    file_obj.flush()
    if num_bytes <= 0:
        return
    fd = file_obj.fileno()
    try:
        os.fsync(fd)
    except OSError:
        pass
    posix_fadvise = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    if posix_fadvise is not None and dontneed is not None:
        try:
            posix_fadvise(fd, 0, num_bytes, dontneed)
        except OSError:
            pass


def _has_free_disk_space(directory: Path, required_bytes: int) -> bool:
    """Return whether ``directory`` has enough free space plus safety reserve."""
    try:
        free_bytes = shutil.disk_usage(directory).free
    except OSError as exc:
        _warn_fallback_once(
            f"disk_usage:{directory}",
            f"[SSD Cache] Cannot query free disk space under {directory} ({exc}); falling back to RAM.",
        )
        return False
    reserve = max(_MIN_FREE_DISK_RESERVE_BYTES, required_bytes // 20)
    if free_bytes < required_bytes + reserve:
        _warn_fallback_once(
            f"low_space:{directory}",
            f"[SSD Cache] Insufficient free disk space under {directory}: need "
            f"{(required_bytes + reserve) / (1024**2):.1f} MiB including reserve, "
            f"have {free_bytes / (1024**2):.1f} MiB; falling back to RAM.",
        )
        return False
    return True


def _detect_filesystem_type(path: Path) -> str | None:
    """Return the mounted filesystem type backing ``path`` from ``/proc/mounts``."""
    mounts_path = Path("/proc/mounts")
    if not mounts_path.is_file():
        return None
    try:
        resolved = os.path.realpath(path)
        best_mount = ""
        best_fstype: str | None = None
        with mounts_path.open("r", encoding="utf-8", errors="replace") as mounts_file:
            for line in mounts_file:
                parts = line.split()
                if len(parts) < 3:
                    continue
                mount_point = parts[1].replace("\\040", " ").replace("\\011", "\t")
                fstype = parts[2]
                if resolved == mount_point or resolved.startswith(mount_point.rstrip("/") + "/") or mount_point == "/":
                    if len(mount_point) >= len(best_mount):
                        best_mount = mount_point
                        best_fstype = fstype
        return best_fstype
    except OSError:
        return None


def _allow_tmpfs() -> bool:
    """Return whether RAM-backed filesystems are explicitly permitted via environment."""
    return os.environ.get(SSD_ALLOW_TMPFS_ENV, "").strip().lower() in _ENABLED_ENV_VALUES


def _resolve_min_tensor_bytes(min_tensor_bytes: int | None = None) -> int:
    """Return the minimum tensor size in bytes to spill to SSD."""
    if min_tensor_bytes is not None:
        return max(1, int(min_tensor_bytes))
    env_val = os.environ.get(SSD_MIN_TENSOR_BYTES_ENV)
    if env_val is not None and env_val.strip():
        try:
            return max(1, int(env_val.strip()))
        except ValueError:
            pass
    return DEFAULT_SSD_BUFFER_MIN_TENSOR_BYTES


def _read_env_rank(*names: str) -> int | None:
    """Read the first integer rank environment variable."""
    for name in names:
        raw_value = os.environ.get(name)
        if raw_value is None:
            continue
        token = raw_value.split("(", 1)[0].strip()
        try:
            return int(token)
        except ValueError:
            continue
    return None


def resolve_local_rank_id() -> int:
    """Return this process's node-local rank (falling back to global rank or 0)."""
    env_rank = _read_env_rank("LOCAL_RANK", "SLURM_LOCALID", "RANK", "SLURM_PROCID")
    if env_rank is not None:
        return max(0, env_rank)
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return int(torch.distributed.get_rank())
    return 0


def resolve_ssd_cache_root(ssd_cache_dir: str | Path | None = None) -> Path | None:
    """Return the configured base SSD cache directory, or ``None`` when caching is disabled."""
    if ssd_cache_dir is None:
        return None
    if isinstance(ssd_cache_dir, bool):
        raise TypeError(f"ssd_cache_dir must be a path or None, got {ssd_cache_dir!r}.")
    text = str(ssd_cache_dir).strip()
    return Path(text) if text else None


def _acquire_lock_file(lock_path: Path) -> Any:
    """Open ``lock_path`` and take a non-blocking exclusive ``flock`` on it.

    ``flock`` is released by the kernel when its holder dies, so a held lock means a live owner.

    Raises:
        RuntimeError: If the lock file cannot be opened or locked, or another live process holds it.
    """
    try:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        lock_file = lock_path.open("a+")
    except OSError as exc:
        raise RuntimeError(f"[SSD Cache] Cannot open lock file {lock_path} ({exc}). {_DISABLE_HINT}") from exc
    try:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        _close_quietly(lock_file)
        raise RuntimeError(
            f"[SSD Cache] {lock_path} is held by another live process using the same rank directory. {_DISABLE_HINT}"
        ) from exc
    except OSError as exc:
        _close_quietly(lock_file)
        raise RuntimeError(
            f"[SSD Cache] Cannot flock {lock_path} ({exc}); its filesystem may not support flock. {_DISABLE_HINT}"
        ) from exc
    return lock_file


def _cleanup_process_ssd_dirs_at_exit() -> None:
    """Remove all SSD cache directories initialized by the current process on exit.

    Each rank lock is released only after its directory is removed, so the next process to take the lock
    cannot lose files to this cleanup.
    """
    pid = os.getpid()
    with _INIT_LOCK:
        owned_dirs = [path for path, owner_pid in list(_INITIALIZED_PROCESS_DIRS.items()) if owner_pid == pid]
        for path in owned_dirs:
            _INITIALIZED_PROCESS_DIRS.pop(path, None)
            shutil.rmtree(path, ignore_errors=True)
            _close_quietly(_ACTIVE_LOCK_FILES.pop(path, None))


def _register_atexit_cleanup_once(pid: int) -> None:
    """Register process-exit cleanup once per PID."""
    if pid not in _ATEXIT_REGISTERED_PIDS:
        _ATEXIT_REGISTERED_PIDS.add(pid)
        atexit.register(_cleanup_process_ssd_dirs_at_exit)


def _drop_inherited_ssd_state_after_fork() -> None:
    """Close the parent's rank-lock handles in a forked child and forget the parent's directories.

    A forked descriptor shares the parent's ``flock``, which the kernel releases only after every copy is
    closed, so a child that outlived its trainer would otherwise keep the rank locked. Closing (never
    ``LOCK_UN``) drops only the child's reference and leaves the parent's lock intact.
    """
    global _INIT_LOCK
    # Another thread may have held the lock at fork time; the state it guarded is reset below.
    _INIT_LOCK = threading.RLock()
    for lock_file in _ACTIVE_LOCK_FILES.values():
        _close_quietly(lock_file)
    _ACTIVE_LOCK_FILES.clear()
    _INITIALIZED_PROCESS_DIRS.clear()


os.register_at_fork(after_in_child=_drop_inherited_ssd_state_after_fork)


def prepare_rank_ssd_cache_dir(
    ssd_cache_dir: str | Path | None = None,
    *,
    sub_dir: str | None = None,
    reset_on_startup: bool = False,
) -> Path | None:
    """Prepare and return this process's SSD cache directory when enabled.

    The trainer process of a rank uses ``<root>/rank_<local_rank>``; a DataLoader worker uses
    ``<root>/rank_<local_rank>/worker_<pid>``. Before wiping its rank directory, the trainer takes the
    ``flock`` on ``<root>/rank_<local_rank>.lock`` so it never deletes files of another live process.

    Returns ``None`` only when SSD caching is disabled (``ssd_cache_dir=None``, the default).

    Raises:
        RuntimeError: If another live process holds the rank lock, the directory cannot be locked or
            created, or the target mount is RAM-backed (``tmpfs`` / ``ramfs``) without
            ``COSMOS3_DATALOADER_SSD_ALLOW_TMPFS``.
    """
    root = resolve_ssd_cache_root(ssd_cache_dir)
    if root is None:
        return None

    rank_dir = root / f"rank_{resolve_local_rank_id()}"
    worker_info = torch.utils.data.get_worker_info()
    pid = os.getpid()
    # Every child DataLoader of a rank numbers its workers from 0, so worker directories are keyed by PID.
    target_base = rank_dir if worker_info is None else rank_dir / f"worker_{pid}"

    with _INIT_LOCK:
        if reset_on_startup or _INITIALIZED_PROCESS_DIRS.get(target_base) != pid:
            held_lock = _ACTIVE_LOCK_FILES.pop(target_base, None)
            lock_file = None
            if _INITIALIZED_PROCESS_DIRS.pop(target_base, None) == pid:
                # Re-wiping this process's own directory: keep its lock so no other process can take it meanwhile.
                lock_file = held_lock
            else:
                # A handle not owned by this process is stale; this process must take its own lock.
                _close_quietly(held_lock)
                # Workers live inside their trainer's locked rank directory, so only the trainer locks.
                if worker_info is None:
                    lock_file = _acquire_lock_file(rank_dir.with_name(f"{rank_dir.name}.lock"))
            try:
                shutil.rmtree(target_base, ignore_errors=True)
                target_base.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                _close_quietly(lock_file)
                raise RuntimeError(
                    f"[SSD Cache] Failed to initialize SSD cache directory {target_base} ({exc}). {_DISABLE_HINT}"
                ) from exc

            fstype = _detect_filesystem_type(target_base)
            if fstype in _RAM_BACKED_FSTYPES and not _allow_tmpfs():
                shutil.rmtree(target_base, ignore_errors=True)
                _close_quietly(lock_file)
                raise RuntimeError(
                    f"[SSD Cache] Refusing to use {target_base} because its backing filesystem is RAM-backed "
                    f"(fstype={fstype!r}); spill files there would consume host RAM. {_DISABLE_HINT}"
                )

            if lock_file is not None:
                _ACTIVE_LOCK_FILES[target_base] = lock_file
            _INITIALIZED_PROCESS_DIRS[target_base] = pid
            _register_atexit_cleanup_once(pid)
            try:
                free_gib = shutil.disk_usage(target_base).free / (1024**3)
            except OSError:
                free_gib = 0.0
            log.info(
                f"[SSD Cache] Initialized rank SSD cache dir={target_base} "
                f"(fstype={fstype or 'unknown'}, free={free_gib:.1f} GiB)",
                rank0_only=False,
            )

    if sub_dir:
        sub_path = target_base / sub_dir
        try:
            sub_path.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise RuntimeError(
                f"[SSD Cache] Failed to create SSD cache subdirectory {sub_path} ({exc}). {_DISABLE_HINT}"
            ) from exc
        return sub_path
    return target_base


class _SpilledSampleArchive:
    """Owns one temporary sample binary file on local SSD until restored or collected."""

    def __init__(self, file_path: Path) -> None:
        self.file_path: Path = file_path
        self._finalizer = weakref.finalize(self, _unlink_quietly, file_path)

    def cleanup(self) -> None:
        """Delete the backing file immediately."""
        self._finalizer()

    def __reduce__(self) -> tuple[Any, tuple[Path]]:
        """Reject ordinary pickle/copy operations that would invalidate another owner."""
        raise TypeError("Restore SSD-spilled samples before copying or pickling them outside a worker queue.")


def _reduce_worker_archive(archive: _SpilledSampleArchive) -> tuple[Any, tuple[Path]]:
    """Transfer this file to one queue consumer; the sender must not unlink it.

    Worker queues are a single-owner handoff, not a broadcast. Unreceived files are
    reclaimed with the trainer-owned queue directory on loader close or rank restart.
    """
    if not archive._finalizer.alive:
        raise RuntimeError("SSD spill file ownership has already been transferred.")
    archive._finalizer.detach()
    return type(archive), (archive.file_path,)


ForkingPickler.register(_SpilledSampleArchive, _reduce_worker_archive)


@dataclass(frozen=True)
class _SpilledTensor:
    """Lightweight descriptor replacing a CPU tensor while a sample is parked on SSD."""

    archive: _SpilledSampleArchive
    offset: int
    nbytes: int
    shape: torch.Size
    dtype: torch.dtype
    requires_grad: bool

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def dim(self) -> int:
        return len(self.shape)

    def numel(self) -> int:
        return math.prod(self.shape)

    def element_size(self) -> int:
        return self.dtype.itemsize


def _should_spill_tensor(tensor: torch.Tensor, min_tensor_bytes: int) -> bool:
    """Return whether ``tensor`` holds at least ``min_tensor_bytes`` of CPU storage."""
    if tensor.device.type != "cpu":
        return False
    logical_bytes = tensor.numel() * tensor.element_size()
    storage_bytes = tensor.untyped_storage().nbytes()
    return logical_bytes >= min_tensor_bytes and storage_bytes >= min_tensor_bytes


def _detach_small_shared_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """Detach a small CPU slice view from a larger or shared ``/dev/shm`` storage."""
    if tensor.device.type != "cpu":
        return tensor
    nbytes = tensor.numel() * tensor.element_size()
    storage_nbytes = tensor.untyped_storage().nbytes()
    if storage_nbytes > nbytes or tensor.is_shared():
        return tensor.clone()  # [...]
    return tensor


def _collect_spillable_tensors(
    value: Any,
    min_tensor_bytes: int,
    out: list[torch.Tensor],
) -> bool:
    """Collect CPU tensors meeting the spill threshold and report if already spilled."""
    if isinstance(value, _SpilledTensor):
        return True
    if isinstance(value, torch.Tensor):
        if _should_spill_tensor(value, min_tensor_bytes):
            out.append(value)
        return False
    if isinstance(value, Mapping):
        already_spilled = False
        for item in value.values():
            if _collect_spillable_tensors(item, min_tensor_bytes, out):
                already_spilled = True
        return already_spilled
    if isinstance(value, (list, tuple)):
        already_spilled = False
        for item in value:
            if _collect_spillable_tensors(item, min_tensor_bytes, out):
                already_spilled = True
        return already_spilled
    return False


def _replace_tensors_with_spilled(
    value: Any,
    min_tensor_bytes: int,
    spilled_iter: Iterator[_SpilledTensor],
) -> tuple[Any, bool]:
    """Replace large CPU tensors with ``_SpilledTensor`` descriptors and clone small views."""
    if isinstance(value, torch.Tensor):
        if _should_spill_tensor(value, min_tensor_bytes):
            return next(spilled_iter), True
        detached = _detach_small_shared_tensor(value)
        return detached, detached is not value
    if isinstance(value, Mapping):
        changed = False
        new_dict: dict[Any, Any] = {}
        for k, v in value.items():
            new_v, item_changed = _replace_tensors_with_spilled(v, min_tensor_bytes, spilled_iter)
            new_dict[k] = new_v
            changed = changed or item_changed
        return (new_dict if changed else value), changed
    if isinstance(value, list):
        changed = False
        new_list: list[Any] = []
        for item in value:
            new_item, item_changed = _replace_tensors_with_spilled(item, min_tensor_bytes, spilled_iter)
            new_list.append(new_item)
            changed = changed or item_changed
        return (new_list if changed else value), changed
    if isinstance(value, tuple):
        changed = False
        new_items: list[Any] = []
        for item in value:
            new_item, item_changed = _replace_tensors_with_spilled(item, min_tensor_bytes, spilled_iter)
            new_items.append(new_item)
            changed = changed or item_changed
        return (tuple(new_items) if changed else value), changed
    return value, False


def _collect_spilled_archives(value: Any, archives: dict[int, _SpilledSampleArchive]) -> None:
    """Collect unique ``_SpilledSampleArchive`` instances referenced in ``value``."""
    if isinstance(value, _SpilledTensor):
        archives[id(value.archive)] = value.archive
        return
    if isinstance(value, Mapping):
        for item in value.values():
            _collect_spilled_archives(item, archives)
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _collect_spilled_archives(item, archives)


def _restore_spilled_tensors(value: Any, open_files: dict[int, Any]) -> tuple[Any, bool]:
    """Recursively replace ``_SpilledTensor`` descriptors with freshly read CPU tensors."""
    if isinstance(value, _SpilledTensor):
        file_obj = open_files[id(value.archive)]
        restored = torch.empty(value.shape, dtype=value.dtype)  # [...]
        # Flatten before reinterpreting: a 0-d tensor cannot be viewed as a different-width dtype.
        byte_view = restored.reshape(-1).view(torch.uint8).numpy()  # [N_bytes]
        file_obj.seek(value.offset)
        bytes_read = file_obj.readinto(memoryview(byte_view))
        if bytes_read != value.nbytes:
            raise RuntimeError(
                f"Short read restoring spilled tensor from {value.archive.file_path}: "
                f"expected {value.nbytes} bytes, got {bytes_read}."
            )
        if value.requires_grad:
            restored.requires_grad_(True)
        return restored, True
    if isinstance(value, Mapping):
        changed = False
        new_dict: dict[Any, Any] = {}
        for k, v in value.items():
            new_v, item_changed = _restore_spilled_tensors(v, open_files)
            new_dict[k] = new_v
            changed = changed or item_changed
        return (new_dict if changed else value), changed
    if isinstance(value, list):
        changed = False
        new_list: list[Any] = []
        for item in value:
            new_item, item_changed = _restore_spilled_tensors(item, open_files)
            new_list.append(new_item)
            changed = changed or item_changed
        return (new_list if changed else value), changed
    if isinstance(value, tuple):
        changed = False
        new_items: list[Any] = []
        for item in value:
            new_item, item_changed = _restore_spilled_tensors(item, open_files)
            new_items.append(new_item)
            changed = changed or item_changed
        return (tuple(new_items) if changed else value), changed
    return value, False


class SSDSampleBufferSpiller:
    """Spill and restore buffered sample dicts to a rank-local SSD directory under ``/tmp``."""

    def __init__(
        self,
        ssd_cache_dir: str | Path | None = None,
        *,
        min_tensor_bytes: int | None = None,
    ) -> None:
        self.min_tensor_bytes: int = _resolve_min_tensor_bytes(min_tensor_bytes)
        self.buffer_dir: Path | None = prepare_rank_ssd_cache_dir(ssd_cache_dir, sub_dir="buffers")
        self._active_archives: weakref.WeakValueDictionary[int, _SpilledSampleArchive] = weakref.WeakValueDictionary()
        self.spilled_samples_count: int = 0
        self.spilled_bytes_total: int = 0
        self._first_spill_logged: bool = False

    @property
    def enabled(self) -> bool:
        """Return whether SSD sample spilling is active."""
        return self.buffer_dir is not None

    @classmethod
    def for_worker_queue(cls, buffer_dir: Path, min_tensor_bytes: int) -> SSDSampleBufferSpiller:
        """Use a queue directory already validated and owned by the trainer.

        Do not initialize a worker-owned directory: its exit cleanup could remove files
        still queued for the trainer. Each file name includes the writing worker's PID.
        """
        spiller = cls(min_tensor_bytes=min_tensor_bytes)
        spiller.buffer_dir = buffer_dir
        return spiller

    def adopt_sample(self, sample: dict[str, Any]) -> None:
        """Track received worker archives so loader cleanup also releases buffered samples."""
        archives: dict[int, _SpilledSampleArchive] = {}
        _collect_spilled_archives(sample, archives)
        self._active_archives.update(archives)

    def spill_sample(self, sample: dict[str, Any]) -> dict[str, Any]:
        """Spill a sample when its aggregate CPU tensor payload reaches ``min_tensor_bytes``.

        Eligible CPU tensors share one archive; tiny metadata tensors stay readable in RAM.
        This avoids retaining multi-camera samples whose individual views fall below the threshold.
        """
        if self.buffer_dir is None:
            return sample

        # Keep scalar metadata usable without restoring media. Explicit smaller thresholds remain supported.
        tensor_threshold = min(self.min_tensor_bytes, _MIN_SPILL_TENSOR_BYTES)
        tensors_to_spill: list[torch.Tensor] = []
        already_spilled = _collect_spillable_tensors(sample, tensor_threshold, tensors_to_spill)
        if already_spilled and not tensors_to_spill:
            return sample
        total_bytes = sum(t.numel() * t.element_size() for t in tensors_to_spill)
        if total_bytes < self.min_tensor_bytes:
            replaced, _ = _replace_tensors_with_spilled(sample, self.min_tensor_bytes, iter(()))
            return replaced

        if not _has_free_disk_space(self.buffer_dir, total_bytes):
            return sample

        file_path = self.buffer_dir / f"sample_{os.getpid()}_{_next_sequence_id()}.bin"
        try:
            descriptors: list[_SpilledTensor] = []
            archive = _SpilledSampleArchive(file_path)
            offset = 0
            with file_path.open("wb") as file_obj:
                for tensor in tensors_to_spill:
                    contiguous = tensor.detach().contiguous()  # [...]
                    nbytes = contiguous.numel() * contiguous.element_size()
                    # Flatten before reinterpreting: a 0-d tensor cannot be viewed as a different-width dtype.
                    byte_view = contiguous.reshape(-1).view(torch.uint8).numpy()  # [N_bytes]
                    file_obj.write(memoryview(byte_view))
                    descriptors.append(
                        _SpilledTensor(
                            archive=archive,
                            offset=offset,
                            nbytes=nbytes,
                            shape=contiguous.shape,
                            dtype=contiguous.dtype,
                            requires_grad=bool(tensor.requires_grad),
                        )
                    )
                    offset += nbytes
                _flush_and_advise_dontneed(file_obj, total_bytes)
        except OSError as exc:
            _unlink_quietly(file_path)
            _warn_fallback_once(
                f"spill_write:{self.buffer_dir}",
                f"[SSD Cache] Failed writing buffered sample to {file_path} ({exc}); keeping sample in RAM.",
            )
            return sample

        self._active_archives[id(archive)] = archive
        self.spilled_samples_count += 1
        self.spilled_bytes_total += total_bytes
        if not self._first_spill_logged:
            self._first_spill_logged = True
            log.info(
                f"[SSD Cache] Spilled first buffered sample ({total_bytes / (1024**2):.1f} MiB, "
                f"{len(descriptors)} tensor(s), min_sample_bytes={self.min_tensor_bytes:,}) to {self.buffer_dir}",
                rank0_only=False,
            )
        replaced, _ = _replace_tensors_with_spilled(sample, tensor_threshold, iter(descriptors))
        return replaced

    def restore_sample(self, sample: dict[str, Any]) -> dict[str, Any]:
        """Restore any ``_SpilledTensor`` descriptors in ``sample`` and unlink the SSD file."""
        archives: dict[int, _SpilledSampleArchive] = {}
        _collect_spilled_archives(sample, archives)
        if not archives:
            return sample

        open_files: dict[int, Any] = {}
        try:
            for archive_id, archive in archives.items():
                open_files[archive_id] = archive.file_path.open("rb")
            restored, _ = _restore_spilled_tensors(sample, open_files)
            return restored
        finally:
            for file_obj in open_files.values():
                try:
                    file_obj.close()
                except OSError:
                    pass
            for archive in archives.values():
                archive.cleanup()

    def discard_sample(self, sample: dict[str, Any]) -> None:
        """Unlink the SSD files of a spilled ``sample`` that will never be used, without reading them back."""
        archives: dict[int, _SpilledSampleArchive] = {}
        _collect_spilled_archives(sample, archives)
        for archive in archives.values():
            archive.cleanup()

    def cleanup(self) -> None:
        """Delete all currently tracked sample buffer files for this loader."""
        for archive in list(self._active_archives.values()):
            archive.cleanup()
        self._active_archives.clear()


def offload_numpy_array_to_ssd(array: np.ndarray, file_path: Path) -> np.ndarray:
    """Write a numeric or boolean NumPy array to ``file_path`` and return an unlinked read-only ``np.memmap``."""
    if isinstance(array, np.memmap) or array.dtype == object or array.nbytes == 0:
        return array
    if not _has_free_disk_space(file_path.parent, array.nbytes):
        return array

    contiguous = np.ascontiguousarray(array)
    try:
        with file_path.open("wb") as file_obj:
            file_obj.write(memoryview(contiguous.view(np.uint8).reshape(-1)))
            _flush_and_advise_dontneed(file_obj, contiguous.nbytes)
        mapped = np.memmap(file_path, dtype=contiguous.dtype, mode="r", shape=contiguous.shape)
        # Unlink immediately after mmap creation so the kernel reclaims disk blocks on SIGKILL/OOM.
        _unlink_quietly(file_path)
        return mapped
    except OSError as exc:
        _unlink_quietly(file_path)
        _warn_fallback_once(
            f"offload_array:{file_path.parent}",
            f"[SSD Cache] Failed offloading NumPy array to {file_path} ({exc}); keeping array in RAM.",
        )
        return array


class MmapStringSequence(Sequence[str]):
    """Read-only UTF-8 string sequence backed by unlinked local SSD ``np.memmap`` files."""

    def __init__(self, offsets: np.ndarray, data: np.ndarray) -> None:
        self._offsets: np.ndarray = offsets
        self._data: np.ndarray = data

    @classmethod
    def from_strings(
        cls,
        values: Sequence[str] | np.ndarray,
        dir_path: Path,
        prefix: str,
    ) -> MmapStringSequence | Sequence[str] | np.ndarray:
        """Materialize ``values`` into unlinked ``<prefix>_offsets.i64`` and ``<prefix>_data.u8`` mmaps on SSD."""
        if isinstance(values, MmapStringSequence):
            return values
        count = len(values)
        offsets = np.empty(count + 1, dtype=np.int64)
        offsets[0] = 0
        data_path = dir_path / f"{prefix}_data.u8"
        offsets_path = dir_path / f"{prefix}_offsets.i64"
        if not _has_free_disk_space(dir_path, offsets.nbytes):
            return values

        try:
            cursor = 0
            with data_path.open("wb") as data_file:
                chunk_parts: list[bytes] = []
                chunk_bytes = 0
                for index, item in enumerate(values):
                    encoded = ("" if item is None else str(item)).encode("utf-8")
                    cursor += len(encoded)
                    offsets[index + 1] = cursor
                    chunk_parts.append(encoded)
                    chunk_bytes += len(encoded)
                    if chunk_bytes >= _STRING_CHUNK_WRITE_BYTES:
                        data_file.write(b"".join(chunk_parts))
                        chunk_parts.clear()
                        chunk_bytes = 0
                if chunk_parts:
                    data_file.write(b"".join(chunk_parts))
                    chunk_parts.clear()
                _flush_and_advise_dontneed(data_file, cursor)

            with offsets_path.open("wb") as offsets_file:
                offsets_file.write(memoryview(offsets.view(np.uint8).reshape(-1)))
                _flush_and_advise_dontneed(offsets_file, offsets.nbytes)

            mmap_offsets = np.memmap(offsets_path, dtype=np.int64, mode="r", shape=(count + 1,))
            _unlink_quietly(offsets_path)
            if cursor > 0:
                mmap_data: np.ndarray = np.memmap(data_path, dtype=np.uint8, mode="r", shape=(cursor,))
            else:
                mmap_data = np.empty(0, dtype=np.uint8)
            _unlink_quietly(data_path)
            return cls(mmap_offsets, mmap_data)
        except OSError as exc:
            _unlink_quietly(data_path)
            _unlink_quietly(offsets_path)
            _warn_fallback_once(
                f"offload_strings:{dir_path}",
                f"[SSD Cache] Failed offloading string table {prefix!r} to {dir_path} ({exc}); keeping strings in RAM.",
            )
            return values

    def __len__(self) -> int:
        return int(len(self._offsets) - 1)

    def __getitem__(self, index: int | slice | np.ndarray | Sequence[int]) -> Any:
        length = len(self)
        if isinstance(index, (int, np.integer)):
            pos = int(index)
            if pos < 0:
                pos += length
            if pos < 0 or pos >= length:
                raise IndexError(f"MmapStringSequence index {index} is outside [0, {length}).")
            start = int(self._offsets[pos])
            end = int(self._offsets[pos + 1])
            if start == end:
                return ""
            return bytes(self._data[start:end]).decode("utf-8")
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(length))]
        return [self[int(i)] for i in index]

    def __iter__(self) -> Iterator[str]:
        for i in range(len(self)):
            yield self[i]

    def tolist(self) -> list[str]:
        """Return all strings materialized as a Python list."""
        return [self[i] for i in range(len(self))]

    @property
    def nbytes(self) -> int:
        """Return total bytes stored in the offsets and UTF-8 data mmaps."""
        return int(self._offsets.nbytes + self._data.nbytes)

    @property
    def shape(self) -> tuple[int]:
        return (len(self),)

    @property
    def ndim(self) -> int:
        return 1

    @property
    def size(self) -> int:
        return len(self)

    @property
    def dtype(self) -> np.dtype[Any]:
        return np.dtype(object)


def create_action_index_ssd_dir(
    ssd_cache_dir: str | Path | None = None,
    *,
    name: str = "action_index",
) -> Path | None:
    """Create a unique subdirectory under this rank's SSD cache dir for one Action index.

    Returns ``None`` only when SSD caching is disabled; raises ``RuntimeError`` if the directory cannot be created.
    """
    parent = prepare_rank_ssd_cache_dir(ssd_cache_dir, sub_dir="action_index")
    if parent is None:
        return None
    entry_dir = parent / f"{_sanitize_name(name)}_{_next_sequence_id()}"
    try:
        entry_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise RuntimeError(
            f"[SSD Cache] Failed to create Action index directory {entry_dir} ({exc}). {_DISABLE_HINT}"
        ) from exc
    return entry_dir


_MISSING = object()


def _stored_attr(obj: Any, name: str, default: Any = None) -> Any:
    """Return ``obj.name`` only when it is stored data, never evaluating a property or other descriptor.

    Properties may raise (``LanceActionSamplerDataset.dataset`` does for multi-family rank groups) or
    build state lazily, so the propagation walk must not trigger them.
    """
    value = inspect.getattr_static(obj, name, _MISSING)
    if value is _MISSING:
        return default
    if isinstance(value, types.MemberDescriptorType):
        return getattr(obj, name, default)
    if hasattr(type(value), "__get__"):
        return default
    return value


def _bound_method(obj: Any, name: str) -> Any:
    """Return ``obj.name`` bound when the class defines it as a plain function, else ``None``."""
    if not inspect.isfunction(inspect.getattr_static(type(obj), name, None)):
        return None
    return getattr(obj, name)


def propagate_ssd_cache_dir(
    root: Any,
    ssd_cache_dir: str | Path | None,
    *,
    _seen: set[int] | None = None,
) -> None:
    """Recursively propagate ``ssd_cache_dir`` across instantiated child loaders and datasets."""
    if ssd_cache_dir is None or root is None:
        return
    if _seen is None:
        _seen = set()
    obj_id = id(root)
    if obj_id in _seen:
        return
    _seen.add(obj_id)

    if isinstance(root, torch.utils.data.DataLoader) and root.pin_memory:
        raise ValueError("SSD caching requires pin_memory=False on every child DataLoader.")

    if isinstance(root, Mapping):
        for item in root.values():
            propagate_ssd_cache_dir(item, ssd_cache_dir, _seen=_seen)
        return
    if isinstance(root, (list, tuple, deque)):
        for item in root:
            propagate_ssd_cache_dir(item, ssd_cache_dir, _seen=_seen)
        return

    configure = _bound_method(root, "configure_ssd_cache")
    if configure is not None:
        configure(ssd_cache_dir)

    if _stored_attr(root, "ssd_cache_dir", _MISSING) is not _MISSING:
        try:
            root.ssd_cache_dir = ssd_cache_dir
        except AttributeError:
            pass
        window_index = _stored_attr(root, "_window_index")
        offload_index = _bound_method(root, "_offload_index_state_to_ssd")
        if window_index is not None and offload_index is not None:
            ssd_dir = create_action_index_ssd_dir(
                ssd_cache_dir,
                name=str(_stored_attr(root, "source_dataset_name", "action_index")),
            )
            if ssd_dir is not None:
                offload_win = _bound_method(window_index, "offload_to_ssd")
                if offload_win is not None:
                    offload_win(ssd_dir)
                offload_index(ssd_dir)

    for attr_name in (
        "dataloader_list",
        "data_loader",
        "pipeline",
        "dataloader",
        "dataset",
        "datasets",
        "_built_datasets",
        "_source",
        "rows",
        "_assigned_group",
        "families",
    ):
        child = _stored_attr(root, attr_name)
        if child is not None:
            propagate_ssd_cache_dir(child, ssd_cache_dir, _seen=_seen)
