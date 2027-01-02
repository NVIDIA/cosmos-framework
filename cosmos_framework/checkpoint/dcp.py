# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""
Distributed checkpoint (DCP) directory structure and storage backends.

The checkpointer saves model state in a sharded format across multiple processes:

self.save_dirname/
├── iter_000000005/                   # Checkpoint at iteration 5
│   ├── model/                        # Model state shards
│   │   ├── __0_0.distcp              # Shard 0 from rank 0
│   │   └── __1_0.distcp              # Shard 1 from rank 1
│   ├── optim/                        # Optimizer state shards
│   │   ├── __0_0.distcp              # Shard 0 from rank 0
│   │   └── __1_0.distcp              # Shard 1 from rank 1
│   ├── scheduler/                    # Learning rate scheduler state
│   │   ├── __0_0.distcp              # Shard 0 from rank 0
│   │   └── __1_0.distcp              # Shard 1 from rank 1
│   └── trainer/                      # Additional training state
│       ├── __0_0.distcp              # Shard 0 from rank 0
│       └── __1_0.distcp              # Shard 1 from rank 1
│   └── dataloader/                   # Optional per-rank dataloader state
│       ├── rank_0.pkl
│       └── rank_1.pkl
└── latest_checkpoint.txt             # Points to most recent checkpoint folder, e.g. iter_000000005

Storage backends:
- Local filesystem:
  self.save_dirname = "{config_job.path_local}/checkpoints"

- S3 object store:
  self.save_dirname = "s3://{bucket}/{config_job.path}/checkpoints"
  where bucket = self.config_checkpoint.save_to_object_store.bucket

The sharded format enables efficient distributed saving/loading by:
1. Parallelizing I/O across processes
2. Reducing memory usage per process
3. Supporting both local and cloud storage backends

Filtered model saves (``checkpoint.model_save_key_filter``):

Adapter training over a frozen base (for example LoRA with ``["lora_", "expert_bias"]``) would otherwise
rewrite the whole frozen base at every save. With a non-empty filter, ``DistributedCheckpointer.save()``
writes only the model keys that contain one of the filter substrings into ``model/``; ``optim/``,
``scheduler/``, ``trainer/`` and ``dataloader/`` are written as usual. The directory layout above is
unchanged, and an empty filter (the default) saves and resumes the whole model exactly as before.

- The filter needs a DCP ``checkpoint.load_path`` (the frozen base) and is refused at construction otherwise,
  as it is for a checkpointer subclass that replaces ``save()`` or ``load()``. The first save refuses a filter
  that leaves out a trainable parameter, because that parameter could not be restored.
- ``checkpoint_complete.json`` additionally records ``model_save_key_filter``, ``base_checkpoint_path`` (the
  concrete base iteration directory this run started from) and, when the network carries LoRA adapters,
  ``lora_metadata`` (see ``extract_lora_metadata``), so a reader can tell what the checkpoint holds and which
  base it belongs to.
- Same-job resume first restores the frozen base from the recorded ``base_checkpoint_path`` the way the first
  start did (``keys_to_skip_loading``, ``load_ema_to_reg`` and ``dcp_load_dedup`` apply), then reads the
  filtered keys, optimizer, scheduler and trainer state from the job's own checkpoint. The recorded base is
  used as is, so a base job that keeps training and moves its ``latest_checkpoint.txt`` does not change what
  a restarted adapter job resumes on; a recorded base outside the configured ``load_path`` is refused.
- On same-job resume, a checkpoint and a config that disagree about the filter are refused even with
  ``strict_resume=False``: removing or changing the filter of a filtered checkpoint, or turning the filter on
  over a full checkpoint.
- A filtered checkpoint cannot be the warm-start source of a model: ``load_path`` (or a recorded base) whose
  completion marker records a filter is refused, also with ``strict_resume=False``, because the partial load
  would otherwise leave the base weights uninitialized without an error. Warm-start from the full base instead.
  A checkpoint whose marker has no filter record, but whose ``model/`` holds only keys the configured filter
  selects, resumes with a warning: its base is resolved from ``load_path`` again and is recorded by the next
  save.
- ``save_components()`` does not apply the filter; its callers build their own component state dicts.
- The first-save check covers trainable parameters only. Other state that training changes is saved only if
  the filter selects it and otherwise returns to the base value on resume: persistent buffers (for example
  the MoE router's ``expert_bias``, or ``router_bias`` with EMA input centering) and, with the EMA module on
  and ``load_ema_to_reg=False``, the ``net_ema.*`` copies of frozen weights, which the EMA update keeps moving
  towards ``net.*`` when the two copies differ in the base checkpoint.
"""

from __future__ import annotations

import dataclasses
import enum
import gc
import hashlib
import json
import multiprocessing
import os
import pickle
import pickletools
import queue
import re
import socket
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import timedelta
from multiprocessing import get_context
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional, Protocol, Tuple, Union, runtime_checkable

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch import nn
from torch.distributed._shard.sharded_tensor import ShardedTensor
from torch.distributed.checkpoint.default_planner import create_default_local_load_plan
from torch.distributed.checkpoint.filesystem import FileSystemWriter
from torch.distributed.checkpoint.metadata import (
    STATE_DICT_TYPE,
    BytesStorageMetadata,
    Metadata,
    StorageMeta,
    TensorStorageMetadata,
)
from torch.distributed.checkpoint.planner import LoadPlan
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
    set_model_state_dict,
)
from torch.distributed.checkpoint.stateful import Stateful
from torch.distributed.tensor import DTensor, Replicate
from torch.nn.modules.module import _IncompatibleKeys

from cosmos_framework.checkpoint.expert_layout import ExpertLayoutLoadPlanner
from cosmos_framework.checkpoint.safe_dcp import SafeLoadPlanner
from cosmos_framework.checkpoint.ssd_staging import (
    MappedSnapshot,
    SSDSnapshot,
    SSDStager,
    SSDStreamingWriter,
)
from cosmos_framework.checkpoint.storage.background_store import (
    build_background_store,
    reserve_background_store_socket,
)
from cosmos_framework.checkpoint.storage.filesystem import FileSystemReader
from cosmos_framework.checkpoint.storage.s3_filesystem import S3StorageReader, S3StorageWriter
from cosmos_framework.configs.core.flags import INTERNAL
from cosmos_framework.contracts.state import ModelStatePort
from cosmos_framework.model.mot.complementary_kv import (
    complementary_basis_for_target,
    delta_seed,
    like_target,
    pool_kv_heads,
    split_kv_delta_name,
)
from cosmos_framework.model.mot.kv_head_expansion import (
    GEN_KV_PROJECTION_SUFFIXES,
    find_gen_attention_head_dim,
    is_gen_kv_projection_key,
    repeat_kv_heads,
)
from cosmos_framework.parallelism import context as distributed
from cosmos_framework.runtime.device import get_rand_state_dict, set_rand_state_dict
from cosmos_framework.runtime.io import easy_io
from cosmos_framework.runtime.logging import log
from cosmos_framework.runtime.safe_unpickle import safe_loads


def restore_rand_state(state_dict: dict[str, torch.Tensor], checkpoint_path: str, rng_key: str) -> None:
    """Apply checkpointed RNG state, naming the checkpoint if its packed state is rejected."""
    try:
        set_rand_state_dict(state_dict)
    except (pickle.UnpicklingError, EOFError, TypeError, ValueError) as e:
        raise ValueError(f"Refusing to load checkpoint state '{rng_key}' from '{checkpoint_path}': {e}") from e


from cosmos_framework.runtime.profiling.timers import timer
from cosmos_framework.runtime.transforms.lora import extract_lora_metadata

if TYPE_CHECKING:
    from cosmos_framework.callbacks.base import CallBackGroup
    from cosmos_framework.configs.core.config import CheckpointConfig, JobConfig, ObjectStoreConfig


@dataclass(frozen=True, slots=True)
class CheckpointLoadSource:
    """Resolved checkpoint location and the object-store access needed to read it.

    Same-job resume uses the save object store (where this job writes checkpoints).
    Warm-start uses the load object store (where ``load_path`` lives). Bundling them
    avoids threading a boolean through every load helper.
    """

    path: str
    backend_key: str | None
    object_store: ObjectStoreConfig
    warm_start: bool

    @property
    def same_job_resume(self) -> bool:
        return not self.warm_start

    @property
    def uses_object_store(self) -> bool:
        """Whether this source should be read through its configured object store."""
        return self.backend_key is not None

    def __str__(self) -> str:
        kind = "warm-start" if self.warm_start else "same-job"
        if self.uses_object_store:
            return f"{self.path} ({kind}, bucket={self.object_store.bucket})"
        return f"{self.path} ({kind}, local)"


class AbstractCheckpointer(ABC):
    """The checkpointer class. Supports checkpoint saving/loading to both local disk or object store."""

    def __init__(
        self,
        config_checkpoint: CheckpointConfig,
        config_job: JobConfig,
        callbacks: Optional[CallBackGroup] = None,
    ):
        """Constructor of the checkpointer.

        Args:
            config_checkpoint (CheckpointConfig): The config object for the checkpointer.
        """
        self.config_checkpoint = config_checkpoint
        # Set the callback functions.
        self.callbacks = callbacks
        self.save_to_object_store = config_checkpoint.save_to_object_store.enabled
        self.load_from_object_store = config_checkpoint.load_from_object_store.enabled

        # Set checkpoint directories for local and object store paths
        self._local_dirname = os.path.join(config_job.path_local, "checkpoints")
        self._object_store_dirname = os.path.join(config_job.path, "checkpoints")

        self.strict_resume = config_checkpoint.strict_resume
        load_path = config_checkpoint.load_path or None
        if not INTERNAL:
            from cosmos_framework.checkpoint.loading import download_checkpoint_v2

            if load_path and not self.load_from_object_store:
                load_path = download_checkpoint_v2(load_path)
        self.load_path = load_path
        self.load_training_state = config_checkpoint.load_training_state
        self.only_load_scheduler_state = config_checkpoint.only_load_scheduler_state
        self.save_thread = None
        self.verbose = config_checkpoint.verbose
        self.keys_not_to_resume = config_checkpoint.keys_not_to_resume
        self.keys_to_skip_loading = getattr(config_checkpoint, "keys_to_skip_loading", [])
        self.broadcast_via_filesystem = config_checkpoint.broadcast_via_filesystem
        # Create the object store client interface.
        if config_checkpoint.load_from_object_store.enabled:
            self.load_s3_backend_key = "_ckpt_s3_loader"
            easy_io.set_s3_backend(
                key="_ckpt_s3_loader",
                backend_args={
                    "backend": "s3",
                    "path_mapping": {
                        "s3://ckpt/": f"s3://{config_checkpoint.load_from_object_store.bucket}/",
                    },
                    "s3_credential_path": config_checkpoint.load_from_object_store.credentials,
                },
            )
        else:
            self.load_s3_backend_key = None

        if config_checkpoint.save_to_object_store.enabled:
            self.save_s3_backend_key = "_ckpt_s3_saver"
            easy_io.set_s3_backend(
                key="_ckpt_s3_saver",
                backend_args={
                    "backend": "s3",
                    "path_mapping": {
                        "s3://ckpt/": f"s3://{config_checkpoint.save_to_object_store.bucket}/",
                    },
                    "s3_credential_path": config_checkpoint.save_to_object_store.credentials,
                },
            )
        else:
            self.save_s3_backend_key = None

    @abstractmethod
    def save(
        self,
        model: ModelStatePort,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        grad_scaler: torch.amp.GradScaler,
        iteration: int,
        epoch: int | None = None,
    ) -> None:
        pass

    @abstractmethod
    def load(
        self,
        model: ModelStatePort,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
        grad_scaler: Optional[torch.amp.GradScaler] = None,
    ) -> int:
        pass

    def poll_async_save(self) -> None:
        """Report an asynchronous save that has since finished, without blocking on one that has not.

        Called once per optimizer step by
        :class:`imaginaire.utils.callback.ConfirmAsyncCheckpoint`. Checkpointers that write in
        the background override this to dispatch ``on_save_checkpoint_success`` as soon as the
        write lands, instead of deferring it to the next save or to ``finalize()`` -- a job
        killed abnormally in between would otherwise never confirm a checkpoint that is
        already durable on disk. Synchronous checkpointers have nothing in flight, so the
        default does nothing.
        """

    @property
    def save_bucket(self):
        """Get the bucket name for saving checkpoints."""
        return self.config_checkpoint.save_to_object_store.bucket if self.save_to_object_store else None

    @property
    def load_bucket(self):
        """Get the bucket name for loading checkpoints."""
        return self.config_checkpoint.load_from_object_store.bucket if self.load_from_object_store else None

    @property
    def save_dirname(self):
        return (
            f"s3://{self.save_bucket}/{self._object_store_dirname}"
            if self.save_to_object_store
            else self._local_dirname
        )

    @property
    def load_dirname(self):
        return (
            f"s3://{self.load_bucket}/{self._object_store_dirname}"
            if self.load_from_object_store
            else self._local_dirname
        )

    def finalize(self) -> None:
        """Finalize the checkpointer."""
        if self.save_thread:
            self.save_thread.join()

    def _same_job_load_source(self, path: str) -> CheckpointLoadSource:
        """Build a load source for checkpoints written by this job (save object store)."""
        return CheckpointLoadSource(
            path=path,
            backend_key=self.save_s3_backend_key if self.save_to_object_store else None,
            object_store=self.config_checkpoint.save_to_object_store,
            warm_start=False,
        )

    def _warm_start_load_source(self, path: str) -> CheckpointLoadSource:
        """Build a load source for ``load_path`` warm-start (load object store)."""
        return CheckpointLoadSource(
            path=path,
            backend_key=self.load_s3_backend_key,
            object_store=self.config_checkpoint.load_from_object_store,
            warm_start=True,
        )

    def _filter_resume_keys(
        self,
        resume_keys: set[str],
        checkpoint_keys: list[str],
        source: CheckpointLoadSource | None,
    ) -> set[str]:
        """Filter checkpoint components excluded from warm-start loading."""
        keys_not_to_resume = set(self.keys_not_to_resume) if source is not None and source.warm_start else set()
        invalid_keys = keys_not_to_resume.difference(checkpoint_keys)
        if invalid_keys:
            raise ValueError(f"Invalid keys to resume: {sorted(invalid_keys)} not in {checkpoint_keys}")
        return resume_keys.difference(keys_not_to_resume)

    def _read_latest_checkpoint_file(self) -> str | None:
        """Get the file name of the latest saved checkpoint. If it doesn't exist, return None.

        Reads from ``save_dirname`` (where ``_write_latest_checkpoint_file`` writes), so
        same-job auto-resume works even when load and save buckets differ.

        Returns:
            checkpoint_file (str | None): file name of the latest saved checkpoint.
        """
        source = self._same_job_load_source(os.path.join(self.save_dirname, "latest_checkpoint.txt"))
        if easy_io.exists(source.path, backend_key=source.backend_key):
            return easy_io.load(source.path, backend_key=source.backend_key).strip()
        return None

    def has_resumable_checkpoint(self) -> bool:
        """True iff a ``latest_checkpoint.txt`` exists in the save directory."""
        return self._read_latest_checkpoint_file() is not None

    def latest_checkpoint_name(self) -> str | None:
        """The checkpoint directory name the pointer under ``save_dirname`` currently names, or ``None``.

        The public form of the pointer read for callbacks (retention protects the pointer's target).
        """
        latest = self._read_latest_checkpoint_file()
        return latest.strip() or None if latest else None

    #: The directory name (``iter_N`` or ``epoch_N``) of the last save this checkpointer confirmed, synchronous or
    #: through the background writer's receipt; callbacks archive or prune the directory that was actually written.
    last_saved_checkpoint_name: str | None = None
    _pending_checkpoint_name: str | None = None

    def _write_latest_checkpoint_file(self, checkpoint_file: str) -> None:
        """Track the file name of the latest saved checkpoint.

        Filesystem updates replace the pointer atomically after syncing its contents,
        so an interrupted write preserves the previous checkpoint name for recovery.

        Args:
            checkpoint_file (str): file name of the latest saved checkpoint.
        """
        content = f"{checkpoint_file}\n"
        checkpoint_path = os.path.join(self.save_dirname, "latest_checkpoint.txt")
        if not self.save_to_object_store:
            os.makedirs(self.save_dirname, exist_ok=True)
            # Keep the temporary file on the same filesystem so replacement is atomic.
            # A trainer killed before replacement leaves the previous pointer intact.
            temporary_path = f"{checkpoint_path}.{uuid.uuid4().hex}.tmp"
            try:
                with open(temporary_path, "x", encoding="utf-8") as stream:
                    stream.write(content)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary_path, checkpoint_path)
                # The replacement above is already atomic: readers see the old or new pointer.
                # Sync the parent directory to persist the rename across a machine crash;
                # opening and syncing this directory does not modify the pointer itself.
                directory_fd = os.open(self.save_dirname, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
            finally:
                if os.path.exists(temporary_path):
                    os.unlink(temporary_path)
            return
        easy_io.dump(
            content,
            checkpoint_path,
            backend_key=self.save_s3_backend_key,
        )

    def _check_checkpoint_exists(self, source: CheckpointLoadSource) -> None:
        """If the checkpoint at ``source.path`` does not exist, raise an error."""
        if not easy_io.exists(source.path, backend_key=source.backend_key):
            raise FileNotFoundError(f"File not found (object store): {source.path}")


class DummyCheckpointer(AbstractCheckpointer):
    """
    A dummy checkpointer that does not save or load anything. This is useful for debugging jobs or share workload with collobrators.
    """

    def save(
        self,
        model: ModelStatePort,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        grad_scaler: torch.amp.GradScaler,
        iteration: int,
        epoch: int | None = None,
    ) -> None:
        pass

    def load(
        self,
        model: ModelStatePort,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
        grad_scaler: Optional[torch.amp.GradScaler] = None,
    ) -> int:
        return 0


class ModelWrapper(Stateful):
    """
    Wrapper for model state dict handling. Strips away the _orig_mod. prefix
    among other things from the state dict keys.
    """

    def __init__(self, model: nn.Module) -> None:
        self.model = model

    def state_dict(self) -> dict[str, Any]:
        return get_model_state_dict(self.model)

    def load_state_dict(self, state_dict: dict[str, Any]) -> _IncompatibleKeys:
        return set_model_state_dict(
            self.model,
            model_state_dict=state_dict,
            options=StateDictOptions(strict=False),
        )


@runtime_checkable
class _DataloaderStateHandler(Protocol):
    """Structural contract for callbacks that participate in dataloader-state checkpointing."""

    checkpoint_component: str

    def has_checkpoint_state(self) -> bool: ...
    def state_dict(self) -> dict[Any, Any]: ...
    def load_state_dict(self, state_dict: dict[Any, Any]) -> None: ...


class _DataloaderWrapper:
    """Adapter that surfaces a dataloader-state callback's checkpoint API.

    Walks the registered callbacks at construction time and binds to the
    first callback that:

    1. Declares ``checkpoint_component == "dataloader"``, AND
    2. Returns ``True`` from ``has_checkpoint_state()``.

    The bound callback's ``state_dict`` / ``load_state_dict`` methods are
    re-exposed via :meth:`state_dict` / :meth:`load_state_dict`.  Callers
    must gate those on :meth:`has_state` — invoking them when nothing was
    bound raises :class:`RuntimeError`.

    Note: only the first callback tagged ``checkpoint_component=="dataloader"``
    is considered; if it does not currently want its state checkpointed,
    no further callbacks are searched.  In practice there is at most one
    such callback (see ``DataLoaderStateCallback``). Callbacks that also set
    ``checkpoint_state_optional = True`` (``LanceReplayResumeCallback``) are
    skipped while inert and bound instead when active.
    """

    def __init__(self, callbacks: CallBackGroup | None) -> None:
        self._callback: _DataloaderStateHandler | None = None
        if callbacks is None:
            return
        handlers = [
            current_callback
            for current_callback in callbacks._callbacks
            if getattr(current_callback, "checkpoint_component", None) == "dataloader"
        ]
        # Callbacks marked ``checkpoint_state_optional`` (LanceReplayResumeCallback) take part only while active, so an
        # inert one never hides the first callback below; when active it is bound, and two active ones are an error.
        optional = [handler for handler in handlers if getattr(handler, "checkpoint_state_optional", False)]
        required = [handler for handler in handlers if not getattr(handler, "checkpoint_state_optional", False)]
        active_optional = [handler for handler in optional if handler.has_checkpoint_state()]
        first_required = required[0] if required and required[0].has_checkpoint_state() else None
        if len(active_optional) > 1 or (active_optional and first_required is not None):
            names = [type(handler).__name__ for handler in [*active_optional, first_required] if handler is not None]
            raise RuntimeError(f"More than one callback wants to checkpoint the dataloader state: {names}")
        self._callback = active_optional[0] if active_optional else first_required

    def has_state(self) -> bool:
        return self._callback is not None

    def state_dict(self) -> dict[Any, Any]:
        if self._callback is None:
            raise RuntimeError("No dataloader state handler is registered, cannot save dataloader state.")
        return self._callback.state_dict()

    def load_state_dict(self, state_dict: dict[Any, Any]) -> None:
        if self._callback is None:
            raise RuntimeError("No dataloader state handler is registered, cannot load dataloader state.")
        self._callback.load_state_dict(state_dict)


def checkpoint_structure_mismatch(source: Any, companion: Any, *, path: str = "root") -> str | None:
    """Return the first container mismatch that prevents reusing a pinned staging buffer for ``source``, or ``None``.

    Dictionaries must have the same keys and sequences the same length, recursively; leaves are not compared (the
    copier handles tensor values). Shared by the async checkpointers so a changed state structure rebuilds the
    staging template instead of failing the save.
    """
    if isinstance(source, dict):
        if not isinstance(companion, dict):
            return f"{path}: expected dictionary companion, got {type(companion).__name__}"
        source_keys = set(source)
        companion_keys = set(companion)
        if source_keys != companion_keys:
            source_only = sorted((repr(key) for key in source_keys - companion_keys))[:5]
            companion_only = sorted((repr(key) for key in companion_keys - source_keys))[:5]
            return (
                f"{path}: dictionary keys differ; source-only sample={source_only}, "
                f"companion-only sample={companion_only}"
            )
        for key, value in source.items():
            mismatch = checkpoint_structure_mismatch(value, companion[key], path=f"{path}[{key!r}]")
            if mismatch is not None:
                return mismatch
        return None
    if isinstance(source, (list, tuple)):
        if not isinstance(companion, (list, tuple)):
            return f"{path}: expected sequence companion, got {type(companion).__name__}"
        if len(source) != len(companion):
            return f"{path}: sequence lengths differ; source={len(source)}, companion={len(companion)}"
        for index, value in enumerate(source):
            mismatch = checkpoint_structure_mismatch(value, companion[index], path=f"{path}[{index}]")
            if mismatch is not None:
                return mismatch
    return None


class AsyncMode(str, enum.Enum):
    DISABLED = "disabled"
    ASYNC_WITH_PINNED_MEM = "async_with_pinned_mem"
    ASYNC_WITH_SSD = "async_with_ssd"


def _check_staging_shared_memory(state_dict: dict[str, Any]) -> None:
    """Reject an async staging allocation that exceeds its shared-memory mount.

    All training ranks participate before allocating. Aggregate ranks sharing
    a host and mount, then raise on every rank if any mount is too small.
    """
    if dist.is_initialized():
        # Distillation releases its previous staging tree before each save.
        # Wait for every rank to release it before sampling shared free space;
        # otherwise an early rank can count a peer's old buffers as still live.
        dist.barrier()
    shm = os.statvfs("/dev/shm")
    required = _staging_shared_memory_bytes(state_dict, os.sysconf("SC_PAGE_SIZE"))
    local = (socket.gethostname(), os.stat("/dev/shm").st_dev, required, shm.f_bavail * shm.f_frsize)
    records: list[Any] = [local]
    if dist.is_initialized():
        records = [None] * dist.get_world_size()
        dist.all_gather_object(records, local)

    per_mount: dict[tuple[str, int], tuple[int, int]] = {}
    for hostname, device, needed, available in records:
        key = (hostname, device)
        total, free = per_mount.get(key, (0, available))
        per_mount[key] = (total + needed, min(free, available))
    for (hostname, _), (needed, available) in per_mount.items():
        if needed > available:
            raise RuntimeError(
                f"Insufficient /dev/shm for asynchronous checkpoint staging on {hostname}: "
                f"local training ranks need {needed / 1024**3:.2f} GiB, "
                f"but {available / 1024**3:.2f} GiB is available. "
                "Increase the container shared-memory allocation (--shm-size or --ipc=host), "
                "or use checkpoint.dcp_async_mode_enabled=false for synchronous saves."
            )


def _staging_shared_memory_bytes(value: Any, page_size: int) -> int:
    """Count local tensor allocations, rounded to shared-memory pages.

    CPU staging creates a separate contiguous tensor for every leaf, even when
    source leaves alias. Count local shards rather than a DTensor's global shape.
    Scalar tensors also enter shared memory when sent to the background writer.
    """
    if isinstance(value, DTensor):
        return _staging_shared_memory_bytes(value.to_local(), page_size)
    if isinstance(value, ShardedTensor):
        return sum(_staging_shared_memory_bytes(shard.tensor, page_size) for shard in value.local_shards())
    if isinstance(value, torch.Tensor):
        size = value.numel() * value.element_size()
        return ((size + page_size - 1) // page_size) * page_size
    if isinstance(value, dict):
        return sum(_staging_shared_memory_bytes(item, page_size) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_staging_shared_memory_bytes(item, page_size) for item in value)
    return 0


# Ceiling on a single async save, enforced by the background process group. This is a budget for the
# whole write phase rather than for any one rank: ranks that own no unique shard finish in ~1s and
# then block in DCP's post-write gather, so their timeout starts almost as soon as the write begins
# and expires while the ranks holding real shards are still uploading. On a 768-node 235B run a
# healthy save takes 2-3 minutes end to end, but object-store slowdowns have stretched the model
# shards alone past 40 minutes, so the ceiling is sized for a degraded store, not the expected case.
BACKGROUND_SAVE_TIMEOUT = timedelta(minutes=60)

# Ceiling on the main process waiting for a result from the background process. Must stay above
# BACKGROUND_SAVE_TIMEOUT so that a stuck save is reported by the background process (which knows
# why it failed) instead of surfacing here as an opaque queue timeout.
SAVE_RESULT_TIMEOUT = timedelta(minutes=70)


class Terminate:
    pass


# Checkpoint directory names written by DistributedCheckpointer.save().
_CHECKPOINT_DIR_RE = re.compile(r"^(?P<kind>iter|epoch)_(?P<number>\d+)$")
# Written by rank 0 into a checkpoint directory once every component of the save is in, before
# latest_checkpoint.txt moves to it. Lists the DCP components the save wrote.
COMPLETION_MARKER = "checkpoint_complete.json"
# Written by rank 0 before a save writes anything and removed after the completion marker: a directory that
# still has it holds a save that was killed part-way (possibly over an older checkpoint's files).
SAVING_MARKER = "checkpoint_saving.json"
# Concurrent shard size lookups when checking a checkpoint (object-store HEAD requests).
_SIZE_CHECK_WORKERS = 16
# Written by the wall-clock retention callback before it deletes a checkpoint
# (cosmos_framework/callbacks/wall_clock_checkpoint.py DELETING_MARKER; a test keeps the two equal).
DELETING_MARKER = "wall_clock_deleting.json"


class SaveDone:
    def __init__(self, iteration: int, elapsed_time: float, succeeded: bool):
        self.iteration = iteration
        self.elapsed_time = elapsed_time
        self.succeeded = succeeded

    def __str__(self):
        return f"SaveDone(iteration={self.iteration}, elapsed_time={self.elapsed_time}, succeeded={self.succeeded})"


@dataclass(frozen=True)
class ComponentSaveJob:
    """A background-writer job for :meth:`DistributedCheckpointer.save_components`.

    The trainer's own :meth:`DistributedCheckpointer.save` hands the writer a bare ``(state_dict, checkpoint_file)``
    tuple and lets it read the iteration out of the ``trainer`` component; a component-level caller has no such
    component, so its job names the iteration the completion receipt should carry and whether the writer may move
    ``latest_checkpoint.txt`` once the save is in. ``state_dict`` is the staged ``{name: (state, directory)}`` mapping
    (or the SSD snapshot of it).
    """

    state_dict: Any
    checkpoint_file: str
    iteration: int
    update_latest: bool
    pickled_keys: tuple[str, ...] = ()
    completion_metadata: dict[str, Any] | None = None


def _resolve_save_job(received: Any) -> tuple[Any, str, int, bool, tuple[str, ...]]:
    """``(state_dict, checkpoint_file, iteration, update_latest, pickled_keys)`` for either background-queue payload
    shape.

    The legacy tuple keeps its contract exactly: the iteration comes from the staged ``trainer`` component, the latest
    pointer moves and the ``dataloader`` component is pickled per rank. A :class:`ComponentSaveJob` carries all of it
    explicitly (its pickles were written before the hand-over, so it names none; a trainer save that became a job
    only to carry ``completion_metadata`` names ``dataloader``, as the legacy tuple implies).
    """
    if isinstance(received, ComponentSaveJob):
        return (
            received.state_dict,
            received.checkpoint_file,
            received.iteration,
            received.update_latest,
            tuple(received.pickled_keys),
        )
    assert isinstance(received, tuple), "Received data must be a tuple of (state_dict, checkpoint_path)"
    state_dict, checkpoint_file = received
    staged = state_dict.state if isinstance(state_dict, SSDSnapshot) else state_dict
    return state_dict, checkpoint_file, staged["trainer"][0]["iteration"], True, ("dataloader",)


def save_checkpoint_in_background(
    receiver_queue: multiprocessing.Queue,
    sender_queue: multiprocessing.Queue,
    config_checkpoint: CheckpointConfig,
    config_job: JobConfig,
    listen_socket: Optional[socket.socket],
    port: int,
) -> None:
    """
    Handles model checkpoint saving in a separate background process using PyTorch's distributed functionality.
    This function runs in a dedicated process to avoid blocking the main training loop.

    Args:
        receiver_queue: Queue to receive state dictionaries and commands from the main process
        sender_queue: Queue to send completion signals back to the main process
        config_checkpoint: Configuration settings for checkpoint saving behavior
        config_job: Configuration settings for the training job
        listen_socket: On rank 0, the socket reserved by the parent for this process group's
            TCPStore; ``None`` on every other rank
        port: Port ``listen_socket`` is bound to, broadcast to every rank by the parent

    Flow:
        1. Initializes distributed processing environment
        2. Continuously waits for state dictionaries to save
        3. Saves checkpoints asynchronously
        4. Signals completion back to main process
        5. Terminates when receiving a Terminate signal

    Raises:
        AssertionError: If received object is neither Terminate signal nor valid state dict tuple

    Note:
        - Serves its store on a port reserved by the parent, so it never competes for one
        - Automatically cleans up distributed process group on exit
    """
    # The writer receives staged CPU tensors and uses Gloo. Keep it off the training GPU.
    store = build_background_store(listen_socket, port)
    dist.init_process_group(
        backend="gloo",
        store=store,
        rank=int(os.environ["RANK"]),
        world_size=int(os.environ["WORLD_SIZE"]),
        timeout=BACKGROUND_SAVE_TIMEOUT,
    )

    # Initialize checkpointing mechanism
    checkpoint_handler = DistributedCheckpointer(
        config_checkpoint=config_checkpoint,
        config_job=config_job,
        callbacks=None,
        disable_async=True,
    )

    while True:
        log.info(f"Checkpoint background process is ready for next task, waiting for new state_dict")
        received_data = receiver_queue.get()
        log.info(f"Checkpoint background process received new state_dict")

        if isinstance(received_data, Terminate):
            log.info(f"Checkpoint background process received termination signal, closing sender queue")
            break

        state_dict, checkpoint_path, iteration, update_latest, pickled_keys = _resolve_save_job(received_data)
        completion_metadata = received_data.completion_metadata if isinstance(received_data, ComponentSaveJob) else None
        snapshot = state_dict if isinstance(state_dict, SSDSnapshot) else None

        # Save checkpoint and measure time taken.
        start_time = time.monotonic()
        succeeded = False

        try:
            if snapshot is not None:
                checkpoint_handler.mapped_snapshot = MappedSnapshot(snapshot)
                checkpoint_handler.ssd_snapshot = snapshot
                state_dict = checkpoint_handler.mapped_snapshot.state
            log.info(f"Saving checkpoint to {checkpoint_path}")
            worker_kwargs: dict[str, Any] = {
                "update_latest": update_latest,
                "pickled_keys": pickled_keys,
            }
            if completion_metadata is not None:
                worker_kwargs["completion_metadata"] = completion_metadata
            checkpoint_handler.save_state_dict_worker(state_dict, checkpoint_path, **worker_kwargs)
            succeeded = True
        except Exception as e:
            # Logged from every rank: the ranks that own no unique shard are usually the first to
            # hit the process group timeout, and rank 0 is typically still inside the collective
            # with nothing to report, so a rank0-only log loses the only record of why a save died.
            log.error(f"Error saving checkpoint to {checkpoint_path}: {e}", rank0_only=False)
            # continue because if the thread exits, the main thread keeps on adding to the queue
        finally:
            # torch.save's local pickler/closure cycles can retain shared storages in GC
            # generation 2 even after the tensors die. Drop both queue-payload references
            # and collect in this background process before allowing the next staging
            # allocation; automatic GC is driven by object count, not storage bytes.
            del state_dict, received_data
            if checkpoint_handler.mapped_snapshot is not None:
                try:
                    # close() clears mapped tensor references before its full GC.
                    # Do not scan the same heap once more while those tensors are live.
                    checkpoint_handler.mapped_snapshot.close()
                except Exception as error:
                    succeeded = False
                    log.error(f"Error closing SSD checkpoint snapshot: {error}", rank0_only=False)
                checkpoint_handler.mapped_snapshot = None
                checkpoint_handler.ssd_snapshot = None
            else:
                gc.collect(2)
            elapsed_time = time.monotonic() - start_time
            log.info(
                f"Checkpoint save completed in background process. "
                f"Time taken: {elapsed_time:.2f} seconds, iteration: {iteration}, "
                f"status: {'SUCCESS' if succeeded else 'FAILURE'}"
            )
            sender_queue.put(SaveDone(iteration, elapsed_time, succeeded))

    log.info("Cleaning up: destroying distributed process group")
    dist.destroy_process_group()


# State-dict namespaces of the network (``net.*``) and of its EMA copy (``net_ema.*``), as written by
# ``OmniMoTModel.state_dict`` and the checkpoints it produces.
_REG_PREFIX = "net."
_EMA_PREFIX = "net_ema."


def _to_ema_key(key: str) -> str:
    """``net.<name>`` -> ``net_ema.<name>``; other keys unchanged.

    The one ``net.`` -> ``net_ema.`` renamer used by every EMA path in this module (the trainer's
    EMA->reg copy and direct EMA read, the inference loader's planner and its EMA cache writer).
    Only the leading prefix is replaced, so a ``net.`` deeper in a name (``net.net.weight``, a child
    module called ``subnet``) is kept.
    """
    return _EMA_PREFIX + key.removeprefix(_REG_PREFIX) if key.startswith(_REG_PREFIX) else key


def _to_reg_key(key: str) -> str:
    """Inverse of :func:`_to_ema_key`: ``net_ema.<name>`` -> ``net.<name>``; other keys unchanged."""
    return _REG_PREFIX + key.removeprefix(_EMA_PREFIX) if key.startswith(_EMA_PREFIX) else key


def _replace_keys_with_ema_keys(state_dict: STATE_DICT_TYPE) -> STATE_DICT_TYPE:
    """
    Renames model parameters from "net." to "net_ema.".

    Used by the inference loader (:class:`CustomLoadPlanner` with ``load_ema_to_reg``) and its EMA cache
    writer (:class:`CustomSavePlanner` with ``save_reg_to_ema``), whose state dicts hold only ``net.*``.
    """
    if not all(k.startswith(_REG_PREFIX) for k in state_dict.keys()):
        raise ValueError("State dict must start with net. keys when load_ema_to_reg is True")
    return {_to_ema_key(k): v for k, v in state_dict.items()}


def _prepare_optimizer_state_dict_for_load(
    optimizer: Any,
    state_dict: dict[str, Any],
    checkpoint_keys: Collection[str],
) -> None:
    """Let inner optimizers remove load-template leaves absent from legacy checkpoints."""
    for inner_optimizer in getattr(optimizer, "optimizers", (optimizer,)):
        prepare = getattr(inner_optimizer, "prepare_state_dict_for_checkpoint_load", None)
        if callable(prepare):
            prepare(state_dict, checkpoint_keys)


_LEGACY_GEN_KV_DELTA_SUFFIXES: tuple[str, ...] = tuple(
    f"{suffix.removesuffix('.weight')}.delta_{kind}"
    for suffix in GEN_KV_PROJECTION_SUFFIXES
    if suffix.endswith(".weight")
    for kind in ("a", "b")
)


def _is_legacy_gen_kv_delta_key(key: str) -> bool:
    """Return True iff ``key`` is a legacy raw ``.delta_a`` / ``.delta_b`` parameter on a gen K/V projection."""
    return any(key == suffix or key.endswith("." + suffix) for suffix in _LEGACY_GEN_KV_DELTA_SUFFIXES)


def _validate_saved_kv_factor_targets(
    state_dict: STATE_DICT_TYPE, metadata: Metadata, keys_to_skip_loading: Collection[str] = ()
) -> None:
    """Reject legacy or discarded residuals only in the branches selected by the load target."""
    branches = {key.partition(".")[0] for key in state_dict}
    legacy_factors = sorted(
        key
        for key in metadata.state_dict_metadata
        if key.partition(".")[0] in branches and _is_legacy_gen_kv_delta_key(key)
    )
    if legacy_factors:
        raise ValueError(f"Legacy raw concatenated KV factors require checkpoint conversion: {legacy_factors}")
    saved_prefixes = sorted(
        {
            delta[0]
            for key in metadata.state_dict_metadata
            if key.partition(".")[0] in branches and (delta := split_kv_delta_name(key)) is not None
        }
    )
    partial_prefixes = [
        prefix
        for prefix in saved_prefixes
        if not (
            (prefix + "delta_a.weight") in metadata.state_dict_metadata
            and (prefix + "delta_b.weight") in metadata.state_dict_metadata
        )
    ]
    if partial_prefixes:
        raise ValueError(f"Partial checkpoint KV factors for {partial_prefixes}")
    missing_targets = sorted(
        key
        for key in metadata.state_dict_metadata
        if key.partition(".")[0] in branches
        and split_kv_delta_name(key) is not None
        and (key not in state_dict or any(pattern in key for pattern in keys_to_skip_loading))
    )
    if missing_targets:
        raise ValueError(
            f"Checkpoint KV factors have no matching target parameters: {missing_targets}; "
            "use a matching residual graph without factor skips or explicitly merge the residual before loading"
        )


TEXT_VALUE_SCALE_PREFIX = "text_value_scale_moe_gen."
_TEXT_SCALE_MODE = TEXT_VALUE_SCALE_PREFIX + "mode_"


def _text_scale_target_branches(targets: STATE_DICT_TYPE) -> set[str]:
    """Top-level model branches (``net`` / ``net_ema``) selected for text-scale checks."""
    return {name.partition(".")[0] for name in targets if name.startswith(("net.", "net_ema."))}


def _legacy_text_scale_mode_keys(saved_keys: Iterable[str], expected_keys: Iterable[str]) -> set[str]:
    """Return mode-marker keys in ``expected_keys`` omitted by legacy learned-scale checkpoints."""
    saved = {key for key in saved_keys if TEXT_VALUE_SCALE_PREFIX in key}
    if any(_TEXT_SCALE_MODE in key for key in saved):
        return set()
    return {key for key in expected_keys if _TEXT_SCALE_MODE in key and key.rpartition(".")[0] + ".delta" in saved}


def validate_text_value_scale_keys(
    saved_keys: Iterable[str],
    expected_keys: Iterable[str],
    skipped_keys: Collection[str] = (),
) -> set[str]:
    """Validate text value scale checkpoint compatibility and return legacy mode keys to omit from reads."""
    # Earlier ablations used a separate generator text norm. A partial load
    # must not silently drop those weights and run a different model.
    saved: set[str] = set()
    for key in saved_keys:
        if key == "generator_text_rmsnorm_initial" or key.endswith(
            (".text_input_layernorm_moe_gen.weight", ".generator_text_rmsnorm_initial")
        ):
            raise ValueError("Generator text RMSNorm checkpoint requires its original experiment and model code.")
        if TEXT_VALUE_SCALE_PREFIX in key:
            saved.add(key)
    expected = {key for key in expected_keys if TEXT_VALUE_SCALE_PREFIX in key}
    skipped = set(skipped_keys) & expected
    if not saved and expected == skipped:
        return set()  # Plain graph, or the first warm start from a donor without this intervention.
    # Older learned scales saved only s0 and delta. Omit just the new mode key
    # from the read plan, retaining the configured marker for the next save.
    legacy = _legacy_text_scale_mode_keys(saved, expected)
    if skipped or saved != expected - legacy:
        raise ValueError(
            "Text value scaling checkpoint mismatch. "
            f"Unmatched or skipped weights (first 3): {sorted((saved - expected) | skipped)[:3]}. "
            f"Missing weights (first 3): {sorted(expected - legacy - saved)[:3]}. Use the matching experiment."
        )
    if legacy:
        log.warning(
            f"Legacy text scaling checkpoint has no parameterization tag. Using configured {sorted(legacy)}.",
            rank0_only=True,
        )
    return legacy


def _text_scale_load_state(targets: STATE_DICT_TYPE, metadata: Metadata, skip_keys: Collection[str]) -> STATE_DICT_TYPE:
    """Require matching text value scales on the selected model branches, including EMA remaps."""
    branches = _text_scale_target_branches(targets)
    if not branches:
        return targets  # Optimizer state has its own keys and skip rules.

    saved_keys = (key for key in metadata.state_dict_metadata if key.partition(".")[0] in branches)
    expected_keys = [key for key in targets if key.partition(".")[0] in branches]
    skipped_keys = {key for key in expected_keys if any(skip in key for skip in skip_keys)}
    legacy = validate_text_value_scale_keys(saved_keys, expected_keys, skipped_keys)
    if legacy:
        return {key: value for key, value in targets.items() if key not in legacy}
    return targets


class CustomLoadPlanner(ExpertLayoutLoadPlanner, SafeLoadPlanner):
    """
    CustomLoadPlanner that supports ignoring keys during checkpoint load.
    It also loads legacy-layout MoE expert weights (see :class:`ExpertLayoutLoadPlanner`).
    This is useful when the checkpoint is saved with a different component
    architecture, e.g. different RoPE embeddings than the current model.

    Setting ``keys_to_skip_loading``: do not construct this planner directly. Set the experiment's
    checkpoint config field ``checkpoint.keys_to_skip_loading`` (a ``list[str]``; see
    :class:`cosmos_framework.configs.core.config.CheckpointConfig`) and the checkpointer forwards it here. Each entry is
    matched as a *substring* against every flattened fully-qualified name in the model/optimizer state
    dict, and any leaf whose fqn contains one of the entries is skipped. The list is only honored on a
    warm start (loading from a *different* run via ``checkpoint.load_path``); when resuming the latest
    checkpoint of the same run it is forced to ``[]``, since there is nothing to skip. Examples:

    1. Skip a reshaped positional embedding (different sequence length) for reg + EMA copies.
       checkpoint.keys_to_skip_loading=["net.latent_pos_embed.seq", "net_ema.latent_pos_embed.seq"]
    2. Skip action-head layers when warm-starting an action model from a non-action checkpoint.
       checkpoint.keys_to_skip_loading=["action2llm", "llm2action", "action_modality_embed", "action_pos_embed"]

    When ``dedup=True`` it additionally elects a single reader per replicated leaf to kill
    redundant storage reads. Two replication patterns waste reads at large world sizes:

    1. Fully-replicated leaves (e.g. optimizer scalar ``step`` tensors, replicated buffers) are
       saved on global rank 0 but appear in *every* rank's state dict, so all ``world_size`` ranks
       read the same object — a single-object hotspot.
    2. HSDP shards are identical across the ``dp_replicate`` dim, so each shard file is read by
       ``dp_replicate`` ranks.

    With ``dedup=True``, ``create_local_plan`` drops, from the read plan it builds, the items this
    rank is *not* the designated reader for, so each leaf is fetched from storage exactly once.

    ``create_local_plan`` always builds the read plan by calling ``create_default_local_load_plan``
    directly on ``self._skip_keys_if_found(self.state_dict)`` rather than delegating to
    ``super().create_local_plan()``. This serves two ends:

    1. It drops ``keys_to_skip_loading`` *before* plan construction, so skipped keys never reach the
       base helper's strict missing-key validation or its *unconditional* size-mismatch check.
       Skipping therefore works with ``strict_resume=True``, with a skipped key absent from the
       checkpoint, and with a skipped key present-but-reshaped (e.g. different RoPE embeddings).
    2. It avoids the base ``create_local_plan``'s pre-2.4 "missing keys" fallback, which would
       re-derive ``self.state_dict`` from the full ``original_state_dict`` and reinstate any skipped
       key still present in the checkpoint. Dropping that fallback is acceptable -- this repo does
       not load pre-2.4 checkpoints.

    ``self.state_dict`` is never mutated (``_skip_keys_if_found`` returns a pruned *copy*, or the dict
    unchanged when nothing matches), so the loader still writes non-tensor leaves back into the caller's
    state dict in place.

    Dedup removes reads at a different point: ``create_local_plan`` filters the already-built plan's
    read items via ``_drop_non_reader_items``, looking each leaf up in the full ``self.state_dict``.

    - ``DTensor`` leaf -> reader is local rank 0 along the tensor's replicate mesh dim (one reader
      per replicate group; a fully-sharded tensor has none, so every rank reads its own shard);
    - non-``DTensor`` leaf (plain tensor / python scalar) -> fully replicated across the world, so
      the reader is global rank 0.

    Reading the replicate dim from each tensor's *own* mesh (rather than one global ``dp_replicate``
    group) generalizes to tensors on different meshes, e.g. MoE expert weights under expert
    parallelism. The dropped data is filled in afterwards by :func:`_broadcast_state_dict`.
    Because each rank then reads a disjoint subset, dedup requires ``no_dist=True`` (there is no
    global plan to coordinate).
    """

    def __init__(
        self,
        flatten_state_dict: bool = True,
        flatten_sharded_tensors: bool = True,
        allow_partial_load: bool = False,
        keys_to_skip_loading: list[str] | None = None,
        load_ema_to_reg: bool = False,
        dedup: bool = False,
        global_rank: int = 0,
        require_kv_deltas: bool = False,
    ) -> None:
        super().__init__(
            flatten_state_dict=flatten_state_dict,
            flatten_sharded_tensors=flatten_sharded_tensors,
            allow_partial_load=allow_partial_load,
        )

        # Default to [] without a mutable default argument (which would be shared across instances).
        # Keep even an empty list shared with the caller. Warm-start metadata can add a
        # text scale exclusion after planner construction, before the model and optimizer reads.
        self.keys_to_skip_loading = keys_to_skip_loading if keys_to_skip_loading is not None else []
        self.load_ema_to_reg = load_ema_to_reg
        # When set, prune non-reader leaves so each replicated leaf is read by exactly one rank.
        self.dedup = dedup
        self._global_rank = global_rank
        # On same-job model resumes (warm_start=False), every KV delta factor in the target state
        # dict must come from the checkpoint even when allow_partial_load=True (strict_resume=False).
        self.require_kv_deltas = require_kv_deltas

        if self.keys_to_skip_loading:
            log.warning(
                f"keys_to_skip_loading={self.keys_to_skip_loading}; checkpoint parameters matching these patterns "
                "will not be loaded. Set keys_to_skip_loading=[] to load all matching modules."
            )

    def set_up_planner(
        self,
        state_dict: STATE_DICT_TYPE,
        metadata: Metadata | None = None,
        is_coordinator: bool = False,
    ) -> None:
        if self.load_ema_to_reg:
            state_dict = _replace_keys_with_ema_keys(state_dict)
            if metadata is not None:
                # Inference EMA read (loading._load_model): refuse a checkpoint without EMA or a skip list that
                # drops every net_ema.* entry, either of which would leave every weight at its initial value.
                # A missing source for a single weight is left to the planner's strict missing-key check.
                checkpoint_id = getattr(metadata.storage_meta, "checkpoint_id", None)
                _check_ema_read_sources(
                    state_dict,
                    metadata,
                    self.keys_to_skip_loading,
                    str(checkpoint_id) if checkpoint_id is not None else "",
                    require_every_source=False,
                )

        super().set_up_planner(
            state_dict=state_dict,
            metadata=metadata,
            is_coordinator=is_coordinator,
        )

    def create_local_plan(self) -> LoadPlan:
        # Build the read plan from a pruned *copy* of self.state_dict so skipped keys never
        # reach create_default_local_load_plan, which would otherwise (a) raise a missing-key
        # error for a skipped key absent from the checkpoint under strict load
        # (allow_partial_load=False), and (b) raise an *unconditional* size-mismatch ValueError
        # for a skipped key that is present in the checkpoint but reshaped.
        if self.metadata is None:
            raise AssertionError("metadata must be set (via set_up_planner) before create_local_plan")

        # EMA remapping and flattening have already selected the source branch.
        _validate_saved_kv_factor_targets(self.state_dict, self.metadata, self.keys_to_skip_loading)
        targets = _text_scale_load_state(self.state_dict, self.metadata, self.keys_to_skip_loading)
        if self.require_kv_deltas:
            missing_factors = sorted(
                key
                for key in self.state_dict
                if split_kv_delta_name(key) is not None and key not in self.metadata.state_dict_metadata
            )
            if missing_factors:
                raise ValueError(
                    f"Same-job resume requires saved KV factors in checkpoint: {missing_factors}; "
                    "use a warm start with kv_init to initialize new factors from a factor-free checkpoint"
                )
        plan = create_default_local_load_plan(
            state_dict=self._skip_keys_if_found(targets),
            metadata=self.metadata,
            strict=not self.allow_partial_load,
        )

        return self._drop_non_reader_items(plan)

    def _drop_non_reader_items(self, plan: LoadPlan) -> LoadPlan:
        """Under dedup load, drop the read items this rank is not the elected reader for.

        ``self.state_dict`` is the full flattened fqn -> leaf mapping at this point, so we look
        each item's leaf up by fqn to decide readership. The dropped reads are filled afterward by
        :func:`_broadcast_state_dict`. No-op unless ``self.dedup`` is set.
        """
        if not self.dedup:
            return plan

        kept_items = [
            item
            for item in plan.items
            if _is_assigned_reader(self.state_dict.get(item.dest_index.fqn), self._global_rank)
        ]
        dropped = len(plan.items) - len(kept_items)
        log.info(
            f"[DCP-LOAD-DEDUP] kept_read_items={len(kept_items)} dropped_read_items={dropped}",
            rank0_only=False,
        )
        return dataclasses.replace(plan, items=kept_items)

    def _skip_keys_if_found(self, state_dict: STATE_DICT_TYPE) -> STATE_DICT_TYPE:
        """Return a *copy* of ``state_dict`` without keys whose fqn contains any ``keys_to_skip_loading`` substring.

        ``create_local_plan`` feeds this pruned copy to ``create_default_local_load_plan`` so skipped
        keys are kept out of the read plan, the base planner's strict missing-key validation, and its
        unconditional size-mismatch check (skipping therefore works with ``strict_resume=True``, with a
        skipped key absent from the checkpoint, and with a skipped key present-but-reshaped). The caller
        never mutates ``self.state_dict`` with this result, so the loader still writes non-tensor leaves
        back into the caller's state dict in place. No-op when no skip patterns are configured.
        """
        if len(self.keys_to_skip_loading) == 0:
            return state_dict

        kept = {}
        for fqn, obj in state_dict.items():
            if any(skip_key in fqn for skip_key in self.keys_to_skip_loading):
                log.warning(f"Skipping loading of key: {fqn}")
                continue
            kept[fqn] = obj
        log.info(
            f"[DCP-LOAD-SKIP-KEYS] kept_keys={len(kept)} dropped_keys={len(state_dict) - len(kept)}",
            rank0_only=False,
        )
        return kept


def _is_assigned_reader(value: Any, global_rank: int) -> bool:
    """Whether this rank is the single elected reader for ``value`` under dedup load.

    Used by :meth:`CustomLoadPlanner.create_local_plan` to drop the read items a rank is not
    responsible for, and mirrored by :func:`_broadcast_state_dict` to fill those dropped leaves back
    in. The election rule depends on how the leaf is replicated:

    - ``DTensor`` -> reader iff this rank sits at local rank 0 along EVERY (size>1) replicate mesh
      dim (see :func:`_replicate_mesh_dims`). A fully-sharded tensor has no replicate dims, so the
      ``all(...)`` over an empty list is ``True`` and every rank reads its own (unique) shard. A
      fully-replicated leaf (e.g. an optimizer ``step`` with ``[Replicate(), Replicate()]``) elects
      exactly one reader instead of a whole ``dp_shard`` line.
    - any other leaf (plain replicated tensor or python scalar) -> fully replicated across the world,
      so global rank 0 is the sole reader.
    """
    if isinstance(value, DTensor):
        dims = _replicate_mesh_dims(value)
        return all(value.device_mesh.get_local_rank(dim) == 0 for dim in dims)
    return global_rank == 0


def _replicate_mesh_dims(value: DTensor) -> list[int]:
    """Mesh-dim indices (ascending) along which a ``DTensor``'s local shard is replicated.

    A ``DTensor``'s local shard is byte-identical across every mesh dim whose placement is
    ``Replicate()``; it differs along ``Shard``/``Partial`` dims. Reading those dims' data once and
    broadcasting along them is therefore lossless. Deriving this from the tensor's *own* mesh (not a
    single global ``dp_replicate`` group) is what lets the dedup generalize to tensors on other
    meshes — e.g. MoE expert weights on a future expert-parallel mesh whose replicate dim differs.

    Mesh dims of **size 1** are excluded: they carry no replication, and — critically — every rank
    is local rank 0 along a size-1 dim, so treating one as a replicate dim would make the
    single-reader election (see :func:`_is_assigned_reader`) pass on *every* rank
    and silently disable dedup along the real replicate dim. This is exactly the failure for a
    fully-replicated leaf (e.g. an optimizer ``step`` with ``[Replicate(), Replicate()]``) on the
    2-D ``(dp_replicate=1, dp_shard=N)`` FSDP mesh: without this filter the size-1 ``dp_replicate``
    dim is picked, so all ``N`` ranks read the single object in ``__0_0.distcp`` instead of just
    global rank 0.

    Returns multiple dims for a leaf replicated across several mesh dims (e.g. a fully-replicated
    tensor on an HSDP ``(dp_replicate>1, dp_shard)`` mesh); empty when the tensor is fully sharded
    (no replication, so every rank legitimately reads its own shard).
    """
    mesh = value.device_mesh
    return [i for i, placement in enumerate(value.placements) if isinstance(placement, Replicate) and mesh.size(i) > 1]


def _broadcast_tensor_leaf(value: torch.Tensor) -> None:
    """Broadcast a tensor leaf from its single reader to the ranks that share it.

    Handles the two tensor leaf kinds the dedup planner drops (see
    :func:`_is_assigned_reader`):

    - ``DTensor`` -> broadcast the local shard across the tensor's replicate mesh dims. The reader
      is the rank at local rank 0 along every (size>1) replicate dim; the local shard is
      byte-identical across those dims, so broadcasting from that rank is lossless. Groups are taken
      from the tensor's *own* mesh so this works regardless of which mesh the tensor lives on (e.g. a
      future expert-parallel mesh). Dims are broadcast in ascending order so each step's source
      already holds valid data: after broadcasting along dim ``d``, every rank that is local rank 0
      along the remaining (higher) replicate dims is populated, which is exactly the source set the
      next broadcast needs. A fully-sharded ``DTensor`` (no replicate dims) needs no broadcast — every
      rank already read its own shard.
    - plain (non-``DTensor``) tensor -> fully replicated across the world and read by global rank 0
      only, so broadcast it over the default (world) group with ``src=0``. This covers replicated
      ``param_groups`` tensors such as a capturable optimizer ``step``.
    """
    if not torch.is_tensor(value):
        raise ValueError(f"Unsupported type: {type(value)}")
    if isinstance(value, DTensor):
        dims = _replicate_mesh_dims(value)
        if not dims:
            # Fully sharded across its mesh: every rank already read its own shard.
            return
        local = value.to_local()
        for dim in dims:
            group = value.device_mesh.get_group(dim)
            _broadcast_local_tensor(local, group=group)
    else:
        _broadcast_local_tensor(value)


@torch.no_grad()
def _broadcast_local_tensor(value: torch.Tensor, *, group: Any = None) -> None:
    """Stage one leaf on CUDA or into a contiguous buffer when NCCL/broadcast requires it.

    CPU-streamed optimizer moments stay on the host; NCCL cannot broadcast them directly, so
    only this leaf's transport buffer lives on the current CUDA device.
    """
    needs_cuda = value.device.type == "cpu" and dist.get_backend(group) == "nccl"
    if needs_cuda or not value.is_contiguous():
        target = torch.device("cuda", torch.cuda.current_device()) if needs_cuda else value.device
        staging = value.to(device=target).contiguous()
        dist.broadcast(staging, group=group, group_src=0)
        value.copy_(staging)
    else:
        dist.broadcast(value, group=group, group_src=0)


def _broadcast_state_dict(
    state_dict: STATE_DICT_TYPE,
    global_rank: int,
) -> None:
    """Broadcast every leaf from its single reader (see :class:`CustomLoadPlanner` dedup mode) to
    the ranks that share it, filling in the reads that the planner dropped.

    Must be called by ALL ranks in lockstep, *after* a dedup ``dcp.load`` and *before* the
    ``load_state_dict`` that consumes ``state_dict``. Each leaf's replication is a
    structural property (identical on every rank), so all ranks walk the (identically ordered) tree
    and issue the same sequence of collectives:

    - ``DTensor`` leaf -> broadcast along its mesh's replicate dims (src = local rank 0 there); a
      fully-sharded tensor needs no broadcast;
    - non-``DTensor`` tensor leaf (e.g. a replicated ``param_groups`` ``step`` tensor) -> replicated
      across the world, broadcast (src = global rank 0);
    - non-tensor leaf (python scalars, e.g. optimizer ``param_groups`` ``lr``/``betas``/``eps``/
      ``step``) -> a single world ``broadcast_object_list`` of the tensor-stripped skeleton, merged
      back in.

    Reader election here mirrors :func:`_is_assigned_reader` exactly so that the
    set of leaves broadcast is precisely the set the planner dropped: DTensors elect a per-mesh
    reader; every other leaf (plain tensor or scalar) is read by global rank 0 only.
    """

    # 1) Broadcast tensor leaves in place. Keys are sorted by repr() so the traversal order is
    #    identical across ranks regardless of key type (int param ids vs str fqns). DTensors go over
    #    their own mesh's replicate dims; plain (non-DTensor) tensors are world-replicated and read by
    #    global rank 0 only, so they broadcast from global src 0. Non-tensor leaves are skipped here
    #    and handled by the object broadcast in step 2.
    def _walk_tensors(obj: Any) -> None:
        if torch.is_tensor(obj):
            _broadcast_tensor_leaf(obj)
        elif isinstance(obj, dict):
            for k in sorted(obj.keys(), key=repr):
                _walk_tensors(obj[k])
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                _walk_tensors(v)
        # else: non-tensor scalar leaf -> handled in step 2.

    start_time_tensor_broadcast = time.monotonic()
    _walk_tensors(state_dict)
    end_time_tensor_broadcast = time.monotonic()

    # 2) Broadcast all non-tensor leaves as one tensor-stripped skeleton (world, src = rank 0).
    #    Tensors (already broadcast in step 1) are stripped to None so they are not pickled; every
    #    other value (python scalars, lists, None, ...) rides along in the object broadcast.
    def _strip(obj: Any) -> Any:
        if torch.is_tensor(obj):
            return None
        if isinstance(obj, dict):
            return {k: _strip(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return type(obj)(_strip(v) for v in obj)
        return obj

    start_time_object_broadcast = time.monotonic()
    box = [_strip(state_dict) if global_rank == 0 else None]
    dist.broadcast_object_list(box, src=0)
    skeleton = box[0]
    end_time_object_broadcast = time.monotonic()

    # 3) Rebuild: keep the (already-broadcast) tensors in place, take non-tensors from rank 0.
    def _rebuild(local_obj: Any, skeleton_obj: Any) -> Any:
        if torch.is_tensor(local_obj):
            return local_obj
        if isinstance(local_obj, dict):
            return {k: _rebuild(local_obj[k], skeleton_obj[k]) for k in local_obj}
        if isinstance(local_obj, list):
            return [_rebuild(lv, sv) for lv, sv in zip(local_obj, skeleton_obj)]
        if isinstance(local_obj, tuple):
            return tuple(_rebuild(lv, sv) for lv, sv in zip(local_obj, skeleton_obj))
        return skeleton_obj

    start_time_rebuild = time.monotonic()
    rebuilt = _rebuild(state_dict, skeleton)
    state_dict.clear()
    state_dict.update(rebuilt)
    end_time_rebuild = time.monotonic()

    log.info(
        "[DCP-LOAD-TIMING] broadcast: "
        f"tensors={end_time_tensor_broadcast - start_time_tensor_broadcast:.1f}s, "
        f"objects={end_time_object_broadcast - start_time_object_broadcast:.1f}s, "
        f"rebuild={end_time_rebuild - start_time_rebuild:.1f}s",
        rank0_only=False,
    )


def save_dcp_state_dict(
    state_dict: STATE_DICT_TYPE,
    *,
    storage_writer: Any,
    planner: CustomSavePlanner | None = None,
    dedup_save_to_lowest_rank: bool = True,
    enable_plan_caching: bool = False,
    cache_plans_key: str | None = None,
    no_dist: bool = False,
) -> Any:
    """Save a component using the framework's deduplicated DCP save planner.

    Defaults to ``dedup_save_to_lowest_rank=True`` so replicated leaves (HSDP
    replicas and world-replicated optimizer scalars) are written once by their
    lowest-rank owner, matching :class:`CustomLoadPlanner` reader election.
    Plan caching is opt-in and must be scoped with a distinct ``cache_plans_key``
    because PyTorch caches plans in a process-wide class dict.
    """
    if planner is None:
        if enable_plan_caching and not cache_plans_key:
            raise ValueError("cache_plans_key must be non-empty when enable_plan_caching=True")
        planner = CustomSavePlanner(
            dedup_save_to_lowest_rank=dedup_save_to_lowest_rank,
            enable_plan_caching=enable_plan_caching,
            cache_plans_key=cache_plans_key,
        )
    return dcp.save(
        state_dict,
        storage_writer=storage_writer,
        planner=planner,
        no_dist=no_dist,
    )


def load_dcp_state_dict(
    state_dict: STATE_DICT_TYPE,
    *,
    storage_reader: Any,
    planner: CustomLoadPlanner | None = None,
    allow_partial_load: bool = False,
    dedup: bool = False,
    no_dist: bool = False,
) -> None:
    """Load a component using the framework's reader election and replica broadcast.

    The caller owns checkpoint transactions and control state. Deduplication is
    valid for world-replicated plain leaves and DTensor-defined replica groups;
    rank-unique RNG/data state must use the ordinary path. All readers finish
    (or converge their failures) before any replica broadcast.
    """
    rank = dist.get_rank() if dist.is_initialized() else 0
    if planner is None:
        planner = CustomLoadPlanner(allow_partial_load=allow_partial_load, dedup=dedup, global_rank=rank)
    elif planner.dedup != dedup:
        raise ValueError("DCP planner and load dedup settings must agree")
    if not dedup:
        dcp.load(state_dict, storage_reader=storage_reader, planner=planner, no_dist=no_dist)
        return

    # Independent read plans intentionally omit non-reader leaves. PyTorch's
    # global plan coordination must therefore remain disabled for these reads.
    failure: BaseException | None = None
    try:
        dcp.load(state_dict, storage_reader=storage_reader, planner=planner, no_dist=True)
    except (Exception, dcp.CheckpointException) as error:
        failure = error
    summary = f"{type(failure).__name__}: {failure}"[:512] if failure is not None else None
    if dist.is_initialized():
        failures: list[str | None] = [None] * dist.get_world_size()
        dist.all_gather_object(failures, summary)
    else:
        failures = [summary]
    failed = [(r, msg) for r, msg in enumerate(failures) if msg is not None]
    if failed:
        details = "; ".join(f"rank {r}: {msg}" for r, msg in failed)
        raise RuntimeError(f"DCP deduplicated read failed before replica broadcast: {details}") from failure
    if dist.is_initialized():
        _broadcast_state_dict(state_dict, rank)


def _validate_kv_init(
    state_dict: STATE_DICT_TYPE,
    metadata: Metadata,
    options: Mapping[str, Any] | None,
    model: nn.Module,
    keys_to_skip_loading: list[str],
) -> None:
    """Validate the explicit warm-start contract against source and target, before loading.

    Existing complete delta checkpoints restore their learned factors and base verbatim;
    their original conversion policy is not reapplied. Same-job resume bypasses this helper.
    """
    if options is None:
        return
    unknown = options.keys() - {"source_attention", "base_init", "delta_init", "pooled_num_kv_heads"}
    if unknown:
        raise ValueError(f"Unknown kv_init options: {sorted(unknown)}")
    expected = options.get("source_attention", "auto")
    base = options.get("base_init")
    delta = options.get("delta_init")
    pooled = options.get("pooled_num_kv_heads")
    if expected not in ("auto", "gqa", "mha"):
        raise ValueError("source_attention must be auto, gqa or mha")
    if base not in ("preserve", "replicate", "pool_replicate"):
        raise ValueError("base_init must be preserve, replicate or pool_replicate")
    if delta not in (None, "orthogonal_residual"):
        raise ValueError("delta_init must be None or orthogonal_residual")
    head_dim = find_gen_attention_head_dim(model)
    query_heads = {
        head_count
        for module in model.modules()
        if hasattr(module, "k_proj_moe_gen")
        and isinstance(head_count := getattr(module, "num_attention_heads", None), int)
    }
    if len(query_heads) != 1:
        raise ValueError("Expected one generation attention query-head count")
    num_query_heads = query_heads.pop()
    layouts: set[tuple[int, int, bool]] = set()
    source_factor_presence: set[bool] = set()
    for key, target in state_dict.items():
        if not is_gen_kv_projection_key(key, weight_only=True):
            continue
        if any(pattern in key for pattern in keys_to_skip_loading):
            raise ValueError(f"Cannot apply kv_init to a skipped K/V weight: {key}")
        stored = metadata.state_dict_metadata.get(key)
        if not isinstance(stored, TensorStorageMetadata) or len(stored.size) != 2:
            raise ValueError(f"Missing or invalid source K/V weight: {key}")
        if stored.size[1] != target.shape[1] or stored.size[0] % head_dim or target.shape[0] % head_dim:
            raise ValueError(f"Incompatible K/V dimensions: {key}")
        source_heads, target_heads = stored.size[0] // head_dim, target.shape[0] // head_dim
        if not 0 < source_heads <= num_query_heads or num_query_heads % source_heads:
            raise ValueError(f"Invalid source K/V head count: {source_heads}")
        prefix = key.removesuffix("weight")
        factors = [prefix + "delta_a.weight", prefix + "delta_b.weight"]
        target_presence = [name in state_dict for name in factors]
        source_presence = [name in metadata.state_dict_metadata for name in factors]
        if any(target_presence) != all(target_presence) or any(source_presence) != all(source_presence):
            raise ValueError(f"Partial K/V factors: {prefix}")
        has_factors = all(target_presence)
        if has_factors != (delta == "orthogonal_residual"):
            raise ValueError("delta_init must agree with the target model's gen_kv_delta_rank")
        layouts.add((source_heads, target_heads, has_factors))
        source_factor_presence.add(all(source_presence))
        if all(source_presence):
            if not has_factors or source_heads != target_heads:
                raise ValueError("Existing delta checkpoint requires a matching target model")
            continue
        source_type = "mha" if source_heads == num_query_heads else "gqa"
        if expected != "auto" and expected != source_type:
            raise ValueError(f"source_attention={expected} disagrees with {source_type} checkpoint: {key}")
        if base == "preserve" and source_heads != target_heads:
            raise ValueError("base_init=preserve requires unchanged K/V head count")
        if base == "replicate" and not (source_type == "gqa" and target_heads == num_query_heads):
            raise ValueError("base_init=replicate requires GQA to MHA")
        if has_factors and target_heads != num_query_heads:
            raise ValueError("Orthogonal residuals require an MHA target")
        needs_pool = source_type == "mha" and has_factors
        if needs_pool:
            if base not in ("preserve", "pool_replicate"):
                raise ValueError("MHA residual initialization requires preserve or pool_replicate")
            if (
                isinstance(pooled, bool)
                or not isinstance(pooled, int)
                or not 0 < pooled < source_heads
                or source_heads % pooled
            ):
                raise ValueError("pooled_num_kv_heads must be a proper divisor of the MHA head count")
        elif pooled is not None or base == "pool_replicate":
            raise ValueError("Pooling is only supported for MHA orthogonal residual initialization")
    if not layouts or len(layouts) != 1 or len(source_factor_presence) != 1:
        raise ValueError("Inconsistent or missing generator K/V layouts across layers/EMA")


def _pop_new_kv_deltas(
    state_dict: STATE_DICT_TYPE,
    metadata: Metadata,
    n_rep_by_fqn: dict[str, int],
    init_options: Mapping[str, Any] | None = None,
    head_dim: int | None = None,
    keys_to_skip_loading: list[str] | None = None,
) -> dict[str, torch.Tensor]:
    """Plan new factors only for GQA expansion or an explicit MHA warm start.

    Saved factors always load unchanged. Validate all projections before removing any
    entries, so partial factors and source-type mismatches cannot silently initialize.
    """
    _validate_saved_kv_factor_targets(state_dict, metadata)
    options = dict(init_options or {})
    unknown = options.keys() - {"source_attention", "base_init", "delta_init", "pooled_num_kv_heads"}
    if unknown:
        raise ValueError(f"Unknown kv_init options: {sorted(unknown)}")
    expected_source = options.get("source_attention", "auto")
    if expected_source not in ("auto", "gqa", "mha"):
        raise ValueError("source_attention must be auto, gqa or mha")
    prefixes = sorted({delta[0] for key in state_dict if (delta := split_kv_delta_name(key)) is not None})
    if init_options is not None and prefixes and options.get("delta_init") != "orthogonal_residual":
        raise ValueError("Target KV factors require delta_init=orthogonal_residual")
    targets: dict[str, torch.Tensor] = {}
    source_types: set[str] = set()
    source_shapes: set[tuple[int, ...]] = set()
    factor_presence: set[bool] = set()
    for prefix in prefixes:
        keys = [prefix + "delta_a.weight", prefix + "delta_b.weight"]
        if not all(key in state_dict for key in keys):
            raise ValueError(f"Incomplete target KV factors for {prefix}")
        for key in keys:
            stored = metadata.state_dict_metadata.get(key)
            if stored is not None and (
                not isinstance(stored, TensorStorageMetadata) or tuple(stored.size) != tuple(state_dict[key].shape)
            ):
                raise ValueError(f"KV delta shape mismatch for {key}; resume with the same rank")
        present = [key in metadata.state_dict_metadata for key in keys]
        if any(present) != all(present):
            raise ValueError(f"Partial checkpoint KV factors for {prefix}")
        factor_presence.add(all(present))
        if all(present):
            # Warm-start skips also apply to model weights. A skip intended for
            # newly introduced optimizer state must not erase a learned residual.
            skipped = [key for key in keys if any(pattern in key for pattern in (keys_to_skip_loading or []))]
            if skipped:
                raise ValueError(
                    f"Checkpoint has saved KV factors {skipped}, but keys_to_skip_loading excludes them; "
                    "remove the matching skip patterns to preserve the learned residual"
                )
            if prefix + "weight" in n_rep_by_fqn:
                raise ValueError("Cannot expand a checkpoint that already contains complementary KV deltas")
            continue
        weight_key = prefix + "weight"
        if any(pattern in weight_key for pattern in (keys_to_skip_loading or [])):
            raise ValueError(f"Cannot initialize KV factors from a skipped source weight: {weight_key}")
        stored_weight = metadata.state_dict_metadata.get(weight_key)
        if not isinstance(stored_weight, TensorStorageMetadata):
            raise ValueError(f"Missing source K/V projection {weight_key}")
        target_a, target_b = (state_dict[key] for key in keys)
        shape = tuple(stored_weight.size)
        source_shapes.add(shape)
        if len(shape) != 2 or shape[1] != target_b.shape[1]:
            raise ValueError(f"Invalid source K/V shape for {weight_key}: {shape}")
        source_type = "gqa" if shape[0] < target_a.shape[0] else "mha"
        source_types.add(source_type)
        if expected_source != "auto" and expected_source != source_type:
            raise ValueError(
                f"source_attention={expected_source} disagrees with {source_type} checkpoint: {weight_key}"
            )
        if source_type == "gqa":
            if weight_key not in n_rep_by_fqn:
                raise ValueError("New GQA factors require a warm-start head expansion")
            if options.get("base_init") not in (None, "replicate") or options.get("pooled_num_kv_heads") is not None:
                raise ValueError("GQA initialization requires base_init=replicate and no pooling count")
        else:
            if shape[0] != target_a.shape[0]:
                raise ValueError("Source MHA head count must match the target")
            if options.get("base_init") not in ("pool_replicate", "preserve"):
                raise ValueError("Factor-free MHA requires explicit base_init=pool_replicate or preserve")
            pooled = options.get("pooled_num_kv_heads")
            if head_dim is None or head_dim <= 0 or shape[0] % head_dim:
                raise ValueError("MHA delta initialization requires a valid head_dim")
            heads = shape[0] // head_dim
            if isinstance(pooled, bool) or not isinstance(pooled, int) or not 0 < pooled < heads or heads % pooled:
                raise ValueError("pooled_num_kv_heads must be a proper divisor of the MHA head count")
        targets.update({key: state_dict[key] for key in keys})
    if len(source_types) > 1 or len(source_shapes) > 1 or len(factor_presence) > 1:
        raise ValueError("Inconsistent K/V source attention or factor presence across layers/EMA")
    for key in targets:
        state_dict.pop(key)
    return targets


def _initialize_loaded_kv_deltas(
    state_dict: STATE_DICT_TYPE,
    targets: dict[str, torch.Tensor],
    head_dim: int | None = None,
    init_options: Mapping[str, Any] | None = None,
    keys_to_skip_loading: Collection[str] | None = None,
) -> None:
    """Initialize new factors from loaded GQA or pooled MHA, separately for net/EMA."""
    options = dict(init_options or {})
    skip_patterns = tuple(keys_to_skip_loading or ())
    prefixes = sorted({delta[0] for key in targets if (delta := split_kv_delta_name(key)) is not None})
    for prefix in prefixes:
        if head_dim is None or head_dim <= 0:
            raise ValueError("Concatenated delta initialization requires the attention head_dim")
        a_key, b_key = prefix + "delta_a.weight", prefix + "delta_b.weight"
        a, b = targets[a_key], targets[b_key]
        loaded = state_dict[prefix + "weight"]
        heads = a.shape[0] // head_dim
        source = loaded
        if loaded.shape[0] == a.shape[0]:
            source = pool_kv_heads(loaded, head_dim, options["pooled_num_kv_heads"])
            if options["base_init"] == "pool_replicate":
                replicated = repeat_kv_heads(source, head_dim, heads // options["pooled_num_kv_heads"])
                state_dict[prefix + "weight"] = like_target(replicated, loaded)
                bias_key = prefix + "bias"
                bias = state_dict.get(bias_key)
                if isinstance(bias, torch.Tensor) and not any(pattern in bias_key for pattern in skip_patterns):
                    full_bias = bias.full_tensor() if isinstance(bias, DTensor) else bias
                    pooled_bias = pool_kv_heads(full_bias[:, None], head_dim, options["pooled_num_kv_heads"])
                    repeated_bias = repeat_kv_heads(pooled_bias, head_dim, heads // options["pooled_num_kv_heads"])
                    state_dict[bias_key] = like_target(repeated_bias.flatten(), bias)
        state_dict[a_key] = torch.zeros_like(a)
        # Match net/EMA random samples while projecting against each copy's own
        # loaded row space. Layer and K/V identities still determine the seed.
        seed_name = prefix.removeprefix("net_ema.").removeprefix("net.")
        state_dict[b_key] = complementary_basis_for_target(
            source, b, heads, delta_seed(seed_name), intermediate_dtype=loaded.dtype
        )


@contextmanager
def _checkpoint_precision_kv_conversion(
    state_dict: STATE_DICT_TYPE,
    delta_targets: dict[str, torch.Tensor],
    metadata: Metadata | None,
    init_options: Mapping[str, Any] | None = None,
    keys_to_skip_loading: Collection[str] | None = None,
) -> Iterator[None]:
    """Read K/V conversion sources in checkpoint precision (when higher) and cast back afterward.

    Without this staging, a lower-precision target (such as a ``bf16`` regular model on the direct
    ``load_ema_to_reg`` route) rounds an ``fp32`` checkpoint's K/V weights to ``bf16`` *before*
    ``pool_kv_heads`` and ``complementary_basis_for_target`` run, diverging from the ``fp32`` EMA
    module route. Only the generation K/V projections undergoing conversion are staged; all other
    parameters load directly into their target dtypes.
    """
    target_dtypes: dict[str, torch.dtype] = {}
    if delta_targets and metadata is not None:
        options = dict(init_options or {})
        skip_patterns = tuple(keys_to_skip_loading or ())
        prefixes = sorted({delta[0] for key in delta_targets if (delta := split_kv_delta_name(key)) is not None})
        for prefix in prefixes:
            candidate_keys = [prefix + "weight"]
            if options.get("base_init") == "pool_replicate":
                bias_key = prefix + "bias"
                if bias_key in state_dict and not any(pattern in bias_key for pattern in skip_patterns):
                    candidate_keys.append(bias_key)
            for fqn in candidate_keys:
                value = state_dict.get(fqn)
                stored = metadata.state_dict_metadata.get(fqn)
                if (
                    isinstance(value, torch.Tensor)
                    and isinstance(stored, TensorStorageMetadata)
                    and stored.properties.dtype.is_floating_point
                    and value.dtype.is_floating_point
                ):
                    compute_dtype = torch.promote_types(stored.properties.dtype, value.dtype)
                    if compute_dtype != value.dtype:
                        target_dtypes[fqn] = value.dtype
                        if isinstance(value, DTensor):
                            state_dict[fqn] = torch.distributed.tensor.empty(
                                tuple(value.shape),
                                dtype=compute_dtype,
                                device_mesh=value.device_mesh,
                                placements=value.placements,
                            )
                        else:
                            state_dict[fqn] = torch.empty(
                                tuple(value.shape),
                                dtype=compute_dtype,
                                device=value.device,
                            )
    yield
    for fqn, target_dtype in target_dtypes.items():
        value = state_dict.get(fqn)
        if isinstance(value, torch.Tensor) and value.dtype != target_dtype:
            state_dict[fqn] = value.to(dtype=target_dtype)


def _expand_loaded_kv_heads(state_dict: STATE_DICT_TYPE, n_rep_by_fqn: dict[str, int], model: nn.Module) -> None:
    """Repeat the KV heads loaded by :func:`_swap_in_checkpoint_kv_head_shapes` up to the model shape."""
    if not n_rep_by_fqn:
        return
    head_dim = find_gen_attention_head_dim(model)
    # Sorted so every rank issues the DTensor gathers in the same order.
    for fqn in sorted(n_rep_by_fqn):
        n_rep = n_rep_by_fqn[fqn]
        state_dict[fqn] = repeat_kv_heads(state_dict[fqn], head_dim, n_rep)
        log.warning(f"Expanded {fqn} from checkpoint by repeating each KV head {n_rep}x (GQA -> more KV heads).")


def _swap_in_checkpoint_kv_head_shapes(
    state_dict: STATE_DICT_TYPE, metadata: Metadata, keys_to_skip_loading: list[str]
) -> dict[str, int]:
    """Prepare a warm start from a checkpoint whose gen-tower K/V projections have fewer KV heads.

    For every generation-pathway K/V projection (see ``GEN_KV_PROJECTION_SUFFIXES``) whose
    checkpoint leading dim evenly divides the model's, the entry in ``state_dict`` is replaced by
    an empty tensor of the checkpoint shape (same mesh and placements for ``DTensor``) so DCP can
    load it. :func:`_expand_loaded_kv_heads` then grows it back to the model shape. Every other
    shape mismatch is left for DCP's own size check to report.

    Entries matching ``keys_to_skip_loading`` (same substring rule as :class:`CustomLoadPlanner`)
    are left untouched: DCP does not read them, so they must keep their initialized values.

    Returns ``{fqn: n_rep}`` for the swapped entries.
    """
    n_rep_by_fqn: dict[str, int] = {}
    for fqn, value in state_dict.items():
        if not isinstance(value, torch.Tensor) or not is_gen_kv_projection_key(fqn):
            continue
        if any(skip_key in fqn for skip_key in keys_to_skip_loading):
            continue
        checkpoint_meta = metadata.state_dict_metadata.get(fqn)
        if not isinstance(checkpoint_meta, TensorStorageMetadata):
            continue
        checkpoint_shape = tuple(checkpoint_meta.size)
        model_shape = tuple(value.shape)
        if (
            checkpoint_shape == model_shape
            or checkpoint_shape[1:] != model_shape[1:]
            or model_shape[0] % checkpoint_shape[0] != 0
        ):
            continue
        if isinstance(value, DTensor):
            state_dict[fqn] = torch.distributed.tensor.empty(
                checkpoint_shape, dtype=value.dtype, device_mesh=value.device_mesh, placements=value.placements
            )
        else:
            state_dict[fqn] = torch.empty(checkpoint_shape, dtype=value.dtype, device=value.device)
        n_rep_by_fqn[fqn] = model_shape[0] // checkpoint_shape[0]
    return n_rep_by_fqn


def _ema_read_targets(state_dict: STATE_DICT_TYPE) -> STATE_DICT_TYPE:
    """Re-key a model state dict that has no ``net_ema.*`` entries so DCP reads EMA weights into it.

    Used for a ``load_ema_to_reg`` warm start of a model built without an EMA copy
    (``model.config.ema.enabled=False``): every ``net.<name>`` entry is re-keyed to the checkpoint's
    ``net_ema.<name>``, keeping the *same* tensor object, so ``dcp.load`` copies the checkpoint's EMA
    weights straight into the regular parameters (``Tensor.copy_`` casts to the parameter dtype, the
    same cast the EMA->reg copy applies when the model does hold ``net_ema``). No fp32 EMA module is
    ever built, which is what keeps EMA reads of large models (Ultra) within GPU memory.

    Only the leading ``net.`` prefix is replaced, so names that contain ``net.`` deeper down are kept.
    ``keys_to_skip_loading`` patterns therefore apply to the ``net_ema.*`` names, exactly as in the
    copy path, where the ``net.*`` value is overwritten from ``net_ema.*``. Entries outside ``net.*``
    keep their names and load as they are, as in the copy path, which only touches ``net.*``.
    """
    return {_to_ema_key(key): value for key, value in state_dict.items()}


def _reg_keys_from_ema_read(state_dict: STATE_DICT_TYPE) -> STATE_DICT_TYPE:
    """Inverse of :func:`_ema_read_targets`: give the loaded ``net_ema.*`` entries back their ``net.*`` names."""
    return {_to_reg_key(key): value for key, value in state_dict.items()}


def _check_ema_read_sources(
    state_dict: STATE_DICT_TYPE,
    metadata: Metadata,
    keys_to_skip_loading: list[str],
    checkpoint_path: str,
    *,
    require_every_source: bool,
) -> None:
    """Fail loudly before a ``load_ema_to_reg`` warm start that would leave regular weights at initial values.

    ``state_dict`` holds the ``net_ema.*`` read targets: the model state dict after
    :func:`_ema_read_targets` on the direct route, or the model's own ``net_ema.*`` entries on the
    EMA-module route. Whatever ``strict_resume`` says, raise when:

    * the checkpoint has no ``net_ema.*`` entries (saved without EMA);
    * ``keys_to_skip_loading`` skips every ``net_ema.*`` target, so no EMA weight is read;
    * none of the non-skipped ``net_ema.*`` targets exists in the checkpoint, so again no EMA weight is
      read (a partial match, where only some targets are new, is allowed).

    On both routes either case gives every regular weight an initial value: the direct route keeps the
    model's initialization, and the EMA-module route copies its unread (initial) ``net_ema`` into ``net``.

    With ``require_every_source`` (the direct route), also raise when a non-skipped ``net_ema.*`` target
    is absent from the checkpoint: the direct read renames the loaded entries back to ``net.*`` before
    ``load_state_dict``, so a regular weight DCP did not read is never reported as missing. Targets
    matching ``keys_to_skip_loading`` (same substring rule as :class:`CustomLoadPlanner`) are
    deliberately not read and keep their initial values, as on the EMA-module route.
    """
    hint = "Use a checkpoint saved with EMA, or set load_ema_to_reg=False to load its regular weights."
    checkpoint = f"the checkpoint {checkpoint_path}" if checkpoint_path else "the checkpoint"
    checkpoint_keys = metadata.state_dict_metadata
    if not any(key.startswith(_EMA_PREFIX) for key in checkpoint_keys):
        raise ValueError(
            f"load_ema_to_reg=True, but {checkpoint} has no {_EMA_PREFIX}* entries "
            f"(it was saved without EMA), so the regular weights would end up at their initial values. {hint}"
        )
    targets = [key for key in state_dict if key.startswith(_EMA_PREFIX)]
    kept = [key for key in targets if not any(skip_key in key for skip_key in keys_to_skip_loading)]
    if targets and not kept:
        raise ValueError(
            f"load_ema_to_reg=True with keys_to_skip_loading={keys_to_skip_loading} skips every "
            f"{_EMA_PREFIX}* entry, so no EMA weight would be loaded from {checkpoint} and every regular "
            "weight would end up at its initial value. Narrow keys_to_skip_loading, or set "
            "load_ema_to_reg=False to load the regular weights."
        )
    missing = [key for key in kept if key not in checkpoint_keys]
    if kept and len(missing) == len(kept):
        # None of the non-skipped targets exists in the checkpoint (e.g. its only EMA layers are skipped and
        # the remaining targets are new modules). With strict_resume=False DCP would read nothing, and the
        # EMA-module route would then copy its initial net_ema over net. A partial match is still accepted.
        raise ValueError(
            f"load_ema_to_reg=True, but none of the {len(kept)} {_EMA_PREFIX}* targets left after "
            f"keys_to_skip_loading={keys_to_skip_loading} exists in {checkpoint}, so no EMA weight would be "
            "loaded and every regular weight would end up at its initial value. Narrow keys_to_skip_loading "
            f"so at least one EMA weight is read. {hint}"
        )
    if not require_every_source:
        return
    # Legacy learned text-value-scale checkpoints store s0 and delta without a mode_* marker;
    # let those reach _text_scale_load_state while keeping missing s0/delta and mode mismatches strict.
    legacy_mode_keys = _legacy_text_scale_mode_keys(
        (key for key in checkpoint_keys if key.startswith(_EMA_PREFIX)),
        missing,
    )
    missing = [key for key in missing if key not in legacy_mode_keys]
    if missing:
        shown = ", ".join(missing[:10]) + (f", ... ({len(missing)} in total)" if len(missing) > 10 else "")
        raise ValueError(
            f"load_ema_to_reg=True, but {checkpoint} has no EMA source for these regular "
            f"weights, which would keep their initial values: {shown}. Add them to keys_to_skip_loading if "
            f"that is intended. {hint}"
        )


def _validate_model_save_key_filter(raw_filter: Any) -> list[str]:
    """Validate and normalize ``checkpoint.model_save_key_filter`` into a list of non-empty substrings."""
    if raw_filter is None:
        return []
    if isinstance(raw_filter, (str, bytes, Mapping)) or not isinstance(raw_filter, Iterable):
        raise ValueError(f"checkpoint.model_save_key_filter must be a sequence of strings, got {raw_filter!r}")
    normalized: list[str] = []
    for item in raw_filter:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"checkpoint.model_save_key_filter entries must be non-empty strings, got {item!r}")
        normalized.append(item)
    return normalized


def _filter_state_dict_keys(state_dict: dict[str, Any], key_filter: list[str]) -> dict[str, Any]:
    """Keep the entries whose key contains any substring of ``key_filter``; none matching is an error."""
    kept = {key: value for key, value in state_dict.items() if any(s in key for s in key_filter)}
    if not kept:
        raise ValueError(f"model_save_key_filter {key_filter} matches no model state key.")
    return kept


def _validate_trainable_keys_covered(model: Any, model_state: dict[str, Any], key_filter: list[str]) -> None:
    """Verify every trainable parameter present in ``model_state`` is covered by ``key_filter``."""
    named_parameters: Any = getattr(model, "named_parameters", None)
    if not callable(named_parameters):
        return
    uncovered: list[str] = []
    entries: Any = named_parameters()
    for raw_name, parameter in entries:
        if not getattr(parameter, "requires_grad", False):
            continue
        clean = raw_name.replace("_orig_mod.", "").replace("_checkpoint_wrapped_module.", "")
        if clean in model_state and not any(substr in clean for substr in key_filter):
            uncovered.append(clean)
    if uncovered:
        raise ValueError(
            f"checkpoint.model_save_key_filter={key_filter!r} does not cover {len(uncovered)} trainable "
            f"parameter(s) that would be lost on resume, e.g. {sorted(uncovered)[:5]}"
        )


def _validate_filtered_kv_factor_pairs(full_keys: Iterable[str], kept_keys: Iterable[str]) -> None:
    """Refuse a ``model_save_key_filter`` that saves only one half of a complementary K/V factor pair."""
    full_pairs: dict[str, set[str]] = {}
    for key in full_keys:
        parsed = split_kv_delta_name(key)
        if parsed is not None:
            full_pairs.setdefault(parsed[0], set()).add(parsed[1])
    kept_pairs: dict[str, set[str]] = {}
    for key in kept_keys:
        parsed = split_kv_delta_name(key)
        if parsed is not None:
            kept_pairs.setdefault(parsed[0], set()).add(parsed[1])
    partial = sorted(
        prefix
        for prefix, full_kinds in full_pairs.items()
        if full_kinds == {"a", "b"} and len(kept_pairs.get(prefix, set())) == 1
    )
    if partial:
        raise ValueError(
            f"checkpoint.model_save_key_filter keeps only one complementary K/V factor for {len(partial)} "
            f"projection(s) (e.g. {partial[:5]}), which would produce an unloadable checkpoint."
        )


def _validate_skip_keys_covered_by_filter(
    state_keys: Iterable[str],
    keys_to_skip_loading: list[str],
    key_filter: list[str],
    *,
    read_ema_into_reg: bool = False,
    copy_ema_to_reg: bool = False,
) -> None:
    """Reject ``keys_to_skip_loading`` entries that skip frozen keys omitted by ``model_save_key_filter``.

    When ``read_ema_into_reg=True`` or ``copy_ema_to_reg=True``, ``net.*`` weights are sourced from
    ``net_ema.*``, so skip patterns are evaluated against both the destination key and its effective EMA source.
    """
    if not keys_to_skip_loading or not key_filter:
        return
    uncovered: list[str] = []
    for dest_key in state_keys:
        ema_source = (
            _to_ema_key(dest_key)
            if (read_ema_into_reg or copy_ema_to_reg) and dest_key.startswith(_REG_PREFIX)
            else dest_key
        )
        if any(skip in dest_key or skip in ema_source for skip in keys_to_skip_loading) and not any(
            flt in dest_key for flt in key_filter
        ):
            uncovered.append(dest_key)
    if uncovered:
        uncovered.sort()
        raise ValueError(
            f"checkpoint.keys_to_skip_loading={keys_to_skip_loading!r} skips {len(uncovered)} model key(s) "
            f"outside checkpoint.model_save_key_filter={key_filter!r} (e.g. {uncovered[:5]}), which would leave "
            "frozen weights uninitialized and unsaved."
        )


def _is_legacy_adapter_only_checkpoint(model: ModelStatePort, ckpt_keys: Iterable[str]) -> bool:
    """Return True when a DCP model checkpoint contains LoRA adapter tensors but zero base model parameters.

    Positively identifies legacy metadata-free adapter-only checkpoints on full-model load paths while
    leaving ordinary permissive partial full-model warm starts unaffected.
    """
    ckpt_key_set = set(ckpt_keys)
    if not any("lora_" in k for k in ckpt_key_set):
        return False
    net = getattr(model, "net", model)
    if not isinstance(net, nn.Module):
        return False
    base_param_keys: set[str] = set()
    for name, _ in net.named_parameters():
        if "lora_" in name:
            continue
        clean = name.replace("_orig_mod.", "").replace("_checkpoint_wrapped_module.", "")
        base_param_keys.add(f"{_REG_PREFIX}{clean}")
        if ".base_layer." in clean:
            base_param_keys.add(f"{_REG_PREFIX}{clean.replace('.base_layer.', '.')}")
    if not base_param_keys:
        return False
    return not any(k in ckpt_key_set or _to_ema_key(k) in ckpt_key_set for k in base_param_keys)


def _refuse_legacy_adapter_only_checkpoint(
    model: ModelStatePort,
    ckpt_keys: Iterable[str],
    checkpoint_path: str,
) -> None:
    """Raise ``ValueError`` if ``ckpt_keys`` identifies a metadata-free adapter-only checkpoint."""
    if _is_legacy_adapter_only_checkpoint(model, ckpt_keys):
        raise ValueError(
            f"Checkpoint {checkpoint_path} contains only LoRA adapter weights without frozen base model "
            "parameters (legacy adapter-only checkpoint without model_save_key_filter metadata); refusing to "
            "load it as a full-model checkpoint even with strict_resume=False. Configure "
            "checkpoint.model_save_key_filter and checkpoint.load_path (frozen base), or use the inference "
            "LoRA overlay loader."
        )


def _normalize_s3_checkpoint_dir(uri: str) -> str:
    """Normalize an ``s3://`` checkpoint directory URI without collapsing meaningful ``//`` key segments."""
    stripped = uri.strip()
    if not stripped.startswith("s3://"):
        raise ValueError(f"Expected s3:// URI, got {uri!r}.")
    rest = stripped[len("s3://") :]
    if not rest or rest.startswith("/"):
        raise ValueError(f"Invalid S3 checkpoint URI (missing bucket): {uri!r}.")
    if "?" in rest or "#" in rest or "\\" in rest:
        raise ValueError(f"Invalid S3 checkpoint URI: {uri!r}.")
    if "//" in rest:
        raise ValueError(
            f"Ambiguous S3 checkpoint URI with empty path segment ('//'): {uri!r}. "
            "Pass a canonical s3://<bucket>/<prefix> URI without duplicate slashes."
        )
    if rest.endswith("/"):
        rest = rest[:-1]
    if not rest:
        raise ValueError(f"Invalid S3 checkpoint URI: {uri!r}.")
    return f"s3://{rest}"


def resolve_dcp_iter_and_model_dirs(checkpoint_path: str) -> tuple[str, str]:
    """Resolve a DCP checkpoint path (iteration dir or ``.../model``) to ``(iter_dir, model_dir)``.

    Inspects the raw trailing ``/model`` component before resolving symlinks so an alias pointing to an
    iteration directory literally named ``model`` is not stripped a second time.
    """
    raw = checkpoint_path.strip()
    if not raw:
        raise ValueError("checkpoint_path must be non-empty")
    if raw.startswith("s3://"):
        norm = _normalize_s3_checkpoint_dir(raw)
        if norm.endswith("/model"):
            return norm[: -len("/model")], norm
        return norm, f"{norm}/model"
    if raw.startswith(("http://", "https://")):
        norm = raw.rstrip("/")
        if norm.endswith("/model"):
            return norm[: -len("/model")], norm
        return norm, f"{norm}/model"
    stripped = raw.rstrip("/") or "/"
    if stripped == "model" or os.path.basename(stripped) == "model":
        parent_part = os.path.dirname(stripped) or "."
        iter_dir = os.path.realpath(parent_part)
    else:
        iter_dir = os.path.realpath(stripped)
    return iter_dir, os.path.join(iter_dir, "model")


def assert_dcp_checkpoint_not_in_flight(
    checkpoint_dir: str,
    *,
    backend_key: str | None = None,
    credential_path: str | None = None,
) -> None:
    """Refuse a DCP checkpoint directory with an active saving or deletion marker."""
    stripped = checkpoint_dir.strip()
    if stripped.startswith(("http://", "https://")):
        raise ValueError(f"Cannot verify in-flight markers for HTTP(S) checkpoint {checkpoint_dir!r}.")
    is_s3 = stripped.startswith("s3://")
    backend_args = (
        {"backend": "s3", "s3_credential_path": credential_path or ""} if is_s3 and backend_key is None else None
    )
    base_prefix = _normalize_s3_checkpoint_dir(stripped) if is_s3 else os.path.realpath(stripped)
    for bad_marker, reason in (
        (DELETING_MARKER, "deletion in progress"),
        (SAVING_MARKER, "incomplete save in progress"),
    ):
        marker_path = f"{base_prefix}/{bad_marker}" if is_s3 else os.path.join(base_prefix, bad_marker)
        if easy_io.exists(marker_path, backend_args=backend_args, backend_key=backend_key):
            raise RuntimeError(f"Refusing to load checkpoint {checkpoint_dir!r}: {reason} ({bad_marker} is present).")


def _s3_object_version_token(etag: Any, last_modified: Any) -> str:
    """Normalize an S3 object's ETag (or last-modified fallback) into a stable string token."""
    cleaned_etag = str(etag or "").strip().strip('"')
    if cleaned_etag:
        return cleaned_etag
    if hasattr(last_modified, "isoformat"):
        return str(last_modified.isoformat())
    return str(last_modified or "")


def _hash_file_edge_sample(path: Path, sample_bytes: int = 65536) -> str:
    """Hash a file's size plus head and tail windows (<=128 KiB total) in O(1) I/O, independent of inode/mtime."""
    hasher = hashlib.sha256()
    size = path.stat().st_size
    hasher.update(str(size).encode("ascii"))
    with path.open("rb") as fh:
        if size <= 2 * sample_bytes:
            hasher.update(fh.read())
        else:
            hasher.update(fh.read(sample_bytes))
            fh.seek(size - sample_bytes)
            hasher.update(fh.read(sample_bytes))
    return hasher.hexdigest()


def _local_dcp_fs_stamp(checkpoint_dir: str, *, model_dir: str | None = None) -> tuple[Any, ...] | None:
    """Cheap local filesystem stat stamp (including inode/mtime) for detecting concurrent writes during one read."""
    raw_uri = checkpoint_dir.strip()
    if raw_uri.startswith(("s3://", "http://", "https://")):
        return None
    base_path = Path(os.path.realpath(raw_uri))
    resolved_model_dir = Path(os.path.realpath(model_dir)) if model_dir is not None else (base_path / "model")
    metadata_file = resolved_model_dir / ".metadata"
    if not metadata_file.is_file():
        return None
    meta_st = metadata_file.stat()
    metadata = FileSystemReader(str(resolved_model_dir)).read_metadata()
    rels = sorted({Path(info.relative_path).as_posix() for info in (metadata.storage_data or {}).values()})
    shards = tuple(
        (rel, (st := (resolved_model_dir / rel).stat()).st_size, st.st_mtime_ns, st.st_ino)
        for rel in rels
        if (resolved_model_dir / rel).is_file()
    )
    return ((meta_st.st_size, meta_st.st_mtime_ns, meta_st.st_ino), shards)


def compute_dcp_checkpoint_fingerprint(
    checkpoint_dir: str,
    *,
    backend_key: str | None = None,
    credential_path: str | None = None,
    model_dir: str | None = None,
) -> str:
    """Compute a portable, lightweight generation fingerprint of a DCP checkpoint without full-shard scans.

    - Local checkpoints verify ``model/.metadata`` via the restricted framework ``FileSystemReader``, hash
      the small ``.metadata`` and ``checkpoint_complete.json`` files, and record ``(rel_path, size, head+tail
      64 KiB sample hash)`` per metadata-referenced shard — O(1) I/O per shard and independent of filesystem
      inode/mtime so byte-identical backup restores resume cleanly while in-place replacements are rejected.
    - S3 checkpoints list ``model/`` objects and ``checkpoint_complete.json`` via ``MSCBackend`` or
      ``Boto3Backend`` with transient retries and hash sorted ``(rel_key, size, etag)`` metadata.
    """
    from cosmos_framework.runtime.io.transient_retry import retry_on_transient_error

    raw_uri = checkpoint_dir.strip()
    if raw_uri.startswith(("http://", "https://")):
        raise ValueError(f"Cannot compute DCP checkpoint fingerprint for HTTP(S) URI {checkpoint_dir!r}.")
    if raw_uri.startswith("s3://"):
        base_uri = _normalize_s3_checkpoint_dir(raw_uri)
        model_uri = f"{base_uri}/model/"
        marker_uri = f"{base_uri}/{COMPLETION_MARKER}"
        backend_args = {"backend": "s3", "s3_credential_path": credential_path or ""} if backend_key is None else None
        file_backend = easy_io.get_file_backend(model_uri, backend_args=backend_args, backend_key=backend_key)

        storage_client = getattr(file_backend, "_storage_client", None)
        if storage_client is not None and hasattr(file_backend, "_translate_filepath"):
            raw_no_scheme = model_uri.removeprefix("s3://")
            translated_model = file_backend._translate_filepath(model_uri)
            if translated_model.rstrip("/") != raw_no_scheme.rstrip("/"):
                raise ValueError(
                    f"S3 checkpoint URI {checkpoint_dir!r} was remapped by backend path_mapping to "
                    f"{translated_model!r}, diverging from S3StorageReader. Pass the canonical s3://<bucket>/... URI."
                )
            model_prefix = translated_model.removesuffix("/") + "/"
            marker_path = file_backend._translate_filepath(marker_uri)

            def _list_msc() -> tuple[list[list[Any]], list[Any] | None]:
                objs: list[list[Any]] = []
                for meta in storage_client.list(path=model_prefix, include_directories=False, include_url_prefix=False):
                    if getattr(meta, "type", "file") != "file":
                        continue
                    rel_key = str(meta.key).removeprefix(model_prefix)
                    if rel_key:
                        objs.append(
                            [
                                rel_key,
                                int(meta.content_length),
                                _s3_object_version_token(
                                    getattr(meta, "etag", None), getattr(meta, "last_modified", None)
                                ),
                            ]
                        )
                objs.sort(key=lambda entry: entry[0])
                m_entry: list[Any] | None = None
                try:
                    m_meta = storage_client.info(path=marker_path, strict=True)
                    m_entry = [
                        int(m_meta.content_length),
                        _s3_object_version_token(getattr(m_meta, "etag", None), getattr(m_meta, "last_modified", None)),
                    ]
                except FileNotFoundError:
                    m_entry = None
                return objs, m_entry

            model_objects, marker_entry = retry_on_transient_error(_list_msc, f"fingerprint({checkpoint_dir})")
        else:
            s3_client = getattr(getattr(file_backend, "_client", None), "_client", None)
            if s3_client is None:
                raise RuntimeError(
                    f"Cannot fingerprint S3 checkpoint {checkpoint_dir!r}: unsupported backend "
                    f"{type(file_backend).__name__}."
                )
            mapped_model = file_backend._map_path(model_uri) if hasattr(file_backend, "_map_path") else model_uri
            mapped_marker = file_backend._map_path(marker_uri) if hasattr(file_backend, "_map_path") else marker_uri
            if mapped_model.rstrip("/") != model_uri.rstrip("/"):
                raise ValueError(
                    f"S3 checkpoint URI {checkpoint_dir!r} was remapped by backend path_mapping to "
                    f"{mapped_model!r}, diverging from S3StorageReader. Pass the canonical s3://<bucket>/... URI."
                )
            bucket, _, model_prefix = mapped_model[5:].partition("/")
            model_prefix = model_prefix.removesuffix("/") + "/"
            marker_bucket, _, marker_key = mapped_marker[5:].partition("/")

            def _list_boto3() -> tuple[list[list[Any]], list[Any] | None]:
                objs: list[list[Any]] = []
                continuation_token: str | None = None
                while True:
                    req_kwargs: dict[str, Any] = {"Bucket": bucket, "Prefix": model_prefix}
                    if continuation_token is not None:
                        req_kwargs["ContinuationToken"] = continuation_token
                    resp = s3_client.list_objects_v2(**req_kwargs)
                    for item in resp.get("Contents", []):
                        rel_key = item["Key"][len(model_prefix) :]
                        if rel_key:
                            objs.append(
                                [
                                    rel_key,
                                    int(item["Size"]),
                                    _s3_object_version_token(item.get("ETag"), item.get("LastModified")),
                                ]
                            )
                    if resp.get("IsTruncated"):
                        continuation_token = resp.get("NextContinuationToken")
                    else:
                        break
                objs.sort(key=lambda entry: entry[0])
                m_entry: list[Any] | None = None
                marker_resp = s3_client.list_objects_v2(Bucket=marker_bucket, Prefix=marker_key, MaxKeys=5)
                for item in marker_resp.get("Contents", []):
                    if item["Key"] == marker_key:
                        m_entry = [
                            int(item["Size"]),
                            _s3_object_version_token(item.get("ETag"), item.get("LastModified")),
                        ]
                        break
                return objs, m_entry

            model_objects, marker_entry = retry_on_transient_error(_list_boto3, f"fingerprint({checkpoint_dir})")

        if not any(entry[0] == ".metadata" for entry in model_objects):
            raise FileNotFoundError(f"Checkpoint {checkpoint_dir!r} is missing model/.metadata.")
        payload = {"scheme": "s3", "completion_marker": marker_entry, "model_objects": model_objects}
        return "sha256:" + hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    base_path = Path(os.path.realpath(raw_uri))
    resolved_model_dir = Path(os.path.realpath(model_dir)) if model_dir is not None else (base_path / "model")
    metadata_file = resolved_model_dir / ".metadata"
    if not metadata_file.is_file():
        raise FileNotFoundError(f"Checkpoint {checkpoint_dir!r} is missing model/.metadata.")
    metadata = FileSystemReader(str(resolved_model_dir)).read_metadata()
    metadata_sha = hashlib.sha256(metadata_file.read_bytes()).hexdigest()
    referenced_rels = sorted(
        {Path(storage_info.relative_path).as_posix() for storage_info in (metadata.storage_data or {}).values()}
    )
    shard_entries: list[list[Any]] = []
    for rel_path in referenced_rels:
        shard_path = resolved_model_dir / rel_path
        if not shard_path.is_file():
            raise FileNotFoundError(f"Checkpoint {checkpoint_dir!r} is missing referenced shard {rel_path!r}.")
        shard_entries.append([rel_path, shard_path.stat().st_size, _hash_file_edge_sample(shard_path)])
    marker_file = base_path / COMPLETION_MARKER
    marker_sha = hashlib.sha256(marker_file.read_bytes()).hexdigest() if marker_file.is_file() else None
    payload = {
        "scheme": "local",
        "metadata_sha256": metadata_sha,
        "completion_marker_sha256": marker_sha,
        "shards": shard_entries,
    }
    return "sha256:" + hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _canonicalize_locked_base_path(path: str) -> str:
    """Normalize a concrete base checkpoint directory for storage in completion markers."""
    stripped = path.strip().rstrip("/")
    if "://" in stripped:
        return stripped
    return os.path.abspath(os.path.normpath(stripped))


def _base_path_matches_configured_load_path(
    locked_base: str,
    configured_load_path: str,
    load_bucket: str | None,
) -> bool:
    """Return whether a marker-locked base iteration path belongs to the configured ``load_path``.

    When ``configured_load_path`` already names a concrete iteration (``iter_*`` / ``epoch_*``), exact
    equality is required. When it names a job root (e.g. a directory whose ``latest_checkpoint.txt`` may
    advance independently), ``locked_base`` must be an iteration directly under that job root (either
    ``<root>/<iter>`` or ``<root>/checkpoints/<iter>``); standalone non-``/checkpoints`` base directories
    still match themselves.
    """
    locked = locked_base.strip().rstrip("/")
    configured = configured_load_path.strip().rstrip("/")
    if load_bucket and not configured.startswith("s3://") and not os.path.isabs(configured):
        configured = f"s3://{load_bucket}/{configured}"
    if "://" in configured or "://" in locked:
        if re.search(r"/(?:iter_\d+|epoch_\d+)$", configured):
            return locked == configured
        if locked == configured:
            return not configured.endswith("/checkpoints")
        if not locked.startswith(f"{configured}/"):
            return False
        suffix = locked[len(configured) :]
        return re.fullmatch(r"(?:/checkpoints)?/(?:iter_\d+|epoch_\d+)", suffix) is not None
    locked_abs = os.path.abspath(os.path.normpath(locked))
    configured_abs = os.path.abspath(os.path.normpath(configured))
    if re.search(r"/(?:iter_\d+|epoch_\d+)$", configured_abs):
        return locked_abs == configured_abs
    if locked_abs == configured_abs:
        return os.path.basename(configured_abs) != "checkpoints" or os.path.isdir(os.path.join(configured_abs, "model"))
    if not locked_abs.startswith(f"{configured_abs}{os.sep}"):
        return False
    suffix = locked_abs[len(configured_abs) :].replace(os.sep, "/")
    return re.fullmatch(r"(?:/checkpoints)?/(?:iter_\d+|epoch_\d+)", suffix) is not None


def _copy_ema_weights_to_reg(state_dict: STATE_DICT_TYPE) -> None:
    """Copy EMA weights to regular weights."""
    for sd_key in list(state_dict.keys()):
        if sd_key.startswith(_REG_PREFIX):
            key_ema = _to_ema_key(sd_key)
            assert key_ema in state_dict, (
                f"EMA key {key_ema} not found in state_dict. Ensure the model has net_ema submodule."
            )
            state_dict[sd_key] = state_dict[key_ema]


class CustomSavePlanner(dcp.DefaultSavePlanner):
    """
    Custom save planner that enables an override for cache_plans_key when
    caching of save plans is enabled. Caching of save plans reduces checkpointing
    time by reusing the same save plan across checkpoints. This reduces the
    checkpointing time by ~60% (benchmarked using the 235B-A22B Qwen3-VL model
    on 64 GB200 nodes).
    """

    def __init__(
        self,
        flatten_state_dict: bool = True,
        flatten_sharded_tensors: bool = True,
        dedup_save_to_lowest_rank: bool = False,
        save_reg_to_ema: bool = False,
        enable_plan_caching: bool = False,
        cache_plans_key: str | None = None,
    ) -> None:
        super().__init__(
            flatten_state_dict=flatten_state_dict,
            flatten_sharded_tensors=flatten_sharded_tensors,
            dedup_save_to_lowest_rank=dedup_save_to_lowest_rank,
            enable_plan_caching=enable_plan_caching,
        )
        if cache_plans_key is not None:
            self._cached_plans_key = cache_plans_key

        self.save_reg_to_ema = save_reg_to_ema

    def set_up_planner(
        self,
        state_dict: STATE_DICT_TYPE,
        storage_meta: StorageMeta | None = None,
        is_coordinator: bool = False,
    ) -> None:
        if self.save_reg_to_ema:
            state_dict = _replace_keys_with_ema_keys(state_dict)

        super().set_up_planner(
            state_dict=state_dict,
            storage_meta=storage_meta,
            is_coordinator=is_coordinator,
        )


class DistributedCheckpointer(AbstractCheckpointer):
    @property
    def supports_data_loading_overlap(self) -> bool:
        # Specialized loaders (e.g. distillation) override load and must opt in
        # separately instead of inheriting a capability their signature lacks.
        return type(self).load is DistributedCheckpointer.load

    @property
    def supports_model_save_key_filter(self) -> bool:
        # Subclasses that replace save() or load() (e.g. distillation) do not run the
        # base filtered-save / base-restore path unless they explicitly opt in.
        return type(self).save is DistributedCheckpointer.save and type(self).load is DistributedCheckpointer.load

    CHECKPOINT_KEYS = ["model", "optim", "scheduler", "trainer", "dataloader"]

    def __init__(
        self,
        config_checkpoint: CheckpointConfig,
        config_job: JobConfig,
        callbacks: Optional[CallBackGroup] = None,
        disable_async: bool = False,
        skip_keys_from_checkpoint: str | None = None,
    ):
        super().__init__(config_checkpoint, config_job, callbacks)
        self.config_checkpoint = config_checkpoint
        self.skip_keys_from_checkpoint = skip_keys_from_checkpoint
        # Completion notification for callers without a CallBackGroup: receives every finished save's receipt
        # (synchronous saves and background saves alike, failures included) after the callbacks have seen it. An
        # attribute, not a constructor argument: the constructor is the serialized `checkpoint.type` LazyCall and its
        # signature is part of the six-YAML config oracle.
        self.on_save_complete: Callable[[SaveDone], None] | None = None
        self._reader_backend_keys: set[str] = set()
        # Set by save_components() around the hand-over to the background writer, so the enqueued job carries the
        # caller's iteration and latest-pointer decision instead of the trainer-component defaults.
        self._component_save_hints: tuple[int, bool, tuple[str, ...]] | None = None
        self._pending_completion_metadata: dict[str, Any] | None = None
        self._locked_base_checkpoint_path: str | None = None
        self._locked_base_checkpoint_fingerprint: str | None = None
        self._locked_base_kv_conversion: dict[str, Any] | None = None
        self._last_warm_start_kv_conversion: dict[str, Any] | None = None
        self._validated_trainable_filter_coverage: bool = False
        model_key_filter = self._model_save_key_filter()
        if model_key_filter:
            if not self.supports_model_save_key_filter:
                raise ValueError(
                    f"{type(self).__name__} does not support checkpoint.model_save_key_filter={model_key_filter!r}."
                )
            if not self.load_path:
                raise ValueError("checkpoint.model_save_key_filter requires a non-empty DCP checkpoint.load_path.")
            if str(self.load_path).endswith(".pt"):
                raise ValueError(
                    f"checkpoint.model_save_key_filter requires a DCP base checkpoint in checkpoint.load_path, "
                    f"got legacy single-file checkpoint {self.load_path!r}."
                )
            if "model" in (config_checkpoint.keys_not_to_resume or []):
                raise ValueError(
                    "checkpoint.model_save_key_filter cannot be combined with 'model' in "
                    "checkpoint.keys_not_to_resume because the frozen base model must be loaded from load_path."
                )
        if config_checkpoint.load_ema_to_reg and config_checkpoint.load_training_state:
            raise ValueError(
                "load_ema_to_reg=True requires load_training_state=False. "
                "Loading optimizer/EMA state after copying EMA->reg weights produces an "
                "inconsistent checkpoint: the optimizer moments would track the original "
                "reg-weight trajectory, not the EMA weights just copied in."
            )
        self.ssd_stager: SSDStager | None = None
        self.ssd_snapshot: SSDSnapshot | None = None
        self.mapped_snapshot: MappedSnapshot | None = None
        if config_checkpoint.dcp_staging_dir is not None and not config_checkpoint.dcp_async_mode_enabled:
            raise ValueError("dcp_staging_dir requires dcp_async_mode_enabled=True.")
        if config_checkpoint.dcp_async_mode_enabled and not disable_async:
            self.async_mode = (
                AsyncMode.ASYNC_WITH_SSD
                if config_checkpoint.dcp_staging_dir is not None
                else AsyncMode.ASYNC_WITH_PINNED_MEM
            )
        else:
            self.async_mode = AsyncMode.DISABLED

        if self.async_mode != AsyncMode.DISABLED:
            # The background process group's TCPStore server lives on rank 0's node. Rank 0
            # reserves the port here and keeps it bound until its background process adopts the
            # socket, so nothing on the node can take the port in between; the port number is
            # broadcast so every background process knows where to connect.
            self.background_listen_socket = None
            background_port = [0]
            if dist.get_rank() == 0:
                self.background_listen_socket, background_port[0] = reserve_background_store_socket()
            dist.broadcast_object_list(background_port, src=0)

            ctx = get_context("spawn")
            self.mp_queue_send = ctx.Queue()
            self.mp_queue_recv = ctx.Queue()
            self.mp = ctx.Process(
                target=save_checkpoint_in_background,
                args=(
                    self.mp_queue_send,
                    self.mp_queue_recv,
                    config_checkpoint,
                    config_job,
                    self.background_listen_socket,
                    background_port[0],
                ),
                daemon=True,
            )
            self.mp.start()
            self.cpu_offload_state_dict = None
            self.staging_ckpt_file = None
            self.staging_stream = torch.cuda.Stream()
            self.checkpoint_in_progress = False
            # A failed result that the per-step poll took off the queue and deliberately did
            # not act on, held for the blocking wait to raise. See poll_async_save().
            self.deferred_save_failure: SaveDone | None = None

    def keys_to_resume_during_load(self) -> tuple[set[str], CheckpointLoadSource | None]:
        """
        Determines the keys to resume from the checkpoint and the checkpoint source.
        If the checkpoint is the latest checkpoint of the same model, then it is a
        normal resume. If the checkpoint is a different model's checkpoint, then it is
        a warm start.

        Returns:
            resume_keys: The keys to resume from the checkpoint.
            source: Resolved path and object-store access, or None to train from scratch.
                ``source.warm_start`` is True for ``load_path`` warm-start and False for
                same-job auto-resume.
        """
        latest_checkpoint_file = self._read_latest_checkpoint_file()

        resume_keys = []
        source: CheckpointLoadSource | None = None

        if latest_checkpoint_file is not None:
            # 1. Resume training from the latest checkpoint of the same model.
            # Use save_dirname (not load_dirname): latest_checkpoint.txt is written to the
            # save bucket, which may differ from the load bucket used only for warm-start.
            source = self._complete_same_job_source(latest_checkpoint_file)
            resume_keys.extend(self.CHECKPOINT_KEYS)

        elif self.load_path and not str(self.load_path).endswith(".pt"):
            # 2. Warm Start: Resume training from a different model's checkpoint
            # specified by `load_path`. Resolve latest_checkpoint.txt on rank 0 so every rank loads
            # the same concrete base iteration even if the base job advances its pointer concurrently.
            resolved_warm_start = self._run_rank0_and_broadcast(self._resolve_warm_start_path)
            source = self._warm_start_load_source(resolved_warm_start)
            if self.load_training_state:
                resume_keys.extend(self.CHECKPOINT_KEYS)
            else:
                resume_keys.append("model")
                if self.only_load_scheduler_state:
                    resume_keys.append("scheduler")

        resume_keys = self._filter_resume_keys(set(resume_keys), self.CHECKPOINT_KEYS, source)
        return resume_keys, source

    def _resolve_warm_start_path(self) -> str:
        """Resolve ``load_path`` to a concrete base checkpoint directory on the load store."""
        checkpoint_path = self.load_path
        assert checkpoint_path is not None
        raw_path = str(checkpoint_path)
        has_filter = bool(self._model_save_key_filter())

        if self.load_s3_backend_key:
            was_prefixed = raw_path.startswith("s3://")
            if not was_prefixed:
                raw_path = f"s3://{self.config_checkpoint.load_from_object_store.bucket}/{raw_path}"
            # Preserve existing base behavior for unfiltered s3:// URIs; resolve latest_checkpoint.txt for
            # relative object-store paths (existing behavior) and filtered s3:// job roots.
            if (not was_prefixed or has_filter) and not re.search(
                r"/checkpoints/(?:iter_\d{9}|epoch_\d+)/?$", raw_path
            ):
                old_ckpt_path = raw_path
                latest_ckpt_path = os.path.join(old_ckpt_path, "checkpoints/latest_checkpoint.txt")

                if easy_io.exists(latest_ckpt_path, backend_key=self.load_s3_backend_key):
                    checkpoint_file = easy_io.load(latest_ckpt_path, backend_key=self.load_s3_backend_key).strip()
                    return f"{old_ckpt_path.rstrip('/')}/checkpoints/{checkpoint_file}"
                log.warning(f"Latest checkpoint file {latest_ckpt_path} not found, load from {old_ckpt_path}")
                return old_ckpt_path
            return raw_path

        if not raw_path.startswith("s3://"):
            # Preserve existing base selection for ordinary unfiltered warm starts, and always prefer an
            # explicitly usable local checkpoint directory (`<load_path>/model`) over any latest pointer.
            has_direct_model = os.path.isdir(os.path.join(raw_path, "model"))
            if has_filter and not has_direct_model:
                resolved = raw_path
                if not re.search(r"/(?:iter_\d+|epoch_\d+)/?$", raw_path):
                    latest_local = os.path.join(raw_path, "checkpoints", "latest_checkpoint.txt")
                    if os.path.isfile(latest_local):
                        checkpoint_file = easy_io.load(latest_local).strip()
                        resolved = os.path.join(raw_path, "checkpoints", checkpoint_file)
                    else:
                        latest_direct = os.path.join(raw_path, "latest_checkpoint.txt")
                        if os.path.isfile(latest_direct):
                            checkpoint_file = easy_io.load(latest_direct).strip()
                            resolved = os.path.join(raw_path, checkpoint_file)
                return _canonicalize_locked_base_path(resolved)
            return raw_path

        return raw_path

    @staticmethod
    def _run_rank0_and_broadcast(fn: Callable[[], Any]) -> Any:
        """Run a metadata preflight on rank 0 and share the result (or a serializable error) across every rank."""
        if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() == 1:
            return fn()
        payload: list[Any] = [None, None]
        if dist.get_rank() == 0:
            try:
                payload[0] = fn()
            except Exception as error:  # noqa: BLE001 - serialize as primitive strings so broadcast cannot fail
                payload[1] = (type(error).__name__, str(error))
        dist.broadcast_object_list(payload, src=0)
        if payload[1] is not None:
            err_type, err_msg = payload[1]
            if err_type == "ValueError":
                raise ValueError(err_msg)
            if err_type == "FileNotFoundError":
                raise FileNotFoundError(err_msg)
            raise RuntimeError(f"{err_type}: {err_msg}")
        return payload[0]

    def _keys_to_skip_for_source(self, source: CheckpointLoadSource) -> list[str]:
        # A repair may be specific to one donor even when a continuation uses load_path.
        donor = getattr(self, "skip_keys_from_checkpoint", None)
        if not source.warm_start:
            return []
        if donor is None:
            return list(self.config_checkpoint.keys_to_skip_loading or ())
        load_bucket = (
            self.config_checkpoint.load_from_object_store.bucket if getattr(self, "load_s3_backend_key", None) else None
        )
        normalized_donor = donor.strip().rstrip("/")
        if load_bucket and not normalized_donor.startswith("s3://") and not os.path.isabs(normalized_donor):
            normalized_donor = f"s3://{load_bucket}/{normalized_donor}"
        # Preserve exact canonical donor matches (including standalone S3 paths ending in
        # /checkpoints) before falling back to job-root matching for resolved iterations.
        if _canonicalize_locked_base_path(normalized_donor) == _canonicalize_locked_base_path(
            source.path
        ) or _base_path_matches_configured_load_path(source.path, donor, load_bucket):
            return list(self.config_checkpoint.keys_to_skip_loading or ())
        return []

    def _model_save_key_filter(self) -> list[str]:
        """Substrings selecting the saved model keys; empty saves (and resumes) the whole model."""
        return _validate_model_save_key_filter(getattr(self.config_checkpoint, "model_save_key_filter", None))

    def _read_source_completion_marker(self, source: CheckpointLoadSource) -> dict[str, Any] | None:
        """Read ``COMPLETION_MARKER`` under ``source.path`` using ``source.backend_key`` if present."""
        marker = os.path.join(source.path, COMPLETION_MARKER)
        if not easy_io.exists(marker, backend_key=source.backend_key):
            return None
        content = easy_io.load(marker, file_format="json", backend_key=source.backend_key)
        return content if isinstance(content, dict) else None

    def _refuse_filtered_warm_start_source(self, source: CheckpointLoadSource) -> None:
        """Refuse to warm-start the model from a checkpoint that was saved with ``model_save_key_filter``.

        Such a checkpoint holds only the keys its filter selected. With ``strict_resume=False`` the partial load
        would leave every other model key at its initial value without an error, and a job that sets a filter
        itself would then record that checkpoint as its frozen base. The completion marker of ``source`` says
        whether it is filtered, so this does not depend on ``strict_resume``; a source without a marker, or
        whose marker records no filter, is accepted as before.
        """
        marker = self._run_rank0_and_broadcast(lambda: self._read_source_completion_marker(source))
        source_filter = marker.get("model_save_key_filter") if marker is not None else None
        if not source_filter:
            return
        recorded_base = marker.get("base_checkpoint_path") if marker is not None else None
        raise ValueError(
            f"Checkpoint {source.path} was saved with model_save_key_filter={source_filter!r}: it holds only "
            "those model keys and cannot initialize a model on its own. Point checkpoint.load_path at the full "
            f"checkpoint it was trained on (its completion marker records base_checkpoint_path={recorded_base!r})."
        )

    def _checkpoint_location(self, checkpoint_file: str) -> str:
        """The directory a save writes into: a name under ``save_dirname`` (the trainer's ``iter_*``/``epoch_*``), or a
        complete location a component-level caller chose itself -- on this checkpointer's save store. The shard
        writer, the per-rank pickles and the markers all come from that store (its credentials, its backend), so a
        complete location must match it: ``s3://`` only with ``save_to_object_store`` enabled, a local absolute path
        only without it."""
        if checkpoint_file.startswith("s3://"):
            if not self.save_to_object_store:
                raise ValueError(
                    f"{checkpoint_file!r} is an object-store location, but this checkpointer saves to the local "
                    "filesystem; enable save_to_object_store or pass a local location"
                )
            return checkpoint_file
        if os.path.isabs(checkpoint_file):
            if self.save_to_object_store:
                raise ValueError(
                    f"{checkpoint_file!r} is a local location, but this checkpointer saves to the object store "
                    f"(bucket {self.config_checkpoint.save_to_object_store.bucket}); pass an s3:// location"
                )
            return checkpoint_file
        return os.path.join(self.save_dirname, checkpoint_file)

    def _marker_backend_key(self, location: str) -> str | None:
        return self.save_s3_backend_key if location.startswith("s3://") else None

    def _write_checkpoint_marker(self, checkpoint_file: str, name: str, content: dict[str, Any]) -> None:
        location = self._checkpoint_location(checkpoint_file)
        path = os.path.join(location, name)
        backend_key = self._marker_backend_key(location)
        if backend_key is None:
            os.makedirs(os.path.dirname(path), exist_ok=True)
        easy_io.dump(content, path, file_format="json", backend_key=backend_key)

    def _remove_checkpoint_marker(self, checkpoint_file: str, name: str) -> None:
        location = self._checkpoint_location(checkpoint_file)
        path = os.path.join(location, name)
        backend_key = self._marker_backend_key(location)
        if easy_io.exists(path, backend_key=backend_key):
            easy_io.remove(path, backend_key=backend_key)

    def _reader_backend_key(self, location: str, object_store: "ObjectStoreConfig | None") -> str | None:
        """The easy_io backend for reading small files of ``location``: this checkpointer's save store, or a backend
        registered for another store's credentials when a reader names one (``object_store``)."""
        if not location.startswith("s3://"):
            return None
        if object_store is None:
            return self.save_s3_backend_key
        key = f"_ckpt_s3_reader_{hashlib.md5(f'{object_store.bucket}|{object_store.credentials}'.encode()).hexdigest()[:12]}"
        if key not in self._reader_backend_keys:
            easy_io.set_s3_backend(
                key=key, backend_args={"backend": "s3", "s3_credential_path": object_store.credentials}
            )
            self._reader_backend_keys.add(key)
        return key

    def _read_location(self, location: str, object_store: "ObjectStoreConfig | None") -> str:
        """A location to read from: a name under ``save_dirname``, or any complete location (reads may address another
        store when they name its credentials; the save-store rule of ``_checkpoint_location`` is for writes)."""
        if location.startswith("s3://") or os.path.isabs(location):
            return location
        return os.path.join(self.save_dirname, location)

    def _read_checkpoint_marker(
        self, checkpoint_file: str, name: str, *, object_store: "ObjectStoreConfig | None" = None
    ) -> dict[str, Any] | None:
        location = self._read_location(checkpoint_file, object_store)
        path = os.path.join(location, name)
        backend_key = self._reader_backend_key(location, object_store)
        if not easy_io.exists(path, backend_key=backend_key):
            return None
        content = easy_io.load(path, file_format="json", backend_key=backend_key)
        return content if isinstance(content, dict) else None

    def _recorded_components(self, source: CheckpointLoadSource) -> list[str] | None:
        """The components a checkpoint's completion marker records, or None when it has no marker.

        Raises ValueError for a damaged marker (not a non-empty list of component directory names), so the
        checkpoint counts as unusable instead of skipping the per-component checks.
        """
        marker = os.path.join(source.path, COMPLETION_MARKER)
        if not easy_io.exists(marker, backend_key=source.backend_key):
            return None
        content = easy_io.load(marker, file_format="json", backend_key=source.backend_key)
        components = content.get("components") if isinstance(content, dict) else None
        if (
            not isinstance(components, list)
            or not components
            or not all(isinstance(c, str) and c and "/" not in c for c in components)
        ):
            raise ValueError(f"{COMPLETION_MARKER} does not list the checkpoint's components: {content!r}")
        return sorted(components)

    def _dataloader_pickle_to_load(self, dataloader_dir: str, source: CheckpointLoadSource) -> str | None:
        """This rank's dataloader pickle in ``dataloader_dir``, or None when it has none to load.

        A rank at or above the world size the completion marker records did not write this save: a ``rank_<rank>.pkl``
        there is an older, larger run's leftover (the resume check ignores it too), so it is never loaded.
        """
        rank = dist.get_rank()
        saved_ranks = self._recorded_world_size(source)
        if saved_ranks is not None and rank >= saved_ranks:
            log.info(
                f"No dataloader checkpoint for rank {rank}: the save at {source.path} had {saved_ranks} ranks",
                rank0_only=False,
            )
            return None
        path = os.path.join(dataloader_dir, f"rank_{rank}.pkl")
        if not easy_io.exists(path, backend_key=source.backend_key):
            log.info(f"No dataloader checkpoint found at {path}", rank0_only=False)
            return None
        return path

    def _recorded_world_size(self, source: CheckpointLoadSource) -> int | None:
        """The number of ranks that wrote the checkpoint, from its completion marker (None: not recorded)."""
        marker = os.path.join(source.path, COMPLETION_MARKER)
        if not easy_io.exists(marker, backend_key=source.backend_key):
            return None
        value = easy_io.load(marker, file_format="json", backend_key=source.backend_key).get("world_size")
        return int(value) if isinstance(value, int) and value > 0 else None

    def _checkpoint_problem(self, source: CheckpointLoadSource, layout: list[str] | None = None) -> str | None:
        """Why the checkpoint at ``source`` cannot be resumed from, or None when it can.

        * A checkpoint the wall-clock retention started deleting (``wall_clock_deleting.json``) is never used.
        * Its components are the ones its completion marker records. Without a marker (a save that did not
          finish, or one written before the marker existed) they are ``layout`` when the caller knows the run's
          layout from another checkpoint's marker, else the standard ``model / optim / scheduler / trainer``
          (distillation: ``model``, ``trainer`` and at least one ``optim_*`` and ``scheduler_*``).
        * Every component needs its DCP ``.metadata`` (written only after all ranks wrote their shards), and every
          shard file that ``.metadata`` references must exist and reach the furthest byte it references.
        * A missing path or an unreadable marker / ``.metadata`` makes the checkpoint unusable; any other error
          (credentials, network) is raised.
        """
        key = source.backend_key
        try:
            if easy_io.exists(os.path.join(source.path, DELETING_MARKER), backend_key=key):
                return f"deletion in progress ({DELETING_MARKER})"
            if easy_io.exists(os.path.join(source.path, SAVING_MARKER), backend_key=key):
                return f"a save into this directory did not finish ({SAVING_MARKER})"
            components = self._recorded_components(source)
            if components is None:
                present = {str(n).strip("/").rsplit("/", 1)[-1] for n in easy_io.list_dir(source.path, backend_key=key)}
                present.discard("dataloader")
                if layout is not None:
                    components = list(layout)
                elif any(n.startswith(("optim_", "scheduler_")) for n in present):
                    # Distillation saves one optimizer and one scheduler per network, under the same key
                    # (optim_net + scheduler_net, optim_fake_score + scheduler_fake_score, ...), after model and
                    # trainer, optimizers first. A save killed part-way leaves an unpaired or missing key.
                    components = sorted(present)
                    optims = {n.removeprefix("optim_") for n in present if n.startswith("optim_")}
                    scheds = {n.removeprefix("scheduler_") for n in present if n.startswith("scheduler_")}
                    if not optims or optims != scheds:
                        return f"optimizer / scheduler components do not pair up (found {components})"
                    for required in ("model", "trainer"):
                        if required not in present:
                            return f"no {required} component (found {components})"
                else:
                    components = ["model", "optim", "scheduler", "trainer"]
            missing = [
                c for c in components if not easy_io.exists(os.path.join(source.path, c, ".metadata"), backend_key=key)
            ]
            if missing:
                return f"no .metadata for {missing}"
            saved_rng_ranks: set[int] = set()
            for component in components:
                part = os.path.join(source.path, component)
                metadata = self.get_storage_reader(part, source).read_metadata()
                if component == "trainer":
                    for fqn in metadata.state_dict_metadata or {}:
                        match = re.match(r"rng_state_(\d+)(?:\.|$)", str(fqn))
                        if match:
                            saved_rng_ranks.add(int(match[1]))
                needed: dict[str, int] = {}  # shard file -> furthest byte .metadata places in it
                for info in (metadata.storage_data or {}).values():
                    needed[info.relative_path] = max(needed.get(info.relative_path, 0), info.offset + info.length)
                files = {
                    str(n).rsplit("/", 1)[-1] for n in easy_io.list_dir_or_file(part, list_dir=False, backend_key=key)
                }
                lost = sorted(set(needed) - files)
                if lost:
                    return f"{component}: {len(lost)} of {len(needed)} shard files missing"
                names = sorted(needed)
                with ThreadPoolExecutor(max_workers=_SIZE_CHECK_WORKERS) as pool:
                    sizes = pool.map(lambda n: easy_io.size(os.path.join(part, n), backend_key=key), names)
                    for name, have in zip(names, sizes):
                        if have < needed[name]:
                            return f"{component}/{name}: {have} bytes, .metadata needs {needed[name]}"
            # Optional per-rank dataloader state: resume unpickles every file present, so a cut-short one is fatal.
            dataloader = os.path.join(source.path, "dataloader")
            try:
                pickles = [
                    str(n).rsplit("/", 1)[-1]
                    for n in easy_io.list_dir_or_file(dataloader, list_dir=False, backend_key=key)
                ]
            except FileNotFoundError:
                pickles = []
            if pickles:
                # Per-rank state must be there for every rank that saved: the world size the completion marker
                # records, else (older checkpoints) the ranks whose RNG state the trainer component holds.
                ranks = sorted(int(m[1]) for m in (re.fullmatch(r"rank_(\d+)\.pkl", n) for n in pickles) if m)
                recorded = self._recorded_world_size(source)
                expected = (
                    recorded
                    or len(saved_rng_ranks)  # every rank saves rng_state_<rank> into trainer/
                    or (max(ranks) + 1 if ranks else 0)
                )
                lost = sorted(set(range(expected)) - set(ranks))
                if lost:
                    return f"dataloader: no rank_*.pkl for ranks {lost[:8]} of {expected}"
                if recorded:
                    # A save with fewer ranks into a directory that held a larger run's checkpoint (replay after a
                    # fallback) leaves the higher ranks' old pickles behind. Resume never reads them, so only the
                    # ranks that wrote this save are checked.
                    pickles = [
                        n for n in pickles if not (m := re.fullmatch(r"rank_(\d+)\.pkl", n)) or int(m[1]) < recorded
                    ]
            for name in pickles:
                data = easy_io.get(os.path.join(dataloader, name), backend_key=key)
                try:  # walk the opcode stream without building any object; a cut-short stream never reaches STOP
                    for _ in pickletools.genops(data):
                        pass
                except ValueError:
                    return f"dataloader/{name} is cut short"
        except (FileNotFoundError, NotADirectoryError, KeyError, ValueError, EOFError, pickle.UnpicklingError) as error:
            return f"unreadable ({type(error).__name__}: {error})"
        return None

    def _extra_checkpoint_problem(self, source: CheckpointLoadSource) -> str | None:
        """Extra requirement a subclass places on any checkpoint (pointer target or fallback) before resuming from
        it (None: no objection)."""
        del source
        return None

    def _complete_same_job_source(self, latest_checkpoint_file: str) -> CheckpointLoadSource:
        """Pick the same-job resume checkpoint on rank 0 only and share the choice (or the error) with every rank, so
        a large job checks the checkpoint once instead of once per rank."""
        if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() == 1:
            source = self._select_complete_same_job_source(latest_checkpoint_file)
            self.resumed_checkpoint_path = source.path
            return source
        choice: list[Any] = [None]
        if dist.get_rank() == 0:
            try:
                choice[0] = self._select_complete_same_job_source(latest_checkpoint_file)
            except Exception as error:  # noqa: BLE001 - re-raised on every rank below
                choice[0] = RuntimeError(f"{type(error).__name__}: {error}")
        dist.broadcast_object_list(choice, src=0)
        if isinstance(choice[0], Exception):
            raise choice[0]
        # Retention (wall_clock_checkpoint._safe_to_delete) never deletes the checkpoint this run resumed from,
        # which after a fallback is not the one latest_checkpoint.txt names.
        self.resumed_checkpoint_path = choice[0].path
        return choice[0]

    def _select_complete_same_job_source(self, latest_checkpoint_file: str) -> CheckpointLoadSource:
        """Load source for same-job resume: the checkpoint ``latest_checkpoint.txt`` names if it can be resumed
        from, else the newest complete checkpoint of the same kind (``iter_*`` / ``epoch_*``) before it.

        ``latest_checkpoint.txt`` is only rewritten after a save has finished, so it normally names a complete
        checkpoint. It can still name an unusable one when that checkpoint lost files afterwards (a partial copy,
        a retention or cleanup job, an interrupted delete). Loading it would then fail deep inside DCP on every
        restart; falling back keeps an automatic resubmit making progress and says so in the log.
        """
        source = self._same_job_load_source(os.path.join(self.save_dirname, latest_checkpoint_file))
        try:
            layout = self._recorded_components(source)
        except (FileNotFoundError, KeyError, ValueError):
            layout = None
        problem = self._checkpoint_problem(source, layout) or self._extra_checkpoint_problem(source)
        if problem is None:
            return source
        log.warning(
            f"Checkpoint {source.path} named by latest_checkpoint.txt cannot be resumed from: {problem}. "
            "Looking for the newest complete checkpoint before it.",
            rank0_only=False,
        )
        match = _CHECKPOINT_DIR_RE.match(latest_checkpoint_file.strip("/"))
        if match is None:
            raise RuntimeError(
                f"Checkpoint {source.path} is unusable ({problem}) and its name does not allow a fallback."
            )
        kind, number = match["kind"], int(match["number"])
        candidates = []
        try:
            names = list(easy_io.list_dir(self.save_dirname, backend_key=source.backend_key))
        except FileNotFoundError:
            names = []
        for name in names:
            other = _CHECKPOINT_DIR_RE.match(str(name).strip("/").rsplit("/", 1)[-1])
            if other is not None and other["kind"] == kind and int(other["number"]) < number:
                candidates.append((int(other["number"]), other.group(0)))
        for _, name in sorted(candidates, reverse=True):
            candidate = self._same_job_load_source(os.path.join(self.save_dirname, name))
            reason = self._checkpoint_problem(candidate, layout) or self._extra_checkpoint_problem(candidate)
            if reason is None:
                log.critical(f"Resuming from {candidate.path} instead of {source.path}.", rank0_only=False)
                return candidate
            log.warning(f"Skipping {candidate.path}: {reason}.", rank0_only=False)
        raise RuntimeError(
            f"Checkpoint {source.path} named by latest_checkpoint.txt is unusable ({problem}) and none of the "
            f"{len(candidates)} earlier {kind}_* checkpoints in {self.save_dirname} is complete."
        )

    def _load_model_component(
        self,
        model: ModelStatePort,
        source: CheckpointLoadSource,
        cur_key_ckpt_full_path: str,
        storage_reader: Any,
        load_planner: Any,
        keys_to_skip_loading: list[str],
        global_rank: int,
        *,
        key_filter: list[str] | None = None,
        omitted_key_filter: list[str] | None = None,
    ) -> None:
        """Load the ``model`` component of ``source`` into ``model``.

        Preserves both the EMA-module and direct-EMA (``ema.enabled=False``) warm-start routes.
        With ``key_filter`` only model keys containing one of its substrings are read (a checkpoint
        saved with ``model_save_key_filter``); every other model key keeps its current value.
        """
        log.info("- Loading the model...")
        _model_wrapper = ModelWrapper(model)
        _state_dict = _model_wrapper.state_dict()
        if key_filter:
            _state_dict = _filter_state_dict_keys(_state_dict, key_filter)
        # EMA weights requested for a model built without the EMA module (ema.enabled=False,
        # e.g. a sample-only / evaluation read): read the checkpoint's net_ema.* straight into
        # the regular parameters instead of building an fp32 EMA copy just to copy from it.
        # Warm start only, for the same reason as the EMA->reg copy below.
        read_ema_into_reg = (
            self.config_checkpoint.load_ema_to_reg
            and source.warm_start
            and not any(k.startswith(_EMA_PREFIX) for k in _state_dict)
        )
        # Reuse metadata across warm-start pre-load checks; S3 reads download and deserialize it.
        # Keep same-job resumes (warm_start=False) free of pre-reads outside load_dcp_state_dict
        # so rank-local metadata read errors stay inside its rank-wide failure exchange.
        coord_filtered = bool(omitted_key_filter or key_filter) and dist.is_initialized()
        model_metadata = None
        delta_init = self.config_checkpoint.kv_init if source.warm_start else None
        kv_n_rep_by_fqn: dict[str, int] = {}
        delta_targets: dict[str, torch.Tensor] = {}
        preflight_error: BaseException | None = None
        try:
            model_metadata = storage_reader.read_metadata() if source.warm_start else None
            if model_metadata is not None:
                if read_ema_into_reg:
                    log.info("load_ema_to_reg: model has no net_ema; reading net_ema.* into net.* directly.")
                    _state_dict = _ema_read_targets(_state_dict)
                net = getattr(model, "net", None)
                branches = _text_scale_target_branches(_state_dict)
                if (
                    branches
                    and getattr(net, "text_value_scale_moe_gen", None) is not None
                    and not any(
                        TEXT_VALUE_SCALE_PREFIX in k and k.partition(".")[0] in branches
                        for k in model_metadata.state_dict_metadata
                    )
                    and TEXT_VALUE_SCALE_PREFIX not in keys_to_skip_loading
                ):
                    # Only an unscaled donor on the loaded branch(es) needs fresh gains and optimizer slots.
                    # A partial checkpoint must reach the planner's validation rather than be skipped.
                    keys_to_skip_loading.append(TEXT_VALUE_SCALE_PREFIX)
                if self.config_checkpoint.load_ema_to_reg:
                    # Refuse an EMA read that would leave every regular weight at an initial value
                    # (checkpoint without EMA, or every net_ema.* skipped), on both routes.
                    _check_ema_read_sources(
                        _state_dict,
                        model_metadata,
                        keys_to_skip_loading,
                        cur_key_ckpt_full_path,
                        require_every_source=False,
                    )
                _validate_kv_init(_state_dict, model_metadata, delta_init, model, keys_to_skip_loading)
                # Warm-starting a model whose gen-tower attention has more KV heads than the
                # checkpoint's (e.g. GQA -> MHA): load the old shapes, expand them below.
                kv_n_rep_by_fqn = _swap_in_checkpoint_kv_head_shapes(_state_dict, model_metadata, keys_to_skip_loading)
                delta_targets = _pop_new_kv_deltas(
                    _state_dict,
                    model_metadata,
                    kv_n_rep_by_fqn,
                    delta_init,
                    find_gen_attention_head_dim(model) if delta_init is not None else None,
                    keys_to_skip_loading,
                )
                if read_ema_into_reg:
                    # The direct route also needs every non-skipped source that DCP will actually
                    # read: a net.* weight it does not read is never reported missing below, because
                    # its key is renamed back first. Run after _pop_new_kv_deltas so conversion-
                    # initialized K/V factors are already removed from _state_dict.
                    _check_ema_read_sources(
                        _state_dict,
                        model_metadata,
                        keys_to_skip_loading,
                        cur_key_ckpt_full_path,
                        require_every_source=True,
                    )
                if omitted_key_filter:
                    # Filtered adapter training/resume omits every frozen key outside omitted_key_filter from the
                    # job's own saves. Even when strict_resume=False, require the locked base checkpoint to supply
                    # every such frozen key (after EMA remapping and K/V conversion planning).
                    copy_ema_to_reg = (
                        self.config_checkpoint.load_ema_to_reg and source.warm_start and not read_ema_into_reg
                    )
                    missing_frozen: list[str] = []
                    skipped_frozen: list[str] = []
                    for read_key in _state_dict:
                        dest_key = (
                            _to_reg_key(read_key)
                            if read_ema_into_reg and read_key.startswith(_EMA_PREFIX)
                            else read_key
                        )
                        if any(substr in dest_key for substr in omitted_key_filter):
                            continue
                        effective_source_key = (
                            _to_ema_key(read_key) if copy_ema_to_reg and read_key.startswith(_REG_PREFIX) else read_key
                        )
                        if any(skip in effective_source_key for skip in keys_to_skip_loading):
                            skipped_frozen.append(
                                f"{dest_key} (source key {effective_source_key})"
                                if effective_source_key != dest_key
                                else dest_key
                            )
                            continue
                        if effective_source_key not in model_metadata.state_dict_metadata:
                            missing_frozen.append(
                                f"{dest_key} (source key {effective_source_key})"
                                if effective_source_key != dest_key
                                else dest_key
                            )
                    if skipped_frozen:
                        skipped_frozen.sort()
                        raise ValueError(
                            f"checkpoint.keys_to_skip_loading={keys_to_skip_loading!r} skips the effective base source "
                            f"of {len(skipped_frozen)} frozen key(s) omitted by model_save_key_filter="
                            f"{omitted_key_filter!r} (e.g. {skipped_frozen[:5]})."
                        )
                    if missing_frozen:
                        missing_frozen.sort()
                        raise ValueError(
                            f"Base checkpoint {cur_key_ckpt_full_path} is missing {len(missing_frozen)} frozen model "
                            f"key(s) omitted by checkpoint.model_save_key_filter={omitted_key_filter!r} "
                            f"(e.g. {missing_frozen[:5]}). Filtered training and resume require the locked base to "
                            "supply every frozen key omitted from filtered saves, even when strict_resume=False."
                        )
                elif not key_filter and getattr(load_planner, "allow_partial_load", False):
                    # Full-model permissive warm start (strict_resume=False, no filter): keep ordinary partial
                    # warm starts allowed, but reject legacy metadata-free adapter-only checkpoints.
                    _refuse_legacy_adapter_only_checkpoint(
                        model, model_metadata.state_dict_metadata.keys(), cur_key_ckpt_full_path
                    )
        except (Exception, dcp.CheckpointException) as exc:
            if not coord_filtered:
                raise
            preflight_error = exc
        if coord_filtered:
            self._raise_if_any_rank_failed(preflight_error, "frozen base model metadata preflight")

        with _checkpoint_precision_kv_conversion(
            _state_dict,
            delta_targets,
            model_metadata,
            delta_init,
            keys_to_skip_loading,
        ):
            read_error: BaseException | None = None
            try:
                load_dcp_state_dict(
                    _state_dict,
                    storage_reader=storage_reader,
                    planner=load_planner,
                    no_dist=True,
                    dedup=self.config_checkpoint.dcp_load_dedup,
                )
            except (Exception, dcp.CheckpointException) as exc:
                if not coord_filtered or self.config_checkpoint.dcp_load_dedup:
                    raise
                read_error = exc
            if coord_filtered and not self.config_checkpoint.dcp_load_dedup:
                self._raise_if_any_rank_failed(read_error, "frozen base model read")
            _initialize_loaded_kv_deltas(
                _state_dict,
                delta_targets,
                find_gen_attention_head_dim(model) if delta_targets else None,
                delta_init,
                keys_to_skip_loading,
            )
        _expand_loaded_kv_heads(_state_dict, kv_n_rep_by_fqn, model)
        if read_ema_into_reg:
            _state_dict = _reg_keys_from_ema_read(_state_dict)
        elif self.config_checkpoint.load_ema_to_reg and source.warm_start:
            # The model has both net.* and net_ema.* submodules, so _state_dict
            # contains both sets of keys after dcp.load(). Copy EMA weights into
            # regular model weights so we can warm-start from EMA (and reset EMA
            # when load_training_state=False).
            #
            # This must only run on warm start. During regular auto-resume
            # (warm_start=False) the full training state is always reloaded, so
            # copying EMA->reg here would silently overwrite the resumed regular
            # weights with the (lagging) EMA snapshot on every restart while the
            # optimizer state still tracks the pre-copy trajectory -- corrupting
            # training in a way that depends on how often the job is preempted.
            _copy_ema_weights_to_reg(_state_dict)

        results = _model_wrapper.load_state_dict(_state_dict)
        missing_keys = list(results.missing_keys)
        if key_filter:
            # A partial load reports every model key outside the filter as missing; only filtered keys count.
            missing_keys = [k for k in missing_keys if any(s in k for s in key_filter)]
        if len(missing_keys) > 0:
            raise ValueError(f"Missing keys (not found in checkpoint): {missing_keys}")
        if len(results.unexpected_keys) > 0:
            raise ValueError(f"Unexpected keys (found in checkpoint but not in model): {results.unexpected_keys}")
        if source.warm_start:
            self._last_warm_start_kv_conversion = {
                "kv_init": dict(delta_init) if isinstance(delta_init, Mapping) else delta_init,
                "expanded_kv_heads": bool(kv_n_rep_by_fqn),
                "initialized_kv_deltas": bool(delta_targets),
            }

    @timer("checkpoint loading")
    def load(
        self,
        model: ModelStatePort,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
        grad_scaler: torch.amp.GradScaler | None = None,
        *,
        on_data_state_loaded: Callable[[int], None] | None = None,
    ) -> int:
        if self.callbacks is not None:
            self.callbacks.on_load_checkpoint_start(model)

        resume_keys, source = self.keys_to_resume_during_load()
        # A model that preflighted weights before materialization can bind that
        # decision to the actual selection and recheck it after all reads.
        guard = getattr(model, "checkpoint_load_guard", None)
        if guard is not None:
            guard.validate_load(self, source, resume_keys, model, optimizer)
        # Opt-in overlap restores the real resume position and sampler cursor
        # before starting workers. Never infer an iteration from a checkpoint path.
        resume_keys = sorted(
            resume_keys,
            key=lambda key: (
                (key not in {"trainer", "dataloader"}, key) if on_data_state_loaded is not None else (False, key)
            ),
        )
        data_startup_pending = on_data_state_loaded
        loaded_trainer_state: dict[str, Any] = {}
        log.critical(f"Resuming ckpt {source} with keys: {resume_keys}")

        iteration = 0
        global_rank = dist.get_rank() if dist.is_initialized() else 0

        if source is not None:
            self._check_checkpoint_exists(source)

            # The model is loaded before optim. Keep donor-only exclusions in sync across
            # both components without mutating the job config or changing same-job resumes.
            keys_to_skip_loading = self._keys_to_skip_for_source(source)
            for key in resume_keys:
                if key not in {"trainer", "dataloader"} and data_startup_pending is not None:
                    log.info(f"Checkpoint data state restored at iteration {iteration}; starting batch prefetch.")
                    data_startup_pending(iteration)
                    data_startup_pending = None
                dist.barrier()

                cur_key_ckpt_full_path = os.path.join(source.path, key)
                log.critical(f"Start loading checkpoint from {cur_key_ckpt_full_path}")

                storage_reader = self.get_storage_reader(cur_key_ckpt_full_path, source)
                strict_resume = self.config_checkpoint.strict_resume

                # Dedup-load context: when enabled, replicated state is read by a single rank and
                # broadcast over the device mesh instead of being read redundantly by every rank. The
                # per-tensor replicate group is derived from each DTensor's own mesh (see
                # _broadcast_state_dict). Applied only to the "model" and "optim" components
                # (the bulk of the data); the per-rank-unique "dataloader" state and
                # "trainer" RNG and the tiny "scheduler" state stay on the normal read-everywhere path.
                if key in ("model", "optim"):
                    load_planner = CustomLoadPlanner(
                        allow_partial_load=not strict_resume,
                        keys_to_skip_loading=keys_to_skip_loading,
                        dedup=self.config_checkpoint.dcp_load_dedup,
                        global_rank=global_rank,
                        require_kv_deltas=(key == "model" and not source.warm_start),
                    )
                else:
                    load_planner = SafeLoadPlanner(allow_partial_load=not strict_resume)

                if key == "model":
                    model_key_filter = self._model_save_key_filter()
                    if source.warm_start:
                        self._refuse_filtered_warm_start_source(source)
                        base_fingerprint_before: str | None = None
                        base_fs_stamp_before: tuple[Any, ...] | None = None
                        if model_key_filter:
                            model_keys_preview = list(ModelWrapper(model).state_dict().keys())
                            has_ema_module = any(k.startswith(_EMA_PREFIX) for k in model_keys_preview)
                            _validate_skip_keys_covered_by_filter(
                                model_keys_preview,
                                keys_to_skip_loading,
                                model_key_filter,
                                read_ema_into_reg=(self.config_checkpoint.load_ema_to_reg and not has_ema_module),
                                copy_ema_to_reg=(self.config_checkpoint.load_ema_to_reg and has_ema_module),
                            )

                            def _check_and_fingerprint_warm_start_base() -> tuple[str, tuple[Any, ...] | None]:
                                assert_dcp_checkpoint_not_in_flight(source.path, backend_key=source.backend_key)
                                return (
                                    compute_dcp_checkpoint_fingerprint(
                                        source.path, backend_key=source.backend_key, model_dir=cur_key_ckpt_full_path
                                    ),
                                    _local_dcp_fs_stamp(source.path, model_dir=cur_key_ckpt_full_path),
                                )

                            base_fingerprint_before, base_fs_stamp_before = self._run_rank0_and_broadcast(
                                _check_and_fingerprint_warm_start_base
                            )
                        self._load_model_component(
                            model,
                            source,
                            cur_key_ckpt_full_path,
                            storage_reader,
                            load_planner,
                            keys_to_skip_loading,
                            global_rank,
                            omitted_key_filter=model_key_filter or None,
                        )
                        if model_key_filter:
                            if dist.is_initialized():
                                dist.barrier()

                            def _confirm_warm_start_base_unchanged() -> str:
                                assert_dcp_checkpoint_not_in_flight(source.path, backend_key=source.backend_key)
                                after_fp = compute_dcp_checkpoint_fingerprint(
                                    source.path, backend_key=source.backend_key, model_dir=cur_key_ckpt_full_path
                                )
                                after_stamp = _local_dcp_fs_stamp(source.path, model_dir=cur_key_ckpt_full_path)
                                if after_fp != base_fingerprint_before or after_stamp != base_fs_stamp_before:
                                    raise RuntimeError(
                                        f"Frozen base checkpoint {source.path!r} changed during load "
                                        f"(before={base_fingerprint_before!r}, after={after_fp!r})."
                                    )
                                return after_fp

                            confirmed_fp = self._run_rank0_and_broadcast(_confirm_warm_start_base_unchanged)
                            self._locked_base_checkpoint_path = _canonicalize_locked_base_path(source.path)
                            self._locked_base_checkpoint_fingerprint = confirmed_fp
                            self._locked_base_kv_conversion = self._last_warm_start_kv_conversion
                    else:

                        def _preflight_same_job_resume() -> tuple[dict[str, Any] | None, list[str] | None, str | None]:
                            m = self._read_source_completion_marker(source)
                            raw_f = m.get("model_save_key_filter") if m is not None else None
                            m_filter = _validate_model_save_key_filter(raw_f)
                            keys: list[str] | None = None
                            if not m_filter and (model_key_filter or not strict_resume):
                                keys = list(storage_reader.read_metadata().state_dict_metadata.keys())
                            fallback_base: str | None = None
                            if (m_filter or model_key_filter) and (m is None or "base_checkpoint_path" not in m):
                                if self.load_path:
                                    fallback_base = self._resolve_warm_start_path()
                            return m, keys, fallback_base

                        marker, legacy_ckpt_model_keys, resolved_fallback_base = self._run_rank0_and_broadcast(
                            _preflight_same_job_resume
                        )
                        raw_marker_filter = marker.get("model_save_key_filter") if marker is not None else None
                        marker_filter = _validate_model_save_key_filter(raw_marker_filter)

                        def _resolve_and_validate_marker_base() -> str:
                            if not self.load_path:
                                raise ValueError("checkpoint.model_save_key_filter requires checkpoint.load_path.")
                            if marker is not None and "base_load_ema_to_reg" in marker:
                                recorded_base_ema = marker["base_load_ema_to_reg"]
                                if not isinstance(recorded_base_ema, bool):
                                    raise ValueError(
                                        f"Checkpoint {source.path} has malformed base_load_ema_to_reg="
                                        f"{recorded_base_ema!r}."
                                    )
                                if recorded_base_ema != bool(self.config_checkpoint.load_ema_to_reg):
                                    raise ValueError(
                                        f"Checkpoint {source.path} was saved with "
                                        f"base_load_ema_to_reg={recorded_base_ema}, but current config has "
                                        f"load_ema_to_reg={bool(self.config_checkpoint.load_ema_to_reg)}."
                                    )
                            if marker is not None and "base_kv_conversion" in marker:
                                recorded_kv = marker["base_kv_conversion"]
                                if not isinstance(recorded_kv, dict):
                                    raise ValueError(
                                        f"Checkpoint {source.path} has malformed base_kv_conversion={recorded_kv!r}."
                                    )
                                current_kv_init = (
                                    dict(self.config_checkpoint.kv_init)
                                    if isinstance(self.config_checkpoint.kv_init, Mapping)
                                    else self.config_checkpoint.kv_init
                                )
                                if recorded_kv.get("kv_init") != current_kv_init:
                                    raise ValueError(
                                        f"Checkpoint {source.path} was saved with kv_init={recorded_kv.get('kv_init')!r}, "
                                        f"but current config has checkpoint.kv_init={current_kv_init!r}."
                                    )
                            if marker is not None and "base_checkpoint_path" in marker:
                                marker_base = marker["base_checkpoint_path"]
                                if not isinstance(marker_base, str) or not marker_base.strip():
                                    raise ValueError(
                                        f"Checkpoint {source.path} has malformed base_checkpoint_path={marker_base!r}."
                                    )
                                load_bucket = (
                                    self.config_checkpoint.load_from_object_store.bucket
                                    if self.load_s3_backend_key
                                    else None
                                )
                                if not _base_path_matches_configured_load_path(
                                    marker_base, str(self.load_path), load_bucket
                                ):
                                    raise ValueError(
                                        f"Checkpoint {source.path} locks base_checkpoint_path={marker_base!r}, "
                                        f"which does not match configured checkpoint.load_path={self.load_path!r}."
                                    )
                                # Use the locked base iteration directly without re-reading base latest_checkpoint.txt.
                                return _canonicalize_locked_base_path(marker_base)
                            if resolved_fallback_base is None:
                                raise ValueError("checkpoint.model_save_key_filter requires checkpoint.load_path.")
                            return resolved_fallback_base

                        resolved_base_for_resume: str | None = None
                        if marker_filter:
                            # The checkpoint's completion marker records the filter it was saved with.
                            # Reject filter deletion or mismatch even when strict_resume=False so a filtered
                            # checkpoint can never be silently loaded as a full model with uninitialized base weights.
                            if not model_key_filter or sorted(model_key_filter) != sorted(marker_filter):
                                raise ValueError(
                                    f"Checkpoint {source.path} was saved with model_save_key_filter={marker_filter!r}, "
                                    f"but current config has model_save_key_filter={model_key_filter!r}."
                                )
                            resolved_base_for_resume = _resolve_and_validate_marker_base()
                        elif model_key_filter:
                            # The config sets a filter, but the completion marker records none.
                            # Inspect the model DCP metadata keys to distinguish a full checkpoint (reject) from
                            # a checkpoint that holds only filtered keys although its marker does not record a
                            # filter (warn, then the next save records the filter and the base).
                            ckpt_model_keys = legacy_ckpt_model_keys or []
                            non_filtered = [
                                k for k in ckpt_model_keys if not any(substr in k for substr in model_key_filter)
                            ]
                            if non_filtered:
                                raise ValueError(
                                    f"Checkpoint {source.path} contains {len(non_filtered)} non-filtered model keys "
                                    f"(e.g. {sorted(non_filtered)[:5]}), so enabling "
                                    f"checkpoint.model_save_key_filter={model_key_filter!r} mid-run would discard "
                                    "those trained weights and revert them to load_path."
                                )
                            log.warning(
                                f"Resuming filtered checkpoint {source.path} without model_save_key_filter marker "
                                "metadata; restoring base from checkpoint.load_path and locking it on the next save."
                            )
                            resolved_base_for_resume = _resolve_and_validate_marker_base()
                        elif not strict_resume and legacy_ckpt_model_keys is not None:
                            # Dropping model_save_key_filter on a legacy metadata-free adapter-only checkpoint
                            # with strict_resume=False must not silently leave frozen weights at initial values.
                            _refuse_legacy_adapter_only_checkpoint(
                                model, legacy_ckpt_model_keys, cur_key_ckpt_full_path
                            )

                        if resolved_base_for_resume is not None:
                            net_module = getattr(model, "net", model)
                            if (marker is not None and "lora_metadata" in marker) or (
                                extract_lora_metadata(net_module) is not None
                            ):
                                from cosmos_framework.checkpoint.lora_overlay import (
                                    validate_overlay_lora_metadata,
                                )

                                validate_overlay_lora_metadata(net_module, marker, checkpoint_path=source.path)
                            base_source = self._warm_start_load_source(resolved_base_for_resume)
                            base_keys_to_skip = self._keys_to_skip_for_source(base_source)
                            model_keys_preview = list(ModelWrapper(model).state_dict().keys())
                            has_ema_module = any(k.startswith(_EMA_PREFIX) for k in model_keys_preview)
                            _validate_skip_keys_covered_by_filter(
                                model_keys_preview,
                                base_keys_to_skip,
                                model_key_filter,
                                read_ema_into_reg=(self.config_checkpoint.load_ema_to_reg and not has_ema_module),
                                copy_ema_to_reg=(self.config_checkpoint.load_ema_to_reg and has_ema_module),
                            )
                            self._refuse_filtered_warm_start_source(base_source)
                            base_path = os.path.join(base_source.path, "model")

                            def _check_and_fingerprint_resume_base() -> tuple[str, tuple[Any, ...] | None]:
                                assert_dcp_checkpoint_not_in_flight(
                                    base_source.path, backend_key=base_source.backend_key
                                )
                                return (
                                    compute_dcp_checkpoint_fingerprint(
                                        base_source.path, backend_key=base_source.backend_key, model_dir=base_path
                                    ),
                                    _local_dcp_fs_stamp(base_source.path, model_dir=base_path),
                                )

                            live_base_fp, live_base_stamp = self._run_rank0_and_broadcast(
                                _check_and_fingerprint_resume_base
                            )
                            if marker is not None and "base_checkpoint_fingerprint" in marker:
                                recorded_base_fp = marker["base_checkpoint_fingerprint"]
                                if not isinstance(recorded_base_fp, str) or not recorded_base_fp.strip():
                                    raise ValueError(
                                        f"Checkpoint {source.path} has malformed base_checkpoint_fingerprint="
                                        f"{recorded_base_fp!r}."
                                    )
                                if live_base_fp != recorded_base_fp:
                                    raise ValueError(
                                        f"Frozen base checkpoint at {base_source.path!r} changed since filtered "
                                        f"checkpoint {source.path!r} was saved: recorded "
                                        f"base_checkpoint_fingerprint={recorded_base_fp!r}, current={live_base_fp!r}."
                                    )

                            log.critical(f"Restoring the frozen base from {base_source} before the saved keys")
                            self._load_model_component(
                                model,
                                base_source,
                                base_path,
                                self.get_storage_reader(base_path, base_source),
                                CustomLoadPlanner(
                                    allow_partial_load=not strict_resume,
                                    keys_to_skip_loading=base_keys_to_skip,
                                    dedup=self.config_checkpoint.dcp_load_dedup,
                                    global_rank=global_rank,
                                ),
                                base_keys_to_skip,
                                global_rank,
                                omitted_key_filter=model_key_filter,
                            )
                            if marker is not None and "base_kv_conversion" in marker:
                                recorded_kv = marker["base_kv_conversion"]
                                replayed_kv = self._last_warm_start_kv_conversion or {}
                                for kv_field in ("kv_init", "expanded_kv_heads", "initialized_kv_deltas"):
                                    if kv_field in recorded_kv and recorded_kv[kv_field] != replayed_kv.get(kv_field):
                                        raise ValueError(
                                            f"Checkpoint {source.path} recorded base_kv_conversion.{kv_field}="
                                            f"{recorded_kv[kv_field]!r}, but base replay produced "
                                            f"{replayed_kv.get(kv_field)!r}."
                                        )
                            if dist.is_initialized():
                                dist.barrier()

                            def _confirm_resume_base_unchanged() -> str:
                                assert_dcp_checkpoint_not_in_flight(
                                    base_source.path, backend_key=base_source.backend_key
                                )
                                after_fp = compute_dcp_checkpoint_fingerprint(
                                    base_source.path, backend_key=base_source.backend_key, model_dir=base_path
                                )
                                after_stamp = _local_dcp_fs_stamp(base_source.path, model_dir=base_path)
                                if after_fp != live_base_fp or after_stamp != live_base_stamp:
                                    raise RuntimeError(
                                        f"Frozen base checkpoint {base_source.path!r} changed during resume load "
                                        f"(before={live_base_fp!r}, after={after_fp!r})."
                                    )
                                return after_fp

                            confirmed_resume_fp = self._run_rank0_and_broadcast(_confirm_resume_base_unchanged)
                            self._locked_base_checkpoint_path = _canonicalize_locked_base_path(resolved_base_for_resume)
                            self._locked_base_checkpoint_fingerprint = confirmed_resume_fp
                            self._locked_base_kv_conversion = self._last_warm_start_kv_conversion
                            if dist.is_initialized():
                                dist.barrier()
                            filtered_load_planner = CustomLoadPlanner(
                                allow_partial_load=False,
                                keys_to_skip_loading=[],
                                dedup=self.config_checkpoint.dcp_load_dedup,
                                global_rank=global_rank,
                                require_kv_deltas=True,
                            )
                            self._load_model_component(
                                model,
                                source,
                                cur_key_ckpt_full_path,
                                storage_reader,
                                filtered_load_planner,
                                [],
                                global_rank,
                                key_filter=model_key_filter,
                            )
                        else:
                            self._load_model_component(
                                model,
                                source,
                                cur_key_ckpt_full_path,
                                storage_reader,
                                load_planner,
                                keys_to_skip_loading,
                                global_rank,
                                key_filter=None,
                            )

                elif key == "optim":
                    log.info("- Loading the optimizer...")
                    _state_dict = optimizer.state_dict()
                    _prepare_optimizer_state_dict_for_load(
                        optimizer,
                        _state_dict,
                        storage_reader.read_metadata().state_dict_metadata.keys(),
                    )
                    load_dcp_state_dict(
                        _state_dict,
                        storage_reader=storage_reader,
                        planner=load_planner,
                        no_dist=True,
                        dedup=self.config_checkpoint.dcp_load_dedup,
                    )
                    optimizer.load_state_dict(_state_dict)

                elif key == "scheduler":
                    log.info("- Loading the scheduler...")
                    _state_dict = scheduler.state_dict()
                    dcp.load(
                        _state_dict,
                        storage_reader=storage_reader,
                        planner=load_planner,
                        no_dist=True,
                    )
                    scheduler.load_state_dict(_state_dict)

                elif key == "trainer":
                    log.info("- Loading the trainer...")

                    # Use rank-specific key for RNG state to support correct per-rank restoration
                    rng_key = f"rng_state_{dist.get_rank()}"
                    _state_dict = {
                        "grad_scaler": grad_scaler.state_dict(),
                        "iteration": iteration,
                    }
                    # Check if rng_key exists in checkpoint metadata to avoid failure with strict_resume=True
                    metadata = storage_reader.read_metadata()
                    rng_key_exists = any(
                        k.startswith(f"{rng_key}.") or k == rng_key for k in metadata.state_dict_metadata.keys()
                    )
                    if rng_key_exists:
                        _state_dict[rng_key] = get_rand_state_dict()
                    if "dataset_exposure" in metadata.state_dict_metadata:
                        _state_dict["dataset_exposure"] = ""
                    # Callbacks can add their own top-level leaves to the trainer state in on_save_checkpoint (for
                    # example OfflineKDMetrics saves the KD settings as a JSON string under "offline_kd"). dcp.load only
                    # reads the keys present in _state_dict, so without this loop such a leaf is never read back and the
                    # callback's on_load_checkpoint does not get it (the KD resume check would see no saved settings).
                    # Request every top-level non-tensor leaf in the checkpoint: dotted names belong to the entries
                    # above, and each rank restores only its own rng_state_<rank> (handled above).
                    for name, leaf in metadata.state_dict_metadata.items():
                        if (
                            isinstance(leaf, BytesStorageMetadata)
                            and "." not in name
                            and not name.startswith("rng_state_")
                        ):
                            _state_dict.setdefault(name, "")

                    dcp.load(
                        _state_dict,
                        storage_reader=storage_reader,
                        planner=load_planner,
                        no_dist=True,
                    )
                    grad_scaler.load_state_dict(_state_dict["grad_scaler"])
                    iteration = _state_dict["iteration"]
                    loaded_trainer_state = _state_dict
                    if rng_key_exists:
                        restore_rand_state(_state_dict[rng_key], cur_key_ckpt_full_path, rng_key)

                elif key == "dataloader":
                    if not easy_io.exists(cur_key_ckpt_full_path, backend_key=source.backend_key):
                        log.info(
                            f"Checkpoint {cur_key_ckpt_full_path} does not exist, skip loading dataloader.",
                            rank0_only=False,
                        )
                        continue

                    dataloader_pkl_path = self._dataloader_pickle_to_load(cur_key_ckpt_full_path, source)
                    if dataloader_pkl_path is None:
                        # A rank this save did not write (more ranks now): a saved rank's state, when the handler
                        # accepts one (``accepts_other_rank_state``); any other handler starts the rank from scratch.
                        rank = dist.get_rank()
                        dataloader_pkl_path = self._other_rank_dataloader_state(cur_key_ckpt_full_path, rank, source)
                        if dataloader_pkl_path is None:
                            log.info(f"No dataloader checkpoint found for rank {rank}", rank0_only=False)
                            continue

                    log.info(f"- Loading the dataloader {cur_key_ckpt_full_path}...", rank0_only=False)
                    _state_dict = self._load_pkl(dataloader_pkl_path, source.backend_key)
                    dataloader_wrapper = _DataloaderWrapper(self.callbacks)
                    if dataloader_wrapper.has_state():
                        dataloader_wrapper.load_state_dict(_state_dict)

                else:
                    raise ValueError(f"Invalid key: {key}. not support to resume.")

            if guard is not None:
                guard.check_version()
            if self.callbacks is not None and resume_keys:
                # Restore callback-owned trainer state only when the trainer component was resumed.
                self.callbacks.on_load_checkpoint(model, state_dict=loaded_trainer_state)
            log.info(f"Loaded checkpoint from {source} in iteration {iteration}")

        else:
            log.info("Training from scratch.")

        if data_startup_pending is not None:
            data_startup_pending(iteration)
        torch.cuda.empty_cache()

        if self.callbacks is not None:
            self.callbacks.on_load_checkpoint_end(
                model, iteration=iteration, checkpoint_path=None if source is None else source.path
            )
        return iteration

    def _checkpoint_async(self, checkpoint_file: str, state_dict: dict[str, tuple[Any, str]]) -> None:
        if self.async_mode == AsyncMode.ASYNC_WITH_PINNED_MEM:
            self._checkpoint_async_with_pinned_memory(checkpoint_file, state_dict)
            return
        assert self.async_mode == AsyncMode.ASYNC_WITH_SSD
        error: Exception | None = None
        try:
            if self.ssd_stager is None:
                assert self.config_checkpoint.dcp_staging_dir is not None
                self.ssd_stager = SSDStager(
                    self.config_checkpoint.dcp_staging_dir,
                    int(os.environ["LOCAL_RANK"]),
                    self.config_checkpoint.dcp_staging_chunk_bytes,
                )
            # State aliases live model/optimizer buffers. Finish the full disk snapshot
            # before training can mutate any of them, including updates on a caller stream.
            self.staging_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.staging_stream):
                self.ssd_snapshot = self.ssd_stager.stage(state_dict)
        except Exception as exc:
            error = exc
            log.error(f"SSD checkpoint staging failed: {exc}", rank0_only=False)
        # All ranks reach save together. Do not enqueue a partial distributed snapshot
        # when one node runs out of disk or fails to copy a tensor.
        failed = torch.tensor(int(error is not None), device=torch.cuda.current_device())  # []
        dist.all_reduce(failed, op=dist.ReduceOp.MAX)
        if failed.item():
            if self.ssd_snapshot is not None:
                self.ssd_snapshot.cleanup()
                self.ssd_snapshot = None
            raise RuntimeError("SSD checkpoint staging failed on at least one rank.") from error
        self._enqueue_save(self.ssd_snapshot, checkpoint_file)
        self.checkpoint_in_progress = True
        log.info(f"Staged immutable SSD checkpoint and submitted background upload: {checkpoint_file}")

    def _enqueue_save(self, staged: Any, checkpoint_file: str) -> None:
        """Hand a staged save to the background writer: the trainer's bare tuple, or a :class:`ComponentSaveJob` when
        :meth:`save_components` set the iteration and latest-pointer hints for this save, or when a filtered save
        attached completion metadata (``model_save_key_filter``) that the bare tuple cannot carry."""
        hints = getattr(self, "_component_save_hints", None)
        completion_metadata = getattr(self, "_pending_completion_metadata", None)
        if hints is None and completion_metadata is None:
            self.mp_queue_send.put_nowait((staged, checkpoint_file))
            return
        if hints is None:
            staged_state = staged.state if isinstance(staged, SSDSnapshot) else staged
            iteration = staged_state["trainer"][0]["iteration"]
            self.mp_queue_send.put_nowait(
                ComponentSaveJob(
                    staged,
                    checkpoint_file,
                    iteration,
                    update_latest=True,
                    pickled_keys=("dataloader",),
                    completion_metadata=completion_metadata,
                )
            )
            return
        iteration, update_latest, pickled_keys = hints
        self.mp_queue_send.put_nowait(
            ComponentSaveJob(
                staged,
                checkpoint_file,
                iteration,
                update_latest,
                tuple(pickled_keys),
                completion_metadata=completion_metadata,
            )
        )

    def _checkpoint_async_with_pinned_memory(
        self, checkpoint_file: str, state_dict: Dict[str, Tuple[Any, str]]
    ) -> None:
        assert self.async_mode == AsyncMode.ASYNC_WITH_PINNED_MEM, "Async mode must be AsyncMode.ASYNC_WITH_PINNED_MEM"

        from torch.distributed._state_dict_utils import _copy_state_dict, _create_cpu_state_dict

        if self.cpu_offload_state_dict is not None:
            # The pinned template is allocated from the first save and reused; PyTorch's copier requires an identical
            # container structure. A component-level caller can change it between saves (a model-only cadence save
            # followed by a full emergency save, lazily created optimizer state), so rebuild rather than fail the
            # save that matters most. The previous async save has been joined by the caller, so nothing in flight
            # references the old buffer.
            mismatch = checkpoint_structure_mismatch(state_dict, self.cpu_offload_state_dict)
            if mismatch is not None:
                log.warning(
                    f"Rebuilding the async checkpoint staging memory because its state structure changed: {mismatch}"
                )
                self.cpu_offload_state_dict = None
        if self.cpu_offload_state_dict is None:
            _check_staging_shared_memory(state_dict)
            log.info(f"Preparing the CPU memory for staging")
            self.cpu_offload_state_dict = _create_cpu_state_dict(state_dict, pin_memory=True, share_memory=True)

        log.info(f"Staging the state_dict in CPU memory")
        # State tensors alias live parameters and optimizer buffers. Wait for
        # their updates on the caller's stream before copying the snapshot.
        self.staging_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.staging_stream):
            self.cpu_offload_state_dict = _copy_state_dict(
                state_dict,
                self.cpu_offload_state_dict,
                non_blocking=True,
            )
            self.staging_ckpt_file = checkpoint_file

        self.staging_stream.synchronize()
        log.info(f"Staging the state_dict in CPU memory completed")

        self._enqueue_save(self.cpu_offload_state_dict, self.staging_ckpt_file)
        self.checkpoint_in_progress = True
        log.info(f"Submitted checkpoint to background process")

    def _report_save_result(self, save_done: SaveDone) -> bool:
        """Hand a finished background save to the callbacks, and report whether it succeeded.

        Clearing ``checkpoint_in_progress`` here is what makes the two paths that can pick up
        a result interchangeable: whichever of :meth:`poll_async_save` and
        :meth:`_wait_for_previous_async_checkpoint` reaches the queue first consumes the
        result and dispatches it, and the other then has nothing left to do.
        """
        log.info(f"Received checkpoint save result: {save_done}")
        if self.ssd_snapshot is not None:
            self.ssd_snapshot.cleanup()
            self.ssd_snapshot = None

        if save_done.succeeded and self._pending_checkpoint_name is not None:
            self.last_saved_checkpoint_name = self._pending_checkpoint_name
        if self.callbacks is not None and save_done.succeeded:
            self.callbacks.on_save_checkpoint_success(
                iteration=save_done.iteration, elapsed_time=save_done.elapsed_time
            )
        self._notify_save_complete(save_done)
        self.checkpoint_in_progress = False
        return save_done.succeeded

    def _notify_save_complete(self, save_done: SaveDone) -> None:
        """Deliver a finished save's receipt to ``on_save_complete``, when a caller installed one."""
        notify = getattr(self, "on_save_complete", None)
        if notify is not None:
            notify(save_done)

    def poll_async_save(self) -> None:
        """Confirm a background save that has already finished, without waiting for one that has not.

        A save is only confirmed once its result is taken off the queue, and that is what
        dispatches ``on_save_checkpoint_success`` -- which drives OneLogger's
        ``train_iterations_productive_end`` and lets wall-clock retention advance. Left to
        :meth:`_wait_for_previous_async_checkpoint` alone, the confirmation waits for the
        *next* save to drain this one, or for :meth:`finalize` on a graceful exit. A job
        killed abnormally in between -- preemption, cancellation, timeout, node failure --
        therefore threw away credit for a checkpoint that had been durable on disk for as
        long as the gap between saves. One job wrote iteration 58500 successfully at
        10:52:04 and was preempted at 11:32:56 having reached 58856, yet still reported
        58000 as its last productive iteration.

        Polling once per optimizer step narrows that window to the write itself plus one
        iteration.

        Unlike the blocking wait, this never adjudicates a result that has not arrived: an
        empty queue means the write is still running, and a queue that cannot be read is
        left to the blocking wait at the next save, which has the timeout needed to tell a
        slow save from a dead background process.

        Nor does it ever end the job -- only success is acted on here. Every rank runs its
        own background writer and reads its own queue, so a failed save surfaces at a
        different step on each rank, and a rank that raised while its peers were still
        writing would drop out of the next collective and hang them rather than bring the
        job down coherently. The writers' own process group tolerates a stalled save for
        ``BACKGROUND_SAVE_TIMEOUT``, so the spread between two ranks' results can be most
        of an hour. A failure is therefore logged here for promptness and left in
        ``deferred_save_failure`` for :meth:`_wait_for_previous_async_checkpoint`, which
        every rank reaches together at the next save or at :meth:`finalize` -- the same
        place, and the same iteration, as before this poll existed.
        """
        if (
            self.async_mode == AsyncMode.DISABLED
            or not self.checkpoint_in_progress
            or self.deferred_save_failure is not None
        ):
            return

        try:
            save_done: SaveDone = self.mp_queue_recv.get_nowait()
        except queue.Empty:
            return
        except Exception as e:
            log.error(f"Error polling for checkpoint save result: {e}", rank0_only=False)
            return

        if save_done.succeeded:
            self._report_save_result(save_done)
            return

        # Leaving ``checkpoint_in_progress`` set is what keeps the blocking wait engaged, so
        # the verdict is still reached -- just where all ranks reach it at once.
        log.error(
            f"Checkpoint save failed in the background process: {save_done}. "
            f"Training will stop at the next checkpoint milestone.",
            rank0_only=False,
        )
        self.deferred_save_failure = save_done

    def _wait_for_previous_async_checkpoint(self) -> None:
        """
        Gets the results of previously submitted checkpoints.
        Pass them to callbacks if checkpoint succeeded.

        Also the single place a failed save is allowed to stop the job, because every rank
        arrives here at the same iteration; :meth:`poll_async_save` defers failures it
        picked up mid-step rather than raising off-step.
        """
        assert self.async_mode != AsyncMode.DISABLED, "Async checkpointing must be enabled"

        if not self.checkpoint_in_progress:
            return

        success = False
        try:
            if self.deferred_save_failure is not None:
                save_done: SaveDone = self.deferred_save_failure
                self.deferred_save_failure = None
            else:
                log.info(f"Waiting for checkpoint save result")

                # Bounded so the main process never blocks indefinitely. Kept above
                # BACKGROUND_SAVE_TIMEOUT so the background process reports the real failure first.
                save_done = self.mp_queue_recv.get(timeout=SAVE_RESULT_TIMEOUT.total_seconds())

            success = self._report_save_result(save_done)

        except Exception as e:
            log.error(f"Error waiting for checkpoint save result: {e}", rank0_only=False)

        if not success:
            # Terminate training execution upon a failed checkpoint save attempt.
            # A failure at this stage typically indicates a non-recoverable system error.
            # Continuing execution would result in subsequent persistent failures and
            # unnecessary waste of GPU resources.
            raise RuntimeError("Previous checkpoint save failed. Exiting...")

    def get_storage_writer(self, checkpoint_path: str) -> Union[S3StorageWriter, FileSystemWriter]:
        # PyTorch's copy-ahead loader otherwise opens a CUDA stream even for staged CPU tensors.
        cpu_writer = (
            dist.is_initialized() and dist.get_backend() == dist.Backend.GLOO
        ) or not torch.cuda.is_initialized()
        writer_kwargs: dict[str, Any] = {"per_thread_copy_ahead": 0} if cpu_writer else {}
        if self.save_to_object_store:
            return S3StorageWriter(
                credential_path=self.config_checkpoint.save_to_object_store.credentials,
                path=checkpoint_path,
                enable_gcs_patch_in_boto3=self.config_checkpoint.enable_gcs_patch_in_boto3,
                **writer_kwargs,
            )
        return FileSystemWriter(path=checkpoint_path, **writer_kwargs)

    def get_storage_reader(
        self,
        checkpoint_path: str,
        source: CheckpointLoadSource,
    ) -> Union[S3StorageReader, FileSystemReader]:
        if source.uses_object_store:
            return S3StorageReader(
                credential_path=source.object_store.credentials,
                path=checkpoint_path,
                enable_gcs_patch_in_boto3=self.config_checkpoint.enable_gcs_patch_in_boto3,
            )
        return FileSystemReader(checkpoint_path)

    def _other_rank_dataloader_state(self, directory: str, rank: int, source: CheckpointLoadSource) -> str | None:
        """For a rank added since the checkpoint (more ranks now): a saved rank's state, if the handler accepts one.

        Only a handler with ``accepts_other_rank_state`` (one that can resume approximately from
        that rank's progress) gets one; any other handler starts the new rank from scratch as before.
        """
        handler = getattr(_DataloaderWrapper(self.callbacks), "_callback", None)
        if not getattr(handler, "accepts_other_rank_state", False):
            return None
        first = os.path.join(directory, "rank_0.pkl")
        if not easy_io.exists(first, backend_key=source.backend_key):
            return None
        saved_world_size = int(self._load_pkl(first, source.backend_key).get("world_size", 1))
        path = os.path.join(directory, f"rank_{rank % max(saved_world_size, 1)}.pkl")
        log.info(f"Dataloader state of a new rank {rank}: resuming approximately from {path}", rank0_only=False)
        return path if easy_io.exists(path, backend_key=source.backend_key) else None

    @staticmethod
    def _raise_if_any_rank_failed(error: BaseException | None, context: str) -> None:
        """Agree across ranks on a rank-local outcome; raise on every rank when any rank failed.

        Mirrors the SSD staging check: the flag travels on the process group's device (a NCCL group needs a CUDA
        tensor, while a Gloo group -- including the spawned background save process -- keeps the flag on CPU so it
        does not initialize a CUDA context on a GPU already filled by training), and a single process just re-raises
        its own error.
        """
        if dist.is_initialized():
            device = torch.cuda.current_device() if dist.get_backend() == dist.Backend.NCCL else "cpu"
            failed = torch.tensor(int(error is not None), device=device)  # []
            dist.all_reduce(failed, op=dist.ReduceOp.MAX)
            if failed.item():
                raise RuntimeError(f"{context} failed on at least one rank") from error
            return
        if error is not None:
            raise RuntimeError(f"{context} failed") from error

    def _save_as_pkl(self, obj: Any, output_dir: str) -> None:
        """Save per-rank Python checkpoint state such as no-replace dataloader progress."""
        rank = dist.get_rank() if dist.is_initialized() else 0
        path = os.path.join(output_dir, f"rank_{rank}.pkl")
        easy_io.dump(
            obj,
            path,
            file_format="pkl",
            backend_key=self.save_s3_backend_key,
        )
        log.info(f"Saved state to {path}")

    def _load_pkl(self, path: str, backend_key: str | None) -> Any:
        """Load per-rank Python checkpoint state written by :meth:`_save_as_pkl`.

        The file is unpickled without resolving any globals, so only builtin containers and scalars load, which is
        all that dataloader progress state holds.
        """
        data = easy_io.get(path, backend_key=backend_key)
        try:
            return safe_loads(bytes(data))
        except Exception as e:
            raise ValueError(f"Refusing to load checkpoint state 'dataloader' from '{path}': {e}") from e

    def _mark_save_started(self, checkpoint_file: str, components: list[str]) -> None:
        """Rank 0 marks the directory as being written; every rank waits for the mark before writing anything.

        A save into a directory that already holds a checkpoint (e.g. after a fallback resume) overwrites files
        in place while the old .metadata and completion marker are still there. The mark stays until the whole
        save is in, so resume never takes a half-replaced checkpoint.
        """
        error: Exception | None = None
        if distributed.is_rank0():
            try:
                self._write_checkpoint_marker(checkpoint_file, SAVING_MARKER, {"components": components})
            except Exception as exc:
                error = exc
                log.error(f"saving marker for {checkpoint_file} could not be written: {exc}", rank0_only=False)
        # The agreement is the wait for the mark (a collective): a failed write raises on every rank instead of
        # leaving the peers in a barrier rank 0 never reaches.
        self._raise_if_any_rank_failed(error, f"saving marker for {checkpoint_file}")

    def save_state_dict_worker(
        self,
        to_save_dict: Dict[str, Tuple[Any, str]],
        checkpoint_file: str,
        *,
        update_latest: bool = True,
        pickled_keys: Collection[str] = ("dataloader",),
        completion_metadata: dict[str, Any] | None = None,
    ) -> None:
        """Write every component of one save, then commit it: completion marker, saving marker removed, and -- unless
        the caller keeps the pointer to itself (``update_latest=False``, a component-level save whose own transaction
        decides what is latest) -- ``latest_checkpoint.txt``. ``pickled_keys`` are written as per-rank pickles instead
        of DCP components and left out of the completion record: the trainer's ``dataloader`` by default, nothing for a
        component-level save (its pickles were written before the hand-over, and a DCP component may carry any name)."""
        self._mark_save_started(checkpoint_file, sorted(to_save_dict))
        for key, (v, full_checkpoint_path) in to_save_dict.items():
            if key in pickled_keys:
                self._save_as_pkl(v, full_checkpoint_path)
            else:
                storage_writer = self.get_storage_writer(full_checkpoint_path)
                if self.mapped_snapshot is not None:
                    assert self.ssd_snapshot is not None
                    storage_writer = SSDStreamingWriter(
                        storage_writer,
                        self.mapped_snapshot,
                        self.ssd_snapshot.directory,
                        self.config_checkpoint.dcp_staging_chunk_bytes,
                    )
                # Note that it is ok to create a new CustomSavePlanner object
                # for each checkpoint save since the save plans are cached in a
                # class dictionary.
                save_dcp_state_dict(
                    v,
                    storage_writer=storage_writer,
                    dedup_save_to_lowest_rank=True,
                    enable_plan_caching=True,
                    cache_plans_key=f"custom_planner_{key}",
                )

        if dist.is_initialized():
            dist.barrier()  # every rank's component writes (DCP shards and per-rank dataloader pickles) are done
        if distributed.is_rank0():
            # Every component is in (dcp.save returns on rank 0 only after its .metadata is written): record which
            # components this save wrote, then advance the pointer. Resume uses the record to tell a finished save
            # from one that was killed part-way (see _checkpoint_problem).
            components = sorted(key for key in to_save_dict if key not in pickled_keys)
            world_size = dist.get_world_size() if dist.is_initialized() else 1
            marker_content: dict[str, Any] = {"components": components, "world_size": world_size}
            if completion_metadata:
                marker_content.update(completion_metadata)
            self._write_checkpoint_marker(checkpoint_file, COMPLETION_MARKER, marker_content)
            self._remove_checkpoint_marker(checkpoint_file, SAVING_MARKER)
            if update_latest:
                log.info(f"Saving last checkpoint file {checkpoint_file}")
                self._write_latest_checkpoint_file(checkpoint_file)

        log.info(f"Saved checkpoint to {self._checkpoint_location(checkpoint_file)}")

    def save(
        self,
        model: ModelStatePort,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        grad_scaler: torch.amp.GradScaler,
        iteration: int,
        epoch: int | None = None,
    ) -> None:
        """Save network weights, optimizer parameters, scheduler parameters to a checkpoint.

        With ``checkpoint.model_save_key_filter`` set, only the model keys containing one of its substrings are
        written, and the completion marker records the filter, the base checkpoint the run started from and
        the LoRA adapter metadata (see the module docstring).

        Args:
            model (ModelStatePort): The PyTorch model.
            optimizer (torch.optim.Optimizer): The model optimizer.
            scheduler (torch.optim.lr_scheduler.LRScheduler): The optimization scheduler.
            grad_scaler (torch.amp.GradScaler): The gradient scaler (for mixed precision training).
            iteration (int): Current iteration number.
        """
        if self.async_mode != AsyncMode.DISABLED:
            self._wait_for_previous_async_checkpoint()

        checkpoint_file = f"epoch_{epoch}" if epoch is not None else f"iter_{iteration:09}"
        # Named before the start callback, which may act on the directory about to be (re)written; confirmed into
        # `last_saved_checkpoint_name` on success.
        self._pending_checkpoint_name = checkpoint_file

        if self.callbacks is not None:
            self.callbacks.on_save_checkpoint_start(model, iteration)

        # Use rank-specific key for RNG state to ensure each rank saves its own state
        rng_key = f"rng_state_{dist.get_rank()}"

        model_state = ModelWrapper(model).state_dict()
        model_key_filter = self._model_save_key_filter()
        completion_metadata: dict[str, Any] | None = None
        if model_key_filter:
            # Adapter training over a frozen base: verify every trainable parameter is covered before filtering,
            # persist only the selected keys, and lock the resolved base path + LoRA metadata in the marker.
            if not self._validated_trainable_filter_coverage:
                _validate_trainable_keys_covered(model, model_state, model_key_filter)
                self._validated_trainable_filter_coverage = True
            filtered_model_state = _filter_state_dict_keys(model_state, model_key_filter)
            _validate_filtered_kv_factor_pairs(model_state.keys(), filtered_model_state.keys())
            model_state = filtered_model_state
            if self._locked_base_checkpoint_path is None:
                raise RuntimeError(
                    "checkpoint.model_save_key_filter requires load() to restore the frozen base model "
                    "from checkpoint.load_path before saving."
                )
            completion_metadata = {
                "model_save_key_filter": list(model_key_filter),
                "base_checkpoint_path": self._locked_base_checkpoint_path,
                "base_load_ema_to_reg": bool(self.config_checkpoint.load_ema_to_reg),
            }
            if self._locked_base_checkpoint_fingerprint is not None:
                completion_metadata["base_checkpoint_fingerprint"] = self._locked_base_checkpoint_fingerprint
            if self._locked_base_kv_conversion is not None:
                completion_metadata["base_kv_conversion"] = dict(self._locked_base_kv_conversion)
            lora_metadata = extract_lora_metadata(getattr(model, "net", model))
            if lora_metadata is not None:
                completion_metadata["lora_metadata"] = lora_metadata

        to_save_dict = {
            "model": model_state,
            "optim": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "trainer": {
                "grad_scaler": grad_scaler.state_dict(),
                "iteration": iteration,
                rng_key: get_rand_state_dict(),
            },
        }
        dataloader_wrapper = _DataloaderWrapper(self.callbacks)
        if dataloader_wrapper.has_state():
            to_save_dict["dataloader"] = dataloader_wrapper.state_dict()

        if self.callbacks is not None:
            self.callbacks.on_save_checkpoint(model, state_dict=to_save_dict)

        for k in to_save_dict.keys():
            output_dirname = os.path.join(self.save_dirname, checkpoint_file, k)
            to_save_dict[k] = (to_save_dict[k], output_dirname)

        if self.async_mode != AsyncMode.DISABLED:
            dataloader_entry = to_save_dict.pop("dataloader", None)
            if dataloader_entry is not None:
                # The per-rank pickles are written here, before the background save starts: mark the directory
                # first, so a kill during this write (possibly over an older checkpoint's pickles) is never
                # mistaken for a complete checkpoint.
                self._mark_save_started(checkpoint_file, sorted([*to_save_dict, "dataloader"]))
                dataloader_state, dataloader_save_dir = dataloader_entry
                self._save_as_pkl(dataloader_state, dataloader_save_dir)
            self._pending_completion_metadata = completion_metadata
            try:
                self._checkpoint_async(checkpoint_file, to_save_dict)
            finally:
                self._pending_completion_metadata = None
        else:
            start_time = time.monotonic()
            if completion_metadata is None:
                # An unfiltered save calls the worker exactly as before, so a subclass that overrides
                # save_state_dict_worker() without the completion_metadata keyword keeps working.
                self.save_state_dict_worker(to_save_dict, checkpoint_file)
            else:
                self.save_state_dict_worker(to_save_dict, checkpoint_file, completion_metadata=completion_metadata)
            elapsed_time = time.monotonic() - start_time
            log.info(f"Checkpoint save completed: Time taken: {elapsed_time:.2f} seconds")
            self.last_saved_checkpoint_name = checkpoint_file

            if self.callbacks is not None:
                self.callbacks.on_save_checkpoint_success(iteration=iteration, elapsed_time=elapsed_time)
            self._notify_save_complete(SaveDone(iteration, elapsed_time, True))

        # This measures exposed (synchronous) checkpoint time, on_save_checkpoint_success()
        # is instead called to measure the entire duration for asynchronous checkpoint for the async case too.
        if self.callbacks is not None:
            self.callbacks.on_save_checkpoint_end(model=None, iteration=iteration)

    # ------------------------------------------------------------------ component-level API ----------------------
    # The trainer's save()/load() above are one consumer of these primitives: a caller that owns its own checkpoint
    # transaction (which components, which directory, when the pointer moves) uses them directly and keeps every
    # mechanism below -- DCP shard writes with the save planner, the background writer with pinned-memory or SSD
    # staging, object-store writers and readers, the saving/completion markers -- without the trainer's layout.

    def save_components(
        self,
        location: str,
        components: Mapping[str, Any],
        *,
        iteration: int,
        update_latest: bool = False,
        pickled_components: Collection[str] = ("dataloader",),
    ) -> None:
        """Write named state dicts as the components of one checkpoint directory, synchronously or in the background.

        ``model_save_key_filter`` is **not** applied by ``save_components``: component-level callers (such as
        posttrain's framework-backed checkpoint store) construct their own component state dicts, so a caller
        that wants a trainable-only ``model`` component filters it before calling this method (for example
        with ``StateDictOptions(ignore_frozen_params=True)``).

        ``location`` is a complete directory on this checkpointer's save store (local path, or ``s3://`` with
        ``save_to_object_store``), or a name under ``save_dirname``. Each entry of
        ``components`` becomes ``<location>/<name>``: a DCP component (sharded, collective, written through the
        configured writer), or for the names in ``pickled_components`` one ``rank_<r>.pkl`` per rank written before the
        hand-over, as the trainer does for its dataloader state. The directory is marked as being written first, and
        the completion marker lists the DCP components once every rank's writes are in. With asynchronous mode on, the
        DCP components are staged and written by the background writer; the completion receipt (``on_save_complete``,
        the callbacks' ``on_save_checkpoint_success``) carries ``iteration``. ``update_latest`` moves this
        checkpointer's ``latest_checkpoint.txt`` to the save and is only meaningful for a name under ``save_dirname``.
        A caller that keeps a pointer of its own leaves it off and commits after the receipt.
        """
        if update_latest and (location.startswith("s3://") or os.path.isabs(location)):
            raise ValueError(
                "update_latest applies to a checkpoint name under save_dirname; a complete location is committed by "
                "its caller's own pointer"
            )
        if not components:
            raise ValueError("save_components needs at least one component")
        if self.async_mode != AsyncMode.DISABLED:
            self._wait_for_previous_async_checkpoint()

        checkpoint_dir = self._checkpoint_location(location)
        pickled = {name: state for name, state in components.items() if name in pickled_components}
        sharded = {
            name: (state, os.path.join(checkpoint_dir, name))
            for name, state in components.items()
            if name not in pickled_components
        }
        if pickled:
            # Per-rank pickles are written up front on every path, under the saving mark, as the trainer's async save
            # does for its dataloader state: a kill during this write is never mistaken for a complete checkpoint.
            self._mark_save_started(location, sorted(components))
            pickle_error: Exception | None = None
            try:
                for name, state in pickled.items():
                    self._save_as_pkl(state, os.path.join(checkpoint_dir, name))
            except Exception as exc:
                pickle_error = exc
                log.error(f"per-rank pickle write failed for {location}: {exc}", rank0_only=False)
            # A pickle is rank-local, so its failure is too: agree on the outcome before any rank commits or goes on
            # (rank 0 alone writes the completion marker below; the DCP path meets again in the writer's barrier). A
            # failure anywhere raises everywhere and leaves the saving mark, so resume never takes the directory.
            self._raise_if_any_rank_failed(pickle_error, f"per-rank pickle write for {location}")
        if not sharded:
            # Nothing for DCP: commit here. The completion marker lists no DCP components, as the worker would record.
            commit_error: Exception | None = None
            if distributed.is_rank0():
                try:
                    world_size = dist.get_world_size() if dist.is_initialized() else 1
                    self._write_checkpoint_marker(
                        location, COMPLETION_MARKER, {"components": [], "world_size": world_size}
                    )
                    self._remove_checkpoint_marker(location, SAVING_MARKER)
                    if update_latest:
                        self._write_latest_checkpoint_file(location)
                except Exception as exc:
                    commit_error = exc
                    log.error(f"pickle-only save commit failed for {location}: {exc}", rank0_only=False)
            # Rank 0's marker and pointer writes are the commit: agree on them too, so no peer reports success (and
            # goes on to its next collective) while rank 0 is failing the commit.
            self._raise_if_any_rank_failed(commit_error, f"pickle-only save commit for {location}")
            self._notify_save_complete(SaveDone(iteration, 0.0, True))
            return

        if self.async_mode != AsyncMode.DISABLED:
            self._component_save_hints = (iteration, update_latest, ())
            try:
                self._checkpoint_async(location, sharded)
            finally:
                self._component_save_hints = None
            return

        start_time = time.monotonic()
        commit_error: Exception | None = None
        try:
            self.save_state_dict_worker(sharded, location, update_latest=update_latest, pickled_keys=())
        except Exception as exc:
            commit_error = exc
            log.error(f"component save for {location} failed: {exc}", rank0_only=False)
        # The worker's barrier precedes rank 0's commit (completion marker, saving mark, pointer): agree on the
        # outcome as the pickle-only path does, so no peer reports success and goes on to its next collective while
        # rank 0 is failing the commit.
        self._raise_if_any_rank_failed(commit_error, f"component save commit for {location}")
        elapsed_time = time.monotonic() - start_time
        if self.callbacks is not None:
            self.callbacks.on_save_checkpoint_success(iteration=iteration, elapsed_time=elapsed_time)
        self._notify_save_complete(SaveDone(iteration, elapsed_time, True))

    def wait_for_async_save(self) -> None:
        """Block until the background writer has reported the save in flight, raising if it failed; a no-op when
        asynchronous mode is off or nothing is in flight. :meth:`poll_async_save` is the non-blocking counterpart."""
        if self.async_mode != AsyncMode.DISABLED:
            self._wait_for_previous_async_checkpoint()

    def _component_reader(
        self, location: str, name: str, object_store: ObjectStoreConfig | None
    ) -> Union[S3StorageReader, FileSystemReader]:
        path = os.path.join(self._read_location(location, object_store), name)
        if path.startswith("s3://"):
            store = object_store if object_store is not None else self.config_checkpoint.save_to_object_store
            return S3StorageReader(
                credential_path=store.credentials,
                path=path,
                enable_gcs_patch_in_boto3=self.config_checkpoint.enable_gcs_patch_in_boto3,
            )
        return FileSystemReader(path)

    def load_component(
        self,
        location: str,
        name: str,
        state_dict: dict[str, Any],
        *,
        allow_partial: bool = False,
        object_store: ObjectStoreConfig | None = None,
    ) -> dict[str, Any]:
        """Read one DCP component of ``location`` into ``state_dict`` in place (the caller's shapes and placements
        decide what each rank reads) and return it. ``object_store`` names the credentials for an ``s3://`` location
        other than this checkpointer's save store. ``allow_partial`` tolerates a component that lacks some of the
        requested keys, as a non-strict resume does."""
        reader = self._component_reader(location, name, object_store)
        load_dcp_state_dict(
            state_dict,
            storage_reader=reader,
            allow_partial_load=allow_partial,
            dedup=bool(getattr(self.config_checkpoint, "dcp_load_dedup", False)) and name in ("model", "optim"),
            no_dist=True,
        )
        return state_dict

    def load_pickled_component(
        self, location: str, name: str, *, rank: int | None = None, object_store: ObjectStoreConfig | None = None
    ) -> Any | None:
        """This rank's (or ``rank``'s) ``rank_<r>.pkl`` of a pickled component of ``location``, or ``None`` if absent.
        ``object_store`` names the credentials for an ``s3://`` location other than this checkpointer's save store."""
        if rank is None:
            rank = dist.get_rank() if dist.is_initialized() else 0
        read_location = self._read_location(location, object_store)
        path = os.path.join(read_location, name, f"rank_{rank}.pkl")
        backend_key = self._reader_backend_key(read_location, object_store)
        if not easy_io.exists(path, backend_key=backend_key):
            return None
        return easy_io.load(path, file_format="pkl", backend_key=backend_key)

    def completed_components(self, location: str, *, object_store: ObjectStoreConfig | None = None) -> list[str] | None:
        """The DCP components the completion marker of ``location`` records, or ``None`` when the save never completed
        (no marker, or the saving marker is still present). ``object_store`` names the credentials for an ``s3://``
        location other than this checkpointer's save store."""
        if self._read_checkpoint_marker(location, SAVING_MARKER, object_store=object_store) is not None:
            return None
        marker = self._read_checkpoint_marker(location, COMPLETION_MARKER, object_store=object_store)
        if marker is None:
            return None
        components = marker.get("components")
        return [str(name) for name in components] if isinstance(components, list) else None

    def finalize(self) -> None:
        super().finalize()
        if self.async_mode != AsyncMode.DISABLED:
            if self.mp and self.mp.is_alive():
                # Wait for the previous checkpoint to complete.
                self._wait_for_previous_async_checkpoint()

                self.mp_queue_send.put(Terminate())
                self.mp.join()
            elif self.mp is not None and self.checkpoint_in_progress:
                # The writer died (OOM-killed, crashed) with a save handed over and never acknowledged. With
                # `save_every=0`, or a run shortened by a termination signal, that save can be the only resumable
                # checkpoint, so finishing quietly would report success without one: surface it instead.
                raise RuntimeError(
                    "checkpoint background writer exited with a save still outstanding "
                    f"(exit code {self.mp.exitcode}); the last checkpoint was not confirmed and may be incomplete"
                )

            if self.ssd_stager is not None:
                self.ssd_stager.close()
                self.ssd_stager = None

            # Release rank 0's copy of the store socket; the background process owns the fd it
            # adopted, so this only drops the parent's now-unused reference.
            if self.background_listen_socket is not None:
                self.background_listen_socket.close()
                self.background_listen_socket = None
