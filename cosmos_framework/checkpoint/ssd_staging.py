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

"""Immutable SSD checkpoint snapshots, staged through one bounded CPU buffer.

Only descriptors cross the multiprocessing queue. The writer maps the snapshot as
CPU tensors, preserving DTensor metadata for the ordinary DCP save planner. No
checkpoint-sized shared or pinned allocation is created. This is transient staging;
the existing remote completion marker remains the authority for checkpoint resume.
"""

from __future__ import annotations

import atexit
import copy
import fcntl
import gc
import io
import mmap
import os
import queue
import re
import shutil
import tempfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

import torch
from torch.distributed._shard.sharded_tensor import ShardedTensor
from torch.distributed.checkpoint import FileSystemWriter
from torch.distributed.checkpoint.filesystem import _StorageInfo
from torch.distributed.checkpoint.planner import SavePlanner, WriteItemType
from torch.distributed.checkpoint.storage import WriteResult
from torch.distributed.tensor import DTensor
from torch.distributed.tensor._dtensor_spec import DTensorSpec
from torch.futures import Future


@dataclass(frozen=True)
class _DiskTensor:
    offset: int
    shape: tuple[int, ...]
    dtype: torch.dtype


@dataclass(frozen=True)
class _DiskDTensor:
    local: _DiskTensor
    spec: DTensorSpec


def _map_tree(value: Any, tensor_fn: Callable[[Any], Any]) -> Any:
    if isinstance(value, (torch.Tensor, _DiskTensor, _DiskDTensor)):
        return tensor_fn(value)
    if isinstance(value, dict):
        return {key: _map_tree(item, tensor_fn) for key, item in value.items()}
    if isinstance(value, list):
        return [_map_tree(item, tensor_fn) for item in value]
    if isinstance(value, tuple):
        items = [_map_tree(item, tensor_fn) for item in value]
        return type(value)(*items) if hasattr(value, "_fields") else tuple(items)
    return copy.deepcopy(value)


def _tensor_chunks(tensor: torch.Tensor, elements: int) -> Iterator[torch.Tensor]:  # [*shape] -> [N<=elements]
    """Visit logical C-order values without making a full contiguous GPU copy."""
    if tensor.numel() == 0:
        return
    if tensor.is_contiguous() or tensor.numel() <= elements:
        flat = tensor.reshape(-1)  # [N]; a non-contiguous copy is at most one chunk
        for offset in range(0, flat.numel(), elements):
            yield flat[offset : offset + elements].contiguous()  # [N<=elements]
        return
    # Split the outer dimension until a non-contiguous contiguous-copy fits the budget.
    row_elements = tensor.numel() // tensor.shape[0]
    if row_elements > elements:
        for index in range(tensor.shape[0]):
            yield from _tensor_chunks(tensor[index], elements)  # [*shape[1:]] -> [N<=elements]
    else:
        rows = max(1, elements // row_elements)
        for start in range(0, tensor.shape[0], rows):
            yield from _tensor_chunks(tensor[start : start + rows], elements)  # [rows,...] -> [N<=elements]


def _disk_backed_directory(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    path = path.resolve()
    selected: tuple[int, str] = (-1, "")
    for line in Path("/proc/mounts").read_text().splitlines():
        fields = line.split()
        mount = Path(re.sub(r"\\([0-7]{3})", lambda match: chr(int(match[1], 8)), fields[1]))
        if path == mount or mount in path.parents:
            selected = max(selected, (len(str(mount)), fields[2]))
    if selected[1] in {"tmpfs", "ramfs"}:
        raise ValueError(f"Checkpoint SSD staging must use a disk-backed directory, not {selected[1]}: {path}")
    return path


@dataclass(frozen=True)
class SSDSnapshot:
    directory: Path
    state: dict[str, Any]
    size_bytes: int

    def cleanup(self) -> None:
        shutil.rmtree(self.directory, ignore_errors=True)


class SSDStager:
    """Own one rank's staging directory and a reusable, bounded transfer buffer."""

    def __init__(self, directory: str | Path, local_rank: int, chunk_bytes: int) -> None:
        if chunk_bytes < 4096 or chunk_bytes % 4096:
            raise ValueError("dcp_staging_chunk_bytes must be a positive multiple of 4096.")
        root = _disk_backed_directory(Path(directory))
        self.chunk_bytes: int = chunk_bytes
        self.directory: Path = root / f"rank_{local_rank}"
        self._owner_pid: int = os.getpid()
        self._buffer: torch.Tensor | None = None
        self._lock: BinaryIO | None = (root / f"rank_{local_rank}.lock").open("a+b")
        try:
            fcntl.flock(self._lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self._lock.close()
            self._lock = None
            raise RuntimeError(f"Checkpoint staging is already in use: {self.directory}") from None
        # The lock excludes a live owner; remove incomplete snapshots from an earlier killed run.
        try:
            shutil.rmtree(self.directory, ignore_errors=True)
            self.directory.mkdir()
        except BaseException:
            self._lock.close()
            self._lock = None
            raise
        atexit.register(self.close)

    def stage(self, state: dict[str, Any]) -> SSDSnapshot:
        """Finish an immutable snapshot before the caller may update model/optimizer tensors."""
        if self._lock is None:
            raise RuntimeError("Checkpoint SSD stager is closed.")
        directory = Path(tempfile.mkdtemp(prefix="snapshot_", dir=self.directory))
        # Preserve shared meshes across DTensor specs without aliasing live training
        # metadata. A fresh memo per snapshot also keeps successive saves independent.
        metadata_memo: dict[int, Any] = {}
        try:
            with (directory / "tensors.bin").open("w+b") as output:
                flushed = 0

                def flush_pages() -> None:
                    nonlocal flushed
                    output.flush()
                    os.fsync(output.fileno())  # A failed checkpoint write must propagate, never fall back to RAM.
                    end = output.tell()
                    os.posix_fadvise(output.fileno(), flushed, end - flushed, os.POSIX_FADV_DONTNEED)
                    flushed = end - end % mmap.PAGESIZE

                def write_tensor(value: torch.Tensor) -> _DiskTensor | _DiskDTensor:  # [*shape]
                    if isinstance(value, DTensor):
                        local = write_tensor(value.to_local())  # [*local_shape]
                        assert isinstance(local, _DiskTensor)
                        return _DiskDTensor(local, copy.deepcopy(value._spec, metadata_memo))
                    if isinstance(value, ShardedTensor) or value.layout != torch.strided or value.is_quantized:
                        raise TypeError("SSD checkpoint staging supports dense Tensor and DTensor state only.")
                    if value.device.type not in {"cpu", "cuda"}:
                        raise ValueError(f"Unsupported checkpoint tensor device: {value.device}")
                    padding = (-output.tell()) % 64
                    output.write(b"\0" * padding)
                    descriptor = _DiskTensor(output.tell(), tuple(value.shape), value.dtype)
                    if self._buffer is None or (value.is_cuda and not self._buffer.is_pinned()):
                        self._buffer = torch.empty(  # [chunk_bytes]
                            self.chunk_bytes, dtype=torch.uint8, pin_memory=value.is_cuda
                        )
                    buffer = self._buffer
                    for chunk in _tensor_chunks(value.detach(), self.chunk_bytes // value.element_size()):
                        source = chunk.resolve_conj().resolve_neg().view(torch.uint8)  # [chunk_nbytes]
                        target = buffer[: source.numel()]  # [chunk_nbytes]
                        target.copy_(source, non_blocking=value.is_cuda)  # [chunk_nbytes]
                        if value.is_cuda:
                            torch.cuda.current_stream(value.device).synchronize()
                        output.write(memoryview(target.numpy()))
                        if output.tell() - flushed >= self.chunk_bytes:
                            flush_pages()
                    return descriptor

                saved = _map_tree(state, write_tensor)
                flush_pages()
                return SSDSnapshot(directory, saved, output.tell())
        except BaseException:
            shutil.rmtree(directory, ignore_errors=True)
            raise

    def close(self) -> None:
        if os.getpid() != self._owner_pid or self._lock is None:
            return
        shutil.rmtree(self.directory, ignore_errors=True)
        self._buffer = None
        self._lock.close()
        self._lock = None
        atexit.unregister(self.close)


class MappedSnapshot:
    """CPU views of SSD data for DCP; the mapped pages are clean and reclaimable."""

    def __init__(self, snapshot: SSDSnapshot) -> None:
        self._file: BinaryIO = (snapshot.directory / "tensors.bin").open("rb")
        self._mapping: mmap.mmap | None = None
        try:
            if snapshot.size_bytes:
                self._mapping = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_COPY)
        except BaseException:
            self._file.close()
            raise

        def restore(value: _DiskTensor | _DiskDTensor) -> torch.Tensor:  # [*shape]
            if isinstance(value, _DiskDTensor):
                return DTensor(restore(value.local), value.spec, requires_grad=False)  # [*global_shape]
            count = 1
            for dimension in value.shape:
                count *= dimension
            if not count:
                return torch.empty(value.shape, dtype=value.dtype)  # [*shape]
            assert self._mapping is not None
            return torch.frombuffer(  # [*shape]; storage covers only this tensor, so DCP need not clone it
                self._mapping, dtype=value.dtype, count=count, offset=value.offset
            ).reshape(value.shape)

        try:
            self.state: dict[str, Any] = _map_tree(snapshot.state, restore)
        except BaseException:
            self._file.close()
            raise

    def release_pages(self) -> None:
        """Drop completed reads; subsequent reads refault from the immutable SSD file."""
        if self._mapping is not None:
            self._mapping.madvise(mmap.MADV_DONTNEED)
        os.posix_fadvise(self._file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)

    def close(self) -> None:
        self.state.clear()
        # torch.save may retain storages through pickler cycles after the writer returns.
        gc.collect(2)
        if self._mapping is not None:
            self._mapping.close()
            self._mapping = None
        self._file.close()


class SSDStreamingWriter(FileSystemWriter):
    """Keep DCP's layout/planning, but serialize tensors through native file IO.

    torch.save(tensor, python_stream) materializes a tensor-sized Python bytes
    object. Passing a filename instead uses the native writer directly on the
    mapped storage. We then copy that record into the normal .distcp stream with
    bounded reads. Only one temporary serialized tensor is retained at a time.
    """

    def __init__(self, backend: FileSystemWriter, snapshot: MappedSnapshot, directory: Path, chunk_bytes: int) -> None:
        super().__init__(path=backend.path, sync_files=backend.sync_files, per_thread_copy_ahead=0)
        self.fs = backend.fs
        self.path = backend.path
        self._snapshot: MappedSnapshot = snapshot
        self._directory: Path = directory
        self._chunk_bytes: int = chunk_bytes

    def _write_data(self, planner: SavePlanner, file_queue: queue.Queue) -> Future[list[WriteResult]]:
        results: list[WriteResult] = []
        record = self._directory / "record.pt"
        try:
            while True:
                try:
                    path, storage_key, items = file_queue.get_nowait()
                except queue.Empty:
                    break
                with self.fs.create_stream(path, "wb") as output:
                    for item in items:
                        data = planner.resolve_data(item)
                        offset = output.tell()
                        if item.type == WriteItemType.BYTE_IO:
                            assert isinstance(data, io.BytesIO)
                            data.seek(0)
                            while block := data.read(self._chunk_bytes):
                                output.write(block)
                        else:
                            assert isinstance(data, torch.Tensor) and data.device.type == "cpu"
                            # Every staged leaf is contiguous with an exactly-sized storage.
                            # Reject an unexpected planner slice instead of serializing unrelated storage.
                            if not data.is_contiguous() or data.untyped_storage().nbytes() != data.nbytes:
                                raise ValueError("SSD checkpoint writer requires a complete contiguous local tensor.")
                            torch.save(data, str(record))
                            self._snapshot.release_pages()
                            with record.open("rb") as source:
                                os.fsync(source.fileno())
                                os.posix_fadvise(source.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                                while block := source.read(self._chunk_bytes):
                                    output.write(block)
                                    os.posix_fadvise(source.fileno(), 0, source.tell(), os.POSIX_FADV_DONTNEED)
                            record.unlink()
                        length = output.tell() - offset
                        results.append(WriteResult(item.index, length, _StorageInfo(storage_key, offset, length)))
                        del data
                    if self.sync_files:
                        output.flush()
                        os.fsync(output.fileno())
        finally:
            record.unlink(missing_ok=True)
            self._snapshot.release_pages()
        future: Future[list[WriteResult]] = Future()
        future.set_result(results)
        return future
