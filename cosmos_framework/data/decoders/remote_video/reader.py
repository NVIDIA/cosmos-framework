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

"""Seekable object-store reader and planned-range fetch utilities for remote video."""

from __future__ import annotations

import io
import os
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import Lock
from typing import Protocol

from cosmos_framework.runtime.io.transient_retry import retry_on_transient_error

_CONTAINER_PROBE_BYTES = 128 * 1024


class ByteRangeBackend(Protocol):
    """Storage backend supporting half-open byte-range reads."""

    def get(self, filepath: str, offset: int | None = None, size: int | None = None) -> bytes: ...


@dataclass(frozen=True)
class RangeRequest:
    """One actual object-store range request issued by the sparse reader."""

    request_index: int
    purpose: str
    start: int
    end: int
    bytes_fetched: int
    duration_s: float


@dataclass
class IOStats:
    """Cumulative logical-reader and remote-request counters."""

    logical_read_calls: int = 0
    logical_seek_calls: int = 0
    logical_bytes_read: int = 0
    range_request_count: int = 0
    remote_bytes_fetched: int = 0
    remote_io_dur_s: float = 0.0

    def add(self, other: IOStats) -> None:
        """Accumulate another reader's statistics."""
        self.logical_read_calls += other.logical_read_calls
        self.logical_seek_calls += other.logical_seek_calls
        self.logical_bytes_read += other.logical_bytes_read
        self.range_request_count += other.range_request_count
        self.remote_bytes_fetched += other.remote_bytes_fetched
        self.remote_io_dur_s += other.remote_io_dur_s


@dataclass(frozen=True)
class FileByteRange:
    """One explicit original-file byte range retained for decoder reads."""

    start: int
    data: bytes

    @property
    def end(self) -> int:
        """Return the exclusive original-file end offset."""
        return self.start + len(self.data)


@dataclass(frozen=True)
class _RemoteFetch:
    """Remote transfer result awaiting serialized bookkeeping."""

    purpose: str
    start: int
    end: int
    data: bytes
    duration_s: float


class RemoteVideoFile(io.RawIOBase):
    """Seekable file backed by exact object-store range requests."""

    def __init__(
        self,
        *,
        backend: ByteRangeBackend,
        path: str,
        size: int,
        request_callback: Callable[[RangeRequest], None] | None = None,
    ) -> None:
        super().__init__()
        if size <= 0:
            raise ValueError(f"size must be positive, got {size}")
        self._backend = backend
        self._path = path
        self._size = size
        self._request_callback = request_callback
        self._position = 0
        self._file_byte_ranges: list[FileByteRange] = []
        self._file_byte_ranges_lock = Lock()
        self.stats = IOStats()

    @property
    def size(self) -> int:
        """Return the virtual file size."""
        return self._size

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._position

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        """Move the logical file position without issuing remote I/O."""
        if self.closed:
            raise ValueError("I/O operation on closed file")
        if whence == os.SEEK_SET:
            new_position = offset
        elif whence == os.SEEK_CUR:
            new_position = self._position + offset
        elif whence == os.SEEK_END:
            new_position = self._size + offset
        else:
            raise ValueError(f"Unsupported whence value: {whence}")
        if new_position < 0:
            raise OSError(f"Cannot seek to negative position {new_position}")
        self._position = new_position
        self.stats.logical_seek_calls += 1
        return self._position

    def read(self, size: int | None = -1) -> bytes:
        """Read from retained file byte ranges or issue one exact remote request."""
        if self.closed:
            raise ValueError("I/O operation on closed file")
        self.stats.logical_read_calls += 1
        if self._position >= self._size:
            return b""
        if size is None or size < 0:
            read_end = self._size
        else:
            read_end = min(self._position + size, self._size)
        if read_end <= self._position:
            return b""

        # Find a retained range containing the current position and the start of the next retained range.
        with self._file_byte_ranges_lock:
            file_byte_range = next(
                (item for item in self._file_byte_ranges if item.start <= self._position < item.end),
                None,
            )
            next_file_byte_range_start = min(
                (item.start for item in self._file_byte_ranges if item.start > self._position),
                default=read_end,
            )
        # Serve retained bytes directly without issuing a remote request.
        if file_byte_range is not None:
            # This may be a short read; stream consumers such as FFmpeg call read() again for the remainder.
            result_end = min(read_end, file_byte_range.end)
            data_start = self._position - file_byte_range.start
            result = file_byte_range.data[data_start : data_start + result_end - self._position]
            self._position = result_end
            self.stats.logical_bytes_read += len(result)
            return result

        # Stop at the next retained range so its bytes are not downloaded again.
        remote_end = min(read_end, next_file_byte_range_start)
        result = self._fetch_remote(self._position, remote_end, purpose="demand_read")
        self._position = remote_end
        self.stats.logical_bytes_read += len(result)
        return result

    def readinto(self, buffer: bytearray | memoryview) -> int:
        """Read bytes into a writable buffer."""
        view = memoryview(buffer).cast("B")
        data = self.read(len(view))
        view[: len(data)] = data
        return len(data)

    def fetch_range(self, start: int, end: int, *, purpose: str) -> bytes:
        """Fetch one planned byte range and retain it for subsequent decoder reads."""
        fetched = self._download_remote(start, end, purpose=purpose)
        self._commit_fetch(fetched, retain=True)
        return fetched.data

    def close(self) -> None:
        """Release retained file byte ranges."""
        with self._file_byte_ranges_lock:
            self._file_byte_ranges.clear()
        super().close()

    def _fetch_remote(self, start: int, end: int, *, purpose: str) -> bytes:
        """Issue and record one exact object-store range request."""
        fetched = self._download_remote(start, end, purpose=purpose)
        self._commit_fetch(fetched, retain=False)
        return fetched.data

    def _download_remote(self, start: int, end: int, *, purpose: str) -> _RemoteFetch:
        """Perform one range transfer without mutating reader state."""
        if start < 0 or end <= start or end > self._size:
            raise ValueError(f"Invalid remote range [{start}, {end}) for file size {self._size}")
        expected_size = end - start

        def read_once() -> bytes:
            data = self._backend.get(filepath=self._path, offset=start, size=expected_size)
            if not isinstance(data, bytes):
                raise TypeError(
                    f"Object-store range read for {self._path!r} returned {type(data).__name__}, expected bytes"
                )
            if len(data) != expected_size:
                raise OSError(
                    f"Short range read for {self._path}: requested [{start}, {end}), received {len(data)} bytes"
                )
            return data

        timer_start = time.perf_counter()
        data = retry_on_transient_error(
            read_once,
            operation=f"video_range({self._path}, {start}:{end})",
        )
        duration_s = time.perf_counter() - timer_start
        return _RemoteFetch(purpose=purpose, start=start, end=end, data=data, duration_s=duration_s)

    def _commit_fetch(self, fetched: _RemoteFetch, *, retain: bool) -> None:
        """Serially record a completed transfer and optionally retain its bytes."""
        self.stats.range_request_count += 1
        self.stats.remote_bytes_fetched += len(fetched.data)
        self.stats.remote_io_dur_s += fetched.duration_s
        request = RangeRequest(
            request_index=self.stats.range_request_count,
            purpose=fetched.purpose,
            start=fetched.start,
            end=fetched.end,
            bytes_fetched=len(fetched.data),
            duration_s=fetched.duration_s,
        )
        if self._request_callback is not None:
            self._request_callback(request)
        if retain:
            self._add_file_byte_range(fetched.start, fetched.data)

    def _add_file_byte_range(self, start: int, data: bytes) -> None:
        """Retain an already-fetched range at its original file offset."""
        if start < 0 or start + len(data) > self._size or not data:
            raise ValueError(f"Invalid file byte range [{start}, {start + len(data)}) for file size {self._size}")
        new_range = FileByteRange(start=start, data=data)
        with self._file_byte_ranges_lock:
            overlapping = [
                item for item in self._file_byte_ranges if new_range.start <= item.end and item.start <= new_range.end
            ]
            if overlapping:
                merged_start = min(new_range.start, *(item.start for item in overlapping))
                merged_end = max(new_range.end, *(item.end for item in overlapping))
                merged_data = bytearray(merged_end - merged_start)
                for item in overlapping:
                    item_start = item.start - merged_start
                    merged_data[item_start : item_start + len(item.data)] = item.data
                    self._file_byte_ranges.remove(item)
                new_start = new_range.start - merged_start
                merged_data[new_start : new_start + len(new_range.data)] = new_range.data
                new_range = FileByteRange(start=merged_start, data=bytes(merged_data))
            self._file_byte_ranges.append(new_range)
            self._file_byte_ranges.sort(key=lambda item: item.start)


def fetch_moov(reader: RemoteVideoFile, *, moov_offset: int, moov_size: int) -> bytes:
    """Fetch and retain a known ``moov`` byte range."""
    return reader.fetch_range(moov_offset, moov_offset + moov_size, purpose="moov_fetch")


def fetch_container_and_moov(
    reader: RemoteVideoFile,
    *,
    moov_offset: int,
    moov_size: int,
    executor: ThreadPoolExecutor,
) -> bytes:
    """Fetch FFmpeg's container probe and ``moov`` ranges, returning the ``moov`` bytes."""
    prefix_end = min(_CONTAINER_PROBE_BYTES, reader.size)
    moov_end = moov_offset + moov_size
    if moov_offset < prefix_end:
        data = reader.fetch_range(0, max(prefix_end, moov_end), purpose="container_and_moov_fetch")
        return data[moov_offset:moov_end]

    container_future = executor.submit(reader._download_remote, 0, prefix_end, purpose="container_fetch")
    moov_future = executor.submit(reader._download_remote, moov_offset, moov_end, purpose="moov_fetch")
    container_fetch = container_future.result()
    moov_fetch = moov_future.result()
    reader._commit_fetch(container_fetch, retain=True)
    reader._commit_fetch(moov_fetch, retain=True)
    return moov_fetch.data
