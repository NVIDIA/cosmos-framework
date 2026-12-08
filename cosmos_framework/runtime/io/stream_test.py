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

import pytest

from cosmos_framework.runtime.io.stream import UnbufferedRetryingStream

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


class _OverReadingBackend:
    data: bytes = b"abcdefghij"

    def size(self, filepath: str) -> int:
        del filepath
        return len(self.data)

    def get(self, filepath: str, offset: int | None = None, size: int | None = None) -> bytes:
        del filepath, size
        return self.data if offset is None else self.data[offset:]


class _ShortReadingBackend:
    data: bytes = b"abcdefghij"
    get_calls: list[tuple[int | None, int | None]]

    def __init__(self) -> None:
        self.get_calls = []

    def size(self, filepath: str) -> int:
        del filepath
        return len(self.data)

    def get(self, filepath: str, offset: int | None = None, size: int | None = None) -> bytes:
        del filepath
        self.get_calls.append((offset, size))
        start = offset or 0
        end = None if size is None else start + size
        chunk = self.data[start:end]
        if len(self.get_calls) == 1:
            return chunk[:-1]
        return chunk


def test_readinto_limits_backend_overread_to_destination_size() -> None:
    stream = UnbufferedRetryingStream(_OverReadingBackend(), "bucket", "sample.tar", retries=1)
    destination_storage = bytearray(4)
    destination = memoryview(destination_storage)

    assert stream.readinto(destination) == 4
    assert destination_storage == b"abcd"
    assert stream.read(4) == b"efgh"
    assert stream.read() == b"ij"


def test_read_retries_short_backend_response(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_sleep(attempt: int) -> None:
        del attempt

    monkeypatch.setattr(UnbufferedRetryingStream, "_exponential_backoff_sleep", staticmethod(no_sleep))
    backend = _ShortReadingBackend()
    stream = UnbufferedRetryingStream(backend, "bucket", "sample.tar", retries=2)

    assert stream.read(4) == b"abcd"
    assert backend.get_calls == [(0, 4), (0, 4)]
    assert stream.read(4) == b"efgh"
