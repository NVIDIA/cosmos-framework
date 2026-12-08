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

"""Tests for object-store-backed remote video files."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from cosmos_framework.data.decoders.remote_video.reader import (
    RangeRequest,
    RemoteVideoFile,
    fetch_container_and_moov,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_fetch_range_retries_a_short_read(monkeypatch: pytest.MonkeyPatch) -> None:
    """A transient short range response should be retried before committing the fetch."""

    def no_sleep(_: float) -> None:
        return None

    monkeypatch.setattr("cosmos_framework.runtime.io.transient_retry.time.sleep", no_sleep)

    class Backend:
        request_count: int = 0

        def get(self, filepath: str, offset: int | None = None, size: int | None = None) -> bytes:
            assert filepath == "video.mp4"
            assert offset == 10
            assert size == 10
            self.request_count += 1
            return b"x" * (size - 1 if self.request_count == 1 else size)

    backend = Backend()
    requests: list[RangeRequest] = []
    reader = RemoteVideoFile(
        backend=backend,
        path="video.mp4",
        size=100,
        request_callback=requests.append,
    )

    assert reader.fetch_range(10, 20, purpose="media_fetch") == b"x" * 10
    assert backend.request_count == 2
    assert reader.stats.range_request_count == 1
    assert reader.stats.remote_bytes_fetched == 10
    assert len(requests) == 1


def test_concurrent_fetch_commits_stats_serially() -> None:
    """Concurrent transfers should produce complete, deterministically indexed statistics."""
    moov_finished = Event()
    transfer_starts: list[int] = []

    class Backend:
        def get(self, filepath: str, offset: int | None = None, size: int | None = None) -> bytes:
            assert filepath == "video.mp4"
            assert offset is not None
            assert size is not None
            transfer_starts.append(offset)
            if offset == 0:
                assert moov_finished.wait(timeout=1)
            else:
                moov_finished.set()
            return bytes([offset % 256]) * size

    requests: list[RangeRequest] = []
    reader = RemoteVideoFile(
        backend=Backend(),
        path="video.mp4",
        size=300_000,
        request_callback=requests.append,
    )

    with ThreadPoolExecutor(max_workers=2) as executor:
        moov = fetch_container_and_moov(reader, moov_offset=200_000, moov_size=100, executor=executor)

    assert sorted(transfer_starts) == [0, 200_000]
    assert len(moov) == 100
    assert reader.stats.range_request_count == 2
    assert reader.stats.remote_bytes_fetched == 128 * 1024 + 100
    assert [request.request_index for request in requests] == [1, 2]
    assert [request.purpose for request in requests] == ["container_fetch", "moov_fetch"]
