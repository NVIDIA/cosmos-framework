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

"""Dataset staging keeps the original cache layout, sentinel and skip rules (no network in these tests)."""

from __future__ import annotations

from pathlib import Path

import pytest

from cosmos_framework.inference.preprocessing import dataset_download

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_uri_parsing_normalizes_gs_and_s3_schemes() -> None:
    assert dataset_download._parse_s3_uri("gs://bucket/a/b/") == ("bucket", "a/b")
    assert dataset_download._to_s3_uri("gs://bucket/a/b/") == "s3://bucket/a/b"
    assert dataset_download._to_s3_uri("s3://bucket/x") == "s3://bucket/x"


def test_download_is_skipped_once_the_sentinel_exists_unless_forced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, Path]] = []
    monkeypatch.setattr(dataset_download, "_download_with_s5cmd", lambda uri, local, creds: calls.append((uri, local)))
    monkeypatch.setattr(dataset_download, "_extract_lz4_archives", lambda root, dataset_name_override="": None)
    target = tmp_path / "bucket" / "data" / "v1"
    first = dataset_download.download_from_gcs_uri("gs://bucket/data/v1", tmp_path)
    assert first == target and (target / ".download_complete").is_file()
    assert calls == [("gs://bucket/data/v1", target)]
    dataset_download.download_from_gcs_uri("gs://bucket/data/v1", tmp_path)
    assert len(calls) == 1  # sentinel honoured
    dataset_download.download_from_gcs_uri("gs://bucket/data/v1", tmp_path, force_download=True)
    assert len(calls) == 2


def test_extract_marker_short_circuits_the_archive_scan(tmp_path: Path) -> None:
    (tmp_path / ".lz4_extract_done").touch()
    dataset_download._extract_lz4_archives(tmp_path)  # no archives, no subprocess
    root = tmp_path / "scoped"
    root.mkdir()
    dataset_download._extract_lz4_archives(root, dataset_name_override="camera, bridge")
    assert (root / ".lz4_extract_done.bridge_camera").is_file()
