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

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock

import pytest

from cosmos_framework.checkpoint import pretrained_models_downloader as downloader
from cosmos_framework.configs.core import flags

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_completion_marker_distinguishes_metadata_and_weights(tmp_path: Path) -> None:
    downloader._mark_cache_complete(str(tmp_path), include_model_weights=False)

    assert downloader._is_cache_complete(str(tmp_path), include_model_weights=False)
    assert not downloader._is_cache_complete(str(tmp_path), include_model_weights=True)

    downloader._mark_cache_complete(str(tmp_path), include_model_weights=True)

    assert downloader._is_cache_complete(str(tmp_path), include_model_weights=False)
    assert downloader._is_cache_complete(str(tmp_path), include_model_weights=True)


def test_tokenizer_json_cache_gets_marker_without_download(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model_name = "test-model"
    s3_prefix = "hf_models"
    model_cache_dir = tmp_path / s3_prefix / model_name
    model_cache_dir.mkdir(parents=True)
    (model_cache_dir / "tokenizer.json").write_text("{}")
    manifest = [(f"{s3_prefix}/{model_name}/tokenizer.json", 2)]

    monkeypatch.setattr(flags, "INTERNAL", True)
    monkeypatch.setattr(downloader, "s3_dir_exists", lambda *_args: True)
    monkeypatch.setattr(downloader, "_list_s3_prefix_objects", lambda *_args: manifest)

    def fail_download(*_args: object, **_kwargs: object) -> list[str]:
        raise AssertionError("An existing cache must not be downloaded again")

    monkeypatch.setattr(downloader, "parallel_download_s3_prefix_to_dir", fail_download)

    result = downloader.maybe_download_hf_model_from_s3(
        model_name,
        credentials="credentials.secret",
        bucket="bucket",
        cache_dir=str(tmp_path),
        s3_prefix=s3_prefix,
    )

    assert result == str(model_cache_dir)
    assert downloader._is_cache_complete(result, include_model_weights=False)


def test_concurrent_cache_miss_has_one_downloader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model_name = "test-model"
    s3_prefix = "hf_models"
    download_count = 0
    count_lock = threading.Lock()
    manifest = [(f"{s3_prefix}/{model_name}/vocab.json", 2)]

    monkeypatch.setattr(flags, "INTERNAL", True)
    monkeypatch.setattr(downloader, "s3_dir_exists", lambda *_args: True)
    monkeypatch.setattr(downloader, "_list_s3_prefix_objects", lambda *_args: manifest)
    monkeypatch.setattr(downloader, "_MARKER_POLL_SECONDS", 0.001)
    monkeypatch.setattr(downloader, "_MARKER_POLL_JITTER_SECONDS", 0.009)

    def download(
        _bucket: str,
        _prefix: str,
        dest_dir: str,
        _credentials: str,
        **_kwargs: object,
    ) -> list[str]:
        nonlocal download_count
        assert _kwargs["objects"] == manifest
        with count_lock:
            download_count += 1
        time.sleep(0.05)
        vocab_path = Path(dest_dir) / "vocab.json"
        vocab_path.write_text("{}")
        return [str(vocab_path)]

    monkeypatch.setattr(downloader, "parallel_download_s3_prefix_to_dir", download)

    def resolve_model() -> str:
        return downloader.maybe_download_hf_model_from_s3(
            model_name,
            credentials="credentials.secret",
            bucket="bucket",
            cache_dir=str(tmp_path),
            s3_prefix=s3_prefix,
        )

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(lambda _index: resolve_model(), range(8)))

    expected_cache_dir = str(tmp_path / s3_prefix / model_name)
    assert results == [expected_cache_dir] * 8
    assert download_count == 1
    assert downloader._is_cache_complete(expected_cache_dir, include_model_weights=False)


def test_download_uses_credentials_and_preserves_metadata_weight_cache_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    credentials = tmp_path / "local.secret"
    credentials.write_text(json.dumps({"endpoint_url": "https://storage.invalid"}))
    objects = {"models/test/config.json": b"{}", "models/test/model.safetensors": b"weights"}
    client = Mock()
    client.list_objects_v2.return_value = {"Contents": [{"Key": "models/test/config.json"}]}
    client.get_paginator.return_value.paginate.return_value = [
        {"Contents": [{"Key": key, "Size": len(value)} for key, value in objects.items()]}
    ]

    def download_file(bucket: str, key: str, filename: str, **kwargs: object) -> None:
        assert bucket == "bucket"
        Path(filename).write_bytes(objects[key])

    client.download_file.side_effect = download_file
    create_client = Mock(return_value=client)
    monkeypatch.setattr(downloader.boto3, "client", create_client)
    monkeypatch.setattr(flags, "INTERNAL", True)
    for include_weights in (False, True):
        result = downloader.maybe_download_hf_model_from_s3(
            "test",
            str(credentials),
            "bucket",
            include_model_weights=include_weights,
            cache_dir=str(tmp_path / "cache"),
            s3_prefix="models",
        )
        assert (Path(result) / "config.json").read_bytes() == b"{}"
        assert (Path(result) / "model.safetensors").exists() is include_weights
        assert downloader._is_cache_complete(result, include_weights)
    create_client.assert_called_with("s3", endpoint_url="https://storage.invalid")
    assert client.download_file.call_count == 2
