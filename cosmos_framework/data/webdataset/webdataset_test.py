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

"""Unit tests for the rank-0-fetch + broadcast optimization in
``imaginaire.datasets.webdataset.webdataset.Dataset.parse_dataset_info``.

Only rank 0 fetches each ``wdinfo.json`` from GCS/S3 (in parallel via a
``ThreadPoolExecutor`` with ``2 * os.cpu_count()`` workers) and broadcasts
the parsed metadata to every other rank via ``torch.distributed``. This
avoids ``world_size`` redundant GCS/S3 ``HEAD`` + ``GET`` round-trips
during dataloader initialization.

Tests covered:
 1. Single-process ``parse_dataset_info`` populates ``self.wdinfo`` correctly
    when ``torch.distributed`` is not initialized (legacy path).
 2. Multi-rank ``parse_dataset_info`` (gloo backend, world_size=2) produces
    identical ``wdinfo`` on every rank while only rank 0 actually reads the
    wdinfo files.
 3. Metadata fetch errors on rank 0 are propagated to every rank instead of
    deadlocking the broadcast collective.

Usage (from the repo root):
    python -m pytest --L1 --CPU -s \
        imaginaire/datasets/webdataset/webdataset_test.py

Note: this file lives next to ``webdataset.py`` which itself does
``import webdataset as wds`` against the third-party ``webdataset`` package.
Running the test as ``python <path>/webdataset_test.py`` puts the local
directory at the head of ``sys.path`` and shadows the third-party package --
always invoke via ``python -m pytest`` from the repo root.
"""

from __future__ import annotations

import builtins
import json
import os
import socket
import tempfile
from pathlib import Path

import pytest
import torch.distributed as dist
import torch.multiprocessing as mp

from cosmos_framework.configs.core.config import ObjectStoreConfig
from cosmos_framework.data.webdataset.schema import DatasetInfo, Wdinfo
from cosmos_framework.data.webdataset.webdataset import Dataset, _load_wdinfo_records
from cosmos_framework.runtime.io.object_store import ObjectStore

# ----------------------------- helpers ---------------------------------------


def _write_wdinfo(tmpdir: Path, name: str, num_tars: int, total_keys: int) -> str:
    """Create a minimal local wdinfo JSON file and return its absolute path."""
    payload = {
        "root": str(tmpdir / "tars"),
        "data_list": [f"{name}_tar_{i:04d}.tar" for i in range(num_tars)],
        "data_list_key_count": [total_keys // num_tars] * num_tars,
        "total_key_count": total_keys,
        "chunk_size": max(1, total_keys // num_tars),
    }
    path = tmpdir / f"{name}.json"
    path.write_text(json.dumps(payload))
    return str(path)


def _write_wdinfo_jsonl(tmpdir: Path) -> str:
    """Create a merged wdinfo JSONL file with two distinct source roots."""
    records = [
        {
            "root": "s3://test-bucket/source-a",
            "data_list": ["a_0000.tar", "a_0001.tar"],
            "data_list_key_count": [3, 5],
            "total_key_count": 8,
            "chunk_size": 4,
        },
        {
            "root": "s3://test-bucket/source-b",
            "data_list": ["b_0000.tar"],
            "data_list_key_count": [4],
            "total_key_count": 4,
            "chunk_size": 4,
        },
    ]
    path = tmpdir / "merged.jsonl"
    path.write_text("\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8")
    return str(path)


def _make_dataset_infos(tmpdir: Path) -> list[DatasetInfo]:
    """Build a couple of local-disk DatasetInfo entries for tests."""
    p1 = _write_wdinfo(tmpdir, "ds_a", num_tars=4, total_keys=400)
    p2 = _write_wdinfo(tmpdir, "ds_b", num_tars=2, total_keys=100)
    return [
        DatasetInfo(
            object_store_config=ObjectStoreConfig(enabled=False),
            wdinfo=[p1],
        ),
        DatasetInfo(
            object_store_config=ObjectStoreConfig(enabled=False),
            wdinfo=[p2],
        ),
    ]


def _make_bare_dataset() -> Dataset:
    """Construct a ``Dataset`` instance without invoking ``__init__``.

    The full ``Dataset.__init__`` requires a fully populated ``DatasetConfig``
    (distributor / decoders / augmentation). For these tests we only exercise
    the metadata-parsing code path, so we bypass ``__init__`` and set the
    minimal attributes it touches.
    """
    ds = Dataset.__new__(Dataset)
    ds.data_keys = ["jpg"]
    ds.wdinfo = Wdinfo([], 0, 0)
    ds.easy_io_backend = {}
    ds.bucket = {}
    return ds


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# ----------------------------- single-process tests --------------------------


@pytest.mark.L1
@pytest.mark.CPU
def test_parse_dataset_info_single_process_no_distributed() -> None:
    """When ``torch.distributed`` is not initialized, ``parse_dataset_info``
    falls back to the legacy direct-fetch path on every rank (rank=0,
    world_size=1) and produces a fully-populated ``wdinfo``.
    """
    assert not dist.is_initialized(), "test invariant: dist must be off here"

    with tempfile.TemporaryDirectory() as td:
        tmpdir = Path(td)
        dataset_info = _make_dataset_infos(tmpdir)

        ds = _make_bare_dataset()
        ds.parse_dataset_info(dataset_info=dataset_info, use_multithread=False)

        assert ds.wdinfo.total_key_count == 400 + 100
        assert len(ds.wdinfo.tar_files) == 4 + 2
        assert ds.use_object_store is False
        # No object store -> easy_io_backend / bucket maps stay empty.
        assert ds.easy_io_backend == {}
        assert ds.bucket == {}


@pytest.mark.L1
@pytest.mark.CPU
def test_parse_dataset_info_reads_merged_jsonl_records() -> None:
    """A JSONL manifest should expand every root record into TAR samples."""
    assert not dist.is_initialized(), "test invariant: dist must be off here"

    with tempfile.TemporaryDirectory() as td:
        tmpdir = Path(td)
        dataset_info = [
            DatasetInfo(
                object_store_config=ObjectStoreConfig(enabled=False),
                wdinfo=[_write_wdinfo_jsonl(tmpdir)],
            )
        ]

        ds = _make_bare_dataset()
        ds.parse_dataset_info(dataset_info=dataset_info, use_multithread=False)

        assert ds.wdinfo.total_key_count == 12
        assert ds.wdinfo.chunk_size == 4
        assert [(sample.root, sample.path, sample.num_samples) for sample in ds.wdinfo.tar_files] == [
            ("source-a", "a_0000.tar", 3),
            ("source-a", "a_0001.tar", 5),
            ("source-b", "b_0000.tar", 4),
        ]


@pytest.mark.L1
@pytest.mark.CPU
def test_parse_dataset_info_applies_local_data_prefix() -> None:
    """A local data prefix applies to both the wdinfo key and its remote root."""
    assert not dist.is_initialized(), "test invariant: dist must be off here"

    with tempfile.TemporaryDirectory() as td:
        local_data_prefix = Path(td) / "mirror"
        wdinfo_path = local_data_prefix / "metadata" / "wdinfo.json"
        wdinfo_path.parent.mkdir(parents=True)
        wdinfo_path.write_text(
            json.dumps(
                {
                    "root": "dataset/shards",
                    "data_list": ["data_0000.tar"],
                    "data_list_key_count": [7],
                    "total_key_count": 7,
                    "chunk_size": 7,
                }
            ),
            encoding="utf-8",
        )
        dataset_info = [
            DatasetInfo(
                object_store_config=ObjectStoreConfig(enabled=False),
                wdinfo=["metadata/wdinfo.json"],
                opts={"local_data_prefix": str(local_data_prefix)},
            )
        ]

        ds = _make_bare_dataset()
        ds.parse_dataset_info(dataset_info=dataset_info, use_multithread=False)

        assert len(ds.wdinfo.tar_files) == 1
        assert ds.wdinfo.tar_files[0].root == str(local_data_prefix / "dataset" / "shards")
        assert ds.wdinfo.tar_files[0].path == "data_0000.tar"


@pytest.mark.L1
@pytest.mark.CPU
def test_load_wdinfo_jsonl_from_object_store_as_text(monkeypatch: pytest.MonkeyPatch) -> None:
    """Object-store JSONL manifests should use the text loader and parse every line."""
    records = [
        {"root": "source-a", "data_list": ["a.tar"], "total_key_count": 2},
        {"root": "source-b", "data_list": ["b.tar"], "total_key_count": 3},
    ]
    reader = ObjectStore.__new__(ObjectStore)

    def load_object(key: str, type: str) -> str:
        assert key == "merged/wdinfo.jsonl"
        assert type == "text"
        return "\n".join(json.dumps(record) for record in records)

    monkeypatch.setattr(reader, "load_object", load_object)

    assert _load_wdinfo_records("merged/wdinfo.jsonl", reader) == records


# ----------------------------- multi-process broadcast fetch test ------------


def _broadcast_worker(
    rank: int,
    world_size: int,
    master_port: int,
    wdinfo_paths: list[str],
    result_queue: "mp.Queue",
) -> None:
    """Worker entry point spawned by ``mp.spawn`` for the broadcast fetch test.

    Each worker:
      * initializes a gloo process group on ``127.0.0.1:<master_port>``,
      * patches ``open`` with a counter wrapper so we can verify only rank 0
        reads the wdinfo files,
      * runs ``parse_dataset_info`` and reports a summary to the parent.
    """
    try:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(master_port)
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world_size)

        dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)

        original_open = builtins.open
        wdinfo_path_set = set(wdinfo_paths)
        wdinfo_read_count = {"n": 0}

        def counting_open(file, *args, **kwargs):  # type: ignore[no-untyped-def]
            if str(file) in wdinfo_path_set:
                wdinfo_read_count["n"] += 1
            return original_open(file, *args, **kwargs)

        builtins.open = counting_open

        try:
            dataset_info = [
                DatasetInfo(
                    object_store_config=ObjectStoreConfig(enabled=False),
                    wdinfo=wdinfo_paths,
                )
            ]

            ds = _make_bare_dataset()
            ds.parse_dataset_info(dataset_info=dataset_info, use_multithread=False)

            tar_paths = sorted(t.path for t in ds.wdinfo.tar_files)
            result_queue.put(
                {
                    "rank": rank,
                    "wdinfo_reads": wdinfo_read_count["n"],
                    "total_key_count": ds.wdinfo.total_key_count,
                    "num_tars": len(ds.wdinfo.tar_files),
                    "tar_paths": tar_paths,
                    "chunk_size": ds.wdinfo.chunk_size,
                }
            )
        finally:
            builtins.open = original_open
            if dist.is_initialized():
                dist.destroy_process_group()
    except Exception as e:  # noqa: BLE001
        result_queue.put({"rank": rank, "error": repr(e)})
        raise


@pytest.mark.L1
@pytest.mark.CPU
@pytest.mark.serial
@pytest.mark.no_xdist
def test_parse_dataset_info_broadcast_two_ranks() -> None:
    """End-to-end: rank 0 fetches and broadcasts; rank 1 only receives.

    Verifies:
      * Both ranks end up with byte-identical ``wdinfo`` (same tar paths,
        same total key count, same chunk size).
      * Only rank 0 actually opens the wdinfo files; rank 1 receives the
        parsed metadata via ``broadcast_object_list``.
    """
    world_size = 2
    master_port = _find_free_port()

    with tempfile.TemporaryDirectory() as td:
        tmpdir = Path(td)
        wdinfo_paths = [
            _write_wdinfo(tmpdir, "ds_a", num_tars=4, total_keys=400),
            _write_wdinfo(tmpdir, "ds_b", num_tars=2, total_keys=100),
        ]

        # ``mp.get_context("spawn")`` ensures a clean interpreter per worker.
        ctx = mp.get_context("spawn")
        result_queue: "mp.Queue" = ctx.Queue()

        procs = []
        for rank in range(world_size):
            p = ctx.Process(
                target=_broadcast_worker,
                args=(rank, world_size, master_port, wdinfo_paths, result_queue),
            )
            p.start()
            procs.append(p)

        # Wait for both ranks (with a generous timeout).
        for p in procs:
            p.join(timeout=120)

        for p in procs:
            assert not p.is_alive(), "worker process did not finish in time"
            assert p.exitcode == 0, f"worker exited with code {p.exitcode}"

        results: dict[int, dict] = {}
        while not result_queue.empty():
            r = result_queue.get_nowait()
            assert "error" not in r, f"worker reported error: {r}"
            results[r["rank"]] = r

    assert set(results.keys()) == {0, 1}, f"missing rank result: {results}"

    r0, r1 = results[0], results[1]

    # Only rank 0 should have actually read the wdinfo JSONs from disk.
    assert r0["wdinfo_reads"] == len(wdinfo_paths), (
        f"rank 0 expected to read {len(wdinfo_paths)} wdinfo files, got {r0['wdinfo_reads']}"
    )
    assert r1["wdinfo_reads"] == 0, (
        f"rank 1 should NOT read wdinfo files when broadcast is active, got {r1['wdinfo_reads']}"
    )

    # Both ranks must agree on the parsed metadata.
    assert r0["total_key_count"] == r1["total_key_count"] == 500
    assert r0["num_tars"] == r1["num_tars"] == 6
    assert r0["tar_paths"] == r1["tar_paths"]
    assert r0["chunk_size"] == r1["chunk_size"]


def _broadcast_error_worker(
    rank: int,
    world_size: int,
    master_port: int,
    missing_wdinfo_path: str,
    result_queue: "mp.Queue",
) -> None:
    """Verify metadata fetch errors from any rank reach every rank."""
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(master_port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)

    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        dataset_info = [
            DatasetInfo(
                object_store_config=ObjectStoreConfig(enabled=False),
                wdinfo=[missing_wdinfo_path],
            )
        ]
        ds = _make_bare_dataset()
        try:
            ds.parse_dataset_info(dataset_info=dataset_info, use_multithread=False)
        except RuntimeError as exc:
            result_queue.put({"rank": rank, "error": str(exc)})
        else:
            result_queue.put({"rank": rank, "error": None})
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.L1
@pytest.mark.CPU
@pytest.mark.serial
@pytest.mark.no_xdist
def test_parse_dataset_info_broadcast_error_reaches_all_ranks() -> None:
    """Rank-0 fetch failures are broadcast as error payloads instead of
    leaving non-zero ranks blocked in ``broadcast_object_list``.
    """
    world_size = 2
    master_port = _find_free_port()

    with tempfile.TemporaryDirectory() as td:
        missing_wdinfo_path = str(Path(td) / "missing.json")
        ctx = mp.get_context("spawn")
        result_queue: "mp.Queue" = ctx.Queue()

        procs = []
        for rank in range(world_size):
            p = ctx.Process(
                target=_broadcast_error_worker,
                args=(rank, world_size, master_port, missing_wdinfo_path, result_queue),
            )
            p.start()
            procs.append(p)

        for p in procs:
            p.join(timeout=120)

        for p in procs:
            assert not p.is_alive(), "worker process did not finish in time"
            assert p.exitcode == 0, f"worker exited with code {p.exitcode}"

        results: dict[int, dict] = {}
        while not result_queue.empty():
            r = result_queue.get_nowait()
            results[r["rank"]] = r

    assert set(results.keys()) == {0, 1}, f"missing rank result: {results}"
    for rank, result in results.items():
        assert result["error"] is not None, f"rank {rank} unexpectedly parsed missing wdinfo"
        # All ranks should see the same propagated error from rank 0's fetch.
        assert "Rank 0 failed while fetching wdinfo metadata" in result["error"]
        assert "FileNotFoundError" in result["error"]
