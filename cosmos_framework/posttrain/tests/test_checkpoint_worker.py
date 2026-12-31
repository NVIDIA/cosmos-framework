# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Distributed checkpoint launch, drain and failure propagation."""

from __future__ import annotations

import threading
import time
import traceback
from collections import Counter
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import torch.distributed as dist

from cosmos_framework.posttrain.checkpoint.worker import start_background_write, wait_for_pending
from cosmos_framework.posttrain.tests.helpers.distributed import init_gloo_process_group, run_spawned_ranks


def _run_writer(rank: int, world_size: int, rendezvous_path: str, queue: Any) -> None:
    timeout = 3.0
    writes: list[str] = []

    def slow_write() -> None:
        time.sleep(timeout + 1)
        writes.append("finished")
        raise OSError("shard upload failed")

    try:
        init_gloo_process_group(rank, world_size, rendezvous_path, timeout_seconds=timeout)
        # A single leader unable to start must cancel even successfully launched siblings.
        with pytest.raises(RuntimeError, match="cannot start"):
            if rank == 1:
                with patch.object(threading.Thread, "start", side_effect=RuntimeError("cannot start")):
                    start_background_write(writes.append, ("partial",), context="launch", active=True)
            else:
                start_background_write(writes.append, ("partial",), context="launch", active=True)

        # Only a nonzero leader works. Rank zero still waits past the process-group timeout
        # and receives that leader's error before it can reuse the slot.
        start_background_write(slow_write, (), context="retry", active=rank == 1)
        with pytest.raises(RuntimeError, match="shard upload failed"):
            wait_for_pending()
        start_background_write(writes.append, ("recovered",), context="last")
        wait_for_pending()
        queue.put((rank, {"writes": writes}))
    except BaseException:  # noqa: BLE001 -- include the failing rank's traceback in the parent
        queue.put((rank, {"worker_error": traceback.format_exc()}))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.L1
@pytest.mark.CPU
def test_collective_checkpoint_wait_outlives_process_group_timeout(tmp_path: Path) -> None:
    results = run_spawned_ranks(
        _run_writer, world_size=2, rendezvous_path=tmp_path / "rendezvous", context="checkpoint workers"
    )
    assert results[0]["writes"] == ["recovered"]
    assert results[1]["writes"] == ["finished"]


def _archive_on_hosts(rank: int, world_size: int, rendezvous_path: str, queue: Any) -> None:
    from cosmos_framework.posttrain.checkpoint.archive import parallel
    from cosmos_framework.posttrain.checkpoint.manager import apply_local_archive_retention, finalize
    from cosmos_framework.posttrain.tests.helpers.object_store_fake import FakeS3Client
    from cosmos_framework.posttrain.utils import object_store

    root = Path(rendezvous_path).parent
    previous = root / "iter_000001"
    checkpoint = root / "iter_000002"
    upload = {"bucket": "test", "prefix": "job", "credentials": str(root / "credentials.json")}
    client = FakeS3Client()

    def archive(*, setup_failures: int = 0, shard_failures: int = 0, lose_receipt: bool = False) -> Counter[str]:
        attempts: list[str] = []
        prefix_store = dist.PrefixStore
        setups = 0

        def open_store(prefix: str, store: dist.Store) -> dist.Store:
            nonlocal setups
            setups += 1
            if rank == 1:
                if setups <= setup_failures:
                    raise RuntimeError("receipt store unavailable")
                if lose_receipt:
                    return dist.HashStore()
            return prefix_store(prefix, store)

        def before_put(key: str) -> None:
            path = key.removeprefix("job/iter_000002/")
            attempts.append(path)
            if path == "optim/__1_0.distcp" and attempts.count(path) <= shard_failures:
                raise OSError("optimizer upload failed")

        client.before_put = before_put
        with patch.object(dist, "PrefixStore", side_effect=open_store):
            apply_local_archive_retention(
                str(checkpoint), upload=upload, keep_model_last=1, keep_optim_last=1, async_archive_retention=True
            )
            finalize()
        if setup_failures and rank == 1:
            assert setups == 3
        return Counter(attempts)

    def assert_unpublished() -> None:
        assert not (checkpoint / ".uploaded").exists()
        assert "job/iter_000002/checkpoint_complete.json" not in client.objects
        assert "job/iter_000002/trainer.pt" not in client.objects
        assert (previous / "model/__0_0.distcp").is_file()
        assert (previous / "optim/__0_0.distcp").is_file()
        dist.barrier()

    try:
        init_gloo_process_group(rank, world_size, rendezvous_path)
        with (
            patch("socket.gethostname", return_value=f"host-{rank % 2}"),
            patch.object(object_store, "build_s3_client", return_value=client),
            patch.object(object_store, "_transfer_config", return_value=object()),
            patch.object(object_store, "_throttle_delay", return_value=0),
            patch.object(parallel, "_RETRY_DELAY_S", 0),
        ):
            # A real prior receipt makes this checkpoint eligible for both retention passes.
            apply_local_archive_retention(str(previous), upload=upload, async_archive_retention=True)
            finalize()
            assert (previous / ".uploaded").is_file()

            # A shard outside the writer world cannot be silently reassigned to rank zero.
            unknown = checkpoint / "model" / f"__{world_size}_0.distcp"
            if rank == 0:
                unknown.write_bytes(b"orphan shard")
            dist.barrier()
            assert not archive()
            assert_unpublished()
            if rank == 0:
                unknown.unlink()
            dist.barrier()

            # One unreachable receipt store must prevent every host from uploading.
            assert not archive(setup_failures=3)
            assert_unpublished()
            exhausted = archive(shard_failures=3)
            assert_unpublished()
            # An isolated store loses an otherwise successful worker's acknowledgement.
            missing = archive(lose_receipt=True)
            assert_unpublished()

            # Both setup and one shard recover on their third attempt.
            client.uploads.clear()
            recovered = archive(setup_failures=2, shard_failures=2)
            uploaded = [key.removeprefix("job/iter_000002/") for _, key, _ in client.uploads]
            queue.put((rank, dict(exhausted=exhausted, missing=missing, recovered=recovered, uploaded=uploaded)))
    except BaseException:  # noqa: BLE001 -- include the failing rank's traceback in the parent
        queue.put((rank, {"worker_error": traceback.format_exc()}))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.L1
@pytest.mark.CPU
def test_archive_distributes_dcp_by_writer_host_and_requires_every_host_on_retry(tmp_path: Path) -> None:
    from cosmos_framework.posttrain.checkpoint.archive.marker import read_marker

    checkpoint = tmp_path / "iter_000002"
    (tmp_path / "credentials.json").write_text('{"endpoint_url":"https://storage.example.test"}')
    expected = {0: ["trainer.pt", "checkpoint_complete.json", "model/.metadata", "optim/.metadata"], 1: [], 2: []}
    for writer in range(3):
        for component in ("model", "optim"):
            expected[writer % 2].append(f"{component}/__{writer}_0.distcp")
    expected[1].append("model/__1_1.distcp")
    for target in (tmp_path / "iter_000001", checkpoint):
        for files in expected.values():
            for name in files:
                (target / name).parent.mkdir(exist_ok=True, parents=True)
                (target / name).write_text(name)
    results = run_spawned_ranks(
        _archive_on_hosts, world_size=3, rendezvous_path=tmp_path / "rendezvous", context="DCP archive"
    )
    for rank, files in expected.items():
        payload = Counter(path for path in files if path not in ("trainer.pt", "checkpoint_complete.json"))
        retries = Counter({"optim/__1_0.distcp": 2}) if rank == 1 else Counter()
        assert results[rank]["exhausted"] == payload + retries
        assert results[rank]["missing"] == payload
        assert results[rank]["recovered"] == Counter(files) + retries
        assert sorted(results[rank]["uploaded"]) == sorted(files)
    assert results[0]["uploaded"][-1] == "checkpoint_complete.json"
    marker = read_marker(str(checkpoint))
    assert marker and set(marker.files) == set(expected[0] + expected[1])
    assert not (tmp_path / "iter_000001").exists()
