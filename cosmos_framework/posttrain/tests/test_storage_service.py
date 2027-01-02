# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Multi-node SimpleStorage reads, collection isolation and supervisor teardown."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest

from cosmos_framework.posttrain.storage import StorageClient, StorageConfig, StorageHandle, StorageUri
from cosmos_framework.posttrain.storage.processes import (
    ensure_secret,
    spawn_node_supervisor,
    stop_process_group,
)

pytestmark = pytest.mark.CPU


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


@pytest.mark.L0
def test_multinode_storage_service_lifecycle_and_zero_orphan_teardown(tmp_path: Path) -> None:
    out_dir = tmp_path / "storage_service"
    out_dir.mkdir()
    tok_file = out_dir / "storage.token"
    ensure_secret(tok_file)

    cfg = StorageConfig(
        output_dir=str(out_dir),
        token_file=str(tok_file),
        shards_per_node=2,
    )
    cfg_path = out_dir / "storage-config.json"
    cfg_path.write_text(json.dumps(cfg.to_dict()))

    hosts = ["127.0.0.1", "127.0.0.1"]
    launch_id = "test-launch-001"
    procs = [
        spawn_node_supervisor(
            config_path=cfg_path,
            hosts=hosts,
            rank=r,
            launch_id=launch_id,
            log_path=out_dir / f"sup-{r}.log",
        )
        for r in range(2)
    ]

    ready_file = out_dir / "storage-ready.json"
    child_pids: list[int] = []
    try:
        deadline = time.monotonic() + 60.0
        while not ready_file.is_file() and time.monotonic() < deadline:
            for idx, p in enumerate(procs):
                assert p.poll() is None, f"Supervisor {idx} exited early: {(out_dir / f'sup-{idx}.log').read_text()}"
            time.sleep(0.05)
        assert ready_file.is_file(), "storage-ready.json was not published"

        allocated = 0
        for r in range(2):
            nm = json.loads((out_dir / f"storage-node-{r:04d}.json").read_text())
            allocated += nm["allocated_memory_bytes"]
            for s in nm["shards"]:
                child_pids.append(int(s["controller_pid"]))
                child_pids.append(int(s["unit_pid"]))
        assert len(child_pids) == 2 * len(hosts) * cfg.shards_per_node

        handle = StorageHandle.from_ready_file(ready_file)
        client = StorageClient(handle)
        try:
            client.check_health(timeout=5)
            effective = json.loads(ready_file.read_text())["sft_max_bytes"]
            assert client.sft_stats()["max_bytes"] == effective == allocated // 1000 > 0
            first = {"meta": b"first", "bulk": b"image-" * 500}
            second = {"meta": b"second", "bulk": b"tiny"}
            local = client.put_row_at_key(0, "current", "a", first)
            sibling = client.put_row_at_key(0, "current", "b", second)
            remote = client.put_row_at_key(cfg.shards_per_node, "current", "c", second)
            other = client.put_row_at_key(0, "next", "a", {"meta": b"keep"})
            rows = client.get_rows_raw_cols([remote, local, sibling, local], ["meta", "bulk"])
            assert rows == [second, first, second, first]

            stale = StorageUri.for_row("old-launch", local.to_row_ref())
            with pytest.raises(ValueError, match="Stale StorageUri launch_id"):
                client.get_rows_raw_cols([stale], ["meta"])

            # Some shards have no rows in this partition. Releasing it twice is harmless.
            client.clear_namespace("current")
            client.clear_namespace("current")
            for uri in (local, sibling, remote):
                assert not client.tensor_fields_ready(uri.to_row_ref(), ["meta"])
            assert client.get_rows_raw_cols([other], ["meta"]) == [{"meta": b"keep"}]
            client.clear_namespace("next")
        finally:
            client.close()
    finally:
        for p in procs:
            stop_process_group(p, eof_grace=5.0, term_grace=5.0)

    deadline = time.monotonic() + 5.0
    while any(_pid_alive(pid) for pid in child_pids) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not any(_pid_alive(pid) for pid in child_pids), f"Orphan worker PIDs survived: {child_pids}"


@pytest.mark.L1
def test_owner_eof_interrupts_startup_with_missing_peer(tmp_path: Path) -> None:
    config = StorageConfig.for_launch(tmp_path, tmp_path / "token", {"shards_per_node": 1, "startup_timeout": 180})
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config.to_dict()))
    proc = spawn_node_supervisor(
        config_path=path, hosts=["127.0.0.1"] * 2, rank=0, launch_id="missing-peer", log_path=tmp_path / "node.log"
    )
    try:
        manifest = tmp_path / "storage-node-0000.json"
        deadline = time.monotonic() + 60
        while not manifest.exists():
            assert proc.poll() is None and time.monotonic() < deadline, (tmp_path / "node.log").read_text()
            time.sleep(0.05)
        (shard,) = json.loads(manifest.read_text())["shards"]
        assert proc.stdin is not None
        proc.stdin.close()
        status = proc.wait(timeout=20)
        assert status == 0 and not (tmp_path / "storage-ready.json").exists()
        assert not any(_pid_alive(shard[k]) for k in ("controller_pid", "unit_pid"))
    finally:
        stop_process_group(proc)
