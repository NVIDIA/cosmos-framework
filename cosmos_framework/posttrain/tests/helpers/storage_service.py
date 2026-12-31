# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""A process-owned two-shard TransferQueue service for CPU integration tests."""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from cosmos_framework.posttrain.storage import (
    STORAGE_HANDLE_ENV,
    StorageClient,
    StorageConfig,
    close_default_client,
    get_storage_client,
)
from cosmos_framework.posttrain.storage.processes import ensure_secret, spawn_node_supervisor, stop_process_group


@pytest.fixture(name="storage")
def tq_service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[StorageClient]:
    ready = tmp_path / "storage-ready.json"
    token = tmp_path / "token"
    ensure_secret(token)
    cfg = tmp_path / "config.json"
    config = StorageConfig.for_launch(tmp_path, token)
    cfg.write_text(json.dumps(config.to_dict()))
    proc = spawn_node_supervisor(
        config_path=cfg,
        hosts=["127.0.0.1"],
        rank=0,
        launch_id="integration",
        log_path=tmp_path / "node.log",
    )
    try:
        deadline = time.monotonic() + 90
        while not ready.exists():
            assert time.monotonic() < deadline and proc.poll() is None, (tmp_path / "node.log").read_text()
            time.sleep(0.1)
        monkeypatch.setenv(STORAGE_HANDLE_ENV, str(ready))
        monkeypatch.setenv("AGENT_MEDIA_ROOT", str(tmp_path / "media"))
        client = get_storage_client()
        assert client.handle.backend == "SimpleStorage"
        assert json.loads(ready.read_bytes())["total_shards"] == config.shards_per_node
        yield client
    finally:
        close_default_client()
        stop_process_group(proc)
