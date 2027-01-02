# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Verify engine IO independently of any GPU, model or sandbox."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pytest

from cosmos_framework.posttrain.roles.rollout.serving.engine_log import EngineLog, close_engine_logs

pytestmark = [pytest.mark.L1, pytest.mark.CPU]


def _discard(log: EngineLog) -> None:
    if log.local.exists():
        log.local.unlink()
        log.local.parent.rmdir()


def test_local_fds_incremental_sync_and_final_drain(tmp_path: Path) -> None:
    remote = tmp_path / "engine-0.log"
    remote.write_bytes(b"previous\n")
    log = EngineLog(remote)
    assert log.local.is_relative_to("/var/tmp")
    command = "import os; os.write(1,b'out\\n'); os.write(2,b'err\\n')"
    process = log.spawn([sys.executable, "-c", command], dict(os.environ))
    try:
        assert process.wait(timeout=5) == 0
        assert log.metadata["fd1"] == log.metadata["fd2"] == str(log.local)
        assert log.local.read_bytes() == b"out\nerr\n"
        log.start_copy()
        deadline = time.monotonic() + 8
        while remote.read_bytes() != b"previous\nout\nerr\n":
            assert time.monotonic() < deadline
            time.sleep(0.05)
        assert json.loads((tmp_path / "engine-0.log.local.json").read_bytes()) == log.metadata
        with log.local.open("ab") as f:
            f.write(b"tail" * 300000)
        close_engine_logs([log])
        assert remote.read_bytes() == b"previous\nout\nerr\n" + b"tail" * 300000
        assert not log.local.exists()
    finally:
        _discard(log)


def test_blocked_shared_open_cannot_block_engine_or_shutdown(tmp_path: Path) -> None:
    # No FIFO reader: the mirror hangs opening the destination even before its first write.
    remote = tmp_path / "engine-51.log"
    os.mkfifo(remote)
    log = EngineLog(remote)
    command = "import os; os.write(1, b'x' * 1048576); os.write(2, b'end')"
    process = log.spawn([sys.executable, "-c", command], dict(os.environ))
    log.start_copy()
    try:
        assert process.wait(timeout=5) == 0
        assert log.copier is not None
        deadline = time.monotonic() + 8
        while not (tmp_path / "engine-51.log.local.json").exists():
            assert time.monotonic() < deadline
            time.sleep(0.05)
        start = time.monotonic()
        close_engine_logs([log], grace=0.2)
        assert time.monotonic() - start < 1.5
        assert log.local.read_bytes() == b"x" * 1048576 + b"end"
        assert log.copier.wait(timeout=2) != 0
    finally:
        _discard(log)


def test_shared_path_recovers_without_losing_startup(tmp_path: Path) -> None:
    dest = tmp_path / "unavailable/engine-2.log"
    log = EngineLog(dest)
    process = log.spawn([sys.executable, "-c", "print('startup')"], dict(os.environ))
    log.start_copy()
    try:
        assert process.wait(timeout=5) == 0
        time.sleep(0.2)
        dest.parent.mkdir()
        with log.local.open("ab") as f:
            f.write(b"healthy\n")
        close_engine_logs([log])
        assert dest.read_bytes() == b"startup\nhealthy\n"
    finally:
        _discard(log)
