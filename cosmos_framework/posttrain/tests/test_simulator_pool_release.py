# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Cancellation while the simulator is still waiting for a startup slot."""

import sys
import time
from contextlib import closing
from pathlib import Path

import pytest

from cosmos_framework.posttrain.simulator_pool.pool import Pool
from cosmos_framework.posttrain.simulator_pool.worker import Worker

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_release_retries_until_cancelled_start_frees_the_gpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pool = Pool()
    command = [sys.executable, "-c", "print('started')"]
    with closing(Worker(root=tmp_path, gpus=[0], total_mib={0: 1024}, starts_at_once=1, poll=0.02)) as worker:
        pool.register("local", worker, worker.total_mib)
        assert worker._turn is not None
        with worker._turn:  # Keep the startup thread from reaching its cleanup until cancellation returns.
            first = pool.acquire({"command": command})["id"]
            deadline = time.monotonic() + 5
            while pool.simulator(first)["state"] == "waiting":
                assert time.monotonic() < deadline
                time.sleep(0.01)
            assert pool.simulator(first)["state"] == "starting"
            gone = worker.simulator(first).gone
            with monkeypatch.context() as patch:
                wait = gone.wait
                patch.setattr(gone, "wait", lambda timeout=None: wait(0))  # Expire only the 30 s cleanup wait.
                assert pool.release(first)["state"] == "released"
            assert first in worker.held()
            second = pool.acquire({"command": command})["id"]
            assert pool.status()["waiting"] == 1
            assert pool.status()["workers"][0]["gpus"][0]["whole"]

        assert gone.wait(timeout=5)
        deadline = time.monotonic() + 5
        while worker.view(first)["takes_start_slot"]:
            assert time.monotonic() < deadline, "worker never released the cancelled start slot"
            time.sleep(0.01)
        # No registration or status poll reconciles this worker. Only a release retry can unblock the queue.
        confirmed = pool.release(first)
        assert confirmed["state"] == "released"
        deadline = time.monotonic() + 5
        while second not in worker.held():
            assert time.monotonic() < deadline, "queued request never dispatched after cleanup"
            time.sleep(0.01)
        # The confirmed result must still be available after the worker forgets its copy.
        worker.keep_ended = 0
        deadline = time.monotonic() + 5
        while True:
            try:
                worker.view(first)
            except KeyError:
                break
            assert time.monotonic() < deadline, "worker never purged the cancelled start"
            time.sleep(0.01)
        assert pool.release(first) == confirmed
        assert second in worker.held()
        pool.release(second)
