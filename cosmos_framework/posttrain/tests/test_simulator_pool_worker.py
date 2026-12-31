# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Budget accounting for a worker opening a simulator on a cold node."""

from pathlib import Path
from unittest.mock import Mock

import pytest

from cosmos_framework.posttrain.simulator_pool import sim_worker


@pytest.mark.L0
@pytest.mark.CPU
def test_cold_open_shares_deadline_across_gates_and_boot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SIM_WARM_CACHE_DIR", raising=False)
    task = tmp_path / "tasks" / "cold" / "simulator"
    task.mkdir(parents=True)
    (task / "suite_runtime.py").touch()
    worker = sim_worker.SimWorker(
        broker_url="http://unused.invalid", dataset_dir=tmp_path / "tasks", work_root=tmp_path / "slots", gpus={}
    )
    clock = Mock(monotonic=Mock(return_value=10.0))
    monkeypatch.setattr(sim_worker, "time", clock)
    spawn, ready, capture = Mock(return_value=None), Mock(), Mock()
    monkeypatch.setattr(sim_worker.subprocess, "Popen", spawn)
    monkeypatch.setattr(worker, "_wait_spec_ready", ready)
    monkeypatch.setattr(worker, "_capture_warm_cache", capture)
    request = {"task_name": "cold", "open_timeout_s": 60.0}

    def wait_for_seed(timeout: float) -> bool:
        clock.monotonic.return_value += 40
        return True

    seed = Mock(acquire=Mock(side_effect=wait_for_seed))
    gate = Mock(acquire=Mock(return_value=False))
    monkeypatch.setattr(worker, "_warm_seed_lock", seed)
    monkeypatch.setattr(worker, "_start_sem", gate)
    try:
        with pytest.raises(TimeoutError):
            worker._handle_open(0, request)
        spawn.assert_not_called()
        assert 0 < gate.acquire.call_args.kwargs["timeout"] <= 20
        seed.release.assert_called_once()
        gate.release.assert_not_called()

        gate.acquire.return_value = True
        assert worker._handle_open(0, request)["ok"]
        remaining = ready.call_args.args[-1]
        assert 0 < remaining <= 20
        assert capture.call_args.kwargs["deadline"] == clock.monotonic() + remaining
        gate.release.assert_called_once()

        # The capture returned without a ready cache. Further starts still use the normal capacity gate.
        seed.reset_mock()
        assert worker._handle_open(1, request)["ok"]
        seed.acquire.assert_not_called()
        assert gate.release.call_count == 2 and capture.call_count == 1
    finally:
        worker.stop()
