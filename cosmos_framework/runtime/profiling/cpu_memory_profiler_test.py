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
import os
import select
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import psutil
import pytest

from cosmos_framework.runtime.profiling.cpu_memory_profiler import (
    collect_process_memory,
    profile_cpu_memory,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _wait_for_sample(path: Path, iteration: int, child_pid: int) -> dict[str, Any]:
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        # The background writer may be appending its last line. Only inspect
        # complete JSONL records that have already been flushed.
        lines = path.read_text().splitlines(keepends=True)
        for line in lines:
            if not line.endswith("\n"):
                continue
            sample = json.loads(line)
            if sample["iteration"] == iteration and any(row["pid"] == child_pid for row in sample["processes"]):
                return sample
        time.sleep(0.01)
    raise AssertionError(f"No sample for iteration {iteration} and child PID {child_pid}")


def test_samples_grandchild_and_closes_after_training_error(tmp_path: Path) -> None:
    # A worker below another subprocess exercises the same recursive topology
    # as a dataloader worker launched through a multiprocessing forkserver.
    grandchild_code = (
        "import os, sys\npayload = bytearray(4 * 1024 * 1024)\nprint(os.getpid(), flush=True)\nsys.stdin.read()\n"
    )
    child_code = (
        "import subprocess, sys\n"
        f"worker = subprocess.Popen([sys.executable, '-c', {grandchild_code!r}], stdin=subprocess.PIPE)\n"
        "try:\n"
        "    sys.stdin.read()\n"
        "finally:\n"
        "    worker.communicate(timeout=5)\n"
    )
    with subprocess.Popen(
        [sys.executable, "-c", child_code], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as child:
        assert child.stdout is not None
        try:
            assert select.select([child.stdout], [], [], 10)[0], "Grandchild did not start"
            grandchild_pid = int(child.stdout.readline())
            with pytest.raises(RuntimeError, match="training failed"):
                with profile_cpu_memory(str(tmp_path), rank=7, global_step=63, sample_interval=0.02) as profiler:
                    sample = _wait_for_sample(profiler.output_path, 64, grandchild_pid)
                    rows = {row["pid"]: row for row in sample["processes"]}
                    assert {os.getpid(), child.pid, grandchild_pid} <= rows.keys()
                    assert rows[grandchild_pid]["ppid"] == child.pid
                    assert rows[grandchild_pid]["rss_bytes"] >= 4 * 1024 * 1024
                    assert rows[grandchild_pid]["create_time"] > 0
                    assert sample["rank"] == 7
                    assert sample["totals"]["rss_bytes"] == sum(row["rss_bytes"] for row in rows.values())
                    profiler.set_step(65)
                    _wait_for_sample(profiler.output_path, 65, grandchild_pid)
                    raise RuntimeError("training failed")
            assert not profiler._thread.is_alive()
            assert profiler._stream.closed
        finally:
            child.communicate(timeout=10)


def test_inaccessible_and_vanishing_children_do_not_discard_other_processes() -> None:
    root = Mock(spec=psutil.Process)
    root.pid = 10
    root.ppid.return_value = 1
    root.create_time.return_value = 123.0
    root.memory_info.return_value = SimpleNamespace(rss=100)
    root.memory_full_info.return_value = SimpleNamespace(rss=100, pss=80, uss=60)
    inaccessible = Mock(spec=psutil.Process)
    inaccessible.pid = 11
    inaccessible.ppid.return_value = 10
    inaccessible.create_time.return_value = 124.0
    inaccessible.memory_info.return_value = SimpleNamespace(rss=50)
    inaccessible.memory_full_info.side_effect = psutil.AccessDenied(11)
    vanished = Mock(spec=psutil.Process)
    vanished.pid = 12
    vanished.ppid.side_effect = psutil.NoSuchProcess(12)
    root.children.return_value = [inaccessible, vanished]

    rows = collect_process_memory(root)

    assert {row["pid"] for row in rows} == {10, 11}
    assert rows[0]["pss_bytes"] == 80
    assert rows[1]["rss_bytes"] == 50
    assert rows[1]["pss_bytes"] is None
    assert rows[1]["uss_bytes"] is None
    root.children.assert_called_once_with(recursive=True)
