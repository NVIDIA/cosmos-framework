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

import contextlib
import json
import logging
import math
import os
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import TextIO, TypedDict

import psutil

_LOGGER = logging.getLogger(__name__)


class ProcessMemory(TypedDict):
    pid: int
    ppid: int
    create_time: float
    rss_bytes: int
    pss_bytes: int | None
    uss_bytes: int | None


def collect_process_memory(root: psutil.Process) -> list[ProcessMemory]:
    """Sample the rank and descendants, including workers below a forkserver.

    PSS apportions shared resident pages; USS counts private resident pages.
    RSS includes shared pages in every process, so summing RSS double-counts them.
    A process that exits during collection does not invalidate the other rows.
    """
    try:
        processes = [root, *root.children(recursive=True)]
    except psutil.Error as error:
        _LOGGER.warning("Cannot enumerate CPU memory descendants of PID %s: %s", root.pid, error)
        processes = [root]
    rows: list[ProcessMemory] = []
    for process in processes:
        try:
            ppid = process.ppid()
            create_time = process.create_time()
            rss_bytes = process.memory_info().rss
            pss_bytes: int | None = None
            uss_bytes: int | None = None
            try:
                full_info = process.memory_full_info()
                rss_bytes = full_info.rss
                pss_bytes = getattr(full_info, "pss", None)
                uss_bytes = getattr(full_info, "uss", None)
            except (psutil.AccessDenied, NotImplementedError) as error:
                _LOGGER.warning("Cannot read PSS/USS for PID %s: %s", process.pid, error)
            rows.append(
                ProcessMemory(
                    pid=process.pid,
                    ppid=ppid,
                    create_time=create_time,
                    rss_bytes=rss_bytes,
                    pss_bytes=pss_bytes,
                    uss_bytes=uss_bytes,
                )
            )
        except psutil.Error as error:
            _LOGGER.warning("Skipping CPU memory sample for PID %s: %s", process.pid, error)
    return rows


def _sum_available_memory(values: list[int | None]) -> int | None:
    if any(value is None for value in values):
        return None
    return sum(value for value in values if value is not None)


class CpuMemoryProfiler:
    """Write bounded, sampled process-tree memory telemetry without collectives.

    ``output_dir`` is the final CPU-memory artifact root. Each invocation uses
    its own session directory so relaunches cannot overwrite previous captures.
    Samples measure resident memory, not allocation stacks or exact peak usage.
    Totals cover successfully observed processes; vanished or inaccessible
    processes are skipped. Unavailable PSS/USS values and totals are null.
    """

    def __init__(self, output_dir: str, *, rank: int, global_step: int, sample_interval: float = 5.0) -> None:
        if not math.isfinite(sample_interval) or sample_interval <= 0:
            raise ValueError("CPU memory sample_interval must be finite and positive.")
        self.rank: int = rank
        self.sample_interval: float = sample_interval
        self._step: int = global_step + 1
        self._root: psutil.Process = psutil.Process(os.getpid())
        self._stop: threading.Event = threading.Event()
        session_dir = Path(output_dir) / f"session_{time.time_ns()}_rank{rank}_{os.getpid()}"
        session_dir.mkdir(parents=True, exist_ok=False)
        self.output_path: Path = session_dir / f"rank{rank}.jsonl"
        self._stream: TextIO = self.output_path.open("x", encoding="utf-8")
        self._thread: threading.Thread = threading.Thread(target=self._run, name=f"cpu-memory-rank{rank}", daemon=True)

    def set_step(self, iteration: int) -> None:
        """Label subsequent samples with the currently pending training step."""
        self._step = iteration

    def start(self) -> None:
        self._thread.start()
        _LOGGER.info("CPU process memory samples will be saved at %s", self.output_path)

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                # Read the step label before probing processes; a sample can span
                # a step boundary and is associated with its collection start.
                iteration = self._step
                timestamp = time.time()
                processes = collect_process_memory(self._root)
                totals = {
                    "rss_bytes": _sum_available_memory([process["rss_bytes"] for process in processes]),
                    "pss_bytes": _sum_available_memory([process["pss_bytes"] for process in processes]),
                    "uss_bytes": _sum_available_memory([process["uss_bytes"] for process in processes]),
                }
                self._stream.write(
                    json.dumps(
                        {
                            "timestamp": timestamp,
                            "rank": self.rank,
                            "iteration": iteration,
                            "root_pid": self._root.pid,
                            "processes": processes,
                            "totals": totals,
                        }
                    )
                    + "\n"
                )
                self._stream.flush()
                self._stop.wait(self.sample_interval)
        except Exception:
            # An optional diagnostic must not terminate training. Preserve all
            # complete records and make a stopped sampler visible in the logs.
            _LOGGER.exception("CPU memory sampling stopped for rank %s", self.rank)

    def close(self) -> None:
        self._stop.set()
        if self._thread.ident is not None:
            self._thread.join()
        self._stream.close()


@contextlib.contextmanager
def profile_cpu_memory(
    output_dir: str, *, rank: int, global_step: int, sample_interval: float = 5.0
) -> Iterator[CpuMemoryProfiler]:
    profiler = CpuMemoryProfiler(output_dir, rank=rank, global_step=global_step, sample_interval=sample_interval)
    try:
        profiler.start()
        yield profiler
    finally:
        profiler.close()
