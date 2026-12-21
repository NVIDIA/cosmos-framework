# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Hardware-counter throughput for the cost-model benchmark, read the way ``ofu/<GPU>`` is.

The benchmark's own TFLOP/s is analytic: model FLOPs from the architecture descriptor
divided by measured time. This module adds a number that does not depend on that FLOP
model, from the GPU's own counters, using the same source and formula as the training
``OFUCallback`` (``callbacks/ofu.py``): ``nvidia-smi dmon --gpm-metrics 5`` reports
Tensor Core activity (``mmaact``, percent of cycles) and the SM clock (``pclk``), and::

    OFU = mmaact * (pclk / max_pclk)          hardware TFLOP/s = OFU * peak TFLOP/s

Two differences from the callback, both because a benchmark point is short (about ten
steps): dmon samples every second rather than every five, and only rows that arrive
inside the timed window are kept -- the first row after the window opens is dropped,
since it averages over an interval that began before it. As in the callback, one dmon
per node (on local rank 0) covers every GPU of that node, and rows with an impossible
value are dropped.

What the number is and is not: ``mmaact`` is the fraction of cycles the Tensor Core
pipe is busy, at whatever precision the kernel issues, so OFU times the dense BF16 peak
is an estimate of tensor FLOP/s, not a count of operations. It counts everything that
runs on Tensor Cores during the window -- activation-checkpoint recompute, padding,
masked attention tiles, the VAE encode -- and nothing that runs on CUDA cores. It is
measured over the full timed step, so compare it to the analytic figure over the full
step, not the VAE-subtracted one.
"""

from __future__ import annotations

import os
import subprocess
import threading
import time
from collections import defaultdict
from typing import Any

import torch
import torch.distributed as dist

from cosmos_framework.runtime.logging import log
from cosmos_framework.runtime.profiling.device_capability import get_arch_tag
from cosmos_framework.runtime.profiling.ofu_counters import (
    DMON_COLUMNS,
    dmon_command,
    hardware_target,
    ofu_percent,
    parse_dmon_header,
    parse_dmon_row,
    plausible_dmon_row,
)

# dmon's minimum interval; a ten-step point at ~10 s/step then yields ~100 rows per GPU.
DMON_INTERVAL_SEC = 1


class TensorActivitySampler:
    """Node-local ``nvidia-smi dmon`` GPM reader whose rows are kept only inside a timed window.

    Every rank constructs one; only local rank 0 launches dmon, the others hold no
    process and contribute nothing to :meth:`reduce`, which every rank must still call.
    """

    def __init__(self, local_rank: int, interval_sec: int = DMON_INTERVAL_SEC) -> None:
        self.target = hardware_target(get_arch_tag())
        self.interval_sec = interval_sec
        self.is_sampler = local_rank == 0
        self._process: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._columns: tuple[int, int, int] | None = None
        self._recording = False
        self._window_open_time = 0.0
        self._window: list[tuple[int, float, float]] = []
        self._rejected = 0

    def start(self) -> None:
        """Launch dmon on local rank 0. A failure is logged and leaves the sampler inert."""
        if not self.is_sampler:
            return
        cmd = dmon_command(self.interval_sec)
        try:
            self._process = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1
            )
        except OSError as error:
            log.warning(f"TensorActivitySampler: could not launch {' '.join(cmd)}: {error}", rank0_only=False)
            return
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()

    def close(self) -> None:
        """Stop dmon and its reader thread."""
        if self._process is not None:
            self._process.terminate()
            try:
                self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._process.kill()
            self._process = None
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None

    def begin_window(self) -> None:
        """Start keeping rows. Call right before the first timed step."""
        with self._lock:
            self._window = []
            self._rejected = 0
            self._window_open_time = time.monotonic()
            self._recording = True

    def end_window(self) -> None:
        """Stop keeping rows. Call after the timed steps have synchronized."""
        with self._lock:
            self._recording = False

    def _parse_header(self, line: str) -> None:
        found = parse_dmon_header(line)
        if len(found) == len(DMON_COLUMNS):
            self._columns = (found["gpu"], found["mmaact"], found["pclk"])

    def _read(self) -> None:
        assert self._process is not None and self._process.stdout is not None
        for raw in self._process.stdout:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("#"):
                # dmon reprints its header; re-parse so a missed first header recovers.
                self._parse_header(line)
                continue
            if self._columns is None:
                continue
            arrived = time.monotonic()
            row = parse_dmon_row(line, self._columns)
            if row is None:
                # "-" for a metric GPM could not read this interval.
                continue
            with self._lock:
                # The first row after the window opens averages an interval that started before it.
                if not self._recording or arrived < self._window_open_time + self.interval_sec:
                    continue
                if not plausible_dmon_row(row[1], row[2]):
                    self._rejected += 1
                    continue
                self._window.append(row)

    def reduce(self, peak_tflops_per_gpu: float | None) -> dict[str, Any] | None:
        """Combine every node's window into job-wide figures. Collective: call on every rank.

        Each GPU's OFU is the mean over its rows; the job's OFU is the mean over GPUs, so
        a GPU with more rows does not weigh more. Returns ``None`` when no GPU produced a
        row (dmon missing, or a window shorter than two dmon intervals).
        """
        with self._lock:
            rows = list(self._window)
            rejected = self._rejected
        max_pclk = self.target.max_pclk_mhz
        per_gpu: dict[int, list[tuple[float, float, float]]] = defaultdict(list)
        for gpu, mmaact, pclk in rows:
            per_gpu[gpu].append((ofu_percent(mmaact, pclk, max_pclk), mmaact, pclk))
        gpu_means = [tuple(sum(column) / len(values) for column in zip(*values)) for values in per_gpu.values()]

        # NCCL reduces device tensors; CPU only where there is no GPU (unit tests).
        device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
        sums = torch.tensor(
            [
                sum(mean[0] for mean in gpu_means),
                sum(mean[1] for mean in gpu_means),
                sum(mean[2] for mean in gpu_means),
                float(len(gpu_means)),
                float(len(rows)),
                float(rejected),
            ],
            dtype=torch.float64,
            device=device,
        )
        extremes = torch.tensor(
            [
                -min((mean[0] for mean in gpu_means), default=float("inf")),
                max((mean[0] for mean in gpu_means), default=float("-inf")),
            ],
            dtype=torch.float64,
            device=device,
        )
        if dist.is_initialized():
            dist.all_reduce(sums, op=dist.ReduceOp.SUM)
            dist.all_reduce(extremes, op=dist.ReduceOp.MAX)
        ofu_sum, mmaact_sum, pclk_sum, gpus, num_rows, num_rejected = sums.tolist()
        if gpus == 0:
            return None
        ofu = ofu_sum / gpus / 100.0
        return {
            "source": f"nvidia-smi dmon --gpm-metrics 5 -d {self.interval_sec}",
            "hardware": self.target.name,
            "max_pclk_mhz": max_pclk,
            "ofu": ofu,
            "ofu_min": -extremes[0].item() / 100.0,
            "ofu_max": extremes[1].item() / 100.0,
            "mmaact": mmaact_sum / gpus / 100.0,
            "pclk_mhz": pclk_sum / gpus,
            # Unknown without the device's peak; OFU and its inputs do not need it.
            "hardware_tflops_per_gpu": ofu * peak_tflops_per_gpu if peak_tflops_per_gpu else None,
            "gpus": int(gpus),
            "rows": int(num_rows),
            "rejected_rows": int(num_rejected),
        }


def local_rank() -> int:
    """This process's rank within its node, as torchrun sets it."""
    return int(os.environ.get("LOCAL_RANK", "0"))
