# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""OFU (Operational FLOPs Utilization) callback for OmniMoT training.

Computes and logs OFU metrics by launching ``nvidia-smi dmon`` as a background
subprocess and parsing the Tensor Core activity (mmaact) and processor clock
(pclk) columns.  OFU is defined as::

    OFU = mmaact * (pclk / max_pclk)

where ``max_pclk`` is the max boost clock for the detected hardware (e.g.
1980 MHz for H100, 2062 MHz for GB200, 2070 MHz for GB300).  The result is in the 0-100 range.
"""

from __future__ import annotations

import subprocess
import threading
import time
from collections import defaultdict
from typing import TYPE_CHECKING, Any

import torch

try:
    import wandb
except ImportError:
    wandb = None  # type: ignore[assignment]

from cosmos_framework.callbacks.every_n import EveryN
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
from cosmos_framework.trainer.pipelines.base import PipelineBase

if TYPE_CHECKING:
    from cosmos_framework.trainer.trainer import Trainer
from cosmos_framework.parallelism.context import is_rank0, rank0_only
from cosmos_framework.runtime.logging import log

# dmon reports every 5 s; this long without a valid row (12 reports) means the reader is not getting samples.
_STALE_SAMPLES_SECONDS = 60.0


class OFUCallback(EveryN):
    """Callback that computes and logs Operational FLOPs Utilization (OFU) to W&B.

    OFU = mmaact * (pclk / max_pclk), where mmaact is the MMA activity
    percentage and pclk is the current processor clock from ``nvidia-smi dmon``.
    ``max_pclk`` is determined from the detected hardware (H100, GB200 or GB300).
    The result is in the 0-100 range.

    The callback launches ``nvidia-smi dmon`` as a background subprocess on
    ``on_train_start`` and a daemon thread continuously reads its output.
    At every logging interval, accumulated samples are consumed, averaged per GPU
    and overall, and logged to W&B under ``ofu/{hardware_name}``. dmon samples every
    5 s, so an interval shorter than that may have no new sample: it logs nothing,
    and its samples are reported with the next interval that has one. Rows with an
    impossible value (mmaact outside 0-100, or a non-positive pclk) are dropped: a
    single corrupt GPM reading would otherwise dominate the interval's mean. Dropped
    rows are counted in ``ofu/rejected_samples``.

    Args:
        hit_thres: Number of warm-up training iterations to skip before logging.
    """

    def __init__(
        self,
        *args: Any,
        hit_thres: int = 5,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.hardware_target = hardware_target(get_arch_tag())
        self.hit_thres = hit_thres

        # Subprocess state
        self._process: subprocess.Popen | None = None
        self._reader_thread: threading.Thread | None = None
        self._stop_event = threading.Event()

        # Buffered samples protected by a lock: list of (gpu_idx, mmaact, pclk)
        self._lock = threading.Lock()
        self._samples: list[tuple[int, float, float]] = []
        # Rows dropped for an impossible value since the last logged interval (also protected by the lock)
        self._rejected: int = 0
        # time.monotonic() of the last valid row (or of the launch), and whether the current stall was reported
        self._last_sample_time: float = time.monotonic()
        self._stall_reported: bool = False

        # Column indices parsed from the header (set by _reader_loop)
        self._col_gpu: int | None = None
        self._col_mmaact: int | None = None
        self._col_pclk: int | None = None

        # Warm-up counter
        self._hit_counter: int = 0

    # ------------------------------------------------------------------ #
    # Background reader
    # ------------------------------------------------------------------ #

    def _parse_header(self, line: str) -> bool:
        """Parse a dmon header line to locate column indices.

        Called on every ``#`` line because nvidia-smi dmon reprints the header
        every few seconds.  Returns True if ``gpu``, ``mmaact``, and ``pclk``
        columns are all found; warns only when the column-names line (identified
        by the presence of ``gpu``) lacks a required column.  Silently ignores
        the units line (``# Idx  W  C ...``) which does not contain ``gpu``.
        """
        found = parse_dmon_header(line)
        if len(found) == len(DMON_COLUMNS):
            if self._col_mmaact is None:
                log.info(f"OFUCallback: found mmaact at column {found['mmaact']}, pclk at column {found['pclk']}")
            self._col_gpu, self._col_mmaact, self._col_pclk = (found[name] for name in DMON_COLUMNS)
            return True
        if "gpu" in found:
            missing = [name for name in DMON_COLUMNS if name not in found]
            cols = line.lstrip("#").strip().split()
            log.warning(
                f"OFUCallback: column(s) {missing} not found in nvidia-smi dmon header: {cols}. "
                "OFU metrics will not be available."
            )
        return False

    def _reader_loop(self) -> None:
        """Background thread that reads nvidia-smi dmon output line-by-line."""
        assert self._process is not None and self._process.stdout is not None

        for line in self._process.stdout:
            if self._stop_event.is_set():
                break
            line = line.strip()
            if not line:
                continue

            # Header lines repeat every few seconds — always re-parse so that a
            # missed or failed first parse is recovered on the next occurrence.
            if line.startswith("#"):
                self._parse_header(line)
                continue

            # Skip data lines until we have column indices
            if self._col_gpu is None or self._col_mmaact is None or self._col_pclk is None:
                continue

            row = parse_dmon_row(line, (self._col_gpu, self._col_mmaact, self._col_pclk))
            if row is None:
                continue
            gpu_idx, mmaact, pclk = row

            if not plausible_dmon_row(mmaact, pclk):
                with self._lock:
                    self._rejected += 1
                    first_in_interval = self._rejected == 1
                if first_in_interval:
                    log.warning(
                        f"OFUCallback: dropping nvidia-smi dmon row with an impossible value (mmaact {mmaact}, expected "
                        f"0-100; pclk {pclk} MHz, expected > 0): {line!r}. Further drops in this interval are only "
                        "counted in ofu/rejected_samples."
                    )
                continue

            with self._lock:
                self._samples.append((gpu_idx, mmaact, pclk))
                self._last_sample_time = time.monotonic()

    # ------------------------------------------------------------------ #
    # Lifecycle hooks
    # ------------------------------------------------------------------ #

    def on_train_start(self, model: PipelineBase, iteration: int = 0) -> None:
        if not is_rank0():
            return

        try:
            # --gpm-metrics 5 means that we access Tensor Activity under mmaact column.
            # -d 5 means that we sample the data every 5 seconds.
            cmd = dmon_command(5)
            self._process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,  # line-buffered
            )
            self._last_sample_time = time.monotonic()
            self._reader_thread = threading.Thread(target=self._reader_loop, daemon=True)
            self._reader_thread.start()
            log.info(f"OFUCallback: launched nvidia-smi dmon --gpm-metrics 5")
        except FileNotFoundError:
            log.warning("OFUCallback: nvidia-smi not found, OFU metrics will not be available")
        except Exception as e:
            log.warning(f"OFUCallback: failed to launch nvidia-smi dmon: {e}")

    def on_train_end(self, model: PipelineBase, iteration: int = 0) -> None:
        if not is_rank0():
            return
        self._stop_event.set()
        if self._process is not None:
            try:
                self._process.terminate()
                self._process.wait(timeout=5)
            except ProcessLookupError:
                pass  # already exited
            except subprocess.TimeoutExpired:
                self._process.kill()
            self._process = None
        if self._reader_thread is not None:
            self._reader_thread.join(timeout=5)
            self._reader_thread = None

    # ------------------------------------------------------------------ #
    # Per-step gating
    # ------------------------------------------------------------------ #

    def on_training_step_end(
        self,
        model: PipelineBase,
        data_batch: dict[str, torch.Tensor],
        output_batch: dict[str, torch.Tensor],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        # All ranks must enter super().on_training_step_end() so they reach the
        # distributed barrier inside EveryN.  Only rank 0 has samples to clear.
        if self._hit_counter < self.hit_thres:
            self._hit_counter += 1
            if self._hit_counter == self.hit_thres:
                # Discard samples collected during warm-up (compilation, allocation, etc.)
                with self._lock:
                    self._samples.clear()
                    self._rejected = 0
            return
        # Delegate to EveryN for the periodic reporting logic
        super().on_training_step_end(model, data_batch, output_batch, loss, iteration)

    # ------------------------------------------------------------------ #
    # Periodic reporting
    # ------------------------------------------------------------------ #

    @rank0_only
    def every_n_impl(
        self,
        trainer: Trainer,
        model: PipelineBase,
        data_batch: dict[str, torch.Tensor],
        output_batch: dict[str, torch.Tensor],
        loss: torch.Tensor,
        iteration: int,
    ) -> None:
        if self._process is None:
            return

        # Drain buffered samples
        with self._lock:
            samples = list(self._samples)
            self._samples.clear()
            since_last_sample = time.monotonic() - self._last_sample_time
            # An interval without valid samples logs nothing, so its drops are reported with the next logged interval.
            rejected = self._rejected
            if samples:
                self._rejected = 0

        if not samples:
            # dmon samples every 5 s, so an interval shorter than that can be empty; the next interval with a sample
            # reports it. Warn if dmon exited, or once per stall if it runs but no row has parsed for a while (for
            # example rows of "-" values).
            if self._process.poll() is not None:
                log.warning(
                    f"OFUCallback: nvidia-smi dmon exited (code {self._process.returncode}); no OFU samples at "
                    f"iteration {iteration}."
                )
            elif since_last_sample > _STALE_SAMPLES_SECONDS and not self._stall_reported:
                self._stall_reported = True
                log.warning(
                    f"OFUCallback: no valid nvidia-smi dmon sample for {since_last_sample:.0f} s at iteration "
                    f"{iteration}; check that its mmaact and pclk columns report values."
                )
            return
        self._stall_reported = False

        # Compute per-GPU OFU: mmaact * (pclk / max_pclk)
        max_pclk = self.hardware_target.max_pclk_mhz
        gpu_ofu: dict[int, list[float]] = defaultdict(list)
        gpu_mmaact: dict[int, list[float]] = defaultdict(list)
        gpu_pclk: dict[int, list[float]] = defaultdict(list)
        for gpu_idx, mmaact, pclk in samples:
            gpu_ofu[gpu_idx].append(ofu_percent(mmaact, pclk, max_pclk))
            gpu_mmaact[gpu_idx].append(mmaact)
            gpu_pclk[gpu_idx].append(pclk)

        # Overall averages across all GPUs and samples
        all_ofu = [v for vals in gpu_ofu.values() for v in vals]
        all_mmaact = [v for vals in gpu_mmaact.values() for v in vals]
        all_pclk = [v for vals in gpu_pclk.values() for v in vals]

        log_info: dict[str, float] = {
            f"ofu/{self.hardware_target.name}": sum(all_ofu) / len(all_ofu),
            "ofu/mmaact": sum(all_mmaact) / len(all_mmaact),
            "ofu/avg_pclk_mhz": sum(all_pclk) / len(all_pclk),
            "ofu/num_samples": float(len(samples)),
            "ofu/rejected_samples": float(rejected),
        }

        if wandb is not None and wandb.run is not None:
            wandb.log(log_info, step=iteration)
