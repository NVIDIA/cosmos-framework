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

"""Buffered per-step CUDA allocator diagnostics without device synchronization."""

import json
import logging
import os
import socket
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, TextIO

import torch
import wandb

_LOGGER = logging.getLogger(__name__)
_COUNTERS = ("num_alloc_retries", "num_ooms", "num_sync_all_streams", "num_device_alloc", "num_device_free")
_MEMORY_KEYS = (
    "allocated_bytes.all.current",
    "reserved_bytes.all.current",
    "active_bytes.all.current",
    "inactive_split_bytes.all.current",
    "allocated_bytes.all.peak",
    "reserved_bytes.all.peak",
    *_COUNTERS,
)
_BATCH_KEYS = (
    "batch_size",
    "is_image_batch",
    "image_batch_size",
    "video_batch_size",
    "und_token_length",
    "gen_token_length",
    "vision_token_length",
    "action_token_length",
    "sound_token_length",
)


class AllocatorStats:
    """Record allocator counters and existing timings, keeping no tensor references.

    Timings come from the trainer's existing host-wall measurements. Allocator
    peaks are *since the last external reset*, not per-step peaks. Nothing here
    starts timers, resets counters, synchronizes CUDA, or communicates ranks.
    Memory outside PyTorch's allocator (for example NCCL buffers) is not included.
    """

    def __init__(self, output_dir: str, *, rank: int, flush_interval: int = 10, wandb_interval: int = 50) -> None:
        if flush_interval <= 0 or wandb_interval <= 0:
            raise ValueError("Allocator statistics intervals must be positive")
        self.rank: int = rank
        self.device: int = torch.cuda.current_device()
        self.flush_interval: int = flush_interval
        self.wandb_interval: int = wandb_interval
        self.host: str = socket.gethostname()
        self.pid: int = os.getpid()
        self.session_id: str = f"{self.host}-{self.pid}-{time.time_ns()}"
        self.output_path: Path = (
            Path(output_dir) / "allocator_stats" / os.environ.get("SLURM_JOB_ID", "local") / f"rank_{rank:05d}.jsonl"
        )
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self._file: TextIO | None = self.output_path.open("a", buffering=64 * 1024)
        self._written: int = 0
        self._record: dict[str, Any] | None = None
        self._window: list[dict[str, Any]] = []
        self._wandb_defined: bool = False
        self._wandb_failed: bool = False

    def _memory(self) -> dict[str, int]:
        stats = torch.cuda.memory_stats(self.device)
        # Omit unsupported counters instead of reporting a misleading zero.
        return {key: stats[key] for key in _MEMORY_KEYS if key in stats}

    def begin_step(self, iteration: int) -> None:
        """Start one optimizer step; repeated calls accumulate its microsteps."""
        if self._record is not None:
            if self._record["iteration"] != iteration:
                raise ValueError("Finish the active allocator statistics step before starting another")
            return
        self._record = {
            "iteration": iteration,
            "rank": self.rank,
            "host": self.host,
            "pid": self.pid,
            "session_id": self.session_id,
            "timestamp_start": time.time(),
            "timing_kind": "host_wall",
            "timing_source": "training_timer",
            "peak_scope": "since_external_reset",
            "timing_s": {},
            "memory_start": self._memory(),
            "microbatches": [],
        }

    def record_timings(self, timings: Mapping[str, float]) -> None:
        """Accumulate existing per-microstep timings before callbacks reset them."""
        if self._record is not None:
            for name, duration in timings.items():
                timing = self._record["timing_s"]
                timing[name] = timing.get(name, 0.0) + duration

    def record_batch(self, output: Mapping[str, Any], *, attention_implementation: str | None = None) -> None:
        """Copy only primitive metadata from the actual CP-selected model output."""
        if self._record is None:
            return
        batch: dict[str, Any] = {
            key: output[key] for key in _BATCH_KEYS if key in output and type(output[key]) in (int, bool)
        }
        if isinstance(attention_implementation, str):
            batch["attention_implementation"] = attention_implementation
        if "und_token_length" in batch and "gen_token_length" in batch:
            batch["total_tokens"] = batch["und_token_length"] + batch["gen_token_length"]
        lengths = output.get("split_lens")
        if isinstance(lengths, (list, tuple)) and lengths and all(type(value) is int for value in lengths):
            batch["sequence_lengths"] = {
                "count": len(lengths),
                "min": min(lengths),
                "max": max(lengths),
                "sum": sum(lengths),
                "sum_squares": sum(value * value for value in lengths),
            }
        for key in ("num_vision_items_per_sample", "num_views_per_vision_item"):
            values = output.get(key)
            if isinstance(values, (list, tuple)) and all(type(value) is int for value in values):
                batch[key] = list(values)
        modes = output.get("attn_modes")
        if isinstance(modes, (list, tuple)) and all(isinstance(value, str) for value in modes):
            batch["attention_mode_counts"] = {value: modes.count(value) for value in set(modes)}
        self._record["microbatches"].append(batch)

    def finish_step(self) -> None:
        """Append a completed step after callbacks and profiler exports have finished."""
        self._finish("complete")

    def _finish(self, status: str) -> None:
        record = self._record
        if record is None:
            return
        record["timestamp"] = time.time()
        record["status"] = status
        record["memory_end"] = self._memory()
        record["counter_delta"] = {
            key: record["memory_end"][key] - record["memory_start"][key]
            for key in _COUNTERS
            if key in record["memory_end"] and key in record["memory_start"]
        }
        self._record = None
        if self._file is not None:
            try:
                self._file.write(json.dumps(record, separators=(",", ":")) + "\n")
                self._written += 1
                if self._written % self.flush_interval == 0:
                    self._file.flush()
            except OSError:
                _LOGGER.warning("Disabling allocator JSONL output after a write failure", exc_info=True)
                self._close_file()
        if status == "complete" and self.rank == 0 and wandb.run is not None and not self._wandb_failed:
            self._window.append(record)
            if record["iteration"] % self.wandb_interval == 0:
                self._log_wandb(record["iteration"])

    def _log_wandb(self, iteration: int) -> None:
        """Publish rank-zero window summaries; JSONL retains the other ranks."""
        payload: dict[str, int | float] = {"allocator_stats/iteration": iteration}
        payload["allocator_stats/rank0/window_steps"] = len(self._window)
        for key in _COUNTERS:
            values = [record["counter_delta"][key] for record in self._window if key in record["counter_delta"]]
            if values:
                payload[f"allocator_stats/rank0/{key}_delta"] = sum(values)
        for key in ("allocated_bytes.all.current", "reserved_bytes.all.current", "inactive_split_bytes.all.current"):
            values = [
                memory[key]
                for record in self._window
                for memory in (record["memory_start"], record["memory_end"])
                if key in memory
            ]
            if values:
                payload[f"allocator_stats/rank0/{key}_sampled_max"] = max(values)
        self._window.clear()
        try:
            if not self._wandb_defined:
                wandb.define_metric("allocator_stats/iteration")
                wandb.define_metric("allocator_stats/*", step_metric="allocator_stats/iteration")
                self._wandb_defined = True
            # Training callbacks may already have committed this iteration. Use a
            # custom axis rather than an explicit W&B step, which could be dropped.
            wandb.log(payload, commit=False)
        except Exception:
            self._wandb_failed = True
            _LOGGER.warning("Disabling allocator W&B summaries after a logging failure", exc_info=True)

    def _close_file(self) -> None:
        stream, self._file = self._file, None
        if stream is not None:
            try:
                stream.close()
            except OSError:
                _LOGGER.warning("Could not flush allocator JSONL output", exc_info=True)

    def close(self) -> None:
        """Flush buffered records, preserving a partially completed step on failure."""
        try:
            self._finish("interrupted")
        finally:
            self._close_file()
            self._window.clear()
