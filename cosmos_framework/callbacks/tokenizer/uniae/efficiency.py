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

"""Low-frequency, rank-aggregated timing for controlled tokenizer efficiency runs."""

from __future__ import annotations

import json
import time
from typing import Any

import torch
import torch.distributed as dist
from loguru import logger as logging

from cosmos_framework.callbacks.base import Callback
from cosmos_framework.parallelism import context as distributed

_GIB = float(1024**3)


class CriticalWallTimingCallback(Callback):
    """Report fixed-window critical wall after all earlier step-end callbacks.

    The callback starts before dataloading and stops after the callbacks ordered
    before it in the trainer configuration. One boundary collective reports
    critical, mean, and skewed rank wall plus allocator peaks. Its own
    aggregation and log emission occur after the timed interval.
    """

    def __init__(
        self,
        experiment_id: str,
        arm: str,
        warmup_steps: int = 50,
        window_steps: int = 50,
    ) -> None:
        super().__init__()
        if not experiment_id.strip():
            raise ValueError("experiment_id must be non-empty")
        if not arm.strip():
            raise ValueError("arm must be non-empty")
        if isinstance(warmup_steps, bool) or not isinstance(warmup_steps, int) or warmup_steps < 0:
            raise ValueError("warmup_steps must be a non-negative integer")
        if isinstance(window_steps, bool) or not isinstance(window_steps, int) or window_steps <= 0:
            raise ValueError("window_steps must be a positive integer")

        self.experiment_id: str = experiment_id
        self.arm: str = arm
        self.warmup_steps: int = warmup_steps
        self.window_steps: int = window_steps
        self._train_start_iteration: int = 0
        self._window_start_iteration: int | None = None
        self._window_start_time: float | None = None
        self._window_completed_steps: int = 0
        self._last_payload: dict[str, float | int | str] | None = None
        self._align_before_next_window: bool = True

    @staticmethod
    def _timing_device() -> torch.device:
        """Return the distributed timing device for the current rank."""
        if torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        return torch.device("cpu")

    def _reset_window(self) -> None:
        """Clear one completed or partial timing window."""
        self._window_start_iteration = None
        self._window_start_time = None
        self._window_completed_steps = 0

    def on_train_start(self, model: Any, iteration: int = 0) -> None:
        """Reset timing relative to the actual fresh or resumed iteration."""
        del model
        self._train_start_iteration = iteration
        self._last_payload = None
        self._align_before_next_window = True
        self._reset_window()

    def on_before_dataloading(self, iteration: int = 0) -> None:
        """Start a clean window immediately before its first dataload operation."""
        first_measured_iteration = self._train_start_iteration + self.warmup_steps
        if iteration < first_measured_iteration or self._window_start_time is not None:
            return

        distributed_world_size = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
        if self._align_before_next_window and distributed_world_size > 1:
            dist.barrier()
        self._align_before_next_window = False
        device = self._timing_device()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        self._window_start_iteration = iteration
        self._window_start_time = time.monotonic()

    def on_training_step_end(
        self,
        model: Any,
        data_batch: dict[str, Any],
        output_batch: dict[str, Any],
        loss: torch.Tensor,  # []
        iteration: int = 0,
    ) -> None:
        """Close and report a complete fixed-work optimizer-step window."""
        del model, data_batch, output_batch
        first_completed_measurement = self._train_start_iteration + self.warmup_steps + 1
        if iteration < first_completed_measurement:
            return
        if self._window_start_time is None or self._window_start_iteration is None:
            raise RuntimeError("Critical-wall timing window did not start before the measured optimizer step")

        self._window_completed_steps += 1
        if self._window_completed_steps < self.window_steps:
            return
        if self._window_completed_steps != self.window_steps:
            raise RuntimeError("Critical-wall timing window exceeded its configured optimizer-step count")

        device = loss.device if loss.device.type == "cuda" else self._timing_device()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        local_elapsed = time.monotonic() - self._window_start_time
        if local_elapsed <= 0:
            raise RuntimeError(f"Critical-wall timing requires positive elapsed time, got {local_elapsed}")

        max_allocated_gib = 0.0
        max_reserved_gib = 0.0
        if device.type == "cuda":
            max_allocated_gib = float(torch.cuda.max_memory_allocated(device)) / _GIB
            max_reserved_gib = float(torch.cuda.max_memory_reserved(device)) / _GIB
        local_values = torch.tensor(  # [3]
            [local_elapsed, max_allocated_gib, max_reserved_gib],
            device=device,
            dtype=torch.float64,
        )
        world_size = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
        if world_size > 1:
            gathered_values = torch.empty(world_size * 3, device=device, dtype=torch.float64)  # [world_size * 3]
            dist.all_gather_into_tensor(gathered_values, local_values)
        else:
            gathered_values = local_values
        rank_values = gathered_values.view(world_size, 3).detach().cpu()  # [world_size, 3]
        rank_wall = rank_values[:, 0]  # [world_size]
        critical_elapsed = float(rank_wall.max().item())
        mean_elapsed = float(rank_wall.mean().item())
        min_elapsed = float(rank_wall.min().item())
        global_allocated_gib = float(rank_values[:, 1].max().item())
        global_reserved_gib = float(rank_values[:, 2].max().item())
        rank_skew = critical_elapsed - min_elapsed

        payload: dict[str, float | int | str] = {
            "schema_version": 2,
            "experiment_id": self.experiment_id,
            "arm": self.arm,
            "window_start_iteration": self._window_start_iteration,
            "window_end_iteration": iteration,
            "window_steps": self.window_steps,
            "critical_wall_sec": critical_elapsed,
            "critical_step_time_sec": critical_elapsed / float(self.window_steps),
            "rank_wall_sec_max": critical_elapsed,
            "rank_wall_sec_mean": mean_elapsed,
            "rank_wall_sec_min": min_elapsed,
            "rank_wall_skew_sec": rank_skew,
            "rank_wall_skew_fraction": rank_skew / critical_elapsed,
            "peak_allocated_gib": global_allocated_gib,
            "peak_reserved_gib": global_reserved_gib,
        }
        self._last_payload = payload
        if distributed.is_rank0():
            logging.info("S4_EFFICIENCY_WINDOW " + json.dumps(payload, sort_keys=True, separators=(",", ":")))
        self._reset_window()
        self._align_before_next_window = True


__all__ = ["CriticalWallTimingCallback"]
