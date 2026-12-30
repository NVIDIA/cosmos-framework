# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Log packed-batch budget utilization independently of detailed loader diagnostics."""

import time
from collections import deque
from dataclasses import dataclass
from typing import Any

import torch

try:
    import wandb
except ImportError:
    wandb = None  # type: ignore[assignment]

from cosmos_framework.callbacks.base import Callback
from cosmos_framework.callbacks.packing_budget import PackingBudgetMetrics
from cosmos_framework.parallelism import context as distributed
from cosmos_framework.runtime.io import easy_io
from cosmos_framework.trainer.pipelines.base import PipelineBase


class _StepStamp:
    """End-of-microstep timestamp on the GPU timeline, or the host clock without CUDA.

    Recording a CUDA event only enqueues it, and its time is read only after
    ``done`` reports completion, so stamping never waits for the device.
    """

    def __init__(self) -> None:
        self._event: torch.cuda.Event | None = None
        self._host_sec: float = 0.0
        if torch.cuda.is_available():
            self._event = torch.cuda.Event(enable_timing=True)
            self._event.record()
        else:
            self._host_sec = time.perf_counter()

    def done(self) -> bool:
        return self._event is None or self._event.query()

    def seconds_since(self, start: "_StepStamp") -> float:
        if self._event is None or start._event is None:
            return self._host_sec - start._host_sec
        return start._event.elapsed_time(self._event) / 1000.0


@dataclass
class _PendingStep:
    start: _StepStamp
    end: _StepStamp
    bucket: str
    projected_sec: float


class PackingBudgetMonitor(Callback):
    """Aggregate consumed batches across ranks and log every ``every_n`` optimizer steps.

    Each training microstep that consumed a length-bucketed batch is also
    timed, from the end of the previous microstep to its own end, so the
    interval includes waiting for data; the last microstep of a step also
    includes the optimizer step. Without gradient accumulation a microstep is a
    step. Under context parallelism only the rank that owns the consumed batch
    knows its bucket and projection, and it records the microstep with them;
    timing per microstep keeps each measured interval matched to the one batch
    whose projection it is compared with, whatever the accumulation. Microsteps
    of unbucketed batches are not recorded, nor are intervals that contain a
    checkpoint save or validation, nor the first microstep after the callback
    starts, which has no previous end. Timing adds no host synchronization: a
    microstep is recorded once its end event has completed, at a later
    microstep or in a later logging window.
    """

    def __init__(self, every_n: int, save_s3: bool = False) -> None:
        super().__init__()
        self.every_n: int = every_n
        self.save_s3: bool = save_s3
        self._packing_budget: PackingBudgetMetrics = PackingBudgetMetrics()
        self._last_stamp: _StepStamp | None = None
        self._interrupted: bool = False
        self._pending_steps: deque[_PendingStep] = deque()

    def on_train_start(self, model: PipelineBase, iteration: int = 0) -> None:
        self._last_stamp = None
        self._interrupted = False

    def on_save_checkpoint_start(self, model: PipelineBase, iteration: int = 0) -> None:
        self._interrupted = True

    def on_validation_start(self, model: PipelineBase, dataloader_val: Any, iteration: int = 0) -> None:
        self._interrupted = True

    def on_training_step_batch_end(
        self,
        model: PipelineBase,
        data_batch: dict[str, Any],
        output_batch: dict[str, torch.Tensor],  # Each value has its model-defined shape.
        loss: torch.Tensor,  # []
        iteration: int = 0,
    ) -> None:
        # Count every gradient-accumulation microstep, once per consumed CP owner.
        parallel_dims = getattr(model, "parallel_dims", None)
        cp_window_slot: int | None = None
        if parallel_dims is not None and parallel_dims.cp_enabled:
            # The trainer advances this slot even when skip_model_update leaves
            # the model's own CP slot unchanged.
            cp_window_slot = self.trainer._cp_data_window.offset
        consumed = self._packing_budget.record_batch(model, data_batch, cp_window_slot=cp_window_slot)
        self._stamp_microstep(consumed)

    def on_training_step_end(
        self,
        model: PipelineBase,
        data_batch: dict[str, Any],
        output_batch: dict[str, torch.Tensor],  # Each value has its model-defined shape.
        loss: torch.Tensor,  # []
        iteration: int = 0,
    ) -> None:
        if iteration == 0 or iteration % self.every_n != 0:
            return

        # Fixed-size summaries count consumed batches rather than CP replicas.
        local = torch.tensor(self._packing_budget.summary(), dtype=torch.float64).cuda()  # [num_metrics]
        gathered = torch.stack(distributed.all_gather_tensor(local))  # [world_size,num_metrics]
        rows = gathered.cpu().tolist()  # [world_size,num_metrics]
        metrics = PackingBudgetMetrics.merge_summaries(rows)
        self._packing_budget = PackingBudgetMetrics()

        if not metrics:
            return
        if wandb.run:
            wandb.log(metrics, step=iteration)
        if self.save_s3 and distributed.is_rank0():
            easy_io.dump(metrics, f"s3://rundir/{self.__class__.__name__}/iter_{iteration:09d}.yaml")

    def _stamp_microstep(self, consumed: tuple[str, float] | None) -> None:
        """Stamp the end of a microstep and queue its interval if this rank consumed a bucketed batch."""
        end = _StepStamp()
        if self._last_stamp is not None and consumed is not None and not self._interrupted:
            bucket, projected_sec = consumed
            self._pending_steps.append(_PendingStep(self._last_stamp, end, bucket, projected_sec))
        self._last_stamp = end
        self._interrupted = False
        # Events complete in stream order, so the oldest pending microstep finishes first.
        while self._pending_steps and self._pending_steps[0].end.done():
            step = self._pending_steps.popleft()
            self._packing_budget.record_step(step.bucket, step.end.seconds_since(step.start), step.projected_sec)
