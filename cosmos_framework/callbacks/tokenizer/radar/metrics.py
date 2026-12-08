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

"""Training callbacks for the radar tokenizer."""

import atexit
import json
import math
import os
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from cosmos_framework.callbacks.tokenizer.radar.host_speed import last_training_iteration
from cosmos_framework.callbacks.tokenizer.uniae.metrics import MetricsLoggingCallback
from cosmos_framework.callbacks.tokenizer.uniae.training import GradientMonitorCallback


def _finite_or_none(value: float) -> float | None:
    """JSON has no NaN/Infinity; a non-finite scalar is logged as ``null`` so the line stays parseable."""
    return value if math.isfinite(value) else None


DIAGNOSTIC_SINKS = ("stdout", "file")


def _diagnostic_record(
    data_batch: dict[str, Any], output_batch: dict[str, Any], loss: torch.Tensor, *, batched_read: bool = False
) -> dict[str, Any]:
    """Sample provenance, loss and scalar terms of one micro-batch (``RADAR_DIAGNOSTIC`` minus the step fields).

    ``batched_read`` reads every scalar with one device-to-host copy instead of one per scalar; the values are the
    same (float64 holds every bf16 / fp32 / fp64 value exactly).
    """
    frame_ids = data_batch.get("frame_ids")
    if batched_read:
        term_keys = [
            key
            for key, value in output_batch.items()
            if key.startswith("loss") and isinstance(value, torch.Tensor) and value.numel() == 1
        ]
        loss_dict = output_batch.get("loss_dict", {})
        diag_keys = [key for key in loss_dict if "/debug_" in key]
        tensors = [loss, *(output_batch[key] for key in term_keys), *(loss_dict[key] for key in diag_keys)]
        values = torch.stack([t.detach().reshape(()).to(torch.float64) for t in tensors]).tolist()
        return {
            "rank": dist.get_rank() if dist.is_initialized() else 0,
            "keys": data_batch.get("__key__"),
            "modality": data_batch.get("modality"),
            "frame_ids": frame_ids.tolist() if isinstance(frame_ids, torch.Tensor) else None,
            "loss": _finite_or_none(values[0]),
            "terms": {
                key: _finite_or_none(v) for key, v in zip(term_keys, values[1 : 1 + len(term_keys)], strict=True)
            },
            "diagnostics": {
                key: _finite_or_none(v) for key, v in zip(diag_keys, values[1 + len(term_keys) :], strict=True)
            },
        }
    record = {
        "rank": dist.get_rank() if dist.is_initialized() else 0,
        "keys": data_batch.get("__key__"),
        "modality": data_batch.get("modality"),
        "frame_ids": frame_ids.tolist() if isinstance(frame_ids, torch.Tensor) else None,
        "loss": _finite_or_none(float(loss.detach())),
        "terms": {
            key: _finite_or_none(float(value.detach()))
            for key, value in output_batch.items()
            if key.startswith("loss") and isinstance(value, torch.Tensor) and value.numel() == 1
        },
        "diagnostics": {
            key: _finite_or_none(float(value.detach()))
            for key, value in output_batch.get("loss_dict", {}).items()
            if "/debug_" in key
        },
    }
    return record


class RadarMetricsLoggingCallback(MetricsLoggingCallback):
    """Console / W&B metric logging for radar tokenizer training.

    ``diagnostic_sink`` (``"stdout"``; keyword option) is where ``RadarDiagnosticLoggingCallback`` writes its
    ``RADAR_DIAGNOSTIC`` lines. It is accepted here so the recipe can set it once and keep it when a config override
    swaps in the diagnostic callback; this callback writes no diagnostic lines. It is an option rather than a
    defaulted parameter so the recipe without it renders exactly as before (``LazyCall`` renders defaults).
    """

    def __init__(
        self,
        log_interval: int = 50,
        log_to_wandb: bool = True,
        distributed_reduce_interval: int = 1,
        **options: Any,
    ) -> None:
        super().__init__(
            log_interval=log_interval,
            log_to_wandb=log_to_wandb,
            distributed_reduce_interval=distributed_reduce_interval,
        )
        unknown = set(options) - {"diagnostic_sink"}
        if unknown:
            raise TypeError(f"unknown {type(self).__name__} options {sorted(unknown)}")
        diagnostic_sink = options.get("diagnostic_sink", "stdout")
        if diagnostic_sink not in DIAGNOSTIC_SINKS:
            raise ValueError(f"diagnostic_sink must be one of {DIAGNOSTIC_SINKS}, got {diagnostic_sink!r}")
        self.diagnostic_sink = diagnostic_sink

    def on_training_step_end(
        self,
        model: Any,
        data_batch: dict[str, Any],
        output_batch: dict[str, Any],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        """As ``MetricsLoggingCallback``; with ``distributed_reduce_interval > 1`` the trainer's last step also closes
        the window, so the last steps of a run whose length is not a multiple of the interval are still reduced,
        logged and checked for non-finite losses."""
        interval = self.distributed_reduce_interval
        last = last_training_iteration(self) if interval > 1 and iteration % interval else None
        if last is None or iteration < last:
            super().on_training_step_end(model, data_batch, output_batch, loss, iteration=iteration)
            return
        self.distributed_reduce_interval = 1  # every rank reaches the same last step, so the collective matches
        try:
            super().on_training_step_end(model, data_batch, output_batch, loss, iteration=iteration)
        finally:
            self.distributed_reduce_interval = interval


class RadarDiagnosticLoggingCallback(RadarMetricsLoggingCallback):
    """Existing metric logging plus per-rank sample provenance on every step.

    One ``RADAR_DIAGNOSTIC`` line per micro-batch, printed at the optimizer step that consumes it, so gradient
    accumulation keeps every micro-batch's keys and loss (the step-end hook only sees the last micro-batch). With
    ``trainer.grad_accum_iter == 1`` the line is unchanged; with accumulation each line also carries
    ``micro_step`` (0-based position in the window).

    ``gradient_log_interval`` (optional) also logs the gradient norms every that many steps, exactly as
    ``GradientMonitorCallback``. Doing it here, in the metrics-logging slot that precedes ``grad_clip`` in the
    recipe, logs them before clipping; a monitor callback added by a config override would run after it.

    ``diagnostic_sink`` (default ``"stdout"``, unchanged): ``"file"`` writes the same ``RADAR_DIAGNOSTIC`` lines to a
    per-rank file, ``<diagnostic_dir>/radar_diagnostic_rank<rank>.jsonl`` (``diagnostic_dir`` defaults to
    ``<job dir>/diagnostics``), instead of printing them through the job's stdout (one ~5 kB line per rank and step
    on the v8 recipe). The file sink also reads each micro-batch's scalars with one device-to-host copy. The line
    content is identical.

    The file is flushed to the OS every ``diagnostic_flush_every`` steps (default 1: every step, so a killed job keeps
    every finished step's line; measured ~10 us per step on Lustre), before each checkpoint save and at train end.
    A step whose metric logging raises (the non-finite-loss abort) still writes its own lines, with either sink,
    before the error propagates, and an exit hook flushes lines still buffered when the process ends on an uncaught
    error (the trainer calls ``on_train_end`` only after a clean finish).
    """

    def __init__(
        self,
        log_interval: int = 50,
        log_to_wandb: bool = True,
        distributed_reduce_interval: int = 1,
        gradient_log_interval: int | None = None,
        diagnostic_sink: str = "stdout",
        diagnostic_dir: str | None = None,
        diagnostic_flush_every: int = 1,
    ) -> None:
        super().__init__(
            log_interval=log_interval,
            log_to_wandb=log_to_wandb,
            distributed_reduce_interval=distributed_reduce_interval,
            diagnostic_sink=diagnostic_sink,
        )
        if gradient_log_interval is not None and (
            isinstance(gradient_log_interval, bool) or int(gradient_log_interval) < 1
        ):
            raise ValueError(f"gradient_log_interval must be a positive integer, got {gradient_log_interval!r}")
        self.gradient_monitor = (
            None if gradient_log_interval is None else GradientMonitorCallback(log_interval=int(gradient_log_interval))
        )
        if isinstance(diagnostic_flush_every, bool) or int(diagnostic_flush_every) < 1:
            raise ValueError(f"diagnostic_flush_every must be a positive integer, got {diagnostic_flush_every!r}")
        self.diagnostic_dir = diagnostic_dir
        self.diagnostic_flush_every = int(diagnostic_flush_every)
        self._diagnostic_file: Any = None
        self._diagnostic_lines: list[str] = []
        self._exit_flush_registered = False

    def on_before_optimizer_step(
        self,
        model: Any,
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
        grad_scaler: torch.amp.GradScaler,
        iteration: int = 0,
    ) -> None:
        super().on_before_optimizer_step(model, optimizer, scheduler, grad_scaler, iteration=iteration)
        if self.gradient_monitor is not None:
            self.gradient_monitor.on_before_optimizer_step(
                model, optimizer, scheduler, grad_scaler, iteration=iteration
            )

    def on_training_step_batch_end(
        self,
        model: Any,
        data_batch: dict[str, Any],
        output_batch: dict[str, Any],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        super().on_training_step_batch_end(model, data_batch, output_batch, loss, iteration=iteration)
        record = _diagnostic_record(data_batch, output_batch, loss, batched_read=self.diagnostic_sink == "file")
        pending = getattr(self, "_diagnostic_records", None)
        if pending is None:
            pending = self._diagnostic_records = []
        pending.append(record)

    def on_training_step_end(
        self,
        model: Any,
        data_batch: dict[str, Any],
        output_batch: dict[str, Any],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        # The trainer calls the batch-end hook first; a caller that skips it still gets this step's line.
        records = getattr(self, "_diagnostic_records", None) or [_diagnostic_record(data_batch, output_batch, loss)]
        self._diagnostic_records = []
        accumulated = len(records) > 1
        # Every step preserves exact data order and per-modality diagnostics. Non-finite values are null
        # (see ``_finite_or_none``); allow_nan=False keeps the line strict JSON.
        texts = [
            "RADAR_DIAGNOSTIC "
            + json.dumps(
                {"iteration": iteration, **({"micro_step": micro_step} if accumulated else {}), **record},
                allow_nan=False,
            )
            for micro_step, record in enumerate(records)
        ]
        try:
            super().on_training_step_end(model, data_batch, output_batch, loss, iteration=iteration)
        except BaseException:
            # The non-finite-loss abort raises here; this step's lines are the ones that explain it.
            self._emit_diagnostics(texts, flush=True)
            raise
        self._emit_diagnostics(texts, flush=iteration % self.diagnostic_flush_every == 0)
        if self.gradient_monitor is not None:
            self.gradient_monitor.on_training_step_end(model, data_batch, output_batch, loss, iteration=iteration)

    def _emit_diagnostics(self, texts: list[str], flush: bool) -> None:
        if self.diagnostic_sink == "stdout":
            for text in texts:
                print(text, flush=True)
            return
        self._diagnostic_lines.extend(texts)
        if not self._exit_flush_registered:
            atexit.register(self._flush_diagnostics)
            self._exit_flush_registered = True
        if flush:
            self._flush_diagnostics()

    def _diagnostic_path(self) -> Path:
        root = self.diagnostic_dir
        if not root:
            job = getattr(getattr(self, "config", None), "job", None)
            root = os.path.join(job.path_local, "diagnostics") if job is not None else "diagnostics"
        Path(root).mkdir(parents=True, exist_ok=True)
        rank = dist.get_rank() if dist.is_initialized() else 0
        return Path(root) / f"radar_diagnostic_rank{rank:04d}.jsonl"

    def _flush_diagnostics(self) -> None:
        if not self._diagnostic_lines:
            return
        if self._diagnostic_file is None:
            self._diagnostic_file = open(self._diagnostic_path(), "a", buffering=1 << 20)  # noqa: SIM115
        self._diagnostic_file.write("\n".join(self._diagnostic_lines) + "\n")
        self._diagnostic_file.flush()
        self._diagnostic_lines = []

    def on_save_checkpoint_start(self, model: Any, iteration: int = 0) -> None:
        # Flush before each save, so the file holds every line up to the step before the checkpoint (the trainer
        # saves before the saved step's own line is written).
        super().on_save_checkpoint_start(model, iteration=iteration)
        self._flush_diagnostics()

    def on_train_end(self, model: Any, iteration: int = 0) -> None:
        super().on_train_end(model, iteration=iteration)
        self._flush_diagnostics()
        if self._exit_flush_registered:
            atexit.unregister(self._flush_diagnostics)
            self._exit_flush_registered = False
        if self._diagnostic_file is not None:
            self._diagnostic_file.close()
            self._diagnostic_file = None
