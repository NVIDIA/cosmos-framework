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

"""Stop training at the step boundary after a preemption/timeout trigger, so the end-of-training save is the
emergency checkpoint.

The generic trainer saved on cadence, on the wall clock and at train end, but nothing saved on a signal: a Slurm
timeout or preemption lost everything since the last cadence/wall-clock save, and the loss was bounded only by the
wall-clock interval. This callback polls :class:`~cosmos_framework.runtime.termination.TerminationWatch`
(rank-consistent) and, on a trigger, lowers ``trainer.max_iterations`` to the current iteration: the loop exits at
this boundary, ``checkpoint.save_on_train_end`` writes the checkpoint (unless this iteration already saved one) and
``Trainer.finalize`` drains the async writer -- the same path a run takes when it finishes, so the checkpoint is
exactly as resumable. With ``save_on_train_end=False`` the callback saves the checkpoint itself at train end, so a
trigger never ends a run without one. A trigger inside a context-parallel data window (the trainer's
``_cp_data_window`` is active or mid-window, as ``WallClockCheckpoint`` checks) waits for the window to finish, so the
stop lands on a boundary every rank resumes from identically. ``termination.json`` records the reason, and after the
drain the run exits with ``exit_code`` (75, ``EX_TEMPFAIL``, by default) instead of 0, so a launcher or batch script
can tell a preempted run that must be resubmitted from one that completed; the next attempt (Slurm requeue, launcher
resubmission) resumes from the checkpoint. ``exit_code=None`` keeps the exit status 0.

Default triggers are the Slurm sentinel (``$SLURM_LOG_DIR/SIGUSR1_RECEIVED``) and a direct SIGUSR1; SIGTERM is
opt-in (``signals=("SIGUSR1", "SIGTERM")``), so ``scancel`` and torchrun's SIGTERM to surviving workers keep their
meaning for a framework run that did not ask for a save on them.

Cost: a sentinel probe per step on every rank, and one all-reduce of two scalars at most every ``check_every_n``
steps -- the stride shrinks with the measured step time so a slow job still notices a trigger within
``max_check_interval_s`` (the WallClockCheckpoint pattern: rank 0's stride travels in the same collective, so every
rank evaluates at the same iterations).
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Iterable
from typing import Any

import torch
import torch.distributed as dist

from cosmos_framework.callbacks.base import Callback
from cosmos_framework.parallelism import context as distributed
from cosmos_framework.runtime.logging import log
from cosmos_framework.runtime.termination import DEFAULT_SIGNALS, TerminationWatch
from cosmos_framework.trainer.pipelines.base import PipelineBase

#: Written under ``job.path_local`` when a run stops on a trigger (rank 0); read by operators and tests.
TERMINATION_RECORD = "termination.json"


class StopOnTermination(Callback):
    """Stop at the next step boundary once a termination trigger is seen; the train-end save is the emergency save.

    Args:
        sentinel: Path of the sentinel file the batch script's trap writes. ``None`` selects
            ``$SLURM_LOG_DIR/SIGUSR1_RECEIVED`` (no sentinel when the variable is unset; direct signals still count).
        record_name: File written under ``config.job.path_local`` with the stop reason.
        signals: Signals trapped directly; SIGUSR1 by default, add ``"SIGTERM"`` to also save on a cancel.
        check_every_n: Upper bound on the steps between two rank-agreements on the trigger (one all-reduce each).
        max_check_interval_s: Upper bound in seconds on the same gap, enforced from rank 0's measured step time.
        exit_code: Process exit status after a trigger, raised as ``SystemExit`` from ``on_app_end`` once the
            emergency checkpoint is confirmed; the callback group runs every callback's ``on_app_end`` first and
            re-raises it after the last one, and the trainer still tears down the process group. ``None`` exits 0
            as a completed run would. ``75`` is ``EX_TEMPFAIL`` ("try again later").
    """

    #: ``EX_TEMPFAIL`` from ``sysexits.h``: the conventional "temporary failure, resubmit" status.
    DEFAULT_EXIT_CODE = 75

    def __init__(
        self,
        sentinel: str | None = None,
        record_name: str = TERMINATION_RECORD,
        signals: Iterable[str | int] = tuple(sig.name for sig in DEFAULT_SIGNALS),
        check_every_n: int = 10,
        max_check_interval_s: float = 60.0,
        exit_code: int | None = DEFAULT_EXIT_CODE,
    ) -> None:
        super().__init__()
        self._sentinel = sentinel
        self._record_name = record_name
        self._signals = tuple(signals)
        self._check_every_n = max(1, int(check_every_n))
        self._max_check_interval_s = max(0.0, float(max_check_interval_s))
        self._exit_code = None if exit_code is None else int(exit_code)
        self.watch: TerminationWatch | None = None
        self.stop_reason: str | None = None
        self.stop_iteration: int | None = None
        self._next_check_iteration = 0
        self._last_step_end: float | None = None
        self._step_seconds: float | None = None
        self._saved_iterations: set[int] = set()

    def on_train_start(self, model: PipelineBase, iteration: int = 0) -> None:
        del model
        # Installed here, on the main thread, after Ray/torchrun set up their own handlers.
        self.watch = TerminationWatch(self._sentinel, signals=self._signals)
        self._next_check_iteration = iteration
        log.info(
            f"[StopOnTermination] watching sentinel {self.watch.sentinel or '<none>'}, signals "
            f"{[sig.name for sig in self.watch.signals]}"
            f"{'' if self.watch.handlers_installed or not self.watch.signals else ' (handlers not installed: not the main thread)'}"
        )

    def on_save_checkpoint_start(self, model: PipelineBase, iteration: int = 0) -> None:
        del model
        self._saved_iterations.add(int(iteration))

    def _observe_step(self) -> None:
        now = time.monotonic()
        if self._last_step_end is not None:
            seconds = now - self._last_step_end
            self._step_seconds = seconds if self._step_seconds is None else 0.5 * (self._step_seconds + seconds)
        self._last_step_end = now

    def _stride(self) -> int:
        """Steps until the next agreement, from rank 0's step-time estimate: never more than ``check_every_n`` nor
        more than ``max_check_interval_s`` worth of steps; one step until a step has been timed."""
        if self._step_seconds is None or self._step_seconds <= 0.0 or self._max_check_interval_s <= 0.0:
            return 1 if self._step_seconds is None else self._check_every_n
        return max(1, min(self._check_every_n, int(self._max_check_interval_s / self._step_seconds)))

    def _agree(self, local: bool, stride: int) -> tuple[bool, int]:
        """Every rank's trigger flag (MAX) and rank 0's stride, in one collective; local values outside a group."""
        if not (dist.is_initialized() and dist.get_world_size() > 1):
            return local, stride
        device = torch.device("cuda", torch.cuda.current_device()) if dist.get_backend() == "nccl" else "cpu"
        decision = torch.tensor(
            [int(local), stride if distributed.is_rank0() else 0], device=device, dtype=torch.int64
        )  # [2]
        dist.all_reduce(decision, op=dist.ReduceOp.MAX)
        return bool(decision[0].item()), max(1, int(decision[1].item()))

    def on_training_step_end(
        self,
        model: PipelineBase,
        data_batch: dict[str, torch.Tensor],
        output_batch: dict[str, torch.Tensor],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        del model, data_batch, output_batch, loss
        if self.watch is None or self.stop_reason is not None:
            return
        self._observe_step()
        if iteration < self._next_check_iteration:
            return  # same iteration on every rank: the gating cannot split the group
        if self._cp_data_window_active():
            # Mid-window, every rank alike (the window is kept in step across the group): a stop here would resume
            # inside a half-consumed context-parallel batch. Look again at the next step boundary.
            self._next_check_iteration = iteration + 1
            return
        local_reason = self.watch.local_reason()
        triggered, stride = self._agree(local_reason is not None, self._stride())
        self._next_check_iteration = iteration + stride
        if not triggered:
            return
        reason = local_reason or "peer rank signaled"
        trainer = self.trainer
        if iteration >= trainer.max_iterations:
            return  # the loop is ending anyway
        self.stop_reason = reason
        self.stop_iteration = iteration
        log.warning(
            f"[StopOnTermination] {reason}: stopping at iteration {iteration} of {trainer.max_iterations}; the "
            "end-of-training save is the emergency checkpoint, the next attempt resumes from it.",
            rank0_only=False,
        )
        # The loop checks `iteration >= max_iterations` before fetching the next batch; the train-end save follows.
        trainer.max_iterations = iteration
        self._write_record(iteration, "preempted")

    def _cp_data_window_active(self) -> bool:
        """Whether a stop now would land inside an unfinished context-parallel data window (`WallClockCheckpoint`)."""
        window = getattr(self.trainer, "_cp_data_window", None)
        if window is None:
            return False
        return bool(getattr(window, "active", False)) or int(getattr(window, "offset", 0)) != 0

    def on_app_end(self) -> None:
        """After the checkpointer finalized (the emergency save confirmed): ask for the process to end with
        ``exit_code`` so the launcher sees a preempted run, not a completed one. ``CallBackGroup.on_app_end`` lets
        every other callback finish its own hook before the exit propagates."""
        if self.stop_reason is None or self._exit_code is None:
            return
        log.warning(
            f"[StopOnTermination] exiting with status {self._exit_code} after {self.stop_reason}: resubmit to resume.",
            rank0_only=False,
        )
        raise SystemExit(self._exit_code)

    def on_train_end(self, model: PipelineBase, iteration: int = 0) -> None:
        if self.stop_reason is None:
            return
        if self.stop_iteration is not None and self.stop_iteration not in self._saved_iterations:
            # `checkpoint.save_on_train_end=False` (or a horizon the loop reached by other means) left the stop
            # iteration unsaved: a trigger must never end a run without its checkpoint.
            trainer = self.trainer
            log.warning(
                f"[StopOnTermination] no checkpoint was saved at iteration {self.stop_iteration}; saving the emergency "
                "checkpoint now.",
                rank0_only=False,
            )
            trainer.checkpointer.save(
                model, trainer.optimizer, trainer.scheduler, trainer.grad_scaler, iteration=self.stop_iteration
            )
        self._write_record(iteration, "preempted")

    def _write_record(self, iteration: int, status: str) -> None:
        if not distributed.is_rank0():
            return
        directory = getattr(getattr(self.config, "job", None), "path_local", None)
        if not directory:
            return
        payload: dict[str, Any] = {
            "status": status,
            "reason": self.stop_reason,
            "iteration": iteration,
            "time": time.time(),
            "pid": os.getpid(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        }
        try:
            os.makedirs(directory, exist_ok=True)
            path = os.path.join(directory, self._record_name)
            temporary = f"{path}.tmp"
            with open(temporary, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, sort_keys=True)
                handle.write("\n")
            os.replace(temporary, path)
        except OSError as error:
            log.warning(f"[StopOnTermination] could not write {self._record_name}: {error}")
