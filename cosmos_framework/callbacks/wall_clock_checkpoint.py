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

"""Callback that saves extra checkpoints on a wall-clock schedule.

Motivation
----------

``checkpoint.save_iter`` bounds checkpoint spacing in *iterations*, which
translates to a wildly varying amount of wall-clock time depending on model
size, resolution and node count.  This callback adds a second, time-based
trigger so that no more than ``interval_minutes`` of training is ever lost,
independent of how slow an iteration happens to be.  It supplements rather
than replaces ``save_iter``: whichever comes first wins.

Rank agreement
--------------

DCP saves are collective, so every rank must reach the same conclusion on
every step.  Each rank's own clock drifts, so comparing per-rank elapsed time
would eventually let ranks disagree and deadlock the job.  Rank 0 therefore
owns the timer and broadcasts its decision.

That collective is throttled to at most every ``check_every_n`` iterations,
but the stride shrinks as the deadline approaches: rank 0 divides the time
still owed by its measured step time and broadcasts the result, so a job at
minutes per iteration ends up checking every step rather than sailing hours
past the interval.  What remains is normally a one-iteration overshoot, because
a checkpoint can only be taken at a step boundary.  With context parallelism,
the save may wait a few more steps until the trainer reaches the next CP
data-window boundary, so dataloader sampler state is checkpointed safely.

What the interval bounds
-----------------------

The clock starts when a save *starts*, not when it lands, so the interval bounds
how often a save is *initiated*: at most ``interval_minutes`` plus the iteration
in flight.  Durability lags that by however long the background write takes, and
that lag adds to work lost in a crash -- a save begun at minute 30 and still
writing when the job dies leaves the previous checkpoint as the resume point.
The lag is not charged against the cadence, though: ``on_save_checkpoint_success``
deliberately does not touch the timer, so a slow write cannot push the next save
further out.

Waiting for durability instead would mean blocking the training step on the write,
which is what asynchronous checkpointing exists to avoid.  What is guaranteed is
that writes never overlap: ``save()`` opens by waiting out the previous async
write, so a save triggered while one is still in flight -- during a filesystem
outage, say -- stalls the step rather than starting a second concurrent write, and
a previous write that failed ends the job there.

Yielding to a nearby milestone
------------------------------

That serialization is why this callback also has to look ahead.  A wall-clock save
started shortly before a ``save_iter`` milestone does not just duplicate it: the
milestone's save blocks until our write drains, and the training step blocks with
it.  On GCP at 470B, a write begun 3.5 minutes before a milestone ran for 844
seconds and stalled the job for ten of them, and because the two cadences were
within a few minutes of each other it recurred on nearly every cycle.

So a save is skipped when the next milestone is projected to arrive sooner than a
write takes.  Yielding costs only the time left until that milestone, which is
about to checkpoint regardless, whereas going ahead costs a stall -- so the write
estimate is deliberately pessimistic in both directions it can be wrong.

It is the larger of ``assumed_write_minutes`` and the slowest write in a short
recent window, never an average.  An average is the wrong statistic for a guard
whose entire purpose is to avoid a tail event: the run above wrote in 84s and in
844s within the same hour, and anything centred between the two clears a
five-minute gap that the slow write would then stall for nine minutes.  The
assumed floor covers the case where nothing has been measured yet, which is not
an edge case -- a duration is only known once a write of this process has landed,
so the first wall-clock decision after a start or resume has no sample at all, and
on a preempted job that first cycle comes around often.

The consequence is worth stating plainly: a job whose milestones are closer
together than roughly the interval plus the assumed write time will run on its
milestone cadence, because every wall-clock save yields.  That is the intended
trade -- those jobs are already checkpointing about as often as this callback
would have made them.

Retention
---------

Extra checkpoints would otherwise pile up in the experiments bucket, so this
callback prunes its own saves down to the last ``keep_last``.  It only ever
deletes checkpoints it created (identified by a marker object it writes) and
never a ``save_iter`` milestone, so tooling that assumes checkpoints persist
-- periodic generation, evaluations pinned to an iteration, retroactive
promotion to the permanent bucket -- is unaffected.

Deletion is asynchronous out of necessity, not as an optimization.
``on_save_checkpoint_success`` is dispatched on the main thread -- by the
checkpointer's per-step poll of the background writer, or by the blocking
drain at the top of the next ``save()``, whichever reaches the finished write
first -- so any blocking work there stalls the training step.  Removing a
checkpoint means thousands of individual object deletions, so it is handed to
a background thread on rank 0.

Because that thread is a daemon, an interpreter exit can abandon a deletion
midway.  A ``.deleting`` marker is therefore written before the first object
is removed, and any checkpoint carrying it is re-queued on the next startup,
which makes deletion idempotent and resumable rather than leaving a partial
directory behind forever.

Completeness
------------

Retention would otherwise delete on the strength of a *reported* success:
``on_save_checkpoint_success`` fires when the background writer says it is
done, and nothing else in the checkpoint path ever reads a checkpoint back to
confirm it is loadable.  Had the object store silently truncated a write the
writer believed it completed, pruning would discard a good checkpoint in
favour of a bad one.

So before an expired checkpoint is removed, the checkpoint that displaced it
is checked two ways.  First, each component must have its ``.metadata``, which
DCP writes only once that component's shards are all in.  Second, every shard
must be at least as long as that metadata says it is: ``storage_data`` records
a file, an offset and a length for every shard written, so the high-water mark
of ``offset + length`` is the last byte the writer claims to have put in each
file, and a ``HEAD`` gives the byte count actually stored.  A failed check
defers the deletion rather than cancelling it: the retained window grows by one
instead of advancing over a checkpoint that may not load, and the next prune
retries.

A ``.metadata`` that will not parse defers too.  It was written by the same DCP
runtime minutes earlier, so it cannot plausibly be a format from the future,
and a corrupt or truncated one is exactly the damage being looked for.

The second check is what covers a shard whose write stopped partway.  The first
cannot see that, because ``.metadata`` is a separate, later object -- its
presence says the writer got to the end of the component, not that every byte
before it arrived.

Neither check reads shard contents, so neither can see corruption *within* a
shard: bytes that are present and the right length but wrong.  Detecting that
would mean reading every byte back on every save, and it would buy little here.
A digest computed while writing cannot catch a source buffer that was already
wrong, TLS covers the wire, and the object store checksums its own bytes at
rest.  Truncation is the failure mode left over, and it is the one this sees.

The cost is one ``HEAD`` per shard plus the metadata read itself, on the rank-0
deletion thread, so the training step pays nothing for it.  The metadata read is
the only part that is not negligible: ``storage_data`` carries an entry per
shard, so on the largest configurations that object is big enough to be worth
watching.
"""

from __future__ import annotations

import bisect
import os
import pickle
import queue
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import torch

from cosmos_framework.callbacks.base import Callback
from cosmos_framework.callbacks.data_stats_writer import checkpoint_data_stats_complete
from cosmos_framework.parallelism import context as distributed
from cosmos_framework.runtime.io import easy_io
from cosmos_framework.runtime.logging import log
from cosmos_framework.trainer.pipelines.base import PipelineBase

#: Set by ``get_executor_gcp()`` for every cluster it serves, so that submitting turns
#: this on without every experiment config having to opt in.
INTERVAL_MINUTES_ENV_VAR = "COSMOS3_CHECKPOINT_WALL_CLOCK_MINUTES"

#: Written inside each checkpoint this callback creates, so it can recognize its
#: own saves after a restart and never delete anyone else's.
SAVED_MARKER = "wall_clock_checkpoint.json"

#: Written before deletion starts so an interrupted deletion can be resumed.
DELETING_MARKER = "wall_clock_deleting.json"

#: Written by the DCP checkpointer before a save writes anything and removed once the save
#: is complete (cosmos_framework/checkpoint/dcp.py SAVING_MARKER; a test keeps the two
#: equal). A checkpoint that still carries it is half written, whatever its metadata says.
SAVING_MARKER = "checkpoint_saving.json"

#: The standard state a resume needs, one DCP component per subdirectory. ``dataloader/`` is
#: left out: it is optional and written as pickles rather than by DCP, so it has no
#: ``.metadata`` and its absence says nothing about whether the save finished.
#: Distillation writes separate optimizer/scheduler components; capture those from
#: the writer's save hook and persist them in each wall-clock marker.
DCP_COMPONENTS = ("model", "optim", "scheduler", "trainer")

#: Written by DCP once a component's shards are all in, which makes it the closest
#: thing a checkpoint has to a completion marker.
DCP_METADATA = ".metadata"

#: How many short shards to name individually before summarizing the remainder, so a
#: component that lost all of them reports the scale rather than flooding the log.
SHORT_SHARD_REPORT_LIMIT = 5

#: How many recent write durations the milestone guard keeps. Long enough that one slow
#: write still counts for a few cycles, short enough that a store which has since got
#: faster is not judged forever by its worst hour.
WRITE_SAMPLE_WINDOW = 8


class WallClockCheckpoint(Callback):
    """Save a checkpoint whenever ``interval_minutes`` of wall-clock time elapses.

    Args:
        interval_minutes: Minutes between wall-clock saves.  ``None`` reads
            ``COSMOS3_CHECKPOINT_WALL_CLOCK_MINUTES`` from the environment;
            a missing or non-positive value disables the callback entirely.
        keep_last: How many wall-clock checkpoints to retain.  Older ones are
            deleted; ``save_iter`` milestones are never touched.  Non-positive
            disables pruning.
        check_every_n: Upper bound on how many optimizer steps may pass between
            timer evaluations, which bounds the cost of the rank-agreement
            collective.  The stride falls to 1 near the deadline, so this only
            takes effect while a save is still far off.
        min_iterations: Minimum iterations since the last checkpoint of any
            kind before a wall-clock save is allowed.
        assumed_write_minutes: Write duration the milestone guard plans against
            until a slower one is measured.  Sized to the slow end of what the
            object store has been seen to do, because guessing low here brings
            back the stall the guard exists to prevent, while guessing high only
            defers a save to a milestone that was about to happen anyway.
        delete_concurrency: Parallel object deletions per checkpoint removal.
    """

    def __init__(
        self,
        interval_minutes: float | None = None,
        keep_last: int = 3,
        check_every_n: int = 10,
        min_iterations: int = 1,
        assumed_write_minutes: float = 15.0,
        delete_concurrency: int = 8,
    ) -> None:
        super().__init__()
        self._interval_seconds = self._resolve_interval_minutes(interval_minutes) * 60.0
        self._keep_last = keep_last
        self._check_every_n = max(1, check_every_n)
        self._min_iterations = max(1, min_iterations)
        self._delete_concurrency = max(1, delete_concurrency)

        self._last_checkpoint_time = time.monotonic()
        self._last_checkpoint_iteration = 0
        # Next iteration at which the timer may be evaluated. Broadcast from rank 0
        # rather than derived locally, so every rank reaches the collective together.
        self._next_check_iteration = 0
        # Rank 0's smoothed step duration, used to convert time remaining into a stride.
        self._previous_step_end: float | None = None
        self._step_seconds: float | None = None
        # Recent write durations on rank 0, used to tell whether a save started now
        # would still be running when the next milestone lands.
        self._assumed_write_seconds = max(0.0, assumed_write_minutes) * 60.0
        self._write_samples: deque[float] = deque(maxlen=WRITE_SAMPLE_WINDOW)
        self._milestone_skip_logged = False
        # Iterations this callback asked for but whose save has not been confirmed yet.
        self._triggered_iterations: set[int] = set()
        # Confirmed wall-clock checkpoints, ascending. Only maintained on rank 0,
        # which is the only rank that prunes.
        self._wall_clock_iterations: list[int] = []
        # After a fallback resume: our checkpoints after the resumed one, held out of retention while replay may
        # save the same iteration again, and taken back once a later save shows replay has passed them.
        self._replay_pending: list[int] = []
        self._dcp_components: tuple[str, ...] = DCP_COMPONENTS
        # Async completion must use that save's layout, even if another save's
        # hook has since described different optimizer/scheduler components.
        self._pending_dcp_components: dict[int, tuple[str, ...]] = {}

        # Captured before optimizer steps, or at train start for dataloading-only runs, to call checkpointer.save().
        self._optimizer: torch.optim.Optimizer | None = None
        self._scheduler: torch.optim.lr_scheduler.LRScheduler | None = None
        self._grad_scaler: torch.amp.GradScaler | None = None

        # Each entry pairs a checkpoint to remove with the one that displaced it, whose
        # completeness the removal is conditional on. ``None`` waives the condition.
        self._delete_queue: queue.Queue[tuple[int, int | None]] = queue.Queue()
        self._delete_thread: threading.Thread | None = None
        # Deletions the completeness probe declined, waiting to be taken back into the
        # history above. Routed through a queue rather than written back directly so that
        # the history stays owned by the one thread that prunes it.
        self._deferred_deletions: queue.Queue[int] = queue.Queue()

    @staticmethod
    def _resolve_interval_minutes(interval_minutes: float | None) -> float:
        if interval_minutes is not None:
            return max(0.0, interval_minutes)
        raw = os.environ.get(INTERVAL_MINUTES_ENV_VAR, "")
        if not raw:
            return 0.0
        try:
            return max(0.0, float(raw))
        except ValueError:
            log.warning(
                f"[WallClockCheckpoint] Ignoring unparseable {INTERVAL_MINUTES_ENV_VAR}={raw!r}; "
                "wall-clock checkpointing is disabled."
            )
            return 0.0

    @property
    def enabled(self) -> bool:
        # ``trainer.sample_only`` is a read: it saves nothing, and must not prune or finish deleting the checkpoints
        # that an earlier (interrupted) run left in this job's directory either.
        config_trainer = getattr(getattr(self, "config", None), "trainer", None)
        return self._interval_seconds > 0.0 and not getattr(config_trainer, "sample_only", False)

    # ------------------------------------------------------------------
    # Lifecycle hooks
    # ------------------------------------------------------------------

    def on_train_start(self, model: PipelineBase, iteration: int = 0) -> None:
        del model
        self._last_checkpoint_time = time.monotonic()
        self._last_checkpoint_iteration = iteration
        self._train_start_iteration = iteration
        self._previous_step_end = None
        if not self.enabled:
            log.info(
                f"[WallClockCheckpoint] Disabled; set {INTERVAL_MINUTES_ENV_VAR} or interval_minutes to enable "
                "(always disabled under trainer.sample_only)."
            )
            return
        # Without a training step on_before_optimizer_step never runs, so take the optimizer state from the trainer.
        if getattr(self.config.trainer, "skip_model_update", False):
            self._optimizer = self.trainer.optimizer
            self._scheduler = self.trainer.scheduler
            self._grad_scaler = self.trainer.grad_scaler
        log.info(
            f"[WallClockCheckpoint] Enabled: saving at least every {self._interval_seconds / 60:.1f} minutes, "
            f"retaining the last {self._keep_last} wall-clock checkpoints."
        )
        if distributed.is_rank0():
            self._recover_tracked_checkpoints()

    def on_before_optimizer_step(
        self,
        model: PipelineBase,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        grad_scaler: torch.amp.GradScaler,
        iteration: int = 0,
    ) -> None:
        del model, iteration
        self._optimizer = optimizer
        self._scheduler = scheduler
        self._grad_scaler = grad_scaler

    def on_save_checkpoint_start(self, model: PipelineBase, iteration: int = 0) -> None:
        del model
        # Any save resets the clock, so the guarantee is "at most interval_minutes
        # since the last checkpoint" regardless of which trigger produced it. This
        # runs before on_training_step_end for periodic saves, which is what keeps
        # us from saving twice on the same iteration.
        self._last_checkpoint_time = time.monotonic()
        self._last_checkpoint_iteration = iteration
        self._milestone_skip_logged = False

    def on_save_checkpoint(self, model: PipelineBase, state_dict: dict[str, Any]) -> None:
        """Capture the actual DCP writer layout, excluding optional pickle state."""
        del model
        self._dcp_components = tuple(key for key in state_dict if key != "dataloader")
        self._pending_dcp_components[self._last_checkpoint_iteration] = self._dcp_components

    def on_save_checkpoint_success(self, iteration: int = 0, elapsed_time: float = 0) -> None:
        self._observe_write_duration(elapsed_time)
        components = self._pending_dcp_components.pop(iteration, self._dcp_components)
        if iteration not in self._triggered_iterations:
            return
        self._triggered_iterations.discard(iteration)
        if not distributed.is_rank0():
            return
        if self._mark_saved(iteration, components):
            self._readmit_replay_passed(iteration)
            self._wall_clock_iterations.append(iteration)
            self._prune()

    def _readmit_replay_passed(self, iteration: int) -> None:
        """Return to retention the held-out checkpoints that replay has passed by the save at ``iteration``.

        Replay saves on elapsed time, so it need not save at the same iterations as before; one it skipped would
        otherwise escape ``keep_last`` for the rest of the run. One it saved again is tracked anew by this save.
        """
        while self._replay_pending and self._replay_pending[0] <= iteration:
            passed = self._replay_pending.pop(0)
            if passed < iteration:
                bisect.insort(self._wall_clock_iterations, passed)

    def on_training_step_end(
        self,
        model: PipelineBase,
        data_batch: dict[str, torch.Tensor],
        output_batch: dict[str, torch.Tensor],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        del data_batch, output_batch, loss
        if not self.enabled:
            return
        self._observe_step_duration()
        if iteration < self._next_check_iteration:
            return
        # Evaluated before the collective rather than inside it: every rank sees the
        # same iteration and the same _last_checkpoint_iteration, so this cannot let
        # ranks disagree, and there is no point paying for a broadcast whose answer
        # we would then discard.
        if iteration - self._last_checkpoint_iteration < self._min_iterations:
            self._next_check_iteration = iteration + 1
            return
        elapsed = time.monotonic() - self._last_checkpoint_time
        due = elapsed >= self._interval_seconds and not self._milestone_lands_mid_write(iteration)
        should_save, stride = self._agree_on_save(due, self._next_stride(elapsed))
        self._next_check_iteration = iteration + stride
        if not should_save:
            return
        if self._cp_data_window_active():
            self._next_check_iteration = iteration + 1
            log.info(
                f"[WallClockCheckpoint] Deferring checkpoint at iteration {iteration}: "
                "context-parallel data window is active."
            )
            return
        assert self._optimizer is not None, (
            "[WallClockCheckpoint] Optimizer reference not set — on_before_optimizer_step was never called"
        )
        log.info(
            f"[WallClockCheckpoint] {elapsed / 60:.1f} minutes since the last checkpoint; "
            f"saving at iteration {iteration}."
        )
        self._triggered_iterations.add(iteration)
        # Deliberately no finalize() here: training continues and the async DCP
        # write should stay overlapped with it.
        self.trainer.checkpointer.save(model, self._optimizer, self._scheduler, self._grad_scaler, iteration=iteration)

    def _milestone_lands_mid_write(self, iteration: int) -> bool:
        """Whether the next ``save_iter`` milestone would arrive before our write ended.

        Saves cannot overlap -- ``save()`` drains the previous write before starting --
        so a wall-clock save begun shortly before a milestone does not merely duplicate
        it, it stalls the training step for whatever is left of the write. Seen on GCP at
        470B, where a save started 3.5 minutes ahead of a milestone took 844 seconds and
        cost the job a 10 minute stall; the two cadences were close enough that this
        repeated on nearly every cycle.

        Yielding to the milestone costs little, since it is about to checkpoint anyway:
        exposure grows only by the time left until it lands, not by a full interval.
        Going ahead when the estimate was optimistic costs a stall of up to a whole
        write, so the estimate errs high -- see ``_write_estimate``.
        """
        save_iter = self.config.checkpoint.save_iter
        if save_iter <= 0 or self._step_seconds is None:
            return False
        write_seconds = self._write_estimate()
        seconds_to_milestone = (save_iter - iteration % save_iter) * self._step_seconds
        if seconds_to_milestone >= write_seconds:
            return False
        if distributed.is_rank0() and not self._milestone_skip_logged:
            self._milestone_skip_logged = True
            basis = "measured" if write_seconds > self._assumed_write_seconds else "assumed"
            log.info(
                f"[WallClockCheckpoint] Yielding to the save_iter milestone at iteration {iteration}: "
                f"it is ~{seconds_to_milestone / 60:.1f} minutes out and a write takes "
                f"~{write_seconds / 60:.1f} minutes ({basis}), so saving now would stall it."
            )
        return True

    def _write_estimate(self) -> float:
        """The write duration to plan against: the recent worst case, floored.

        Not an average of any kind. The guard exists to avoid a tail event, so the
        number it needs is the one it has to survive -- the same run wrote in 84s and
        844s within the hour, and any statistic sitting between the two clears a
        five-minute gap the slow write would stall for nine minutes.

        The floor carries the cold start. A write's duration is only known once one has
        landed, so the first decision after a start or resume has nothing measured yet,
        and it is also the decision most likely to sit near a milestone.
        """
        return max(self._assumed_write_seconds, max(self._write_samples, default=0.0))

    def _cp_data_window_active(self) -> bool:
        """Return whether saving now would land inside an unfinished CP data window."""
        cp_data_window = getattr(self.trainer, "_cp_data_window", None)
        if cp_data_window is None:
            return False
        return bool(getattr(cp_data_window, "active", False)) or int(getattr(cp_data_window, "offset", 0)) != 0

    def _agree_on_save(self, should_save: bool, stride: int) -> tuple[bool, int]:
        """Replace every rank's answer with rank 0's, so the collective save stays in step.

        The stride travels in the same broadcast because it is derived from rank 0's
        step-time estimate, and a rank gating on its own estimate would arrive at this
        collective on a different iteration than everyone else.
        """
        device = "cuda" if torch.cuda.is_available() else "cpu"
        decision = torch.tensor([1 if should_save else 0, stride], dtype=torch.int64, device=device)
        distributed.broadcast(decision, src=0)
        return bool(decision[0].item()), int(decision[1].item())

    def _next_stride(self, elapsed: float) -> int:
        """How many iterations may pass before the timer is evaluated again.

        A flat ``check_every_n`` stride costs a slow job up to that many iterations of
        overshoot -- at minutes per iteration, hours past the interval it was supposed
        to enforce. Dividing the time still owed by the measured step time collapses
        the stride to 1 as the deadline nears, which is as tight as this can get: a
        checkpoint is only possible at a step boundary.

        Until a step has been timed, or once the interval has already elapsed, check
        every iteration. A step time that changes abruptly is absorbed at the next
        evaluation, so the worst case reverts to ``check_every_n`` iterations.
        """
        remaining = self._interval_seconds - elapsed
        if remaining <= 0.0 or self._step_seconds is None or self._step_seconds <= 0.0:
            return 1
        return max(1, min(self._check_every_n, int(remaining / self._step_seconds)))

    def _observe_write_duration(self, elapsed_time: float) -> None:
        """Record how long a checkpoint write took, counting milestone saves too.

        Every save reports here, not only ours, so a store slower than assumed widens
        the guard as soon as it shows itself.
        """
        if elapsed_time <= 0.0:
            return
        self._write_samples.append(elapsed_time)

    def _observe_step_duration(self) -> None:
        """Smooth the observed step time, which is what makes the stride adaptive."""
        now = time.monotonic()
        previous, self._previous_step_end = self._previous_step_end, now
        if previous is None:
            return
        sample = now - previous
        # Smoothed because step time is noisy -- data stalls, resolution changes -- and
        # one anomalously fast step should not stretch the stride past the deadline.
        self._step_seconds = sample if self._step_seconds is None else 0.8 * self._step_seconds + 0.2 * sample

    # ------------------------------------------------------------------
    # Retention
    # ------------------------------------------------------------------

    def _checkpoint_dirname(self, iteration: int) -> str:
        return os.path.join(self.trainer.checkpointer.save_dirname, f"iter_{iteration:09}")

    @property
    def _backend_key(self) -> str | None:
        return self.trainer.checkpointer.save_s3_backend_key

    def _mark_saved(self, iteration: int, components: tuple[str, ...]) -> bool:
        """Tag a checkpoint as ours. Returns False if the tag could not be written."""
        path = os.path.join(self._checkpoint_dirname(iteration), SAVED_MARKER)
        try:
            easy_io.dump(
                {"iteration": iteration, "saved_at": time.time(), "dcp_components": list(components)},
                path,
                backend_key=self._backend_key,
            )
        except Exception as error:  # noqa: BLE001 - a missing tag only costs us pruning
            log.warning(f"[WallClockCheckpoint] Could not write {path}: {error}. This checkpoint will not be pruned.")
            return False
        return True

    def _prune(self) -> None:
        if self._keep_last <= 0:
            return
        self._readmit_deferred()
        while len(self._wall_clock_iterations) > self._keep_last:
            expired = self._wall_clock_iterations.pop(0)
            # The newest checkpoint is what pushed this one out of the window, and it is
            # unaffected by popping from the front, so it survives a multi-step catch-up.
            self._enqueue_delete(expired, displaced_by=self._wall_clock_iterations[-1])

    def _readmit_deferred(self) -> None:
        """Take back the deletions the completeness probe declined, so this prune retries them.

        Each one is re-inserted in order and then immediately reconsidered against the
        checkpoint that has since arrived, which is how retention catches up as soon as a
        save turns up complete. Until then the window simply holds one more checkpoint.
        """
        while True:
            try:
                iteration = self._deferred_deletions.get_nowait()
            except queue.Empty:
                return
            bisect.insort(self._wall_clock_iterations, iteration)

    def _enqueue_delete(self, iteration: int, displaced_by: int | None = None) -> None:
        if self._delete_thread is None:
            self._delete_thread = threading.Thread(
                target=self._delete_worker,
                name="wall-clock-ckpt-delete",
                daemon=True,
            )
            self._delete_thread.start()
        self._delete_queue.put((iteration, displaced_by))
        log.info(
            f"[WallClockCheckpoint] Queued iteration {iteration} for deletion "
            f"(queue depth {self._delete_queue.qsize()})."
        )

    def _delete_worker(self) -> None:
        while True:
            iteration, displaced_by = self._delete_queue.get()
            try:
                self._delete_checkpoint(iteration, displaced_by)
            except Exception as error:  # noqa: BLE001 - deletion must never take down training
                log.error(f"[WallClockCheckpoint] Failed to delete checkpoint at iteration {iteration}: {error}")
            finally:
                self._delete_queue.task_done()

    def _delete_checkpoint(self, iteration: int, displaced_by: int | None = None) -> None:
        dirname = self._checkpoint_dirname(iteration)
        if not self._safe_to_delete(iteration, dirname):
            return
        # A startup re-entry (`_recover_tracked_checkpoints`, no displacer) into a directory that carries the deleting
        # marker finishes a deletion this callback already authorized (archive coverage and the displacer's
        # completeness were checked before the marker was written) that an interruption cut short. The archive marker
        # was inventoried before the deleting marker existed, or is already gone, so re-checking would defer the
        # leftover forever, and a replay into the same directory would trip over the marker. A deletion requested by
        # a new save (a displacer is named) is a new decision and passes every check.
        # The marker records the archive destination the deletion was authorized against; a marker from a run with
        # another destination (or none) does not carry this run's authorization and the guard applies again.
        resuming_authorized_deletion = displaced_by is None and self._deletion_authorized_here(iteration)
        if resuming_authorized_deletion:
            log.info(f"[WallClockCheckpoint] Finishing the interrupted deletion of {dirname}.")
        elif not self._archived_if_required(dirname):
            # Queued or mid-upload by `ArchiveCheckpoints`: deleting now would remove the only copy. Held like an
            # incomplete displacer, and retried after the next save (the upload will have landed by then).
            log.warning(
                f"[WallClockCheckpoint] Keeping {dirname}: it is not archived yet and an archive is configured. "
                "Retention holds one extra checkpoint and will retry after the next save."
            )
            self._deferred_deletions.put(iteration)
            return
        # Probed here rather than at enqueue time because this is the deletion thread:
        # the same reason the deletion itself is not done on the training step.
        if displaced_by is not None and not self._verify_complete(displaced_by):
            log.error(
                f"[WallClockCheckpoint] Keeping {dirname}: iteration {displaced_by}, which displaced it, "
                "does not look complete. Retention holds one extra checkpoint rather than advancing "
                "over one that may not load, and will retry after the next save."
            )
            self._deferred_deletions.put(iteration)
            return
        start_time = time.monotonic()
        deleting_marker = os.path.join(dirname, DELETING_MARKER)
        # Record the intent before removing anything, and tear it down last, so that
        # an interrupted deletion always leaves behind the one marker that lets the
        # next startup recognize the directory and finish the job.
        easy_io.dump(
            {"iteration": iteration, "archive": self._archive_destination_label()},
            deleting_marker,
            backend_key=self._backend_key,
        )
        paths = [
            os.path.join(dirname, relative_path)
            for relative_path in easy_io.list_dir_or_file(
                dirname, list_dir=False, list_file=True, recursive=True, backend_key=self._backend_key
            )
        ]
        paths = [path for path in paths if path != deleting_marker]
        with ThreadPoolExecutor(max_workers=self._delete_concurrency) as pool:
            list(pool.map(self._delete_object, paths))
        swept = self._sweep_subdirectories(dirname)
        self._delete_object(deleting_marker)
        # Nothing but an empty directory is left; drop it so that anything scanning for
        # iter_* directories does not mistake the husk for a checkpoint. Only a
        # filesystem backend leaves one: an object store has no directory to remove once
        # its contents are gone, and asking anyway answers 404, which reads like a failed
        # deletion in the logs. Probe first rather than warn about the expected case.
        if self._exists(dirname):
            self._rmtree(dirname)
        log.info(
            f"[WallClockCheckpoint] Deleted wall-clock checkpoint {dirname} "
            f"({len(paths) + 1} objects, {swept} subtrees in {time.monotonic() - start_time:.1f}s)."
        )

    def _archive_destination_label(self) -> str | None:
        from cosmos_framework.callbacks.checkpoint_archive import archive_destination_label

        return archive_destination_label(self.trainer)

    def _deletion_authorized_here(self, iteration: int) -> bool:
        """Whether the directory's deleting marker records a deletion authorized against this run's archive destination
        (a marker without that record, or with another destination, does not)."""
        if not self._read_markers(iteration)[1]:
            return False
        marker = os.path.join(self._checkpoint_dirname(iteration), DELETING_MARKER)
        try:
            record = easy_io.load(marker, backend_key=self._backend_key)
        except Exception as error:  # noqa: BLE001 - an unreadable record carries no authorization
            log.warning(f"[WallClockCheckpoint] Could not read {marker}: {error}")
            return False
        return (
            isinstance(record, dict) and "archive" in record and record["archive"] == self._archive_destination_label()
        )

    def _archived_if_required(self, dirname: str) -> bool:
        """The same archive-eligibility decision `KeepLastCheckpoints` applies (`checkpoint_archive.archive_guard`):
        with an `ArchiveCheckpoints` callback configured, only a directory whose upload marker covers it may go."""
        from cosmos_framework.callbacks.checkpoint_archive import archive_guard

        guard = archive_guard(self.trainer)
        return True if guard is None else guard(dirname)

    def _sweep_subdirectories(self, dirname: str) -> int:
        """Remove the checkpoint's subtrees wholesale, returning how many were swept.

        The listing above leaves two kinds of residue on a filesystem backend: it omits
        dotfiles, so DCP's per-directory ``.metadata`` survives it, and it never reports
        the directories themselves. An object store has neither, so its subtrees are
        already gone and this is a no-op. Sweeping before the deleting marker comes down
        preserves the invariant that payload never outlives its marker.
        """
        swept = 0
        for name in self._list_subdirectories(dirname):
            if self._rmtree(os.path.join(dirname, name)):
                swept += 1
        return swept

    def _list_subdirectories(self, dirname: str) -> list[str]:
        try:
            return [name.rstrip("/") for name in easy_io.list_dir(dirname, backend_key=self._backend_key)]
        except Exception as error:  # noqa: BLE001 - an unlistable directory only costs us the sweep
            log.warning(f"[WallClockCheckpoint] Could not list subdirectories of {dirname}: {error}")
            return []

    def _exists(self, path: str) -> bool:
        try:
            return bool(easy_io.exists(path, backend_key=self._backend_key))
        except Exception as error:  # noqa: BLE001 - an unanswerable probe is treated as absent
            log.warning(f"[WallClockCheckpoint] Could not check whether {path} exists: {error}")
            return False

    def _rmtree(self, path: str) -> bool:
        try:
            easy_io.rmtree(path, backend_key=self._backend_key)
        except Exception as error:  # noqa: BLE001 - keep deleting the rest of the checkpoint
            log.warning(f"[WallClockCheckpoint] Could not remove {path}: {error}")
            return False
        return True

    def _delete_object(self, path: str) -> None:
        try:
            easy_io.remove(path, backend_key=self._backend_key)
        except Exception as error:  # noqa: BLE001 - keep deleting the rest of the checkpoint
            log.warning(f"[WallClockCheckpoint] Could not remove {path}: {error}")

    def _verify_complete(self, iteration: int) -> bool:
        """Report whether a checkpoint carries its metadata and shards of the stated length.

        This is the difference between a save that was *reported* successful and one that
        left something loadable behind. It stops short of being an integrity check: a
        shard of the right length holding the wrong bytes still passes, since proving
        otherwise means reading the checkpoint back. What it catches is truncation, at
        either granularity -- a component that never reached its metadata, or a shard that
        stopped partway -- which is the shape of failure that would have us delete the
        better of two checkpoints.

        A probe that cannot be answered counts as incomplete, so a blip in the object
        store costs a retained checkpoint rather than the one we were about to keep.
        """
        dirname = self._checkpoint_dirname(iteration)
        config = getattr(self, "config", None)
        if getattr(getattr(config, "data_setting", None), "data_stats_writer_enabled", False):
            # A checkpoint counts as complete only once its data stats are merged, so an older one is kept until then.
            if not checkpoint_data_stats_complete(dirname):
                log.error(f"[WallClockCheckpoint] Data stats for {dirname} are not merged yet.")
                return False
        try:
            if easy_io.exists(os.path.join(dirname, SAVING_MARKER), backend_key=self._backend_key):
                log.error(f"[WallClockCheckpoint] {dirname} carries {SAVING_MARKER}: its last save did not finish.")
                return False
        except Exception as error:  # noqa: BLE001 - an unanswerable probe is not a pass
            log.warning(f"[WallClockCheckpoint] Could not probe {dirname}/{SAVING_MARKER}: {error}")
            return False
        components = self._saved_dcp_components(dirname)
        if components is None:
            return False
        for component in components:
            component_dirname = os.path.join(dirname, component)
            path = os.path.join(component_dirname, DCP_METADATA)
            try:
                if not easy_io.exists(path, backend_key=self._backend_key):
                    log.error(f"[WallClockCheckpoint] {path} is missing; iteration {iteration} may not load.")
                    return False
            except Exception as error:  # noqa: BLE001 - an unanswerable probe is not a pass
                log.warning(f"[WallClockCheckpoint] Could not probe {path}: {error}")
                return False
            if not self._verify_shard_sizes(component_dirname):
                log.error(f"[WallClockCheckpoint] {component_dirname} is short; iteration {iteration} may not load.")
                return False
        return True

    def _saved_dcp_components(self, dirname: str) -> tuple[str, ...] | None:
        """Read the writer's saved layout, retaining support for older markers."""
        path = os.path.join(dirname, SAVED_MARKER)
        try:
            marker = easy_io.load(path, backend_key=self._backend_key)
            # Older markers carry no layout. Use the current writer's known
            # components, or the standard layout before its first save hook.
            components = marker.get("dcp_components", self._dcp_components)
            if (
                not isinstance(components, (list, tuple))
                or not all(isinstance(name, str) and name and os.path.basename(name) == name for name in components)
                or not {"model", "trainer"}.issubset(components)
            ):
                raise ValueError("Checkpoint marker has no valid DCP component layout.")
            return tuple(components)
        except Exception as error:  # noqa: BLE001 - unreadable completion evidence must defer deletion
            log.warning(f"[WallClockCheckpoint] Could not read components from {path}: {error}")
            return None

    def _verify_shard_sizes(self, component_dirname: str) -> bool:
        """Check every shard is at least as long as this component's metadata says.

        Sizes come from ``HEAD`` requests, so nothing is downloaded but the metadata. Only
        short files count as damage: a longer one is not a truncation, and padding a writer
        chose to add is none of our business.

        Metadata this cannot interpret is damage rather than an exemption, which is the
        distinction between the two early returns below; see ``_expected_shard_sizes``.
        """
        metadata_path = os.path.join(component_dirname, DCP_METADATA)
        try:
            payload = easy_io.get(metadata_path, backend_key=self._backend_key)
        except Exception as error:  # noqa: BLE001 - transient, and the next prune retries
            log.warning(f"[WallClockCheckpoint] Could not read {metadata_path}: {error}")
            return False
        expected = self._expected_shard_sizes(payload, metadata_path)
        if expected is None:
            return False
        if not expected:
            return True
        relative_paths = sorted(expected)
        # ``map`` submits every request before the first result can be read, so there is no
        # early exit to be had inside the pool: leaving the block early would still await
        # the requests already in flight. The sizes are therefore gathered inside the pool
        # and judged outside it, which also lets a component that lost many shards be
        # reported as the single systemic failure it is rather than as its first casualty.
        with ThreadPoolExecutor(max_workers=self._delete_concurrency) as pool:
            paths = (os.path.join(component_dirname, name) for name in relative_paths)
            sizes = list(pool.map(self._object_size, paths))
        short: list[tuple[str, int]] = []
        for relative_path, size in zip(relative_paths, sizes):
            if size is None:
                return False
            if size < expected[relative_path]:
                short.append((relative_path, size))
        if not short:
            return True
        for relative_path, size in short[:SHORT_SHARD_REPORT_LIMIT]:
            log.error(
                f"[WallClockCheckpoint] {os.path.join(component_dirname, relative_path)} holds {size} bytes "
                f"but its metadata accounts for {expected[relative_path]}; the write was cut short."
            )
        if len(short) > SHORT_SHARD_REPORT_LIMIT:
            log.error(
                f"[WallClockCheckpoint] ...and {len(short) - SHORT_SHARD_REPORT_LIMIT} further short shards under "
                f"{component_dirname}, of {len(relative_paths)} checked."
            )
        return False

    @staticmethod
    def _expected_shard_sizes(payload: bytes, metadata_path: str) -> dict[str, int] | None:
        """The byte length DCP's metadata implies for each shard file it wrote.

        ``None`` means the payload could not be interpreted, which counts as damage. The
        metadata was written by the same DCP runtime minutes earlier, so a payload that
        will not parse is evidence the save did not land rather than evidence of a format
        from the future -- and a corrupt or truncated ``.metadata`` is exactly the damage
        this is looking for, so reading it as "nothing to check" would clear the successor
        precisely when it is least trustworthy.

        An empty mapping is the separate, benign case: metadata that parsed and recorded
        no shards, which leaves nothing for the size check to compare.

        Each layout is therefore recognized explicitly -- a ``str`` path with a
        non-negative ``int`` offset and length -- and anything else defers. If a future
        format needs supporting, teach this function that format rather than widening what
        counts as acceptable.
        """
        try:
            # Plain pickle rather than a reader: this mirrors how DCP's own
            # FileSystemReader.read_metadata loads the file, without needing a
            # CheckpointLoadSource built to point back at the save location.
            metadata = pickle.loads(payload)
        except Exception as error:  # noqa: BLE001 - a payload that will not parse is damage
            log.error(f"[WallClockCheckpoint] Could not unpickle {metadata_path}: {error}.")
            return None
        storage_data = getattr(metadata, "storage_data", None)
        if not isinstance(storage_data, dict):
            log.error(
                f"[WallClockCheckpoint] {metadata_path} carries no storage_data mapping "
                f"(found {type(storage_data).__name__})."
            )
            return None
        sizes: dict[str, int] = {}
        for info in storage_data.values():
            relative_path = getattr(info, "relative_path", None)
            offset = getattr(info, "offset", None)
            length = getattr(info, "length", None)
            if (
                not isinstance(relative_path, str)
                or not isinstance(offset, int)
                or not isinstance(length, int)
                # A negative byte range is not something DCP writes, and left alone it would
                # be worse than useless: the high-water mark below floors at zero, so one
                # negative entry would quietly reduce a shard's expected length to nothing
                # and pass any file at all.
                or offset < 0
                or length < 0
            ):
                log.error(
                    f"[WallClockCheckpoint] {metadata_path} holds a storage_data entry this cannot read: {info!r}."
                )
                return None
            sizes[relative_path] = max(sizes.get(relative_path, 0), offset + length)
        return sizes

    def _object_size(self, path: str) -> int | None:
        try:
            return easy_io.size(path, backend_key=self._backend_key)
        except Exception as error:  # noqa: BLE001 - an unanswerable probe is not a pass
            log.warning(f"[WallClockCheckpoint] Could not size {path}: {error}")
            return None

    def _safe_to_delete(self, iteration: int, dirname: str) -> bool:
        """Refuse anything that is not unambiguously an expendable wall-clock save."""
        save_iter = self.config.checkpoint.save_iter
        if save_iter > 0 and iteration % save_iter == 0:
            log.warning(f"[WallClockCheckpoint] Refusing to delete iteration {iteration}: it is a save_iter milestone.")
            return False
        latest = self.trainer.checkpointer._read_latest_checkpoint_file()
        if latest is not None and latest.strip() == f"iter_{iteration:09}":
            log.info(f"[WallClockCheckpoint] Skipping iteration {iteration}: it is the checkpoint to resume from.")
            return False
        # Resume may have fallen back to an earlier checkpoint than the pointer names: that one is protected too.
        resumed = getattr(self.trainer.checkpointer, "resumed_checkpoint_path", None)
        if resumed and os.path.basename(str(resumed).rstrip("/")) == f"iter_{iteration:09}":
            log.info(f"[WallClockCheckpoint] Skipping iteration {iteration}: this run resumed from it.")
            return False
        # Either marker proves the checkpoint is ours; a resumed deletion may have
        # already removed the saved marker along with the rest of the payload.
        saved, deleting = self._read_markers(iteration)
        if not (saved or deleting):
            log.warning(f"[WallClockCheckpoint] Refusing to delete {dirname}: not tagged as a wall-clock checkpoint.")
            return False
        return True

    def _recover_tracked_checkpoints(self) -> None:
        """Rediscover our own checkpoints after a restart, and finish interrupted deletions.

        Without this, wall-clock checkpoints orphaned by a preemption would never be
        pruned and would accumulate one restart at a time.
        """
        save_dirname = self.trainer.checkpointer.save_dirname
        try:
            # list_dir rather than list_dir_or_file: the object-store backend rejects
            # the directories-only, non-recursive combination outright.
            names = [name.rstrip("/") for name in easy_io.list_dir(save_dirname, backend_key=self._backend_key)]
            iterations = sorted(
                int(name[len("iter_") :])
                for name in names
                if name.startswith("iter_") and name[len("iter_") :].isdigit()
            )
        except Exception as error:  # noqa: BLE001 - a failed scan only costs us pruning
            log.warning(f"[WallClockCheckpoint] Could not list {save_dirname}: {error}. Starting with no history.")
            return
        if not iterations:
            return

        with ThreadPoolExecutor(max_workers=self._delete_concurrency) as pool:
            states = list(pool.map(self._read_markers, iterations))

        interrupted = [iteration for iteration, (_, deleting) in zip(iterations, states) if deleting]
        self._wall_clock_iterations = [
            iteration for iteration, (saved, deleting) in zip(iterations, states) if saved and not deleting
        ]
        # After a resume that fell back to an earlier checkpoint, replay saves again into the directories after it.
        # Retention must not track those yet: a replay save could push one out of the window and delete it while
        # the same iteration is being saved again. Each returns once a later save shows replay has passed it.
        resumed = self._resumed_iteration()
        if resumed is not None:
            replayed = [iteration for iteration in self._wall_clock_iterations if iteration > resumed]
            if replayed:
                log.info(
                    f"[WallClockCheckpoint] Holding {len(replayed)} wall-clock checkpoints after iteration "
                    f"{resumed}, which this run resumed from, out of retention until replay passes them."
                )
                self._wall_clock_iterations = [i for i in self._wall_clock_iterations if i <= resumed]
                self._replay_pending = replayed
        log.info(
            f"[WallClockCheckpoint] Recovered {len(self._wall_clock_iterations)} wall-clock checkpoints "
            f"and {len(interrupted)} interrupted deletions from {save_dirname}."
        )
        for iteration in interrupted:
            # Unconditional: this checkpoint has already been partly dismantled, so there
            # is nothing left to preserve by holding it back.
            self._enqueue_delete(iteration, displaced_by=None)
        self._prune()
        # Finish these deletions before training starts: an interrupted deletion can sit in a directory that replay
        # saves into again, and if still running it would remove the new checkpoint.
        if self._delete_thread is not None:
            self._delete_queue.join()

    def _resumed_iteration(self) -> int | None:
        """The iteration of the checkpoint this run resumed from, if any.

        An ``iter_*`` name carries it. An ``epoch_*`` name does not, so it is the iteration the trainer restored
        from that checkpoint and passed to ``on_train_start``.
        """
        resumed = getattr(self.trainer.checkpointer, "resumed_checkpoint_path", None)
        if not isinstance(resumed, str):
            return None
        name = os.path.basename(resumed.rstrip("/"))
        if name.startswith("iter_") and name[len("iter_") :].isdigit():
            return int(name[len("iter_") :])
        if name.startswith("epoch_") and name[len("epoch_") :].isdigit():
            return getattr(self, "_train_start_iteration", None)
        return None

    def _read_markers(self, iteration: int) -> tuple[bool, bool]:
        """Return whether the checkpoint is ours and whether its deletion was interrupted."""
        dirname = self._checkpoint_dirname(iteration)
        try:
            saved = easy_io.exists(os.path.join(dirname, SAVED_MARKER), backend_key=self._backend_key)
            deleting = easy_io.exists(os.path.join(dirname, DELETING_MARKER), backend_key=self._backend_key)
        except Exception as error:  # noqa: BLE001 - treat an unreadable checkpoint as not ours
            log.warning(f"[WallClockCheckpoint] Could not inspect {dirname}: {error}")
            return False, False
        return saved, deleting
