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

"""Host-side speed callbacks for radar tokenizer training.

The v8 production run lost about 17% of its wall step outside the GPU step. The radar tokenizer recipe adds both
callbacks by default (``radar_transformer_vae.make_config``); ``~trainer.callbacks.gc_control`` /
``~trainer.callbacks.host_timing`` remove each one, and the debug variant ``radar_transformer_vae_debug.py`` leaves
both out (see the recipe docstring). They never touch the model, the optimizer, the loss or any random-number
stream, so the training math is unchanged:

* ``RadarHostTimingCallback``: per-rank, per-step host timeline written to a buffered per-rank TSV (no stdout, no
  collective): data wait, step body, every other callback's own time, the trainer's time between steps, Python
  garbage-collection pauses (``gc.callbacks``) and ``getrusage`` deltas (page faults, context switches). In a slow
  step, the late rank is the one whose host time outside the collectives is longer.
* ``RadarGCControlCallback``: ``gc.freeze()`` of the start-up heap (the model, configs and imports are never scanned
  again) and, with ``mode="manual"``, automatic collection off with a young-generation collection every ``every_n``
  steps and a full one every ``full_every`` steps, at the same step on every rank. With automatic collection, each
  rank's full pass (0.34-0.45 s on the v8 recipe, every ~37 steps) lands at a different step and the other ranks wait
  for it at the next collective; the waiting grows as ranks drift apart over hours.
  ``cosmos_framework.callbacks.manual_gc.ManualGarbageCollection`` collects one generation at a fixed
  interval and does not freeze the start-up heap; the 1-node measurement used the freeze plus the two-level schedule
  here.
"""

from __future__ import annotations

import functools
import gc
import os
import resource
import time
from pathlib import Path
from typing import Any

from cosmos_framework.callbacks.base import Callback
from cosmos_framework.runtime.logging import log

# Hooks of the other callbacks whose time is attributed per callback.
TIMED_HOOKS = ("on_training_step_batch_end", "on_training_step_end", "on_training_step_start", "on_before_dataloading")
GC_MODES = ("freeze", "manual")
_RUSAGE_FIELDS = ("ru_minflt", "ru_majflt", "ru_nvcsw", "ru_nivcsw", "ru_utime", "ru_stime")


def _stops_at_max_iter(trainer_type: Any) -> bool:
    """Whether the trainer class runs to ``trainer.max_iter`` whatever the epoch settings (``TokenizerTrainer``)."""
    if not isinstance(trainer_type, type):
        return False
    from cosmos_framework.trainer.pipelines.tokenizer.visual.trainer import TokenizerTrainer

    return issubclass(trainer_type, TokenizerTrainer)


def last_training_iteration(callback: Any) -> int | None:
    """The trainer's last step for a callback that knows the trainer or the config, else ``None``.

    ``TokenizerTrainer`` (the radar tokenizer's trainer) stops at ``trainer.max_iter``. The base ``Trainer``
    stops at ``trainer.max_iterations``: ``steps_per_epoch * num_epochs`` when epochs are configured, else
    ``trainer.max_iter``. Without a trainer the same rules are applied to the config (its ``trainer.type``).
    """
    trainer = getattr(callback, "trainer", None)
    config = getattr(callback, "config", None) or getattr(trainer, "config", None)
    trainer_config = getattr(config, "trainer", None)
    trainer_type = type(trainer) if trainer is not None else getattr(trainer_config, "type", None)
    if _stops_at_max_iter(trainer_type) and getattr(trainer_config, "max_iter", None) is not None:
        return int(trainer_config.max_iter)
    last = getattr(trainer, "max_iterations", None)
    if last is None:
        steps_per_epoch = getattr(trainer_config, "steps_per_epoch", None)
        num_epochs = getattr(trainer_config, "num_epochs", None)
        if steps_per_epoch and num_epochs:
            last = int(steps_per_epoch) * int(num_epochs)
        else:
            last = getattr(trainer_config, "max_iter", None)
    return None if last is None else int(last)


def _rank() -> int:
    import torch.distributed as dist

    return dist.get_rank() if dist.is_available() and dist.is_initialized() else 0


class RadarHostTimingCallback(Callback):
    """Per-rank host timeline of every training step, to a buffered per-rank TSV.

    The file is ``<output_dir>/host_timing_rank<rank>_pid<pid>.tsv`` (``output_dir`` defaults to
    ``<job dir>/host_timing``), flushed every ``flush_every`` steps and at train end.

    Columns (seconds unless noted; ``t_*`` are ``time.time()`` stamps so ranks can be aligned):
    ``iteration``, ``t_data`` (before the batch fetch), ``data`` (fetch), ``pre`` (fetch end to step start: H2D and
    trainer bookkeeping), ``step`` (step start to batch end: forward, backward, optimizer launch and every wait on the
    other ranks inside them), ``cb_end`` (all ``on_training_step_end`` callbacks, without checkpoint saves),
    ``ckpt`` (synchronous part of the checkpoint saves of this step, ``on_save_checkpoint_start`` to ``_end``: the
    trainer saves after ``on_training_step_batch_end`` and before ``on_training_step_end``, and again at train end),
    ``between`` (end of this step's callbacks to the first ``on_before_dataloading`` hook of the next step, without
    checkpoint saves: async-checkpoint poll, validation, the trainer's per-step tail), ``gc_n`` /
    ``gc_s`` / ``gc_max`` / ``gc_gen2`` (Python GC passes, their total and longest pause, full passes),
    ``minflt`` / ``majflt`` / ``nvcsw`` / ``nivcsw`` / ``utime`` / ``stime`` (``getrusage`` deltas of this process),
    then one ``cb:<name>`` column per other callback (its time in the timed hooks of this step).

    A step's row is closed at the first ``on_before_dataloading`` hook of the next step, whichever callback runs it,
    so other callbacks' ``on_before_dataloading`` time is charged to the step it runs in, not the previous one; the
    data fetch is timed from the last of those hooks.
    """

    def __init__(self, output_dir: str | None = None, flush_every: int = 100) -> None:
        super().__init__()
        if isinstance(flush_every, bool) or not isinstance(flush_every, int) or flush_every < 1:
            raise ValueError(f"flush_every must be >= 1, got {flush_every}")
        self.output_dir = output_dir
        self.flush_every = int(flush_every)
        self._file: Any = None
        self._names: list[str] = []
        self._cb_time: dict[str, float] = {}
        self._row: dict[str, float] = {}
        self._gc_start: float | None = None
        self._gc = [0, 0.0, 0.0, 0]
        self._rusage: Any = None
        self._t_after_cb = 0.0
        self._ckpt_start: float | None = None
        self._ckpt_at_close = 0.0
        self._last_iteration = 0
        self._pending: list[str] = []
        self._wrapped = False

    # ---- set-up ------------------------------------------------------------------------------------------------
    def _path(self) -> Path:
        root = self.output_dir
        if not root:
            job = getattr(getattr(self, "config", None), "job", None)
            root = os.path.join(job.path_local, "host_timing") if job is not None else "host_timing"
        Path(root).mkdir(parents=True, exist_ok=True)
        return Path(root) / f"host_timing_rank{_rank():04d}_pid{os.getpid()}.tsv"

    def _wrap_callbacks(self) -> None:
        trainer = getattr(self, "trainer", None)
        group = getattr(trainer, "callbacks", None)
        callbacks = getattr(group, "_callbacks", None) or []
        for index, callback in enumerate(callbacks):
            if callback is self:
                continue
            name = f"{index:02d}_{type(callback).__name__}"
            self._names.append(name)
            for hook in TIMED_HOOKS:
                original = getattr(callback, hook, None)
                if original is None or not callable(original):
                    continue
                setattr(callback, hook, self._timed(name, original))
        self._wrapped = True

    def _timed(self, name: str, original: Any) -> Any:
        opens_step = getattr(original, "__name__", "") == "on_before_dataloading"

        @functools.wraps(original)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if opens_step:
                self._begin_step()  # close the previous row before any of this step's callback time is counted
            start = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                self._cb_time[name] = self._cb_time.get(name, 0.0) + time.perf_counter() - start

        return wrapper

    def _gc_hook(self, phase: str, info: dict[str, Any]) -> None:
        if phase == "start":
            self._gc_start = time.perf_counter()
        elif self._gc_start is not None:
            pause = time.perf_counter() - self._gc_start
            self._gc_start = None
            self._gc[0] += 1
            self._gc[1] += pause
            self._gc[2] = max(self._gc[2], pause)
            self._gc[3] += int(info.get("generation", 0) == 2)

    def on_train_start(self, model: Any, iteration: int = 0) -> None:
        del model, iteration
        if not self._wrapped:
            self._wrap_callbacks()
            install_host_timing(self)
        path = self._path()
        self._file = open(path, "a", buffering=1 << 20)  # noqa: SIM115 - closed in on_train_end / flush
        header = ["iteration", "t_data", "data", "pre", "step", "cb_end", "ckpt", "between", "gc_n", "gc_s", "gc_max"]
        header += ["gc_gen2", "minflt", "majflt", "nvcsw", "nivcsw", "utime", "stime"]
        self._file.write("\t".join(header + [f"cb:{n}" for n in self._names]) + "\n")
        gc.callbacks.append(self._gc_hook)
        self._rusage = resource.getrusage(resource.RUSAGE_SELF)
        log.info(f"[HostTiming] per-rank host timeline -> {path}", rank0_only=False)

    # ---- per step ---------------------------------------------------------------------------------------------
    def _begin_step(self) -> None:
        """Close the previous step's row and open this one's; a no-op once this step's row is open."""
        if self._file is None:
            return
        now = time.perf_counter()
        if self._row.get("done"):
            self._finish_row(self._last_iteration, now - self._t_after_cb)
        if not self._row:
            self._row = {"t_data": time.time(), "data": 0.0}
            self._t_data = now

    def _mark_data_start(self) -> None:
        """Start of the batch fetch (the last ``on_before_dataloading`` hook of the step)."""
        if self._file is not None and self._row:
            self._row["t_data"] = time.time()
            self._t_data = time.perf_counter()

    def on_before_dataloading(self, iteration: int = 0) -> None:
        del iteration
        self._begin_step()
        self._mark_data_start()

    def on_after_dataloading(self, iteration: int = 0) -> None:
        del iteration
        if self._row:
            now = time.perf_counter()
            self._row["data"] += now - self._t_data
            self._t_after_data = now

    def on_training_step_start(self, model: Any, data: Any, iteration: int = 0) -> None:
        del model, data, iteration
        if self._row and "pre" not in self._row:
            now = time.perf_counter()
            self._row["pre"] = now - getattr(self, "_t_after_data", now)
            self._t_step = now

    def on_training_step_batch_end(
        self, model: Any, data_batch: Any, output_batch: Any, loss: Any, iteration: int = 0
    ) -> None:
        del model, data_batch, output_batch, loss, iteration
        if self._row:
            now = time.perf_counter()
            self._row["step"] = now - getattr(self, "_t_step", now)  # first micro-batch start to last batch end
            self._t_batch_end = now

    def on_save_checkpoint_start(self, model: Any, iteration: int = 0) -> None:
        del model, iteration
        self._ckpt_start = time.perf_counter()

    def on_save_checkpoint_end(self, model: Any, iteration: int = 0) -> None:
        del model, iteration
        if self._ckpt_start is None:
            return
        elapsed = time.perf_counter() - self._ckpt_start
        self._ckpt_start = None
        if self._row:  # a save before the first step (iteration 0) belongs to no step
            self._row["ckpt"] = self._row.get("ckpt", 0.0) + elapsed

    def _close_step(self, iteration: int) -> None:
        """Called by the step-end stamp registered after every other callback."""
        if self._file is None or not self._row:
            return
        now = time.perf_counter()
        # The trainer saves between on_training_step_batch_end and on_training_step_end: not callback time.
        self._ckpt_at_close = self._row.get("ckpt", 0.0)
        self._row["cb_end"] = now - getattr(self, "_t_batch_end", now) - self._ckpt_at_close
        self._row["done"] = 1.0
        self._t_after_cb = now
        self._last_iteration = iteration

    def _finish_row(self, iteration: int, between: float) -> None:
        usage = resource.getrusage(resource.RUSAGE_SELF)
        delta = [getattr(usage, f) - getattr(self._rusage, f) for f in _RUSAGE_FIELDS]
        self._rusage = usage
        row = self._row
        ckpt = row.get("ckpt", 0.0)
        values = [
            iteration,
            f"{row.get('t_data', 0.0):.3f}",
            *(f"{row.get(k, float('nan')):.4f}" for k in ("data", "pre", "step", "cb_end")),
            f"{ckpt:.4f}",
            f"{between - (ckpt - self._ckpt_at_close):.4f}",  # a save after the step's callbacks (train end)
            self._gc[0],
            f"{self._gc[1]:.4f}",
            f"{self._gc[2]:.4f}",
            self._gc[3],
            *(int(v) for v in delta[:4]),
            *(f"{v:.3f}" for v in delta[4:]),
            *(f"{self._cb_time.get(n, 0.0):.4f}" for n in self._names),
        ]
        self._pending.append("\t".join(str(v) for v in values))
        self._row = {}
        self._ckpt_at_close = 0.0
        self._gc = [0, 0.0, 0.0, 0]
        self._cb_time = {}
        if len(self._pending) >= self.flush_every:
            self.flush()

    def flush(self) -> None:
        if self._file is not None and self._pending:
            self._file.write("\n".join(self._pending) + "\n")
            self._file.flush()
            self._pending = []

    def on_train_end(self, model: Any, iteration: int = 0) -> None:
        del model, iteration
        if self._row.get("done"):
            self._finish_row(self._last_iteration, time.perf_counter() - self._t_after_cb)
        self.flush()
        if self._file is not None:
            self._file.close()
            self._file = None
        if self._gc_hook in gc.callbacks:
            gc.callbacks.remove(self._gc_hook)


class _StepEndStamp(Callback):
    """Last callback of a ``RadarHostTimingCallback``: closes ``cb_end`` and opens ``between`` at step end, and marks
    the start of the batch fetch after every other ``on_before_dataloading`` hook."""

    def __init__(self, timing: RadarHostTimingCallback) -> None:
        super().__init__()
        self.timing = timing

    def on_before_dataloading(self, iteration: int = 0) -> None:
        del iteration
        self.timing._begin_step()
        self.timing._mark_data_start()

    def on_training_step_end(
        self, model: Any, data_batch: Any, output_batch: Any, loss: Any, iteration: int = 0
    ) -> None:
        del model, data_batch, output_batch, loss
        self.timing._close_step(iteration)


def install_host_timing(timing: RadarHostTimingCallback) -> None:
    """Append the closing stamp to the trainer's callback group (call once the group exists)."""
    group = getattr(getattr(timing, "trainer", None), "callbacks", None)
    callbacks = getattr(group, "_callbacks", None)
    if callbacks is not None and not any(isinstance(c, _StepEndStamp) for c in callbacks):
        callbacks.append(_StepEndStamp(timing))


# Whether a manual-mode RadarGCControlCallback has disabled automatic collection in this process (a forked child, such
# as a DataLoader worker, re-enables it), and whether the fork hook is registered (it cannot be unregistered).
_MANUAL_GC_ACTIVE = [False]
_FORK_HOOK_INSTALLED = [False]


def _enable_gc_in_child() -> None:
    if _MANUAL_GC_ACTIVE[0]:
        _MANUAL_GC_ACTIVE[0] = False
        gc.enable()


def _install_fork_hook() -> None:
    if not _FORK_HOOK_INSTALLED[0]:
        os.register_at_fork(after_in_child=_enable_gc_in_child)
        _FORK_HOOK_INSTALLED[0] = True


class RadarGCControlCallback(Callback):
    """Python GC control for the training process (main process only; loader workers keep automatic GC).

    ``mode="freeze"``: at train start, collect once and ``gc.freeze()`` everything alive (model, configs, imports),
    so later collections never scan it. Automatic GC stays on.
    ``mode="manual"``: freeze as above, turn automatic GC off, run ``gc.collect(1)`` every ``every_n`` steps and a
    full ``gc.collect(2)`` every ``full_every`` steps; a process forked from the training process (a DataLoader
    worker) gets automatic collection back. All ranks collect at the same iterations, so a pause costs one
    pause per collection instead of stalling the 63 other ranks at a random step.
    At train end the collector state found at train start is restored: automatic collection is re-enabled only if it
    was on, and the heap is unfrozen only if nothing was frozen at train start. ``gc.unfreeze`` releases every frozen
    object and cannot undo just this callback's freeze, so an earlier freeze (by other code, or the interpreter's own
    start-up objects on some Python builds) is left in place together with ours; frozen objects are still freed by
    reference counting, only the cyclic collector skips them.
    """

    def __init__(self, mode: str = "freeze", every_n: int = 100, full_every: int = 1000) -> None:
        super().__init__()
        if mode not in GC_MODES:
            raise ValueError(f"mode must be one of {GC_MODES}, got {mode!r}")
        for name, value in (("every_n", every_n), ("full_every", full_every)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        self.mode = mode
        self.every_n = int(every_n)
        self.full_every = int(full_every)
        self._started = False
        self._gc_was_enabled = True
        self._frozen_before = 0

    def on_train_start(self, model: Any, iteration: int = 0) -> None:
        del model, iteration
        start = time.perf_counter()
        self._gc_was_enabled = gc.isenabled()
        self._frozen_before = gc.get_freeze_count()
        gc.collect()
        gc.freeze()
        if self.mode == "manual":
            # Data-loader workers forked after this point would inherit the disabled collector but never run the
            # scheduled collections, so a forked child turns automatic collection back on.
            _install_fork_hook()
            _MANUAL_GC_ACTIVE[0] = True
            gc.disable()
        self._started = True
        log.info(
            f"[GCControl] mode={self.mode} frozen={gc.get_freeze_count()} objects in "
            f"{time.perf_counter() - start:.2f}s; automatic gc {'off' if self.mode == 'manual' else 'on'}",
            rank0_only=False,
        )

    def on_training_step_end(
        self, model: Any, data_batch: Any, output_batch: Any, loss: Any, iteration: int = 0
    ) -> None:
        del model, data_batch, output_batch, loss
        if self.mode != "manual" or not self._started:
            return
        if iteration % self.full_every == 0:
            gc.collect(2)
        elif iteration % self.every_n == 0:
            gc.collect(1)

    def on_train_end(self, model: Any, iteration: int = 0) -> None:
        del model, iteration
        if self._started:
            self._started = False
            _MANUAL_GC_ACTIVE[0] = False
            if self._frozen_before == 0:
                gc.unfreeze()
            else:
                log.info(
                    f"[GCControl] heap left frozen: {self._frozen_before} objects were already frozen at train start",
                    rank0_only=False,
                )
            if self._gc_was_enabled:
                gc.enable()
