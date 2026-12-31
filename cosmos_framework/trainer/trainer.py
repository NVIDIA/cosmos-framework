# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Trainer: the loop driver.

The trainer owns the training loop, the services around it (callbacks, checkpointer, timer, straggler detector,
the context-parallel data window, the step watchdog) and the Executor it drives. ``train(pipeline, ...)`` keeps the
legacy ``train(model, ...)`` shape: the entry builds the pipeline from ``config.model`` as it always did, and the
trainer builds the executor around it from ``config.executor``. The executor turns a batch into (output, loss) and
receives the update hooks; the pipeline is the nn.Module the trainer moves to the device, wraps in DDP, hands to
callbacks and to the checkpointer. The trainer never touches the denoiser network.
Under DDP, the trainer routes the executor's step through the wrapped forward so DDP prepares gradient reduction.

Process-level setup (distributed init, seed, cudnn, job directory, one_logger) is not done here; the entry runs
cosmos_framework.runtime.launch.init_runtime(config) before constructing the trainer.
"""

import datetime
import functools
import os
import signal
import time
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import torch
import torch.distributed as dist
import torch.utils.data

# Checkpoint and straggler services still bind to legacy implementations until their schema migration.
from cosmos_framework.callbacks import base as callback
from cosmos_framework.checkpoint import Checkpointer
from cosmos_framework.checkpoint.training_state import (
    model_state_dict,
    optimizer_state_dict,
    restore_model_state_dict,
    restore_optimizer_state_dict,
)
from cosmos_framework.configs.core import instantiate
from cosmos_framework.parallelism import context as distributed
from cosmos_framework.runtime import device
from cosmos_framework.runtime.launch.one_logger.one_logger_utils import (
    one_logger_train_step_timer_end,
    one_logger_train_step_timer_start,
)
from cosmos_framework.runtime.launch.process import (
    set_random_seed,
    set_torch_compile_options,
    timeout_handler,
)
from cosmos_framework.runtime.logging import log
from cosmos_framework.runtime.profiling.allocator_stats import AllocatorStats
from cosmos_framework.runtime.profiling.profilers import (
    maybe_enable_allocator_stats,
    maybe_enable_cpu_memory_profiling,
    maybe_enable_memory_snapshot,
    maybe_enable_nsys_profiling,
    maybe_enable_profiling,
)
from cosmos_framework.runtime.profiling.straggler import StragglerDetectorV2
from cosmos_framework.runtime.profiling.timers import TrainingTimer
from cosmos_framework.trainer.executor import Executor
from cosmos_framework.trainer.optimization import ema
from cosmos_framework.trainer.optimization.lr_scheduler import LambdaWarmUpCosineScheduler
from cosmos_framework.trainer.optimizer_state import eager_init_optimizer_state


@dataclass(frozen=True)
class TrainingStepReceipt:
    """One execution result; a failed call retains its stage while re-raising the original exception."""

    output: dict[str, Any]
    loss: torch.Tensor | None  # []
    outcome: Literal["accumulating", "applied", "skipped", "failed"]
    iteration: int
    optimizer_steps: int
    update_started: bool
    stage: str | None


# ``Executor.restore_released_callback_inputs``: (callback batch to fill, host batch, prepared device batch).
RestoreReleasedInputs = Callable[[dict[str, Any], dict[str, Any], dict[str, Any]], None]


@dataclass
class ContextParallelDataWindow:
    """Caches one dataloader batch across a ``cp_size``-step CP data window.

    Each slot is one training step within the window; CP rank ``s`` owns slot ``s``.
    The cached batch is cleared after the final slot. When raw-batch release is
    enabled, ``batch`` remains on the host and ``prepared_batch`` holds the much
    smaller device batch left after model preprocessing.
    """

    batch: dict[str, Any] | None = None
    prepared_batch: dict[str, Any] | None = None
    offset: int = 0

    @property
    def active(self) -> bool:
        return self.batch is not None

    def clear(self) -> None:
        self.batch = None
        self.prepared_batch = None
        self.offset = 0

    def advance(self, cp_size: int) -> None:
        self.offset += 1
        if self.offset == cp_size:
            self.clear()

    def store_device_batch(self, data_batch: dict[str, Any]) -> None:
        """Replace the cached batch with a device copy while the window is active."""
        if self.active:
            self.batch = data_batch

    def store_prepared_batch(self, data_batch: dict[str, Any]) -> None:
        """Cache the device batch after its raw video tensors are released."""
        if self.active:
            self.prepared_batch = data_batch

    @staticmethod
    def build_callback_batch(
        host_batch: dict[str, Any] | None,
        prepared_batch: dict[str, Any],
        restore_released: RestoreReleasedInputs | None = None,
    ) -> dict[str, Any]:
        """Restore host raw inputs alongside metadata produced during preprocessing.

        When video was released from the prepared batch during tokenization, the
        host batch's video is restored.  If the prepared batch carries
        ``num_vision_items_per_sample`` (indicating a flattened multi-item
        layout), the restored host video is flattened to match: each nested
        sub-list is expanded and every item gains a leading batch dimension.
        For uint8 multiview video these are tensor views — no pixel copy.

        Family-specific raw inputs the executor released (e.g. MoT LiDAR and radar
        clips) are restored by ``restore_released`` (the executor's
        ``restore_released_callback_inputs``), called last with the callback,
        host and prepared batches.

        ``is_preprocessed`` is set to ``False`` only when the restored video is
        unnormalized uint8.  Already-normalized float32 host video and retained
        CUDA images keep the flag so downstream consumers skip re-normalization.
        """
        if host_batch is None:
            return prepared_batch
        callback_batch = dict(host_batch)
        callback_batch.update(prepared_batch)

        # Detect video keys restored from the host: present in host but absent
        # from the prepared batch (the model popped them during tokenization).
        _VIDEO_KEYS = ("video", "images")
        for key in _VIDEO_KEYS:
            if key not in host_batch or key in prepared_batch:
                continue
            # Video was restored from host.  Flatten nested multi-item lists to
            # match the ``num_vision_items_per_sample`` layout the prepared batch
            # carries, and add the batch dimension that preprocessing added.
            items = callback_batch[key]
            if isinstance(items, list) and items and isinstance(items[0], (list, tuple)):
                callback_batch[key] = [
                    item.unsqueeze(0) if isinstance(item, torch.Tensor) and item.dim() == 4 else item
                    for sublist in items
                    for item in sublist
                ]
                items = callback_batch[key]

            # Set ``is_preprocessed`` to False only when the restored media is
            # unnormalized uint8 and therefore needs re-normalization.
            if (
                isinstance(items, list)
                and items
                and isinstance(items[0], torch.Tensor)
                and items[0].dtype == torch.uint8
            ):
                callback_batch["is_preprocessed"] = False

        if restore_released is not None:
            restore_released(callback_batch, host_batch, prepared_batch)

        return callback_batch

    def assert_synced_with(self, owner: Any) -> None:
        """Raise if the step owner's CP window slot has drifted from this window's offset.

        The trainer offset and the executor's slot are advanced by different components but must
        track the same position within a window. Catch drift early — e.g. if a prior
        training step aborted mid-window and left the executor slot behind.
        """
        window_slot = getattr(owner, "_cp_window_slot", None)
        if window_slot is not None and window_slot != self.offset:
            raise RuntimeError(
                f"CP data-window desync: trainer offset {self.offset} != executor window slot {window_slot}."
            )


@dataclass
class AccumulationDataWindow:
    """Bounded CPU lookahead; consumed batches are released before the next fetch.

    An incomplete window survives an epoch boundary. No optimizer checkpoint can
    observe unread lookahead, because all batches are consumed before the update.
    """

    batches: deque[dict[str, Any]] = field(default_factory=deque)
    ready: bool = False
    last_stop_count: int | None = None

    def fetch(
        self,
        iterator: Iterator[dict[str, Any]],
        size: int,
        prepare: Callable[[tuple[dict[str, Any], ...]], None],
    ) -> tuple[dict[str, Any] | None, bool]:
        if not self.ready:
            try:
                while len(self.batches) < size:
                    self.batches.append(next(iterator))
            except StopIteration:
                if self.last_stop_count == len(self.batches):
                    raise RuntimeError("Cannot complete an accumulation window from an empty dataloader")
                self.last_stop_count = len(self.batches)
                return None, True
            prepare(tuple(self.batches))
            self.ready = True
            self.last_stop_count = None
        batch = self.batches.popleft()
        if not self.batches:
            self.ready = False
        return batch, False


def move_host_batch_out_of_shared_memory(data: Any) -> tuple[Any, int]:
    """Replace shared-memory CPU tensors in a host batch with private copies, in place where the container allows.

    A spawned dataloader worker hands its batch over in shared memory (``/dev/shm``). Without raw-batch release the
    trainer drops that host batch right after the CUDA copy, so the segment lives for one step. In release mode the
    CP data window keeps it for all ``cp_size`` steps, so each rank holds one extra batch in ``/dev/shm`` on top of the
    worker's prefetched one. With 5-radar 397-frame batches (~25-40 GiB per rank) that filled the node's ``/dev/shm``
    tmpfs (440 GiB) and the async checkpoint staging then failed with ENOSPC (job 3126495). The private copy holds the
    same values in ordinary host memory, and the shared segment is freed once its last reference goes.

    Dicts and lists are updated in place, so every holder of the batch sees the copies; tuples are rebuilt. A tensor
    reached twice in the batch is copied twice (the alias is not kept).

    Returns:
        (data, bytes copied out of shared memory)
    """
    if isinstance(data, torch.Tensor):
        if data.device.type == "cpu" and data.is_shared():
            return data.clone(), data.numel() * data.element_size()
        return data, 0
    moved = 0
    if isinstance(data, dict):
        for key in list(data.keys()):
            data[key], n = move_host_batch_out_of_shared_memory(data[key])
            moved += n
        return data, moved
    if isinstance(data, list):
        for index in range(len(data)):
            data[index], n = move_host_batch_out_of_shared_memory(data[index])
            moved += n
        return data, moved
    if isinstance(data, tuple):
        items = []
        for item in data:
            item, n = move_host_batch_out_of_shared_memory(item)
            items.append(item)
            moved += n
        return (type(data)(*items) if hasattr(data, "_fields") else type(data)(items)), moved
    return data, 0


@dataclass
class StepBatch:
    """Encapsulates batch routing for one training step.

    Returned by :meth:`Trainer._next_step_batch` so the ``train()``
    loop never needs conditional logic for CP window slots or raw-batch release.
    """

    training: dict[str, Any]
    """Batch on CUDA, passed to ``training_step``."""

    _host_raw: dict[str, Any] | None
    """Host batch with raw uint8 pixels.  ``None`` outside release mode."""

    _window: ContextParallelDataWindow | None
    """Reference to the CP data window; used by :meth:`finalize`."""

    _is_fetch_slot: bool
    """``True`` for the first slot of a CP window (where fresh data is fetched
    and tokenized), or for every step in non-CP training."""

    _restore_released: RestoreReleasedInputs | None = None
    """The executor's ``restore_released_callback_inputs``: restores the family raw inputs it
    released from the device batch.  ``None`` outside release mode."""

    _cached_pre: dict[str, Any] | None = field(default=None, init=False, repr=False)
    """Cached pre-step callback batch.  Computed on first access so that
    paired hooks (``on_training_step_start`` / ``on_training_step_batch_start``)
    share the same dictionary and observe each other's edits."""

    _cached_post: dict[str, Any] | None = field(default=None, init=False, repr=False)
    """Cached post-step callback batch.  Computed on first access after
    :meth:`finalize` so that paired hooks
    (``on_training_step_batch_end`` / ``on_training_step_end``) share the same
    dictionary and observe each other's edits."""

    @property
    def callback_pre_step(self) -> dict[str, Any]:
        """Batch for ``on_training_step_start`` / ``on_training_step_batch_start``.

        At the fetch slot with release, the CUDA batch still has raw tensors
        (the model hasn't run yet), so no merge is needed.  At later slots the
        raw pixels only exist on the host and must be merged with the device
        metadata.  The result is cached so both hooks see the same object.
        """
        if self._cached_pre is None:
            if self._host_raw is None or self._is_fetch_slot:
                self._cached_pre = self.training
            else:
                self._cached_pre = ContextParallelDataWindow.build_callback_batch(
                    self._host_raw, self.training, self._restore_released
                )
        return self._cached_pre

    @property
    def callback_post_step(self) -> dict[str, Any]:
        """Batch for ``on_training_step_batch_end`` / ``on_training_step_end``.

        After the training step the model may have trimmed raw tensors from the
        CUDA batch in-place, so both fetch and later slots need the host merge.
        The result is cached so both hooks see the same object.
        """
        if self._cached_post is None:
            if self._host_raw is None:
                self._cached_post = self.training
            else:
                self._cached_post = ContextParallelDataWindow.build_callback_batch(
                    self._host_raw, self.training, self._restore_released
                )
        return self._cached_post

    def finalize(self) -> None:
        """Post-training-step bookkeeping.

        At the fetch slot in release mode the model has trimmed the raw device
        tensors in-place; store what remains so later slots can reuse it.
        """
        if self._window is not None and self._is_fetch_slot and self._host_raw is not None:
            self._window.store_prepared_batch(self.training)


def persistent_validation_enabled(config_trainer: Any) -> bool:
    """Whether training keeps one validation iterator alive, so validation data advances across calls."""
    return bool(
        config_trainer.run_validation
        and getattr(config_trainer, "prefetch_validation", False)
        and config_trainer.max_val_iter is not None
    )


def validation_due(config_trainer: Any, iteration: int, steps_per_epoch: int | None) -> bool:
    """Whether the training loop validates after the optimizer step that completes ``iteration``.

    ``trainer.validation_freq_in_epoch`` (every N completed epochs) takes priority over ``trainer.validation_iter``.
    """
    if not config_trainer.run_validation:
        return False
    validation_freq_in_epoch = int(getattr(config_trainer, "validation_freq_in_epoch", 0))
    if validation_freq_in_epoch > 0:
        return bool(
            steps_per_epoch
            and iteration % steps_per_epoch == 0
            and (iteration // steps_per_epoch) % validation_freq_in_epoch == 0
        )
    return iteration % config_trainer.validation_iter == 0


def train_end_save_kwargs(config_checkpoint: Any, iteration: int, steps_per_epoch: int | None) -> dict[str, Any] | None:
    """Keyword arguments for the end-of-training checkpoint save, or None when no save is due.

    No save is due when the last iteration already saved one (``save_iter`` or ``save_freq_in_epoch``), or when
    ``checkpoint.save_on_train_end`` is False.
    """
    if not bool(getattr(config_checkpoint, "save_on_train_end", True)):
        log.info(
            f"checkpoint.save_on_train_end=False: no checkpoint saved at the end of training (iteration {iteration})."
        )
        return None
    final_epoch = iteration // steps_per_epoch if steps_per_epoch and iteration % steps_per_epoch == 0 else None
    save_freq_in_epoch = int(getattr(config_checkpoint, "save_freq_in_epoch", 0))
    final_already_saved = (
        final_epoch is not None and save_freq_in_epoch > 0 and final_epoch % save_freq_in_epoch == 0
    ) or (save_freq_in_epoch == 0 and iteration % config_checkpoint.save_iter == 0)
    if final_already_saved:
        return None
    return {"epoch": final_epoch} if save_freq_in_epoch > 0 else {}


def _members(container: Any, attribute: str) -> list[Any]:
    """The optimizers (schedulers) of a container such as ``OptimizersContainer``, or the object itself, that expose
    ``param_groups`` (``base_lrs``)."""
    members = getattr(container, attribute, None)
    candidates = list(members) if members is not None else [container]
    field_name = "param_groups" if attribute == "optimizers" else "base_lrs"
    return [member for member in candidates if hasattr(member, field_name)]


def validate_lr_schedule_horizon(scheduler: Any, remaining_steps: int, strict: bool = False) -> None:
    """Report a cycle-based LR schedule that ends before the run does, before the first training step.

    ``LambdaLinearScheduler`` / ``LambdaWarmUpCosineScheduler`` define the multiplier only up to
    ``sum(cycle_lengths)``. This runs after the checkpoint load, so each ``LambdaLR``'s step count is the restored one
    (or 0 for a fresh or reset scheduler); stepping once per remaining iteration, the last multiplier the run evaluates
    is at ``last_epoch + remaining_steps``. A schedule with ``hold_after_last_cycle`` is not checked. Other schedulers
    (WSD, constant) and containers that step per phase (the distillation ``PhaseScheduler``) are left alone.

    By default the run still starts, as it did before this check: a warning states the numbers, and the schedule's own
    ``ValueError`` at the first step past its end (``LambdaWarmUpCosineScheduler._cycle_and_offset``) stops the run
    there. With ``strict`` (``trainer.strict_lr_schedule_horizon``) the run is refused here instead.

    It assumes the default cadence of one ``scheduler.step()`` per iteration (``Executor.should_step_scheduler``), so
    it is called from ``Trainer.train`` and not from ``initialize``, which embedded sessions drive with their own
    horizon and cadence. A schedule that is not a ``LambdaWarmUpCosineScheduler`` (e.g. posttrain SFT's plain function
    that clamps to its minimum) is not inspected. Each distinct message is logged once, however many optimizer meshes share the schedule.
    """
    schedulers = getattr(scheduler, "schedulers", None)
    warned: set[str] = set()
    for lr_scheduler in schedulers if isinstance(schedulers, list) else [scheduler]:
        if not isinstance(lr_scheduler, torch.optim.lr_scheduler.LambdaLR):
            continue
        for lr_lambda in lr_scheduler.lr_lambdas:
            # The bound ``schedule`` method (``LRSchedulersContainer``) or the scheduler object itself (``__call__``).
            schedule = getattr(lr_lambda, "__self__", lr_lambda)
            if not isinstance(schedule, LambdaWarmUpCosineScheduler) or schedule.hold_after_last_cycle:
                continue
            total = int(schedule.cum_cycles[-1])
            final_step = lr_scheduler.last_epoch + remaining_steps
            if final_step > total:
                message = (
                    f"The learning-rate schedule ends at step {total} (sum of scheduler.cycle_lengths), but this run "
                    f"steps it to {final_step} ({remaining_steps} iterations from scheduler step "
                    f"{lr_scheduler.last_epoch}); extend scheduler.cycle_lengths to cover the run (preferred), or set "
                    "scheduler.hold_after_last_cycle=True to keep the multiplier at the last cycle's end value "
                    f"f_min={schedule.f_min[-1]} for the rest of the run"
                )
                if strict:
                    raise ValueError(message)
                if message not in warned:
                    warned.add(message)
                    log.warning(
                        f"{message}. Otherwise the run stops with an error at scheduler step {total + 1}, "
                        "before the end-of-run checkpoint."
                    )


class Trainer:
    """Drives the training loop over an Executor.

    Attributes:
        executor (Executor): the training counterpart of the pipeline, built in ``train``.
        optimizer, scheduler, grad_scaler: the optimization state, built in ``train``.
        model_ddp (torch.nn.Module): the pipeline, DDP-wrapped under ``distributed_parallelism="ddp"``; routes the step
            through DDP forward and gates gradient sync.
        grad_accum_iter (int): micro-batches accumulated so far in the current update window.
        callbacks (callback.CallBackGroup): the configured callbacks; they receive the pipeline as ``model``.
        checkpointer (Checkpointer): saves/loads the pipeline, optimizer, scheduler and grad scaler.
        training_timer (TrainingTimer): times the dataloader / forward / backward / optimizer sections.
        straggler_detector (StragglerDetectorV2): per-section straggler profiling and reports.
    """

    iteration: int
    optimizer_steps: int
    last_step_receipt: TrainingStepReceipt | None
    update_started: bool
    update_stage: str | None
    _active_accumulation_steps: int | None
    _initialized: bool
    _finalized: bool
    _embedded: bool
    _step_applied: bool
    _window_rejected: bool
    _step_output: dict[str, Any]
    _sm_carveout: int

    def __init__(self, config: Any, *, embedded: bool = False) -> None:
        """Build the trainer's services. Expects the runtime (distributed, seed, job dir) to be initialized already.

        Args:
            config (Config): the frozen job config.
        """
        super().__init__()
        self.config = config
        self._eager_init_done = False
        self._eager_init_enabled = getattr(config.trainer, "eager_init_optimizer_state", False)
        self._embedded = embedded
        self._initialized, self._finalized = False, False
        self.iteration = self.optimizer_steps = 0
        self.last_step_receipt = None
        self._active_accumulation_steps = None
        self.update_started, self.update_stage = False, None
        self._step_applied, self._window_rejected = False, False
        self._step_output = {}
        steps_per_epoch = getattr(config.trainer, "steps_per_epoch", None)
        num_epochs = getattr(config.trainer, "num_epochs", None)
        self.steps_per_epoch = int(steps_per_epoch) if steps_per_epoch else None
        self.num_epochs = int(num_epochs) if num_epochs else None
        if (self.steps_per_epoch is None) != (self.num_epochs is None):
            raise ValueError("trainer.steps_per_epoch and trainer.num_epochs must be configured together")
        self.max_iterations = (
            self.steps_per_epoch * self.num_epochs
            if self.steps_per_epoch is not None and self.num_epochs is not None
            else int(config.trainer.max_iter)
        )
        cycle_lengths = getattr(config.scheduler, "cycle_lengths", None)
        # A schedule that opts in to holding its final value past the last cycle need not cover the run.
        holds_final_value = bool(getattr(config.scheduler, "hold_after_last_cycle", False))
        if (
            self.num_epochs is not None
            and cycle_lengths
            and not holds_final_value
            and sum(cycle_lengths) < self.max_iterations
        ):
            raise ValueError(
                "scheduler.cycle_lengths must cover trainer.num_epochs * trainer.steps_per_epoch; "
                "update the learning-rate schedule when changing the epoch horizon, or set "
                "scheduler.hold_after_last_cycle=True to hold the last cycle's end value (f_min)"
            )
        if int(getattr(config.checkpoint, "save_freq_in_epoch", 0)) > 0 and self.steps_per_epoch is None:
            raise ValueError("checkpoint.save_freq_in_epoch requires trainer.num_epochs and trainer.steps_per_epoch")
        if int(getattr(config.trainer, "validation_freq_in_epoch", 0)) > 0 and self.steps_per_epoch is None:
            raise ValueError("trainer.validation_freq_in_epoch requires trainer.num_epochs and trainer.steps_per_epoch")
        self._validation_iterator: Iterator[Any] | None = None
        self.last_validation_iteration: int | None = None
        # Initialize the callback functions.
        self.callbacks = callback.CallBackGroup(config=config, trainer=self)
        # Initialize the model checkpointer.
        if config.checkpoint.type is None:
            self.checkpointer = Checkpointer(config.checkpoint, config.job, callbacks=self.callbacks)
        else:
            self.checkpointer: Checkpointer = instantiate(
                config.checkpoint.type, config.checkpoint, config.job, callbacks=self.callbacks
            )
        # Initialize the timer for speed benchmarking.
        self.training_timer = TrainingTimer()
        self.allocator_stats: AllocatorStats | None = None
        # Initialize Straggler Detection
        self.straggler_detector = StragglerDetectorV2(
            enabled=self.config.trainer.straggler_detection.enabled,
            report_freq=self.config.trainer.straggler_detection.report_freq,
            profile_freq=self.config.trainer.straggler_detection.profile_freq,
            max_diff=self.config.trainer.straggler_detection.max_diff,
            raise_error=self.config.trainer.straggler_detection.raise_error,
            save_s3=self.config.trainer.straggler_detection.save_s3,
        )
        set_torch_compile_options(
            self.config.trainer.compile_config.recompile_limit,
            self.config.trainer.compile_config.use_duck_shape,
            self.config.trainer.compile_config.mix_order_reduction_non_strict_mode,
        )
        self.straggler_detector.initialize()
        # One fetched batch reused for cp_size consecutive steps when CP is enabled.
        self._cp_data_window = ContextParallelDataWindow()
        self._accumulation_data_window = AccumulationDataWindow()
        # Release mode logs its first host-batch copy out of shared memory at INFO, later ones at DEBUG.
        self._logged_host_batch_unshare: bool = False
        # The training loader, once ``train`` has it.
        self.dataloader_train: Any = None
        # Send a TimeoutError if a training step takes over timeout_period seconds.
        if not embedded:
            signal.signal(signal.SIGALRM, functools.partial(timeout_handler, config.trainer.timeout_period))  # type: ignore

    def _fetch_data_batch(self, dataloader_iter: Any) -> tuple[Any, bool]:
        """
        Fetch the next training batch.

        Without CP, or with a loader that already replicates CP samples, fetch a
        new batch each step. Other CP models retain their rotation window: each rank
        fetches one independent local batch at the start of a ``cp_size``-step data
        window. ``self._cp_data_window`` returns that same batch for every slot
        (each slot is one training step within the window; CP rank ``s`` owns slot
        ``s``) and is cleared after the final slot. The executor separately tokenizes,
        caches, and rotates the rank-local payloads across the CP group.

        Returns:
            tuple: (data_batch, stop_signal)
                - data_batch: The fetched data batch (or None if stopped).
                - stop_signal (bool): True if StopIteration was encountered.
        """
        if getattr(self.executor, "requires_accumulation_window", False) and self.config.trainer.grad_accum_iter > 1:
            if self._context_parallel_size() != 1:
                raise ValueError("Accumulation lookahead requires a loader that already replicates CP samples")
            return self._accumulation_data_window.fetch(
                dataloader_iter, self.config.trainer.grad_accum_iter, self.executor.prepare_accumulation_window
            )
        parallel_dims = getattr(self.executor.pipeline, "parallel_dims", None)
        if (
            parallel_dims is None
            or not parallel_dims.cp_enabled
            or not getattr(self.executor, "context_parallel_data_window", True)
        ):
            try:
                return next(dataloader_iter), False
            except StopIteration:
                return None, True

        cp_size = parallel_dims.cp_mesh.size()
        # sample_only advances the executor's slot without a training step, so the guard still applies.
        if not getattr(self.config.trainer, "skip_model_update", False):
            self._cp_data_window.assert_synced_with(self.executor)
        if not self._cp_data_window.active:
            try:
                self._cp_data_window.batch = next(dataloader_iter)
                local_stop = False
            except StopIteration:
                self._cp_data_window.clear()
                local_stop = True

            cp_group = parallel_dims.cp_mesh.get_group()
            collective_device = (
                torch.device("cuda", torch.cuda.current_device())
                if dist.get_backend(cp_group) == dist.Backend.NCCL
                else torch.device("cpu")
            )
            stop_tensor = torch.tensor([local_stop], dtype=torch.uint8, device=collective_device)  # [1]
            dist.all_reduce(stop_tensor, op=dist.ReduceOp.MAX, group=cp_group)
            if bool(stop_tensor.item()):
                self._cp_data_window.clear()
                return None, True

        if not isinstance(self._cp_data_window.batch, dict):
            raise TypeError(
                "Context-parallel data windows require dictionary batches, "
                f"got {type(self._cp_data_window.batch).__name__}."
            )

        data_batch = self._cp_data_window.batch
        self._cp_data_window.advance(cp_size)
        return data_batch, False

    def _next_step_batch(
        self,
        dataloader_iter: Any,
    ) -> tuple[StepBatch | None, bool]:
        """Fetch, prepare, and route the next training batch.

        Delegates to :meth:`_fetch_data_batch` for the actual fetch (which
        subclasses may override), then wraps the result in a :class:`StepBatch`
        that encapsulates CUDA transfer, host-batch retention, and callback
        batch construction.  The ``train()`` loop is routing-agnostic.

        Returns:
            tuple: (step_batch, stop_signal)
                - step_batch: A :class:`StepBatch` ready for the training step,
                  or ``None`` if stopped.
                - stop_signal (bool): ``True`` if the dataloader is exhausted.
        """
        parallel_dims = getattr(self.executor.pipeline, "parallel_dims", None)
        cp_enabled = parallel_dims is not None and parallel_dims.cp_enabled
        release = cp_enabled and self.executor.releases_cp_raw_batch_after_preprocessing

        # Fast path: no release mode — fetch, move to CUDA, cache for later CP slots.
        if not release:
            data_batch, stop = self._fetch_data_batch(dataloader_iter)
            if stop:
                return None, True
            # Inputs the executor moves itself stay on the host (an owned pack's pixels, sent at its step).
            training = self._to_device_keeping_host_inputs(data_batch)
            # Before any callback: under CP pack ownership every rank then holds the step's pack.
            self._prepare_fetched_batch(training)
            self._cp_data_window.store_device_batch(training)
            return StepBatch(training=training, _host_raw=None, _window=None, _is_fetch_slot=True), False

        # Release mode: capture window references *before* _fetch_data_batch,
        # whose internal advance() may clear the window at the last slot.
        is_fetch_slot = not self._cp_data_window.active
        if self._cp_data_window.active:
            host_raw: dict[str, Any] | None = self._cp_data_window.batch
            prepared: dict[str, Any] | None = (
                self._cp_data_window.prepared_batch if self._cp_data_window.offset > 0 else None
            )
        else:
            host_raw = None
            prepared = None

        data_batch, stop = self._fetch_data_batch(dataloader_iter)
        if stop:
            return None, True

        # For the fetch slot the returned batch itself is the host batch.
        if is_fetch_slot:
            host_raw = data_batch
            training = device.to(data_batch, device="cuda")
            # The window keeps this host batch for cp_size steps. When the executor retains raw inputs large enough
            # to exhaust /dev/shm, move the whole batch out of the worker's shared-memory segment (the
            # device copy above is made from the original, so training inputs are unchanged). The copy is
            # non-blocking, and on hardware-coherent hosts (e.g. Grace NVLink-C2C) it can still be reading the
            # pageable source after it returns, so wait for it before the shared storage can be freed. Once per
            # CP window, and only where the executor asks for it: other release-mode batches (camera-only) keep the
            # host batch as the worker delivered it, with no clone or stream synchronize.
            if self.executor.cp_host_batch_needs_private_copy(data_batch):
                if torch.cuda.is_available():
                    torch.cuda.current_stream().synchronize()
                start = time.monotonic()
                # Use the returned batch: a top-level tuple is rebuilt rather than mutated in place.
                data_batch, moved = move_host_batch_out_of_shared_memory(data_batch)
                host_raw = data_batch
                if self._cp_data_window.active:  # advance() may already have cleared a single-slot window
                    self._cp_data_window.batch = data_batch
                if moved:
                    message = (
                        f"CP release mode: copied the retained host batch out of shared memory "
                        f"({moved / 2**30:.2f} GiB in {time.monotonic() - start:.2f} s)"
                    )
                    # Once at INFO so a run shows the copy is active; every later window at DEBUG. getattr: tests
                    # build the Trainer without __init__.
                    if getattr(self, "_logged_host_batch_unshare", False):
                        log.debug(message)
                    else:
                        log.info(message)
                        self._logged_host_batch_unshare = True
        else:
            # Non-owner slots use the pre-captured prepared batch
            # (the trimmed device batch stored by finalize() at slot 0).
            if prepared is None:
                raise RuntimeError("CP prepared batch is empty before its data window is complete.")
            training = prepared

        return StepBatch(
            training=training,
            _host_raw=host_raw,
            _window=self._cp_data_window,
            _is_fetch_slot=is_fetch_slot,
            _restore_released=self.executor.restore_released_callback_inputs,
        ), False

    def _host_resident_keys(self, data_batch: Any) -> set[str]:
        host_resident_batch_keys = getattr(self.executor, "host_resident_batch_keys", None)
        if host_resident_batch_keys is None or not isinstance(data_batch, dict):
            return set()
        keys = host_resident_batch_keys(data_batch)
        if not isinstance(keys, (tuple, list, set, frozenset)):
            return set()
        return {key for key in keys if key in data_batch}

    def _prepare_fetched_batch(self, data_batch: Any, *, phase: str = "Training") -> None:
        """Let the executor complete a fetched batch in place before any callback sees it."""
        prepare = getattr(self.executor, "prepare_fetched_batch", None)
        if prepare is not None and isinstance(data_batch, dict):
            prepare(data_batch, phase=phase)

    def _to_device_keeping_host_inputs(self, data_batch: Any) -> Any:
        """Move a batch to CUDA, except the inputs the executor copies to the device itself.

        Those inputs move out of the fetched batch, which the loader holds until its next fetch, so the executor's
        batch is their only reference and they are freed as soon as it releases them.
        """
        host_keys = self._host_resident_keys(data_batch)
        if not host_keys:
            return device.to(data_batch, device="cuda")
        moved = device.to({k: v for k, v in data_batch.items() if k not in host_keys}, device="cuda")
        moved.update({k: data_batch.pop(k) for k in host_keys})
        return moved

    def _context_parallel_size(self) -> int:
        parallel_dims = getattr(self.executor.pipeline, "parallel_dims", None)
        if (
            parallel_dims is None
            or not parallel_dims.cp_enabled
            or not getattr(self.executor, "context_parallel_data_window", True)
        ):
            return 1
        return int(parallel_dims.cp_mesh.size())

    def _resume_dataloader_fetch_count(self, iteration: int) -> int:
        """Return the raw-batch position used to restart the dataloader.

        Partial CP windows are intentionally discarded on resume because their
        rank-local batches and tokenized payloads are not checkpointed. Starting at
        the next raw batch avoids replaying any data from that partial window.
        """
        microsteps = iteration * self.config.trainer.grad_accum_iter
        # Models with an already CP-replicated loader consume one batch each microstep.
        cp_size = self._context_parallel_size()
        return (microsteps + cp_size - 1) // cp_size

    def initialize(
        self,
        pipeline: torch.nn.Module,
        *,
        executor: Executor | None = None,
        optimizer: Any = None,
        scheduler: Any = None,
        device: torch.device | str | None = "cuda",
        restore: bool = True,
        dataloader_train: Any = None,
    ) -> int:
        """Prepare one persistent execution session; an injected optimizer and placed model keep their identity.

        ``device=None`` leaves model placement to its caller. Embedded sessions do not own process-level signals
        or distributed teardown; ``restore=False`` lets an application's checkpoint owner restore this session.
        """
        if getattr(self, "_initialized", False):
            raise RuntimeError("trainer execution is already initialized")
        if getattr(getattr(self.config, "trainer", None), "sample_only", False) and not getattr(
            self, "_initialized_by_train", False
        ):
            # ``sample_only`` (the learning-rate check, the EMA / checkpoint freeze, the skipped step) lives in
            # ``train``: an embedded session that drives ``run_microbatch`` itself would silently train.
            raise ValueError("trainer.sample_only is only supported through Trainer.train, not an embedded session.")
        # The loader this run trains on, for callbacks that keep loader-owned state (e.g. its data position) with
        # the checkpoint; set before the checkpoint loads.
        self.dataloader_train = dataloader_train
        # The trainer owns the executor: build it around the pipeline from the config.executor LazyCall.
        self.executor = executor if executor is not None else instantiate(self.config.executor, pipeline=pipeline)
        if self.executor.pipeline is not pipeline:
            raise ValueError("the executor belongs to another pipeline")
        if device is not None:
            pipeline.to(device, memory_format=self.config.trainer.memory_format)
        self.executor.on_train_start(self.config.trainer.memory_format)

        validate_training_horizon = getattr(dataloader_train, "validate_training_horizon", None)
        if callable(validate_training_horizon):
            validate_training_horizon(self._resume_dataloader_fetch_count(self.max_iterations))

        # Initialize the optimizer, scheduler, and grad_scaler.
        self.callbacks.on_optimizer_init_start()
        if optimizer is None:
            self.optimizer, self.scheduler = self.executor.init_optimizer_scheduler(
                self.config.optimizer, self.config.scheduler
            )
        else:
            self.optimizer, self.scheduler = optimizer, scheduler
        if device is None:
            parameter = next(pipeline.parameters(), None)  # [*parameter] or None
            scaler_device = parameter.device.type if parameter is not None else "cpu"
        else:
            scaler_device = torch.device(device).type
        self.grad_scaler = torch.amp.GradScaler(scaler_device, **self.config.trainer.grad_scaler_args)
        self.callbacks.on_optimizer_init_end()
        # Load the checkpoint and get the starting iteration number.
        # Worker base seeds must be drawn after the deterministic RNG reset in the training loop.
        overlap_data_loading = restore and (
            bool(getattr(dataloader_train, "overlap_checkpoint_loading", False))
            and not torch.are_deterministic_algorithms_enabled()
        )
        if overlap_data_loading:
            if not getattr(self.checkpointer, "supports_data_loading_overlap", False):
                raise ValueError("overlap_checkpoint_loading requires a supporting distributed checkpointer.")

            def start_data_prefetch(resume_iteration: int) -> None:
                dataloader_train.set_start_iteration(self._resume_dataloader_fetch_count(resume_iteration))
                if resume_iteration < self.max_iterations:
                    dataloader_train.start_prefetch()

            try:
                iteration = self.checkpointer.load(
                    pipeline, self.optimizer, self.scheduler, self.grad_scaler, on_data_state_loaded=start_data_prefetch
                )
            except BaseException:
                try:
                    dataloader_train.close()
                except Exception as cleanup_error:
                    # Keep the checkpoint failure as the exception received by the caller.
                    log.exception(
                        f"Dataloader cleanup failed after checkpoint load failure: {cleanup_error!r}",
                        rank0_only=False,
                    )
                raise
        else:
            iteration = (
                self.checkpointer.load(pipeline, self.optimizer, self.scheduler, self.grad_scaler) if restore else 0
            )
            dataloader_fetch_count = self._resume_dataloader_fetch_count(iteration)
            if hasattr(dataloader_train, "set_start_iteration"):
                dataloader_train.set_start_iteration(dataloader_fetch_count)
        self.grad_accum_iter = 0
        self._active_accumulation_steps = None
        self.iteration = self.optimizer_steps = int(iteration)
        self.last_step_receipt = None
        self.update_started, self.update_stage = False, None
        self._step_applied, self._window_rejected = False, False
        self._step_output = {}
        log.critical(f"Distributed parallelism mode: {self.config.trainer.distributed_parallelism}")
        if self.config.trainer.distributed_parallelism == "ddp":
            # Create a DDP wrapper around the whole pipeline.
            self.model_ddp = distributed.parallel_model_wrapper(self.config.trainer.ddp, pipeline)
        elif self.config.trainer.distributed_parallelism == "fsdp":
            self.model_ddp = pipeline
        else:
            raise ValueError(f"Unknown distributed parallelism mode: {self.config.trainer.distributed_parallelism}")
        log.info("Starting training...")
        sm_carveout = int(os.environ.get("GROUPED_MM_SM_CARVEOUT", "0"))
        self._sm_carveout = sm_carveout
        if sm_carveout:
            torch._C._set_sm_carveout_experimental(sm_carveout)
            log.info(f"Set SM carveout to {sm_carveout}")
        self.callbacks.on_train_start(pipeline, iteration=iteration)
        self._initialized, self._finalized = True, False
        return int(iteration)

    @property
    def accumulation_steps(self) -> int:
        return getattr(self, "_active_accumulation_steps", None) or int(self.config.trainer.grad_accum_iter)

    def set_accumulation_window(self, n_micro: int) -> None:
        """Set the next complete window without mutating the recipe or buffering application batches."""
        if type(n_micro) is not int or n_micro < 1:
            raise ValueError("accumulation window must contain a positive integer number of microbatches")
        if self.grad_accum_iter:
            raise RuntimeError("finish or abort the current accumulation window before replacing it")
        self._active_accumulation_steps = n_micro

    def abort_window(self) -> None:
        """Release gradients of a rejected/incomplete window without advancing an optimizer clock."""
        self._zero_grad(self.iteration)
        self.grad_accum_iter = 0

    def run_microbatch(self, data: Any, *, iteration: int | None = None) -> TrainingStepReceipt:
        """Execute the existing microstep and expose an applied/skip receipt to an external loop."""
        if (
            self.last_step_receipt is not None
            and self.last_step_receipt.outcome == "failed"
            and self.last_step_receipt.update_started
        ):
            raise RuntimeError("restore the trainer after a failed optimizer mutation before executing another window")
        self.update_started, self.update_stage = False, "forward"
        self._step_applied, self._window_rejected = True, False
        try:
            if self.grad_accum_iter == 0 and getattr(self, "_embedded", False):
                self.update_stage = "window_start"
                self.training_timer.reset()
                self._zero_grad(self.iteration if iteration is None else iteration)
            self.update_stage = "forward"
            output, loss = self.training_step(data, iteration=self.iteration if iteration is None else iteration)
        except BaseException:
            self.last_step_receipt = TrainingStepReceipt(
                {}, None, "failed", self.iteration, self.optimizer_steps, self.update_started, self.update_stage
            )
            raise
        outcome: Literal["accumulating", "applied", "skipped", "failed"] = "accumulating"
        if self.grad_accum_iter == 0:
            self.iteration += 1
            if self._step_applied and not self._window_rejected:
                self.optimizer_steps += 1
                outcome = "applied"
            else:
                outcome = "skipped"
        receipt = TrainingStepReceipt(
            output, loss, outcome, self.iteration, self.optimizer_steps, self.update_started, self.update_stage
        )
        # The caller owns graph-bearing outputs. Keep only clock/failure metadata between calls.
        self.last_step_receipt = TrainingStepReceipt(
            {}, None, outcome, self.iteration, self.optimizer_steps, self.update_started, self.update_stage
        )
        return receipt

    def run_window(self, batches: Sequence[Any], *, iteration: int | None = None) -> TrainingStepReceipt:
        """Convenience complete-window call using the same microstep path as standalone and embedded callers."""
        self.set_accumulation_window(len(batches))
        if self.executor.requires_accumulation_window and len(batches) > 1:
            self.executor.prepare_accumulation_window(tuple(batches))
        receipt = None
        for batch in batches:
            receipt = self.run_microbatch(batch, iteration=iteration)
            if receipt.outcome == "skipped":
                break
        assert receipt is not None  # set_accumulation_window refuses an empty window
        return receipt

    def capture_training_state(
        self,
        components: tuple[str, ...] = ("model", "optimizer", "training_state"),
        *,
        full_state_dict: bool = False,
        cpu_offload: bool = False,
    ) -> dict[str, Any]:
        """Extract worker-local training components through framework-owned state ports."""
        if (
            self.last_step_receipt is not None
            and self.last_step_receipt.outcome == "failed"
            and self.last_step_receipt.update_started
        ):
            raise RuntimeError("a failed optimizer mutation is not a checkpoint boundary")
        if self.grad_accum_iter:
            raise RuntimeError("training state requires a complete accumulation window")
        if set(components) - {"model", "optimizer", "training_state"}:
            raise ValueError("unknown logical training-state component")
        result: dict[str, Any] = {}
        if "model" in components:
            result["model"] = model_state_dict(
                self.executor.pipeline, full_state_dict=full_state_dict, cpu_offload=cpu_offload
            )
        if "optimizer" in components:
            result["optim"] = optimizer_state_dict(
                self.executor.pipeline, self.optimizer, full_state_dict=full_state_dict, cpu_offload=cpu_offload
            )
        if "training_state" in components:
            result["trainer"] = {
                "version": 1,
                "iteration": self.iteration,
                "optimizer_steps": self.optimizer_steps,
                "scheduler": self.scheduler.state_dict() if self.scheduler is not None else None,
                "grad_scaler": self.grad_scaler.state_dict(),
                "rng": device.get_rand_state_dict(),
            }
        return result

    def restore_training_state(
        self, state: dict[str, Any], *, full_state_dict: bool = False, strict: bool = True
    ) -> None:
        """Restore real model/optimizer components and this session's clocks, scaler, schedule and rank-local RNG."""
        if self.grad_accum_iter:
            self.abort_window()
        if "model" in state:
            restore_model_state_dict(
                self.executor.pipeline, state["model"], full_state_dict=full_state_dict, strict=strict
            )
        if "optim" in state:
            restore_optimizer_state_dict(
                self.executor.pipeline, self.optimizer, state["optim"], full_state_dict=full_state_dict
            )
        if "trainer" in state:
            control = state["trainer"]
            if control["version"] != 1:
                raise ValueError("unsupported framework trainer-state version")
            if (control["scheduler"] is None) != (self.scheduler is None):
                raise ValueError("restored trainer and configured scheduler disagree")
            if self.scheduler is not None:
                self.scheduler.load_state_dict(control["scheduler"])
            self.grad_scaler.load_state_dict(control["grad_scaler"])
            self.iteration, self.optimizer_steps = control["iteration"], control["optimizer_steps"]
            device.set_rand_state_dict(control["rng"])
        self.last_step_receipt = None
        self.update_started, self.update_stage = False, None
        self._step_output = {}

    def finalize(self) -> None:
        """Finish this session once; an embedded caller retains its distributed runtime."""
        if getattr(self, "_finalized", False):
            return
        if getattr(self, "_sm_carveout", 0):
            torch._C._set_sm_carveout_experimental(None)
            self._sm_carveout = 0
        self.callbacks.on_train_end(self.executor.pipeline, iteration=self.iteration)
        self.checkpointer.finalize()
        if not getattr(self, "_embedded", False):
            distributed.barrier()
        try:
            # May raise SystemExit (StopOnTermination after a preemption trigger) once every callback has run.
            self.callbacks.on_app_end()
        except SystemExit:
            # The ranks whose app-end hooks finished first must not leave while rank 0 is still draining its
            # archive uploads: with a non-zero status the launcher (torchrun, `srun --kill-on-bad-exit`) would
            # treat the early exits as a failure and kill the remaining rank mid-upload -- the very checkpoint the
            # exit request exists to protect. Wait for every rank first, on a group whose timeout is sized for an
            # upload rather than for a collective.
            if not getattr(self, "_embedded", False) and dist.is_available() and dist.is_initialized():
                self._wait_for_every_rank_app_end()
            raise
        finally:
            if not getattr(self, "_embedded", False):
                distributed.destroy_process_group()  # runs the pre-destroy hooks first
            self._finalized = True

    #: How long the ranks wait for each other's `on_app_end` when an exit request is pending (an archive drain).
    APP_END_WAIT = datetime.timedelta(hours=12)

    def _wait_for_every_rank_app_end(self) -> None:
        distributed.wait_for_every_rank(self.APP_END_WAIT)

    def train(
        self,
        pipeline: torch.nn.Module,
        dataloader_train: torch.utils.data.DataLoader,
        dataloader_val: torch.utils.data.DataLoader,
    ) -> None:
        """The training function.

        Args:
            pipeline (torch.nn.Module): The pipeline to train (the entry builds it from ``config.model``).
            dataloader_train (torch.utils.data.DataLoader): The training data loader.
            dataloader_val (torch.utils.data.DataLoader): The validation data loader.
        """
        self._initialized_by_train = True
        iteration = self.initialize(pipeline, dataloader_train=dataloader_train)
        sample_only = bool(getattr(self.config.trainer, "sample_only", False))
        if sample_only:
            # After the load: a restored optimizer state carries its own learning rates.
            self._check_sample_only(iteration)
            self._freeze_state_for_sample_only(pipeline)
        # After the checkpoint load, so the scheduler's step count is the restored one. Only here, not in
        # ``initialize``: embedded sessions (posttrain) call ``initialize`` with their own horizon and step cadence.
        # Posttrain SFT also reaches this call through ``train``, but its schedule is a plain ``LambdaLR`` function
        # that clamps to ``f_min`` past its cycle, so the check skips it: it only inspects the cycle-based schedulers.
        # Runs without a training step never step the scheduler (``skip_model_update``, ``sample_only``).
        if not (self.config.trainer.skip_model_update or sample_only):
            validate_lr_schedule_horizon(
                self.scheduler,
                self.max_iterations - iteration,
                strict=bool(getattr(self.config.trainer, "strict_lr_schedule_horizon", False)),
            )
        # Initial validation.
        if self.config.trainer.run_validation and iteration == 0 and self.config.trainer.run_validation_on_start:
            self.validate(dataloader_val, iteration=iteration)
        elif (
            0 < iteration < self.max_iterations
            and persistent_validation_enabled(self.config.trainer)
            and validation_due(self.config.trainer, iteration, self.steps_per_epoch)
            and self.last_validation_iteration != iteration
        ):
            # In-loop checkpoints (save_iter, epoch, milestone and wall-clock saves) are written before the
            # validation of their own iteration, so the restored validation cursor stops one window short of it.
            # Score that window now, as the run would have; otherwise each resume shifts every later validation back
            # by one window against an uninterrupted run. A final save can already contain that validation; its
            # restored completion marker prevents scoring the next window twice at the same iteration.
            self.validate(dataloader_val, iteration=iteration)

        if self.config.trainer.save_zero_checkpoint and iteration == 0:
            self.checkpointer.save(pipeline, self.optimizer, self.scheduler, self.grad_scaler, iteration=0)

        _end_training = False
        if torch.are_deterministic_algorithms_enabled():
            # Re-seed all global RNGs after init (model load, checkpoint load, compile warmup,
            # callbacks) so data-augmentation randomness starts from a deterministic state
            # regardless of how much RNG state init consumed.
            set_random_seed(seed=self.config.trainer.seed, by_rank=True)
        if persistent_validation_enabled(self.config.trainer) and self._validation_iterator is None:
            self._validation_iterator = iter(dataloader_val)
        with (
            maybe_enable_allocator_stats(self.config) as self.allocator_stats,
            maybe_enable_cpu_memory_profiling(self.config, global_step=iteration) as cpu_memory_profiler,
            maybe_enable_profiling(self.config, global_step=iteration) as torch_profiler,
            maybe_enable_memory_snapshot(self.config, global_step=iteration) as memory_profiler,
            maybe_enable_nsys_profiling(self.config, global_step=iteration) as nsys_profiler,
        ):
            allocator_stats = self.allocator_stats
            # Once per run: a per-step config probe could pin each step's batch (see Executor.joint_attn_implementation).
            attention_implementation = self.executor.joint_attn_implementation if allocator_stats else None
            while True:
                if iteration >= self.max_iterations:
                    break
                dataloader_train_iter = iter(dataloader_train)
                while True:
                    # Stop at the effective epoch/iteration horizon before fetching another batch.
                    if iteration >= self.max_iterations:
                        _end_training = True
                        break
                    if cpu_memory_profiler:
                        cpu_memory_profiler.set_step(iteration + 1)
                    if allocator_stats:
                        allocator_stats.begin_step(iteration + 1)
                    self.callbacks.on_before_dataloading(iteration)
                    try:
                        with (
                            self.training_timer("dataloader_train"),
                            self.straggler_detector.profile_section(
                                "dataloading",
                                self.config.trainer.straggler_detection.analyze_dataloading,
                                profile_cuda=False,
                            ),
                        ):
                            step_batch, stop_signal = self._next_step_batch(dataloader_train_iter)
                            if stop_signal:
                                raise StopIteration
                    except StopIteration:
                        break
                    finally:
                        self.callbacks.on_after_dataloading(iteration)
                    # The actual training step.
                    one_logger_train_step_timer_start()
                    self.callbacks.on_training_step_start(pipeline, step_batch.callback_pre_step, iteration=iteration)
                    self.callbacks.on_training_step_batch_start(
                        pipeline, step_batch.callback_pre_step, iteration=iteration
                    )
                    if not pipeline.training:
                        self.model_ddp.train()
                    assert self.model_ddp.training, "model_ddp is not in training mode."
                    assert pipeline.training, "pipeline is not in training mode."
                    if self.config.trainer.skip_model_update or sample_only:
                        output_batch = {}
                        loss = torch.zeros((), device="cuda")  # []
                        if sample_only:
                            # No forward/backward/update; the CP slot the sampling callback reads still advances.
                            self.executor.skip_training_step(step_batch.training, iteration)
                        self.grad_accum_iter = (self.grad_accum_iter + 1) % self.accumulation_steps
                        if self.grad_accum_iter == 0:
                            self.iteration += 1
                    else:
                        receipt = self.run_microbatch(step_batch.training, iteration=iteration)
                        output_batch, loss = receipt.output, receipt.loss
                        del receipt
                        assert loss is not None
                    if allocator_stats:
                        # Copy existing measurements before callbacks can reset the timer.
                        # Optimizer timings from earlier microsteps must not be counted again.
                        timer_keys = ["dataloader_train"]
                        if not (self.config.trainer.skip_model_update or sample_only):
                            timer_keys.extend(("forward", "backward"))
                            if self.grad_accum_iter == 0:
                                timer_keys.append("optimizer_step")
                        allocator_stats.record_timings(
                            {
                                key: self.training_timer.results[key][-1]
                                for key in timer_keys
                                if self.training_timer.results.get(key)
                            }
                        )
                        allocator_stats.record_batch(
                            output_batch,
                            attention_implementation=attention_implementation,
                        )
                    step_batch.finalize()
                    self.callbacks.on_training_step_batch_end(
                        pipeline, step_batch.callback_post_step, output_batch, loss, iteration=iteration
                    )
                    # If the gradients are still being accumulated, continue to load the next training batch.
                    if self.grad_accum_iter != 0:
                        # Release this microstep's outputs before the next forward/backward.
                        del output_batch, loss
                        continue
                    # Finish an optimizer step, or its equivalent dataloading window in skip mode.
                    iteration = self.iteration
                    # Save checkpoint.
                    completed_epoch = (
                        iteration // self.steps_per_epoch
                        if self.steps_per_epoch and iteration % self.steps_per_epoch == 0
                        else None
                    )
                    save_freq_in_epoch = int(getattr(self.config.checkpoint, "save_freq_in_epoch", 0))
                    epoch_save_due = bool(
                        completed_epoch is not None
                        and save_freq_in_epoch > 0
                        and completed_epoch % save_freq_in_epoch == 0
                    )
                    iter_save_due = save_freq_in_epoch == 0 and iteration % self.config.checkpoint.save_iter == 0
                    if epoch_save_due or iter_save_due:
                        # Only epoch saves pass ``epoch``; not every checkpointer accepts it.
                        save_kwargs = {"epoch": completed_epoch} if epoch_save_due else {}
                        self.checkpointer.save(
                            pipeline,
                            self.optimizer,
                            self.scheduler,
                            self.grad_scaler,
                            iteration=iteration,
                            **save_kwargs,
                        )
                    self.callbacks.on_training_step_end(
                        pipeline,
                        step_batch.callback_post_step,
                        output_batch,
                        loss,
                        iteration=iteration,
                    )
                    # Callback consumers have finished; do not retain GPU outputs through
                    # validation or the next training step. Callback-owned references remain valid.
                    del output_batch, loss
                    one_logger_train_step_timer_end()
                    # Validation.
                    if validation_due(self.config.trainer, iteration, self.steps_per_epoch):
                        self.validate(dataloader_val, iteration=iteration)
                    # This iteration is successful; reset the timeout signal.
                    signal.alarm(self.config.trainer.timeout_period)
                    self.straggler_detector.generate_report(iteration)
                    if torch_profiler:
                        torch_profiler.step()
                    if memory_profiler:
                        memory_profiler.step()
                    if nsys_profiler:
                        nsys_profiler.step()
                    if allocator_stats:
                        allocator_stats.finish_step()
                if _end_training:
                    break
        self.allocator_stats = None
        self._validation_iterator = None
        log.success("Done with training.")
        if self._sm_carveout:
            torch._C._set_sm_carveout_experimental(None)
            self._sm_carveout = 0
        final_save_kwargs = train_end_save_kwargs(self.config.checkpoint, iteration, self.steps_per_epoch)
        if final_save_kwargs is not None:
            self.checkpointer.save(
                pipeline, self.optimizer, self.scheduler, self.grad_scaler, iteration=iteration, **final_save_kwargs
            )
        self.finalize()

    def _reject_sample_only(self) -> None:
        """For trainers that override :meth:`train` with their own loop: ``trainer.sample_only`` would be ignored there."""
        config_trainer = getattr(self.config, "trainer", None)  # a minimal config may carry no trainer section
        if getattr(config_trainer, "sample_only", False):
            raise ValueError(
                f"trainer.sample_only is not supported by {type(self).__name__}: it runs its own training loop and "
                "would silently train."
            )

    def _check_sample_only(self, iteration: int) -> None:
        """Refuse ``trainer.sample_only`` unless skipping the training step cannot change what the run samples.

        The skipped step must be a no-op on the weights (every learning rate 0), the run must draw samples from its
        training batches, and the executor must know how to advance its per-step state without the step.
        """
        config_trainer = self.config.trainer
        if config_trainer.skip_model_update:
            raise ValueError("trainer.sample_only and trainer.skip_model_update are mutually exclusive.")
        configured_lr = getattr(self.config.optimizer, "lr", None)
        if configured_lr is not None and float(configured_lr) != 0.0:
            raise ValueError(f"trainer.sample_only needs optimizer.lr = 0, got {configured_lr}.")
        group_lrs = [
            float(group["lr"])
            for optimizer in _members(self.optimizer, "optimizers")
            for group in optimizer.param_groups
        ]
        if not group_lrs:
            raise ValueError("trainer.sample_only cannot read the optimizer's learning rates to check that they are 0.")
        # The schedulers' base rates bound every later rate (a LambdaLR multiplies them): 0 stays 0 for the whole run.
        group_lrs += [float(lr) for scheduler in _members(self.scheduler, "schedulers") for lr in scheduler.base_lrs]
        if any(lr != 0.0 for lr in group_lrs):
            raise ValueError(f"trainer.sample_only needs every learning rate to be 0, got {sorted(set(group_lrs))}.")
        parallel_dims = getattr(self.executor.pipeline, "parallel_dims", None)
        if (
            parallel_dims is not None
            and parallel_dims.cp_enabled
            and self.executor.releases_cp_raw_batch_after_preprocessing
        ):
            raise ValueError(
                "trainer.sample_only is not validated with executor.config.release_cp_raw_batch_after_preprocessing."
            )
        if not self.executor.supports_sample_only:
            raise ValueError(f"trainer.sample_only is not supported by {type(self.executor).__name__}.")
        samplers = self.callbacks.sampling_callbacks(iteration, self.max_iterations)
        # A callback that draws with the EMA weights returns without drawing when the EMA is disabled, so with
        # ``ema.enabled=False`` it is not a sampler. A missing flag counts as enabled. With the EMA enabled such a
        # callback is fine: :meth:`_freeze_state_for_sample_only` keeps the EMA at its loaded value for the whole run
        # (whichever callback would update it), so the draw reads the checkpoint's EMA, not a drifting one.
        ema_enabled = getattr(getattr(self.executor.pipeline.config, "ema", None), "enabled", True)
        if not ema_enabled:
            samplers = [callback for callback in samplers if not getattr(callback, "draws_with_ema_weights", False)]
        if not samplers:
            raise ValueError("trainer.sample_only needs a sampling callback that draws during the run.")
        log.info(
            f"trainer.sample_only: the training step is skipped; {len(samplers)} sampling callback(s) draw at learning "
            "rate 0."
        )

    def _freeze_state_for_sample_only(self, pipeline: Any) -> None:
        """``trainer.sample_only`` is a read: make every write to the EMA and to checkpoints a no-op.

        The step-end hooks still run (the sampling callbacks live there). Whatever updates the EMA from a hook would
        move it toward the (frozen) regular weights at every iteration: the default ``EMAModelCallback`` (through
        ``pipeline.ema``), or a hook that drives the MoT pipeline's ``net_ema_worker``. (The MoT executor's own EMA update
        is in ``on_before_zero_grad``, which a skipped step never reaches.) Both updaters are blocked at the object
        that performs the update, not in each caller, and ``checkpointer.save``, which every save path calls (the zero,
        iteration and end-of-run saves, and the milestone and wall-clock callbacks), is replaced too, so a read cannot
        change the EMA or write a checkpoint whatever the recipe sets for ``checkpoint.save_on_train_end`` or
        ``save_iter``. The EMA draws then read the EMA exactly as the checkpoint load left it.
        """
        for updater_name in ("ema", "net_ema_worker"):
            updater = getattr(pipeline, updater_name, None)
            if updater is not None and callable(getattr(updater, "update_average", None)):

                def skip_ema_update(*args: Any, **kwargs: Any) -> None:
                    del args, kwargs

                updater.update_average = skip_ema_update
        skipped_saves = 0

        def skip_checkpoint_save(*args: Any, **kwargs: Any) -> None:
            nonlocal skipped_saves
            del args
            if skipped_saves == 0:
                log.info(
                    f"trainer.sample_only: checkpoint saves are skipped (first skipped at iteration "
                    f"{kwargs.get('iteration')})."
                )
            skipped_saves += 1

        self.checkpointer.save = skip_checkpoint_save
        log.info("trainer.sample_only: the EMA is frozen at its loaded value and no checkpoint will be saved.")

    def training_step(
        self, data: dict[str, torch.Tensor], iteration: int = 0
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """The training step: one micro-batch; forward, backward and, when the accumulation window closes, the update.

        Reads the trainer's own state: ``executor``, ``model_ddp`` (gates gradient sync), ``optimizer``, ``scheduler``,
        ``grad_scaler`` and the ``grad_accum_iter`` counter, which returns to 0 after an update.

        Args:
            data (dict[str, torch.Tensor]): Data batch (dictionary of tensors).
            iteration (int): Current iteration number.

        Returns:
            output (dict[str, torch.Tensor]): The executor output from the training data batch (dictionary of tensors).
            loss (torch.Tensor): The total loss of the training data batch.
        """
        # Reused FSDP groups may expose different gradient sets during one LOOP backward. Their deferred
        # HSDP fusion buffer cannot accumulate those shapes; synchronizing each microbatch keeps the same
        # accumulated gradient and optimizer clock without retaining that buffer across group reentries.
        sync_gradients = self.grad_accum_iter == self.accumulation_steps - 1 or bool(
            getattr(self.config.trainer, "sync_gradients_every_microbatch", False)
        )
        with distributed.ddp_sync_grad(self.model_ddp, sync_gradients):
            self.callbacks.on_before_forward(iteration=iteration)
            with self.training_timer("forward"):
                with self.straggler_detector.profile_section(
                    "fwd", self.config.trainer.straggler_detection.analyze_forward
                ):
                    if isinstance(self.model_ddp, distributed.DistributedDataParallel):
                        output_batch, loss = self.model_ddp.forward_with(self.executor.training_step, data, iteration)
                    else:
                        output_batch, loss = self.executor.training_step(data, iteration)
            self.callbacks.on_after_forward(iteration=iteration)
            self.update_stage = "backward"
            self.callbacks.on_before_backward(self.executor.pipeline, loss, iteration=iteration)
            with self.training_timer("backward"):
                with self.straggler_detector.profile_section(
                    "bwd", self.config.trainer.straggler_detection.analyze_backward
                ):
                    backward_loss = self.executor.prepare_backward(
                        output_batch, loss, accumulation_steps=self.accumulation_steps
                    )  # [] or None
                    if backward_loss is None:
                        self._window_rejected, self._step_applied = True, False
                        self.abort_window()
                        self._step_scheduler(output_batch, applied=False)
                        return output_batch, loss
                    loss_scaled = self.grad_scaler.scale(backward_loss)  # []
                    loss_scaled.backward()
                    self.executor.on_after_backward()
            self.callbacks.on_after_backward(self.executor.pipeline, iteration=iteration)
        self.grad_accum_iter += 1
        if self.grad_accum_iter == self.accumulation_steps:
            with self.training_timer("optimizer_step"):
                with self.straggler_detector.profile_section(
                    "opt", self.config.trainer.straggler_detection.analyze_optimizer
                ):
                    # Window-normalized objectives must scale accumulated gradients before
                    # clipping/norm-monitor callbacks inspect them. Other executors retain the
                    # historical callback-before-executor hook order.
                    if "_backward_loss" in output_batch:
                        self.executor.on_before_optimizer_step(self.optimizer, self.scheduler, iteration=iteration)
                        self.callbacks.on_before_optimizer_step(
                            self.executor.pipeline,
                            self.optimizer,
                            self.scheduler,
                            self.grad_scaler,
                            iteration=iteration,
                        )
                    else:
                        self.callbacks.on_before_optimizer_step(
                            self.executor.pipeline,
                            self.optimizer,
                            self.scheduler,
                            self.grad_scaler,
                            iteration=iteration,
                        )
                        self.executor.on_before_optimizer_step(self.optimizer, self.scheduler, iteration=iteration)
                    self.update_stage = "optimizer_admission"
                    if self.executor.optimizer_step_allowed(self.optimizer, self.scheduler, iteration, output_batch):
                        self.update_started, self.update_stage = True, "optimizer_step"
                        self._step_output = output_batch
                        try:
                            self._optimizer_step(iteration)
                        finally:
                            self._step_output = {}
                    else:
                        self._step_applied = False
                        self._step_scheduler(output_batch, applied=False)
                    self.update_stage = "zero_grad"
                    self.callbacks.on_before_zero_grad(
                        self.executor.pipeline, self.optimizer, self.scheduler, iteration=iteration
                    )
                    self.executor.on_before_zero_grad(self.optimizer, self.scheduler, iteration=iteration)
                    self._zero_grad(iteration)
            self.grad_accum_iter = 0
        return output_batch, loss

    def _optimizer_step(self, iteration: int) -> None:
        """Execute the optimizer step. Override to customise (e.g. PhaseOptimizer)."""

        def step() -> None:
            scale = self.grad_scaler.get_scale()
            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()
            self._step_applied = self.grad_scaler.get_scale() >= scale

        if getattr(self, "_eager_init_enabled", False) and not self._eager_init_done:
            # A selected parameter the data never exercises would otherwise have no optimizer state in the
            # checkpoint, and a strict resume would stop on its missing exp_avg.
            self._eager_init_done = eager_init_optimizer_state(self.optimizer, "optimizer")
        self.executor.run_update_stage(step, stage="optimizer_step")
        if self._step_applied:
            self.update_stage = "post_optimizer_step"
            self.executor.run_update_stage(
                lambda: self.executor.on_after_optimizer_step(self.optimizer, self.scheduler, iteration),
                stage="post_optimizer_step",
            )
        self._step_scheduler(self._step_output, applied=self._step_applied)

    def _step_scheduler(self, output: dict[str, Any], *, applied: bool) -> None:
        # Schedule policy may advance an application clock even when no scheduler tick is due.
        self.update_started, self.update_stage = True, "scheduler"

        def advance() -> None:
            if self.executor.should_step_scheduler(output, applied=applied) and self.scheduler is not None:
                self.scheduler.step()

        self.executor.run_update_stage(advance, stage="scheduler")

    def _zero_grad(self, iteration: int) -> None:
        """Zero gradients. Override to customise (e.g. PhaseOptimizer)."""
        self.optimizer.zero_grad(set_to_none=True)

    @torch.no_grad()
    def validate(self, dataloader_val: torch.utils.data.DataLoader, iteration: int = 0) -> None:
        """Validate on at most the configured number of validation batches. The pipeline is switched to eval mode
        under the EMA scope.

        Args:
            dataloader_val (torch.utils.data.DataLoader): The validation data loader.
            iteration (int): Current iteration number.
        """
        preserve_rng = getattr(self.config.trainer, "preserve_validation_rng", False)
        devices = [torch.cuda.current_device()] if preserve_rng and torch.cuda.is_available() else []
        with torch.random.fork_rng(devices=devices, enabled=preserve_rng):
            self._validate(dataloader_val, iteration)

    def _validate(self, dataloader_val: torch.utils.data.DataLoader, iteration: int) -> None:
        self.callbacks.on_validation_start(self.executor.pipeline, dataloader_val, iteration=iteration)
        self.executor.pipeline.eval()
        max_val_iter = self.config.trainer.max_val_iter
        reuse_iterator = getattr(self.config.trainer, "prefetch_validation", False) and max_val_iter is not None
        validation_iterator = self._validation_iterator if reuse_iterator else None
        if validation_iterator is None:
            validation_iterator = iter(dataloader_val)
            if reuse_iterator:
                self._validation_iterator = validation_iterator

        val_iter = 0
        restarted_iterator = False
        with ema.ema_scope(self.executor.pipeline, enabled=self.executor.pipeline.config.ema.enabled):
            while max_val_iter is None or val_iter < max_val_iter:
                try:
                    data_batch = next(validation_iterator)
                except StopIteration:
                    if reuse_iterator:
                        self._validation_iterator = None
                        if val_iter == 0 and not restarted_iterator:
                            validation_iterator = iter(dataloader_val)
                            self._validation_iterator = validation_iterator
                            restarted_iterator = True
                            continue
                    break
                # Inputs the executor moves itself stay on the host (an owned pack's pixels, sent at its step).
                data_batch = self._to_device_keeping_host_inputs(data_batch)
                self._prepare_fetched_batch(data_batch, phase="Validation")
                self.callbacks.on_validation_step_start(self.executor.pipeline, data_batch, iteration=iteration)
                output_batch, loss = self.executor.validation_step(data_batch, iteration)
                self.callbacks.on_validation_step_end(
                    self.executor.pipeline, data_batch, output_batch, loss, iteration=iteration
                )
                val_iter += 1
        self.callbacks.on_validation_end(self.executor.pipeline, iteration=iteration)
        self.last_validation_iteration = iteration
