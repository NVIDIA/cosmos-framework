# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Tokenizer-local trainer overrides.

This keeps tokenizer-specific training-mode and validation semantics out of
core ``imaginaire``.
"""

from __future__ import annotations

import random
import signal
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.utils.data

from cosmos_framework.checkpoint.uniae.checkpointer import (
    TokenizerCheckpointer,
    TokenizerDistributedCheckpointer,
)
from cosmos_framework.configs.core import instantiate
from cosmos_framework.parallelism import context as distributed
from cosmos_framework.runtime import device
from cosmos_framework.runtime.launch.one_logger.one_logger_utils import (
    one_logger_train_step_timer_end,
    one_logger_train_step_timer_start,
)
from cosmos_framework.runtime.logging import log
from cosmos_framework.runtime.profiling.profilers import (
    maybe_enable_memory_snapshot,
    maybe_enable_profiling,
)
from cosmos_framework.trainer.optimization import ema
from cosmos_framework.trainer.pipelines.base import PipelineBase
from cosmos_framework.trainer.pipelines.tokenizer.visual.executor import (
    LATENT_DENOISING_ACCUMULATION_SLOT_KEY,
    PREFETCHED_DISTRIBUTED_NORMALIZERS_KEY,
)
from cosmos_framework.trainer.trainer import Trainer, validate_lr_schedule_horizon

_HOST_BATCH_METADATA_KEYS: frozenset[str] = frozenset(
    {
        "__key__",
        "__url__",
        "packed_dataset_names",
        "packed_sample_keys",
        "packed_source_urls",
        "sample_rank",
        "sample_worker_id",
        "sample_epoch",
        "sample_index",
        "sample_resume_anchor_epoch",
        "sample_resume_anchor_index",
        "sample_resume_anchor_sample_offset",
        "sample_stream_name",
        "sample_topology_fingerprint",
        LATENT_DENOISING_ACCUMULATION_SLOT_KEY,
    }
)


@dataclass(frozen=True, slots=True)
class _TrainingRNGState:
    """One rank's process RNG state at an exact training boundary."""

    torch_cpu: torch.Tensor  # [R_cpu]
    torch_cuda: torch.Tensor | None  # [R_cuda] or None
    torch_cuda_device: int | None
    numpy: tuple[str, np.ndarray, int, int, float]
    python: tuple[Any, ...]


def _capture_training_rng_state() -> _TrainingRNGState:
    """Capture one rank's current process RNG state."""
    cuda_device = torch.cuda.current_device() if torch.cuda.is_available() else None
    cuda_state = torch.cuda.get_rng_state(device=cuda_device).clone() if cuda_device is not None else None  # [R_cuda]
    numpy_state = np.random.get_state()
    return _TrainingRNGState(
        torch_cpu=torch.get_rng_state().clone(),  # [R_cpu]
        torch_cuda=cuda_state,
        torch_cuda_device=cuda_device,
        numpy=(numpy_state[0], numpy_state[1].copy(), numpy_state[2], numpy_state[3], numpy_state[4]),
        python=random.getstate(),
    )


def _capture_resume_rng_state(iteration: int) -> _TrainingRNGState | None:
    """Capture checkpoint-restored RNG state before resume startup can consume it."""
    if isinstance(iteration, bool) or not isinstance(iteration, int) or iteration < 0:
        raise ValueError(f"Resume iteration must be a nonnegative integer, got {iteration!r}.")
    if iteration == 0:
        return None
    return _capture_training_rng_state()


def _restore_training_rng_state(state: _TrainingRNGState) -> None:
    """Restore one exact per-rank training RNG boundary before resumed model work."""
    torch.set_rng_state(state.torch_cpu)
    if state.torch_cuda is not None:
        if state.torch_cuda_device is None:
            raise RuntimeError("CUDA RNG state is present without its device identity.")
        torch.cuda.set_rng_state(state.torch_cuda, device=state.torch_cuda_device)
    elif state.torch_cuda_device is not None:
        raise RuntimeError("CUDA device identity is present without its RNG state.")
    np.random.set_state(state.numpy)
    random.setstate(state.python)


def _move_training_batch_to_cuda(host_batch: dict[str, Any]) -> dict[str, Any]:
    """Move runtime fields to CUDA while keeping cursor and provenance metadata on the host."""
    runtime_fields = {key: value for key, value in host_batch.items() if key not in _HOST_BATCH_METADATA_KEYS}
    device_fields = device.to(runtime_fields, device="cuda")
    return {key: host_batch[key] if key in _HOST_BATCH_METADATA_KEYS else device_fields[key] for key in host_batch}


def _attach_latent_denoising_accumulation_slot(host_batch: dict[str, Any], *, accumulation_slot: int) -> None:
    """Attach the current optimizer-window slot without moving it through CUDA."""
    if LATENT_DENOISING_ACCUMULATION_SLOT_KEY in host_batch:
        raise ValueError(f"Training batch already contains reserved key {LATENT_DENOISING_ACCUMULATION_SLOT_KEY!r}.")
    if isinstance(accumulation_slot, bool) or not isinstance(accumulation_slot, int) or accumulation_slot < 0:
        raise ValueError(f"Accumulation slot must be a nonnegative integer, got {accumulation_slot!r}.")
    host_batch[LATENT_DENOISING_ACCUMULATION_SLOT_KEY] = accumulation_slot


def _should_save_final_checkpoint(checkpoint: Any, *, iteration: int) -> bool:
    """Return whether training shutdown needs a non-periodic final checkpoint."""
    return (
        getattr(checkpoint, "save_enabled", True)
        and getattr(checkpoint, "save_at_train_end", True)
        and iteration % checkpoint.save_iter != 0
    )


def _recycle_train_workers_before_validation(dataloader_train: Any) -> None:
    """Recycle opted-in persistent workers before a long validation pause."""
    recycle_task_names = getattr(dataloader_train, "recycle_task_names_before_validation", ())
    if not recycle_task_names:
        return
    if not isinstance(recycle_task_names, tuple) or any(
        not isinstance(task_name, str) or not task_name for task_name in recycle_task_names
    ):
        raise TypeError(
            "The training dataloader recycle_task_names_before_validation value must be a tuple of non-empty "
            f"task names, got {recycle_task_names!r}."
        )
    recycle_worker_pools = getattr(dataloader_train, "recycle_worker_pools", None)
    if not callable(recycle_worker_pools):
        raise TypeError(
            "The training dataloader configures recycle_task_names_before_validation "
            "but does not implement recycle_worker_pools()."
        )
    recycle_worker_pools(recycle_task_names)


def _shutdown_train_workers(dataloader_train: Any) -> None:
    """Release tokenizer-owned persistent worker pools when training ends."""
    shutdown_worker_pools = getattr(dataloader_train, "shutdown_worker_pools", None)
    if callable(shutdown_worker_pools):
        shutdown_worker_pools()


@contextmanager
def _shutdown_train_workers_on_exit(dataloader_train: Any) -> Iterator[None]:
    """Guarantee worker-pool teardown after normal or exceptional training exit."""
    try:
        yield
    finally:
        _shutdown_train_workers(dataloader_train)


class TokenizerTrainer(Trainer):
    """Tokenizer-local trainer with explicit checkpoint and validation behavior."""

    def __init__(self, config: Any) -> None:
        super().__init__(config)
        checkpointer_cls = (
            TokenizerDistributedCheckpointer if config.checkpoint.dcp_async_mode_enabled else TokenizerCheckpointer
        )
        self.checkpointer = checkpointer_cls(config.checkpoint, config.job, callbacks=self.callbacks)
        self._startup_validation_active = False

    @property
    def startup_validation_active(self) -> bool:
        """Return whether validation is the launch-time gate for this process."""
        return self._startup_validation_active

    def _should_run_startup_validation(self, dataloader_val: torch.utils.data.DataLoader | None) -> bool:
        """Return whether this process must validate immediately after checkpoint load."""
        return bool(
            self.config.trainer.run_validation
            and dataloader_val is not None
            and self.config.trainer.run_validation_on_start
        )

    def _fetch_training_batch(
        self,
        dataloader_train_iter: Any,
        iteration: int,
    ) -> dict[str, Any] | None:
        """Fetch one host batch while preserving tokenizer callback timing."""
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
                data_batch, stop_signal = self._fetch_data_batch(
                    dataloader_train_iter,
                )
                if stop_signal:
                    return None
                return data_batch
        except StopIteration:
            return None
        finally:
            self.callbacks.on_after_dataloading(iteration)

    @staticmethod
    def _ensure_training_pass_progress(processed_batches: int) -> None:
        """Reject an empty training iterable before the outer restart loop spins."""
        if processed_batches == 0:
            raise RuntimeError(
                "Training dataloader produced no batches. Check dataset manifests, filters, task patterns, and "
                "child dataloader batch sizes before relaunching."
            )

    def _finish_training_iteration(
        self,
        model: PipelineBase,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        grad_scaler: torch.amp.GradScaler,
        data_batch: dict[str, Any],
        output_batch: dict[str, Any],
        loss: torch.Tensor,
        *,
        iteration: int,
    ) -> None:
        """Update step-end state, including EMA, before snapshotting a checkpoint."""
        self.callbacks.on_training_step_end(model, data_batch, output_batch, loss, iteration=iteration)
        if getattr(self.config.checkpoint, "save_enabled", True) and iteration % self.config.checkpoint.save_iter == 0:
            self.checkpointer.save(model, optimizer, scheduler, grad_scaler, iteration=iteration)

    def train(
        self,
        pipeline: torch.nn.Module,
        dataloader_train: torch.utils.data.DataLoader,
        dataloader_val: torch.utils.data.DataLoader | None,
    ) -> None:
        """Run tokenizer training with stable resume and validation semantics."""
        # The loader this run trains on, for callbacks that keep loader-owned state (e.g. its data position) with
        # the checkpoint; set before anything else runs, including the sample_only rejection (as ``Trainer.train``).
        self.dataloader_train = dataloader_train
        self._reject_sample_only()
        # The trainer owns the executor: build it around the pipeline from the config.executor LazyCall.
        self.executor = instantiate(self.config.executor, pipeline=pipeline)
        pipeline = pipeline.to("cuda", memory_format=self.config.trainer.memory_format)  # type: ignore[arg-type]
        self.executor.on_train_start(self.config.trainer.memory_format)

        self.callbacks.on_optimizer_init_start()
        self.optimizer, self.scheduler = self.executor.init_optimizer_scheduler(
            self.config.optimizer, self.config.scheduler
        )
        self.grad_scaler = torch.amp.GradScaler("cuda", **self.config.trainer.grad_scaler_args)
        self.callbacks.on_optimizer_init_end()

        iteration = self.checkpointer.load(pipeline, self.optimizer, self.scheduler, self.grad_scaler)
        validate_lr_schedule_horizon(
            self.scheduler,
            self.config.trainer.max_iter - iteration,
            strict=bool(getattr(self.config.trainer, "strict_lr_schedule_horizon", False)),
        )
        resume_rng_state = _capture_resume_rng_state(iteration)
        if hasattr(dataloader_train, "set_start_iteration"):
            dataloader_train.set_start_iteration(iteration * self.config.trainer.grad_accum_iter)
        self.grad_accum_iter = 0

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        log.critical(f"Distributed parallelism mode: {self.config.trainer.distributed_parallelism}")
        if self.config.trainer.distributed_parallelism == "ddp":
            self.model_ddp = distributed.parallel_model_wrapper(self.config.trainer.ddp, pipeline)
        elif self.config.trainer.distributed_parallelism == "fsdp":
            self.model_ddp = pipeline
        else:
            raise ValueError(f"Unknown distributed parallelism mode: {self.config.trainer.distributed_parallelism}")

        log.info("Starting training...")
        self.callbacks.on_train_start(pipeline, iteration=iteration)
        self.model_ddp.train()

        if self._should_run_startup_validation(dataloader_val):
            assert dataloader_val is not None
            self.validate(dataloader_val, iteration=iteration, startup=True)

        loss_fn = getattr(pipeline, "loss_fn", None)
        prefetch_accumulation_normalizers = bool(
            getattr(loss_fn, "prefetch_distributed_normalizers_across_accumulation", False)
        )
        if prefetch_accumulation_normalizers and self.config.trainer.grad_accum_iter < 2:
            raise ValueError("Accumulation-window normalizer prefetch requires grad_accum_iter >= 2.")
        prepare_distributed_normalizers = getattr(
            self.executor,
            "prepare_training_batch_distributed_normalizers",
            None,
        )
        if prefetch_accumulation_normalizers and not callable(prepare_distributed_normalizers):
            raise TypeError("Model does not implement accumulation-window distributed normalizer prefetch.")
        normalizer_target_device = (
            torch.device("cuda", torch.cuda.current_device()) if prefetch_accumulation_normalizers else None
        )

        end_training = False
        with (
            maybe_enable_profiling(self.config, global_step=iteration) as torch_profiler,
            maybe_enable_memory_snapshot(self.config, global_step=iteration) as memory_profiler,
            _shutdown_train_workers_on_exit(dataloader_train),
        ):
            while True:
                processed_batches_in_pass = 0
                dataloader_train_iter = iter(dataloader_train)
                while True:
                    if iteration >= self.config.trainer.max_iter:
                        end_training = True
                        break

                    batches_to_fetch = (
                        self.config.trainer.grad_accum_iter - self.grad_accum_iter
                        if prefetch_accumulation_normalizers
                        else 1
                    )
                    host_batches: list[dict[str, Any]] = []
                    dataloader_exhausted = False
                    for batch_offset in range(batches_to_fetch):
                        fetch_iteration = (
                            iteration + (self.grad_accum_iter + batch_offset) // self.config.trainer.grad_accum_iter
                        )
                        host_batch = self._fetch_training_batch(dataloader_train_iter, fetch_iteration)
                        if host_batch is None:
                            dataloader_exhausted = True
                            break
                        host_batches.append(host_batch)
                    if len(host_batches) == 0:
                        break

                    if prefetch_accumulation_normalizers:
                        assert normalizer_target_device is not None
                        prepared_normalizers = [
                            prepare_distributed_normalizers(
                                host_batch,
                                target_device=normalizer_target_device,
                            )
                            for host_batch in host_batches
                        ]
                    else:
                        prepared_normalizers = [{} for _host_batch in host_batches]

                    for host_batch, batch_normalizers in zip(
                        host_batches,
                        prepared_normalizers,
                        strict=True,
                    ):
                        processed_batches_in_pass += 1
                        # Constructing a fresh DataLoader iterator and priming its
                        # workers consumes process RNG on resume. DCP restores the
                        # exact continuation state before that startup, so retain
                        # it until the last boundary before model-side work.
                        if resume_rng_state is not None:
                            _restore_training_rng_state(resume_rng_state)
                            resume_rng_state = None
                            log.info(
                                "Restored checkpoint RNG state at the first resumed model-microbatch "
                                f"boundary for iteration {iteration}."
                            )
                        _attach_latent_denoising_accumulation_slot(
                            host_batch,
                            accumulation_slot=self.grad_accum_iter,
                        )
                        data_batch = _move_training_batch_to_cuda(host_batch)
                        # OneLogger times the whole optimizer iteration (every accumulation microbatch, the update,
                        # the step-end callbacks and the checkpoint save) as ``Trainer.train`` does. Repeated starts
                        # inside one accumulation window keep the running timer. Without this pair OneLogger reports
                        # zero train iterations, which the cluster goodput report reads as 0% goodput.
                        one_logger_train_step_timer_start()
                        self.callbacks.on_training_step_start(pipeline, data_batch, iteration=iteration)
                        self.callbacks.on_training_step_batch_start(pipeline, data_batch, iteration=iteration)
                        if batch_normalizers:
                            data_batch[PREFETCHED_DISTRIBUTED_NORMALIZERS_KEY] = batch_normalizers
                        if not pipeline.training:
                            self.model_ddp.train()
                        assert self.model_ddp.training, "model_ddp is not in training mode."
                        assert pipeline.training, "model is not in training mode."
                        output_batch, loss = self.training_step(
                            data_batch,
                            iteration=iteration,
                        )
                        self.callbacks.on_training_step_batch_end(
                            pipeline, data_batch, output_batch, loss, iteration=iteration
                        )
                        if self.grad_accum_iter != 0:
                            continue

                        iteration += 1
                        self._finish_training_iteration(
                            pipeline,
                            self.optimizer,
                            self.scheduler,
                            self.grad_scaler,
                            data_batch,
                            output_batch,
                            loss,
                            iteration=iteration,
                        )
                        self._poll_async_checkpoint_completion()
                        one_logger_train_step_timer_end()
                        if (
                            self.config.trainer.run_validation
                            and dataloader_val is not None
                            and iteration % self.config.trainer.validation_iter == 0
                        ):
                            _recycle_train_workers_before_validation(dataloader_train)
                            self.validate(dataloader_val, iteration=iteration)
                        signal.alarm(self.config.trainer.timeout_period)
                        self.straggler_detector.generate_report(iteration)
                        if torch_profiler:
                            torch_profiler.step()
                        if memory_profiler:
                            memory_profiler.step()
                    if dataloader_exhausted:
                        break
                if end_training:
                    break
                self._ensure_training_pass_progress(processed_batches_in_pass)

        log.success("Done with training.")
        if _should_save_final_checkpoint(self.config.checkpoint, iteration=iteration):
            self.checkpointer.save(pipeline, self.optimizer, self.scheduler, self.grad_scaler, iteration=iteration)
        self.callbacks.on_train_end(pipeline, iteration=iteration)
        self.checkpointer.finalize()
        distributed.barrier()
        self.callbacks.on_app_end()
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()

    @torch.no_grad()
    def validate(
        self,
        dataloader_val: torch.utils.data.DataLoader,
        iteration: int = 0,
        *,
        startup: bool = False,
    ) -> None:
        """Validate while restoring RNG state and train/eval mode afterwards."""
        was_training = self.executor.pipeline.training
        previous_startup_validation_active = self._startup_validation_active
        self._startup_validation_active = startup
        cpu_rng_state = torch.get_rng_state()
        cuda_rng_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        numpy_rng_state = np.random.get_state()
        python_rng_state = random.getstate()

        try:
            self.callbacks.on_validation_start(self.executor.pipeline, dataloader_val, iteration=iteration)
            self.executor.pipeline.eval()
            with ema.ema_scope(self.executor.pipeline, enabled=self.executor.pipeline.config.ema.enabled):
                for val_iter, data_batch in enumerate(dataloader_val):
                    if self.config.trainer.max_val_iter is not None and val_iter >= self.config.trainer.max_val_iter:
                        break
                    data_batch = device.to(data_batch, device="cuda")
                    self.callbacks.on_validation_step_start(self.executor.pipeline, data_batch, iteration=iteration)
                    output_batch, loss = self.executor.validation_step(data_batch, iteration)
                    self.callbacks.on_validation_step_end(
                        self.executor.pipeline, data_batch, output_batch, loss, iteration=iteration
                    )
                    self._poll_async_checkpoint_completion()
                self._wait_for_async_checkpoint_completion()
                self.callbacks.on_validation_end(self.executor.pipeline, iteration=iteration)
        finally:
            self._startup_validation_active = previous_startup_validation_active
            self.executor.pipeline.train(was_training)
            torch.set_rng_state(cpu_rng_state)
            if cuda_rng_states is not None:
                torch.cuda.set_rng_state_all(cuda_rng_states)
            np.random.set_state(numpy_rng_state)
            random.setstate(python_rng_state)

    def _poll_async_checkpoint_completion(self) -> None:
        """Publish tokenizer checkpoint acceptance on the trainer's main thread."""
        poll_completion = getattr(self.checkpointer, "poll_async_checkpoint_completion", None)
        if callable(poll_completion):
            poll_completion()

    def _wait_for_async_checkpoint_completion(self) -> None:
        """Finish checkpoint acceptance before callbacks that may run for many minutes."""
        wait_for_completion = getattr(self.checkpointer, "wait_for_async_checkpoint_completion", None)
        if callable(wait_for_completion):
            wait_for_completion()
