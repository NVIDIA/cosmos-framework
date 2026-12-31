# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Executor: the trainer's per-pipeline counterpart, and the only owner of the training hook set.

An executor holds a pipeline (the nn.Module that owns parameters, EMA copy, codecs and parallel dims) and its own
config, and implements the training step and the update hooks the trainer calls. It owns no parameters. The pipeline
has no training methods; the hook set and its default bodies live here and nowhere else. Defaults are those the
legacy ImaginaireModel base provided (init_optimizer_scheduler over the parameter owner, no-op update hooks).

The trainer owns the executor: ``Trainer.train(pipeline, ...)`` builds it from the ``config.executor`` LazyCall with the
pipeline supplied at call time, the way the optimizer and scheduler LazyCalls receive their runtime arguments.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

import torch

from cosmos_framework.configs.core import LazyDict, instantiate


class Executor(ABC):
    # Only objectives that need future CPU labels opt into trainer lookahead.
    requires_accumulation_window: bool = False

    def prepare_accumulation_window(self, batches: tuple[dict[str, Any], ...]) -> None:
        """Inspect one complete CPU accumulation window before its first forward."""
        del batches

    def __init__(self, pipeline: torch.nn.Module, config: Any) -> None:
        self.pipeline = pipeline
        self.config = config

    @abstractmethod
    def training_step(
        self, data_batch: dict[str, torch.Tensor], iteration: int
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Turn one prepared batch into (output_batch, loss)."""

    @property
    def supports_sample_only(self) -> bool:
        """Whether :meth:`skip_training_step` advances all the per-step state a sampling callback reads."""
        return False

    def skip_training_step(self, data_batch: dict[str, Any], iteration: int) -> None:
        """``trainer.sample_only``: account for one training step on ``data_batch`` without running it.

        Advance whatever per-step state the training step would have advanced and the sampling callback reads (for
        example a context-parallel data-window slot), without a forward, backward or optimizer step.
        """
        raise NotImplementedError(f"{type(self).__name__} does not support trainer.sample_only")

    def validation_step(
        self, data_batch: dict[str, torch.Tensor], iteration: int
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        raise NotImplementedError

    def init_optimizer_scheduler(
        self, optimizer_config: LazyDict, scheduler_config: LazyDict
    ) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
        # Default body of ImaginaireModel.init_optimizer_scheduler, with the pipeline as the parameter owner.
        optimizer_config.params = self.pipeline.parameters()
        optimizer = instantiate(optimizer_config)
        scheduler_config.optimizer = optimizer
        scheduler = instantiate(scheduler_config)
        return optimizer, scheduler

    def on_train_start(self, memory_format: torch.memory_format = torch.preserve_format) -> None:
        """The model preparation before the training is launched

        Args:
            memory_format (torch.memory_format): Memory format of the model.
        """
        pass

    def on_before_optimizer_step(
        self, optimizer: torch.optim.Optimizer, scheduler: torch.optim.lr_scheduler.LRScheduler, iteration: int
    ) -> None:
        pass

    def on_before_zero_grad(
        self, optimizer: torch.optim.Optimizer, scheduler: torch.optim.lr_scheduler.LRScheduler, iteration: int
    ) -> None:
        pass

    def on_after_backward(self, iteration: int = 0) -> None:
        pass

    def prepare_backward(
        self, output: dict[str, Any], loss: torch.Tensor, *, accumulation_steps: int
    ) -> torch.Tensor | None:  # loss: [], returns [] or None
        """Return the scalar to backpropagate, or reject the window before backward.

        The default preserves mean accumulation, including the existing ``_backward_loss`` convention. An executor
        whose objective normalizes once over a complete window may return its unnormalized numerator instead.
        """
        return output.get("_backward_loss", loss) / accumulation_steps  # []

    def optimizer_step_allowed(self, optimizer: Any, scheduler: Any, iteration: int, output: dict[str, Any]) -> bool:
        """Decide after the existing normalization/clip hooks whether this window may update parameters."""
        return True

    def on_after_optimizer_step(self, optimizer: Any, scheduler: Any, iteration: int) -> None:
        """Validate an applied mutation before the schedule advances."""
        pass

    def should_step_scheduler(self, output: dict[str, Any], *, applied: bool) -> bool:
        """Select schedule cadence; the default retains the standalone trainer's consumed-window clock."""
        return True

    def run_update_stage(self, action: Callable[[], None], *, stage: str) -> None:
        """Run a native mutation phase; applications may converge local failures across their workers."""
        action()

    @property
    def joint_attn_implementation(self) -> str | None:
        """The pipeline's joint-attention pathway, which the trainer records with each step's allocator statistics.

        ``None`` for a family without one. The trainer reads it once per run, not per step: probing a config key that
        the family does not declare raises and catches an OmegaConf error, and that exception's traceback keeps the
        calling frames, the step's batch included, alive until the next garbage collection.
        """
        return None

    @property
    def releases_cp_raw_batch_after_preprocessing(self) -> bool:
        """CP raw-batch release: whether :meth:`training_step` drops raw inputs from the device batch after slot 0.

        When ``True`` and context parallelism is on, the trainer keeps the fetch slot's host batch for the whole CP
        data window and rebuilds each callback batch from it through :meth:`cp_host_batch_needs_private_copy` and
        :meth:`restore_released_callback_inputs`. The executor that drops the inputs is the one that answers, so the
        trainer and the training step cannot disagree. The default releases nothing.
        """
        return False

    def host_resident_batch_keys(self, batch: dict[str, Any]) -> tuple[str, ...]:
        """Keys of a training batch that the trainer leaves on the host when it moves the batch to the device.

        For an executor that copies some inputs to the device itself, and only when it needs them: under CP pack
        ownership the owner of a step sends each CP rank only its share of the pack's pixels, round by round, so
        copying the whole pack's pixels to its device first would waste memory. The default moves everything.
        """
        del batch
        return ()

    def prepare_fetched_batch(self, batch: dict[str, Any], *, phase: str = "Training") -> None:
        """Complete, in place, a batch the trainer has just fetched and moved to the device, before any callback.

        For an executor whose ranks fetch different parts of a step's input: under CP pack ownership only the owner
        of a step holds its pack, and it sends the group its pack here, so every callback sees the input that is
        trained. The default does nothing.
        """
        del batch, phase

    def cp_host_batch_needs_private_copy(self, host_batch: dict[str, Any]) -> bool:
        """CP raw-batch release: whether the trainer must move the retained host batch out of shared memory.

        In release mode the trainer keeps the fetch slot's host batch for the whole CP data window so callbacks can
        restore the raw inputs the executor released from the device batch. A spawned dataloader worker hands that
        batch over in ``/dev/shm``; an executor whose retained raw inputs are large enough to exhaust it returns
        ``True`` and the trainer replaces every shared tensor of the host batch (not only the executor's own raw
        inputs) with a private host copy once per window, after a stream synchronize. ``host_batch`` is the
        dataloader's dict batch. The default
        keeps the host batch as the worker delivered it.
        """
        del host_batch
        return False

    def restore_released_callback_inputs(
        self,
        callback_batch: dict[str, Any],
        host_batch: dict[str, Any],
        prepared_batch: dict[str, Any],
    ) -> None:
        """CP raw-batch release: put back, in ``callback_batch``, the family raw inputs this executor released.

        The trainer builds ``callback_batch`` from the retained host batch overlaid with the prepared device batch and
        restores the generic image/video keys itself. An executor that released other raw inputs from the device batch
        restores them here in the layout its pipeline left in ``prepared_batch``. ``host_batch`` and ``prepared_batch``
        must not be modified. The default releases nothing family-specific and restores nothing.
        """
        del callback_batch, host_batch, prepared_batch
