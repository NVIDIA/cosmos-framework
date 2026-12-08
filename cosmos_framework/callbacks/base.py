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

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any, Callable, Optional

import omegaconf
import torch
import torch.utils.data

from cosmos_framework.configs.core import LazyCall, instantiate
from cosmos_framework.runtime.logging import log

if TYPE_CHECKING:
    from cosmos_framework.configs.base.config import Config
    from cosmos_framework.trainer.pipelines.base import PipelineBase

if TYPE_CHECKING:
    from cosmos_framework.trainer.trainer import Trainer


class CallBackGroup:
    """A class for hosting a collection of callback objects.

    It is used to execute callback functions of multiple callback objects with the same method name.
    When callbackgroup.func(args) is executed, internally it loops through the objects in self._callbacks and runs
    self._callbacks[0].func(args), self._callbacks[1].func(args), etc. The method name and arguments should match.

    Attributes:
        _callbacks (list[Callback]): List of callback objects.
    """

    def __init__(self, config: Config, trainer: Trainer) -> None:
        """Initializes the list of callback objects.

        Args:
            config (Config): The config object for the Imaginaire codebase.
            trainer (Trainer): The main trainer.
        """
        self._callbacks = []
        callback_configs = config.trainer.callbacks
        if callback_configs:
            if isinstance(callback_configs, list) or isinstance(callback_configs, omegaconf.listconfig.ListConfig):
                warnings.warn(
                    "The 'config.trainer.callbacks' parameter should be a dict instead of a list. "
                    "Please update your code",
                    DeprecationWarning,
                    stacklevel=2,
                )
                callback_configs = {f"callback_{i}": v for i, v in enumerate(callback_configs)}
            for callback_name, current_callback_cfg in callback_configs.items():
                if "_target_" not in current_callback_cfg:
                    log.critical(
                        f"Callback {callback_name} is missing the '_target_' field. \n SKip {current_callback_cfg}"
                    )
                    continue
                log.critical(f"Instantiating callback {callback_name}: {current_callback_cfg}")
                _callback = instantiate(current_callback_cfg)
                if not isinstance(_callback, Callback):
                    missing_hooks = _missing_callback_hooks(_callback)
                    if missing_hooks:
                        raise TypeError(
                            f"{current_callback_cfg} is not a valid callback; "
                            f"missing required callback hooks: {', '.join(missing_hooks)}"
                        )
                try:
                    _callback.config = config
                    _callback.trainer = trainer
                except (AttributeError, TypeError) as error:
                    raise TypeError(
                        f"{current_callback_cfg} is not a valid callback; "
                        "cannot assign required callback metadata 'config' and 'trainer'"
                    ) from error
                self._callbacks.append(_callback)

    def on_app_end(self) -> None:
        """Every callback's ``on_app_end`` runs, even when one of them asks the process to exit.

        ``StopOnTermination`` ends a preempted run with ``SystemExit(exit_code)`` from this hook; raised through the
        generic dispatch it would skip the callbacks listed after it (an archive drain, a logger flush). The request
        is held until the last callback has run and raised then; a later exit request replaces an earlier one.
        """
        exit_request: SystemExit | None = None
        for callback in self._callbacks:
            try:
                callback.on_app_end()
            except SystemExit as request:
                exit_request = request
        if exit_request is not None:
            raise exit_request

    def sampling_callbacks(self, start: int, stop: int) -> list[Any]:
        """The callbacks that draw samples from the training batch at some iteration in ``(start, stop]``.

        Used by ``trainer.sample_only``. A callback that does not define ``draws_training_samples_between`` (a duck-typed
        one that does not inherit :class:`Callback`) draws none.
        """
        return [
            callback
            for callback in self._callbacks
            if callable(getattr(callback, "draws_training_samples_between", None))
            and callback.draws_training_samples_between(start, stop)
        ]

    def __getattr__(self, method_name: str) -> Callable:
        """Loops through the callback objects to call the corresponding callback function.

        Args:
            method_name (str): Callback method name.
        """

        def multi_callback_wrapper(*args, **kwargs) -> None:
            for callback in self._callbacks:
                if method_name in _OPTIONAL_CALLBACK_HOOKS and (not callable(getattr(callback, method_name, None))):
                    continue
                assert hasattr(callback, method_name)
                method = getattr(callback, method_name)
                assert callable(method)
                _ = method(*args, **kwargs)

        return multi_callback_wrapper


class Callback:
    """The base class for all callbacks.

    All callbacks should inherit from this class and adhere to the established method names and signatures.
    """

    # ``trainer.sample_only`` skips the training step, so the Trainer asks the callbacks (through
    # ``CallBackGroup.sampling_callbacks``) which of them still draw samples from the training batch, and whether those
    # draws use the EMA weights (which sample_only keeps frozen at their loaded value). A callback owns the answer; the
    # Trainer reads no callback internals.
    def draws_training_samples_between(self, start: int, stop: int) -> bool:
        """Whether this callback draws samples from the training batch at some iteration in ``(start, stop]``."""
        return False

    @property
    def draws_with_ema_weights(self) -> bool:
        """Whether this callback's draws use the EMA weights (it draws nothing when the EMA is disabled)."""
        return False

    def __init__(
        self,
        config: Optional["Config"] = None,
        trainer: Optional["Trainer"] = None,
        *,
        _deprecation_warning_stacklevel: int = 2,
    ) -> None:
        """Initializes a Callback object.

        Args:
            config (Optional[Config]): The configuration object for the Imaginaire codebase, if available.
            trainer (Optional[Trainer]): The main trainer handling the training loop, if available.
            _deprecation_warning_stacklevel (int): Stack level for deprecated constructor arguments.

        Notes:
            The config and trainer parameters are optional to maintain backward compatibility.
            In future releases, these parameters will be removed. Upon using these parameters, a deprecation
            warning will be issued.

        """
        if config is not None or trainer is not None:
            warnings.warn(
                "The 'config' and 'trainer' parameters are deprecated and will be removed in a future release. "
                "Please update your code to create Callback instances without these parameters.",
                DeprecationWarning,
                stacklevel=_deprecation_warning_stacklevel,
            )
        del config, trainer

    def on_train_start(self, model: PipelineBase, iteration: int = 0) -> None:
        pass

    def on_training_step_start(self, model: PipelineBase, data: dict[str, torch.Tensor], iteration: int = 0) -> None:
        """
        Called before the training step, for each batch. This is paired with on_training_step_end() but note that
        when using gradient accumulation, while on_training_step_end() is only called when the optimizer is updated,
        this function is called for every batch.
        Use on_training_step_batch_start and on_training_step_batch_end if you need callbacks that are called
        for every batch, albeit with the same iteration number.
        FIXME - should this either be deprecated, or called only when a new training step is started after having updated
        the optimizer?
        """
        pass

    def on_training_step_batch_start(
        self, model: PipelineBase, data: dict[str, torch.Tensor], iteration: int = 0
    ) -> None:
        """
        Called before the training step, for each batch, similarly to on_training_step_start(). This function is paired with
        on_training_step_batch_end(), and both functions are called for every batch even when using gradient accumulation.
        Note that the iteration is only updated when the optimizer is updated, and therefore it may be the same for multiple invocations.
        """
        pass

    def on_before_forward(self, iteration: int = 0) -> None:
        pass

    def on_after_forward(self, iteration: int = 0) -> None:
        pass

    def on_before_backward(self, model: PipelineBase, loss: torch.Tensor, iteration: int = 0) -> None:
        pass

    def on_after_backward(self, model: PipelineBase, iteration: int = 0) -> None:
        pass

    def on_before_dataloading(self, iteration: int = 0) -> None:
        pass

    def on_after_dataloading(self, iteration: int = 0) -> None:
        pass

    def on_optimizer_init_start(self) -> None:
        pass

    def on_optimizer_init_end(self) -> None:
        pass

    def on_before_optimizer_step(
        self,
        model: PipelineBase,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        grad_scaler: torch.amp.GradScaler,
        iteration: int = 0,
    ) -> None:
        pass

    def on_before_zero_grad(
        self,
        model: PipelineBase,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        iteration: int = 0,
    ) -> None:
        pass

    def on_training_step_batch_end(
        self,
        model: PipelineBase,
        data_batch: dict[str, torch.Tensor],
        output_batch: dict[str, torch.Tensor],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        """
        Called at the end of a training step for every batch even when using gradient accumulation.
        This is paired with on_training_step_batch_start(). Note that the iteration is only updated when the optimizer is updated,
        and therefore it may be the same for multiple batches.
        """
        pass

    def on_training_step_end(
        self,
        model: PipelineBase,
        data_batch: dict[str, torch.Tensor],
        output_batch: dict[str, torch.Tensor],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        """
        Called at the end of a training step, but note that when using gradient accumulation, this is only called
        when the optimizer is updated, and the iteration incremented, whereas on_training_step_start is called every time.
        Use on_training_step_batch_start and on_training_step_batch_end if you need callbacks that are called
        for every batch.
        """
        pass

    def on_validation_start(
        self, model: PipelineBase, dataloader_val: torch.utils.data.DataLoader, iteration: int = 0
    ) -> None:
        pass

    def on_validation_step_start(self, model: PipelineBase, data: dict[str, torch.Tensor], iteration: int = 0) -> None:
        pass

    def on_validation_step_end(
        self,
        model: PipelineBase,
        data_batch: dict[str, torch.Tensor],
        output_batch: dict[str, torch.Tensor],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        pass

    def on_validation_end(self, model: PipelineBase, iteration: int = 0) -> None:
        pass

    def on_load_checkpoint_start(self, model: PipelineBase) -> None:
        pass

    def on_load_checkpoint_end(
        self, model: PipelineBase, iteration: int = 0, checkpoint_path: Optional[str] = None
    ) -> None:
        pass

    def on_load_checkpoint(self, model: PipelineBase, state_dict: dict[Any]) -> None:
        """
        Called when checkpoint loading is about to start, but after on_save_checkpoint_start().
        FIXME - why do we need this callback, can't we just use on_save_checkpoint_start()?
        """
        pass

    def on_save_checkpoint_start(self, model: PipelineBase, iteration: int = 0) -> None:
        """
        Called when checkpoint saving is about to start.
        """
        pass

    def on_save_checkpoint_end(self, model: PipelineBase, iteration: int = 0) -> None:
        """
        Called when the synchronous part of checkpointing is finished, this function can be used
        along with on_save_checkpoint_start() to measure the exposed (synchronous) checkpoint time.
        Note that for asynchronous checkpoint, the checkpoint may still be ongoing, so this function
        does not mean the checkpoint is finished for the asynchronous case, use on_save_checkpoint_success()
        for that.
        """
        pass

    def on_save_checkpoint_success(self, iteration: int = 0, elapsed_time: float = 0) -> None:
        """
        Called when checkpoint saving is fully finished, and succeeded. Not called if checkpoint failed.
        For synchronous checkpoint, it is called at the same time as on_save_checkpoint_end(), but for asynchronous
        checkpoint, it is called after the asynchronous part has also finished. For checkpointers with out-of-process
        checkpointing, this function is called as soon as the notification is received from the checkpointer process,
        which may not be immediately after the checkpoint has completed but later on. Therefore, if you need to measure
        the full checkpoint duration for the asynchronous part, use the elapsed_time parameter, do not measure it directly
        as this would be a significant overestimate.
        """
        pass

    def on_save_checkpoint(self, model: PipelineBase, state_dict: dict[Any]) -> None:
        pass

    def on_train_end(self, model: PipelineBase, iteration: int = 0) -> None:
        pass

    def on_app_end(self) -> None:
        pass

    def on_exception(self, error: BaseException) -> None:
        """Called when the application exits because of an uncaught exception."""
        pass


_OPTIONAL_CALLBACK_HOOKS = frozenset({"on_exception"})


def _missing_callback_hooks(callback: object) -> list[str]:
    """Return required callback hooks that are absent or non-callable."""
    return sorted(
        name
        for name, member in vars(Callback).items()
        if name.startswith("on_")
        and name not in _OPTIONAL_CALLBACK_HOOKS
        and callable(member)
        and not callable(getattr(callback, name, None))
    )


class ConfirmAsyncCheckpoint(Callback):
    """Reaps the background checkpoint writer's result once per optimizer step.

    A background save counts as confirmed only once the main process takes the writer's
    result off the queue, because that is what dispatches ``on_save_checkpoint_success`` --
    the hook behind OneLogger's ``train_iterations_productive_end`` and wall-clock
    checkpoint retention. Without a per-step poll, that only happens at the next ``save()``
    or at ``finalize()``, so a job killed abnormally in between reports nothing for a
    checkpoint that is already durable on disk. See
    :meth:`projects.cosmos3.cosmos3.checkpointer.dcp.DistributedCheckpointer.poll_async_save`
    for the full account, including the job it was measured on.

    Ordering within the callback group does not matter. Reaping before a wall-clock save
    leaves that save's own blocking drain with nothing to collect; reaping after it means
    the drain already collected the result and the poll finds an empty queue.
    """

    def on_training_step_end(
        self,
        model: PipelineBase,
        data_batch: dict[str, torch.Tensor],
        output_batch: dict[str, torch.Tensor],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        del model, data_batch, output_batch, loss, iteration
        self.trainer.checkpointer.poll_async_save()


#: Key :class:`ConfirmAsyncCheckpoint` is registered under in ``config.trainer.callbacks``.
CONFIRM_ASYNC_CHECKPOINT_KEY = "confirm_async_checkpoint"


def _has_confirm_async_checkpoint(callbacks: object) -> bool:
    """Whether :class:`ConfirmAsyncCheckpoint` already appears in a callback collection."""
    entries = callbacks if isinstance(callbacks, (list, omegaconf.ListConfig)) else callbacks.values()
    return any(
        isinstance(entry, (dict, omegaconf.DictConfig)) and entry.get("_target_") is ConfirmAsyncCheckpoint
        for entry in entries
    )


def ensure_async_checkpoint_confirmation(config: Config) -> Config:
    """Add :class:`ConfirmAsyncCheckpoint` to ``config.trainer.callbacks`` if it is absent.

    Merged in at config load rather than registered in a callback group, following the
    same route as :class:`OneLoggerCallback`. Groups are selected per experiment and the
    jobs that need this do not agree on one: the cosmos3 VFM default is ``[basic,
    optimization, job_monitor, generation]`` while the reasoner experiments run
    ``[basic_vlm, basic_log]`` against the same checkpointer. Spreading the callback over
    every group would leave the guarantee one config edit away from lapsing, and a lapse
    is invisible -- the metric is merely low, and only on the runs that were killed.
    """
    # Both lookups have to tolerate absence. ``load_config`` is not reached only by full
    # training configs -- projects declare their own Config classes, and the serialization
    # tests round-trip minimal ones with no ``trainer`` section at all. Either way, a
    # missing or empty collection means ``CallBackGroup`` runs nothing, so there is no
    # dispatch of ``on_save_checkpoint_success`` left to make prompt.
    callbacks = getattr(getattr(config, "trainer", None), "callbacks", None)
    if not callbacks or _has_confirm_async_checkpoint(callbacks):
        return config

    lazy_callback = LazyCall(ConfirmAsyncCheckpoint)()
    if isinstance(callbacks, (list, omegaconf.ListConfig)):
        callbacks.append(lazy_callback)
    elif isinstance(callbacks, omegaconf.DictConfig):
        # Struct mode rejects unknown keys, so it comes off for the assignment and goes back
        # exactly as it was. Restoring rather than forcing it on matters because this runs
        # for every training config: a config whose callbacks were mutable before would
        # otherwise start rejecting callbacks that callers add after load_config(). The flag
        # is tri-state -- None means inherited -- and set_struct round-trips that faithfully.
        was_struct = omegaconf.OmegaConf.is_struct(callbacks)
        omegaconf.OmegaConf.set_struct(callbacks, False)
        callbacks[CONFIRM_ASYNC_CHECKPOINT_KEY] = lazy_callback
        omegaconf.OmegaConf.set_struct(callbacks, was_struct)
    else:
        callbacks[CONFIRM_ASYNC_CHECKPOINT_KEY] = lazy_callback

    return config
