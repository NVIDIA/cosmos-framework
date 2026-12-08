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

import inspect
from collections.abc import Iterator
from contextlib import contextmanager

import torch

from cosmos_framework.parallelism import context as distributed
from cosmos_framework.trainer.optimizer_state import (
    _eager_init_group_state,
    _eager_init_master_weights,
    _optimizer_zero_like,
    _uses_group_step,
    eager_init_optimizer_state,
)
from cosmos_framework.trainer.trainer import Trainer

__all__: tuple[str, ...] = ("DistillationTrainer",)


@contextmanager
def _sync_grad_for_closure(model: torch.nn.Module, enabled: bool) -> Iterator[None]:
    """Toggle per-closure gradient sync for DDP and FSDP2/HSDP models."""
    fsdp_modules = [
        module for module in model.modules() if callable(getattr(module, "set_requires_gradient_sync", None))
    ]
    if fsdp_modules:
        for module in fsdp_modules:
            module.set_requires_gradient_sync(enabled, recurse=False)
        try:
            yield
        finally:
            for module in fsdp_modules:
                module.set_requires_gradient_sync(True, recurse=False)
        return

    with distributed.ddp_sync_grad(model, enabled):
        yield


class DistillationTrainer(Trainer):
    """Trainer for distillation / interactive model training.

    Inherits ImaginaireTrainer verbatim and overrides only the optimizer hooks.
    Routing is resolved through model.get_optimizer_key when available, with
    model.get_phase as the compatibility fallback.
    """

    @staticmethod
    def _merge_output_batches(
        base: dict[str, torch.Tensor],
        update: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        for key, value in update.items():
            if key in base and isinstance(base[key], torch.Tensor) and isinstance(value, torch.Tensor):
                base[key] = base[key] + value.detach()
            else:
                base[key] = value.detach() if isinstance(value, torch.Tensor) else value
        return base

    def training_step(
        self,
        data: dict[str, torch.Tensor],
        iteration: int = 0,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        model = self.model_ddp.module if self.config.trainer.distributed_parallelism == "ddp" else self.model_ddp
        closure_fn = getattr(self.executor, "training_step_closures", None)
        if not inspect.ismethod(closure_fn):
            return super().training_step(data, iteration=iteration)

        self.callbacks.on_before_forward(iteration=iteration)
        with self.training_timer("forward"):
            with self.straggler_detector.profile_section(
                "fwd", self.config.trainer.straggler_detection.analyze_forward
            ):
                closures = list(closure_fn(data, iteration))
        self.callbacks.on_after_forward(iteration=iteration)
        if len(closures) == 0:
            raise RuntimeError(f"{type(self.executor).__name__}.training_step_closures yielded no closures.")

        output_batch: dict[str, torch.Tensor] = {}
        total_loss: torch.Tensor | None = None
        should_sync_grad = self.grad_accum_iter == self.config.trainer.grad_accum_iter - 1
        for _closure_name, closure, is_last_closure in closures:
            with _sync_grad_for_closure(self.model_ddp, should_sync_grad and is_last_closure):
                self.callbacks.on_before_forward(iteration=iteration)
                with self.training_timer("forward"):
                    with self.straggler_detector.profile_section(
                        "fwd", self.config.trainer.straggler_detection.analyze_forward
                    ):
                        closure_output, closure_loss = closure()
                self.callbacks.on_after_forward(iteration=iteration)
                self._merge_output_batches(output_batch, closure_output)
                closure_loss_detached = closure_loss.detach()  # []
                total_loss = closure_loss_detached if total_loss is None else total_loss + closure_loss_detached  # []
                self.callbacks.on_before_backward(model, closure_loss, iteration=iteration)
                with self.training_timer("backward"):
                    with self.straggler_detector.profile_section(
                        "bwd", self.config.trainer.straggler_detection.analyze_backward
                    ):
                        loss_scaled = self.grad_scaler.scale(closure_loss / self.config.trainer.grad_accum_iter)
                        loss_scaled.backward()
                        self.executor.on_after_backward()
                self.callbacks.on_after_backward(model, iteration=iteration)

        if total_loss is None:
            raise RuntimeError("No closure loss was produced.")
        self.grad_accum_iter += 1
        if self.grad_accum_iter == self.config.trainer.grad_accum_iter:
            with self.training_timer("optimizer_step"):
                with self.straggler_detector.profile_section(
                    "opt", self.config.trainer.straggler_detection.analyze_optimizer
                ):
                    self.callbacks.on_before_optimizer_step(
                        model, self.optimizer, self.scheduler, self.grad_scaler, iteration=iteration
                    )
                    self.executor.on_before_optimizer_step(self.optimizer, self.scheduler, iteration=iteration)
                    self._optimizer_step(iteration=iteration)
                    self.callbacks.on_before_zero_grad(model, self.optimizer, self.scheduler, iteration=iteration)
                    self.executor.on_before_zero_grad(self.optimizer, self.scheduler, iteration=iteration)
                    self._zero_grad(iteration)
            self.grad_accum_iter = 0
        return output_batch, total_loss

    def _optimizer_step(self, iteration: int) -> None:
        if not getattr(self, "_eager_init_done", False):
            ready = [self._eager_init_optimizer_state(opt, key) for key, opt in self.optimizer.items()]
            self._eager_init_done = all(ready)
        key = self._optimizer_key(self.executor, iteration)
        self.optimizer.step(key, self.grad_scaler)
        self.scheduler.step(key)

    def _zero_grad(self, iteration: int) -> None:
        key = self._optimizer_key(self.executor, iteration)
        self.optimizer.zero_grad(key)
        self.executor.zero_grad_for_phase(iteration)

    @staticmethod
    def _optimizer_key(model: torch.nn.Module, iteration: int) -> str:
        get_optimizer_key = getattr(model, "get_optimizer_key", None)
        if callable(get_optimizer_key):
            key = get_optimizer_key(iteration)
            if isinstance(key, str):
                return key

        phase = model.get_phase(iteration)
        return "net" if phase == "student" else "fake_score"

    @staticmethod
    def _eager_init_optimizer_state(optimizer: object, key: str) -> bool:
        return eager_init_optimizer_state(optimizer, key)

    _uses_group_step = staticmethod(_uses_group_step)
    _optimizer_zero_like = staticmethod(_optimizer_zero_like)
    _eager_init_master_weights = staticmethod(_eager_init_master_weights)
    _eager_init_group_state = staticmethod(_eager_init_group_state)
