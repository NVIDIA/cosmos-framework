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

import torch
import wandb

from cosmos_framework.callbacks.base import Callback
from cosmos_framework.parallelism import context as distributed


class LearningRateLogger(Callback):
    """Log reasoner default and LR-multiplier groups.

    Parameters that do not match a configured ``optimizer.lr_multipliers`` key
    are logged as ``optim/lr_default``. Named multiplier groups, such as
    ``model.visual``, are logged as ``optim/lr_model.visual`` every
    ``every_n × logging_iter`` steps.
    """

    def __init__(self, every_n: int = 10) -> None:
        self.every_n: int = every_n
        self._pending_lr: dict[str, float | torch.Tensor] = {}

    def on_before_optimizer_step(
        self,
        model: torch.nn.Module | list[torch.nn.Module],
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        grad_scaler: torch.amp.GradScaler,
        iteration: int = 0,
    ) -> None:
        del model, scheduler, grad_scaler
        gate = self.config.trainer.logging_iter * self.every_n
        next_step = iteration + 1
        if not (next_step == 1 or (gate > 0 and next_step % gate == 0)):
            return
        if not (hasattr(optimizer, "optimizers") and hasattr(optimizer, "model")):
            return

        lr_multiplier_keys = list(self.config.optimizer.get("lr_multipliers", {}))
        optimizer_net = getattr(optimizer.model, "net", None)
        if optimizer_net is None:
            return

        lr_key_by_param_id: dict[int, str] = {}
        for param_name, param in optimizer_net.named_parameters():
            lr_key_by_param_id[id(param)] = next(
                (lr_key for lr_key in lr_multiplier_keys if lr_key in param_name),
                "default",
            )

        unique_lr: dict[str, float | torch.Tensor] = {}
        for inner_optimizer in optimizer.optimizers:
            for param_group in inner_optimizer.param_groups:
                for param in param_group["params"]:
                    lr_key = lr_key_by_param_id.get(id(param))
                    if lr_key is not None:
                        unique_lr[f"optim/lr_{lr_key}"] = param_group["lr"]
        self._pending_lr = unique_lr

    def on_training_step_end(
        self,
        model: torch.nn.Module | list[torch.nn.Module],
        data_batch: dict[str, torch.Tensor],
        output_batch: dict[str, torch.Tensor],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        del model, data_batch, output_batch, loss
        gate = self.config.trainer.logging_iter * self.every_n
        if not (iteration == 1 or (gate > 0 and iteration % gate == 0)):
            return
        if not distributed.is_rank0() or not wandb.run:
            return
        if not self._pending_lr:
            return
        wandb.log(self._pending_lr, step=iteration)
        self._pending_lr = {}
