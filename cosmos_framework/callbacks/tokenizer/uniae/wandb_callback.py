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

from cosmos_framework.callbacks.tokenizer.uniae.common import (
    Any,
    ImaginaireWandBCallback,
    dist,
    distributed,
    torch,
    wandb,
    wandb_util,
)


class TokenizerWandBCallback(ImaginaireWandBCallback):
    """Tokenizer-specific W&B callback.

    This keeps W&B resume behavior aligned with tokenizer checkpoint resume
    behavior so debug canaries do not accidentally resume stale W&B runs.

    It also intentionally avoids logging the generic ``train/loss`` scalar from
    the base Imaginaire callback, because that value reflects only the last
    micro-batch loss of an optimizer step. Tokenizer multitask runs use
    gradient accumulation and task interleaving, so the meaningful training
    scalar is emitted by ``MetricsLoggingCallback`` as an optimizer-step
    average across all micro-batches in the step.
    """

    def on_train_start(self, model: Any, iteration: int = 0) -> None:
        del iteration
        wandb_util.init_wandb(self.config, model=model)

    def on_before_optimizer_step(
        self,
        model: Any,
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
        grad_scaler: torch.amp.GradScaler,
        iteration: int = 0,
    ) -> None:
        """Log optimizer state without mixing encoder LR into ``optim/lr``."""
        del model, optimizer
        if iteration % self.config.trainer.logging_iter != 0:
            return
        if not distributed.is_rank0():
            return

        all_lrs = scheduler.get_last_lr()
        log_payload = {
            "optim/lr": all_lrs[-1],
            "optim/grad_scale": grad_scaler.get_scale(),
        }
        if len(all_lrs) > 1:
            log_payload["optim/encoder_lr"] = all_lrs[0]
        wandb.log(log_payload, step=iteration)

    def on_training_step_end(
        self,
        model: Any,
        data_batch: dict[str, torch.Tensor],
        output_batch: dict[str, torch.Tensor],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        """Log timer/iteration stats while leaving loss logging to tokenizer metrics.

        The base callback logs ``train/loss`` using the single loss tensor
        passed by the trainer, which corresponds to the last micro-batch in the
        gradient accumulation window. That is misleading for tokenizer
        multitask runs, so ``MetricsLoggingCallback`` owns the training loss
        scalar instead.
        """
        del model, data_batch, output_batch, loss
        if iteration % self.config.trainer.logging_iter == 0:
            timer_results = self.trainer.training_timer.compute_average_results()
            if distributed.is_rank0():
                wandb.log({f"timer/{key}": value for key, value in timer_results.items()}, step=iteration)
                wandb.log({"iteration": iteration}, step=iteration)
                wandb_util.record_wandb_log_heartbeat(self.config, iteration=iteration)
            self.trainer.training_timer.reset()

    def on_validation_step_end(
        self,
        model: Any,
        data_batch: dict[str, torch.Tensor],
        output_batch: dict[str, torch.Tensor],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        """Accumulate only validation losses that represent an actual objective."""
        if output_batch.get("validation_loss_valid") is False:
            return
        super().on_validation_step_end(model, data_batch, output_batch, loss, iteration=iteration)

    def on_validation_end(self, model: Any, iteration: int = 0) -> None:
        """Log validation loss only when at least one valid loss was accumulated."""
        del model
        loss_sum: torch.Tensor = self._val_cache["loss"]  # []
        sample_size: torch.Tensor = self._val_cache["sample_size"]  # []
        dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM)
        dist.all_reduce(sample_size, op=dist.ReduceOp.SUM)
        valid_sample_count = int(sample_size.item())

        if not distributed.is_rank0():
            return
        log_payload = {"val/loss_available": float(valid_sample_count > 0)}
        if valid_sample_count > 0:
            log_payload["val/loss"] = float(loss_sum.item()) / valid_sample_count
        wandb.log(log_payload, step=iteration)


__all__ = ["TokenizerWandBCallback"]
