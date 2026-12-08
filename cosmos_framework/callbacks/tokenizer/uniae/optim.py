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
    HAS_WANDB,
    Any,
    Callback,
    distributed,
    torch,
    wandb,
)


class EncoderLRLoggingCallback(Callback):
    """Callback for logging separate learning rates for encoder and main model.

    When using different learning rates for encoder vs main model (e.g., frozen
    or lower LR encoder), this callback logs both LRs separately to wandb.

    Assumes optimizer param groups are ordered: encoder groups first, then main model.

    Args:
        log_interval: Interval (in iterations) for logging LRs to wandb.
    """

    def __init__(self, log_interval: int = 1) -> None:
        super().__init__()
        self.log_interval = log_interval

    def on_before_optimizer_step(
        self,
        model: Any,
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
        grad_scaler: torch.amp.GradScaler,
        iteration: int = 0,
    ) -> None:
        """Log learning rates before optimizer step.

        Args:
            model: The (unwrapped) model.
            optimizer: The optimizer.
            scheduler: The learning rate scheduler.
            grad_scaler: The gradient scaler for mixed precision.
            iteration: Current training iteration.
        """
        if iteration <= 0 or iteration % self.log_interval != 0:
            return

        if not distributed.is_rank0():
            return

        if not HAS_WANDB or wandb.run is None:
            return

        # Get all learning rates from scheduler
        all_lrs = scheduler.get_last_lr()

        # Log main model LR (last group - typically the main model)
        wandb.log({"optim/lr": all_lrs[-1]}, step=iteration)

        # Log encoder LR if there are multiple param groups
        if len(all_lrs) > 1:
            wandb.log({"optim/encoder_lr": all_lrs[0]}, step=iteration)


__all__ = ["EncoderLRLoggingCallback"]
