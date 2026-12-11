# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Whole-model EMA offload for the local training smoke run."""

from typing import Any

import torch

from cosmos_framework.callbacks.base import Callback
from cosmos_framework.runtime.logging import log


class EmaCpuOffload(Callback):
    """Keep EMA on CPU except while the existing GPU EMA update runs."""

    def on_training_step_start(self, model: Any, data: dict, iteration: int = 0) -> None:
        if model.config.ema.enabled:
            model.net_ema.to("cpu")
            log.info(f"EMA offloaded to CPU before iteration {iteration}", rank0_only=False)

    def on_before_zero_grad(
        self,
        model: Any,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        iteration: int = 0,
    ) -> None:
        # Trainer invokes this after optimizer.step and before the executor's
        # on_before_zero_grad hook, which performs the unchanged EMA update.
        if model.config.ema.enabled:
            model.net_ema.to("cuda")

    def on_training_step_batch_end(
        self, model: Any, data: dict, output: dict, loss: torch.Tensor, iteration: int = 0
    ) -> None:
        if model.config.ema.enabled:
            model.net_ema.to("cpu")
