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
