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

import torch

from cosmos_framework.configs.core import LazyDict
from cosmos_framework.trainer.executor import Executor
from cosmos_framework.trainer.optimization.ema import llm_ema_beta
from cosmos_framework.trainer.pipelines.reasoner.llm import LLMPretrainModel


class LLMCausalLMExecutor(Executor):
    def __init__(self, pipeline: LLMPretrainModel) -> None:
        super().__init__(pipeline, pipeline.config)

    def on_before_zero_grad(
        self, optimizer: torch.optim.Optimizer, scheduler: torch.optim.lr_scheduler.LRScheduler, iteration: int
    ) -> None:
        """Update EMA weights after each optimizer step."""
        del optimizer, scheduler

        if self.config.ema.enabled:
            ema_beta = llm_ema_beta(self.pipeline, iteration)
            self.pipeline.net_ema_worker.update_average(self.pipeline.net, self.pipeline.net_ema, beta=ema_beta)

    def init_optimizer_scheduler(
        self, optimizer_config: LazyDict, scheduler_config: LazyDict
    ) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
        from cosmos_framework.configs.core import instantiate as lazy_instantiate

        optimizer = lazy_instantiate(optimizer_config, model=self.pipeline)
        scheduler = lazy_instantiate(scheduler_config, optimizer=optimizer)
        return optimizer, scheduler

    # ------------------------------------------------------------------
    # Training step
    # ------------------------------------------------------------------

    def _forward_loss(self, data_batch: dict[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Forward pass + causal LM loss without updating training counters."""
        input_ids = data_batch["input_ids"]
        labels = data_batch["labels"]

        seq_len = input_ids.shape[1]
        if seq_len > self.config.max_seq_len:
            raise ValueError(
                f"Dataloader produced seq_len={seq_len} > "
                f"max_seq_len={self.config.max_seq_len}. "
                "Update the config or the dataloader's seq_len."
            )

        with torch.amp.autocast("cuda", dtype=self.pipeline._dtype):
            outputs = self.pipeline.net(input_ids=input_ids, labels=labels, use_cache=False)

        loss = outputs.loss
        output_batch: dict[str, torch.Tensor] = {"loss": loss.detach()}
        return output_batch, loss

    def training_step(
        self, data_batch: dict[str, torch.Tensor], iteration: int
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Forward pass + causal LM loss, then update training token count."""
        input_ids = data_batch["input_ids"]
        output_batch, loss = self._forward_loss(data_batch)

        # Advance the cumulative token counter. Each rank holds a different
        # shard of the global batch, so tokens_this_step_global = per-rank
        # token count × dp_world_size (all ranks increment by the same value
        # to stay in sync, since the buffer is replicated under FSDP2).
        self.pipeline.net.accum_token_counter += input_ids.numel() * self.pipeline.dp_world_size

        return output_batch, loss

    def validation_step(
        self, data_batch: dict[str, torch.Tensor], iteration: int
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        with torch.no_grad():
            output_batch, loss = self._forward_loss(data_batch)
        output_batch["val_loss"] = loss.detach()
        return output_batch, loss
