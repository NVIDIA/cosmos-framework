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

"""Log packed-batch budget utilization independently of detailed loader diagnostics."""

from typing import Any

import torch
import wandb

from cosmos_framework.callbacks.base import Callback
from cosmos_framework.callbacks.packing_budget import PackingBudgetMetrics
from cosmos_framework.parallelism import context as distributed
from cosmos_framework.runtime.io import easy_io
from cosmos_framework.trainer.pipelines.base import PipelineBase


class PackingBudgetMonitor(Callback):
    """Aggregate consumed batches across ranks and log every ``every_n`` optimizer steps."""

    def __init__(self, every_n: int, save_s3: bool = False) -> None:
        super().__init__()
        self.every_n: int = every_n
        self.save_s3: bool = save_s3
        self._packing_budget: PackingBudgetMetrics = PackingBudgetMetrics()

    def on_training_step_batch_end(
        self,
        model: PipelineBase,
        data_batch: dict[str, Any],
        output_batch: dict[str, torch.Tensor],  # Each value has its model-defined shape.
        loss: torch.Tensor,  # []
        iteration: int = 0,
    ) -> None:
        # Count every gradient-accumulation microstep, once per consumed CP owner.
        parallel_dims = getattr(model, "parallel_dims", None)
        cp_window_slot: int | None = None
        if parallel_dims is not None and parallel_dims.cp_enabled:
            # The trainer advances this slot even when skip_model_update leaves
            # the model's own CP slot unchanged.
            cp_window_slot = self.trainer._cp_data_window.offset
        self._packing_budget.record_batch(model, data_batch, cp_window_slot=cp_window_slot)

    def on_training_step_end(
        self,
        model: PipelineBase,
        data_batch: dict[str, Any],
        output_batch: dict[str, torch.Tensor],  # Each value has its model-defined shape.
        loss: torch.Tensor,  # []
        iteration: int = 0,
    ) -> None:
        if iteration == 0 or iteration % self.every_n != 0:
            return

        # Fixed-size summaries count consumed batches rather than CP replicas.
        local = torch.tensor(self._packing_budget.summary(), dtype=torch.float64).cuda()  # [num_metrics]
        gathered = torch.stack(distributed.all_gather_tensor(local))  # [world_size,num_metrics]
        rows = gathered.cpu().tolist()  # [world_size,num_metrics]
        metrics = PackingBudgetMetrics.merge_summaries(rows)
        self._packing_budget = PackingBudgetMetrics()

        if not metrics:
            return
        if wandb.run:
            wandb.log(metrics, step=iteration)
        if self.save_s3 and distributed.is_rank0():
            easy_io.dump(metrics, f"s3://rundir/{self.__class__.__name__}/iter_{iteration:09d}.yaml")
