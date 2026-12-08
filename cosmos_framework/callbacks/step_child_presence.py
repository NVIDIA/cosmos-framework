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

"""Count the optimizer steps in which each hybrid child is trained, and by how many replica groups."""

from collections.abc import Sequence
from typing import Any

import torch
import torch.distributed as dist
import wandb

from cosmos_framework.callbacks.base import Callback


class StepChildPresence(Callback):
    """Log how often each named dataloader child takes part in an optimizer step.

    ``DatasetExposure`` counts samples and tokens; this counts steps. In each replica group the CP-window owner
    reports the child path of the payload it trains (``_exposure_categories``, which nested
    ``HybridJointDataLoader`` instances fill outermost first). Per optimizer step, a max-reduction within each CP
    group merges the reports of its accumulation microbatches, which can have different owners, and one int64
    all-reduce sums the groups, so every rank sees how many replica groups trained each name in that step. A name
    matches any component of the path, so an outer class and its inner children can be tracked together.

    Every ``every_n`` steps rank 0 logs, over the steps since the previous log:

    - ``step_presence/<name>/steps_per_1k``: steps in which at least one replica group trained ``name``, per 1,000;
    - ``step_presence/<name>/replicas_per_step``: replica groups that trained ``name``, averaged over all steps;
    - ``step_presence/replica_groups_per_step``: replica groups that reported a payload, averaged over all steps.

    With synchronized child selection every replica group trains the same child, so ``steps_per_1k`` equals the
    child's draw rate; with independent per-replica draws a step can contain several children.
    """

    trainer: Any

    def __init__(self, names: Sequence[str], every_n: int = 100) -> None:
        if every_n <= 0:
            raise ValueError("every_n must be positive")
        names = [str(name) for name in names]
        if not names or len(set(names)) != len(names) or not all(names):
            raise ValueError("names must be non-empty and unique")
        self.names: list[str] = names
        self.every_n: int = every_n
        # The current optimizer step's report, OR-ed over its accumulation microbatches.
        self._local: list[int] = [0] * len(names)
        self._local_reported: int = 0
        # Since the previous log: steps, steps with each name, replica groups with each name, reporting groups.
        self._steps: int = 0
        self._present: list[int] = [0] * len(names)
        self._replicas: list[int] = [0] * len(names)
        self._reporting: int = 0

    def on_train_start(self, model: Any, iteration: int = 0) -> None:
        dims = getattr(model, "parallel_dims", None)
        if dims is not None and any(
            getattr(dims, name, False) for name in ("tp_enabled", "pp_enabled", "cfgp_enabled")
        ):
            raise ValueError("StepChildPresence supports DP/CP training, not TP/PP/CFGP replication")

    def on_training_step_batch_start(self, model: Any, data_batch: dict[str, Any], iteration: int = 0) -> None:
        dims = getattr(model, "parallel_dims", None)
        owner = getattr(self.trainer, "executor", model)
        # Only the CP rank whose payload the group trains at this window slot reports it.
        if dims is not None and dims.cp_enabled and dims.cp_rank != owner._cp_window_slot:
            return
        categories = {str(name) for name in data_batch.get("_exposure_categories", [])}
        self._local = [int(flag or name in categories) for flag, name in zip(self._local, self.names, strict=True)]
        self._local_reported = 1

    def on_training_step_end(
        self, model: Any, data_batch: dict[str, Any], output_batch: Any, loss: Any, iteration: int = 0
    ) -> None:
        counts = [self._local_reported, *self._local]
        self._local = [0] * len(self.names)
        self._local_reported = 0
        if dist.is_available() and dist.is_initialized():
            device = (
                torch.device("cuda", torch.cuda.current_device())
                if dist.get_backend() == "nccl"
                else torch.device("cpu")
            )
            reduced = torch.tensor(counts, dtype=torch.int64, device=device)  # [1+N]
            dims = getattr(model, "parallel_dims", None)
            if dims is not None and dims.cp_enabled:
                # Accumulation microbatches of one step can have different CP owners: merge the group's reports
                # first, then let one rank per group carry them into the count across groups.
                dist.all_reduce(reduced, op=dist.ReduceOp.MAX, group=dims.cp_mesh.get_group())  # [1+N]
                if dims.cp_rank != 0:
                    reduced.zero_()
            dist.all_reduce(reduced)  # [1+N]
            counts = reduced.cpu().tolist()  # [1+N] -> list
        self._steps += 1
        self._reporting += counts[0]
        for index, replicas in enumerate(counts[1:]):
            self._present[index] += int(replicas > 0)
            self._replicas[index] += replicas
        if iteration == 0 or iteration % self.every_n:
            return
        if (not dist.is_initialized() or dist.get_rank() == 0) and wandb.run is not None:
            metrics: dict[str, float] = {
                "step_presence/replica_groups_per_step": self._reporting / self._steps,
            }
            for name, present, replicas in zip(self.names, self._present, self._replicas, strict=True):
                metrics[f"step_presence/{name}/steps_per_1k"] = 1000.0 * present / self._steps
                metrics[f"step_presence/{name}/replicas_per_step"] = replicas / self._steps
            wandb.log(metrics, step=iteration)
        self._steps = 0
        self._present = [0] * len(self.names)
        self._replicas = [0] * len(self.names)
        self._reporting = 0
