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

"""Experiment-local checkpoint milestones for full-state editing continuations."""

from __future__ import annotations

from typing import TYPE_CHECKING

from cosmos_framework.callbacks.base import Callback

if TYPE_CHECKING:
    import torch

    from cosmos_framework.configs.base.config import Config
    from cosmos_framework.trainer.pipelines.base import ImaginaireModel
    from cosmos_framework.trainer.trainer import ImaginaireTrainer


class CheckpointMilestones(Callback):
    """Save at explicit global iterations without changing the shared trainer.

    Only completed steps trigger saves, so resuming does not replay past milestones.
    The trainer still owns periodic and final saves, including a shortened run's final save.
    """

    config: Config
    trainer: ImaginaireTrainer

    def __init__(self, iterations: list[int]) -> None:
        super().__init__()
        self._iterations: frozenset[int] = frozenset(iterations)

    def on_training_step_end(
        self,
        model: ImaginaireModel,
        data_batch: dict[str, torch.Tensor],  # values: [...]
        output_batch: dict[str, torch.Tensor],  # values: [...]
        loss: torch.Tensor,  # []
        iteration: int = 0,
    ) -> None:
        del data_batch, output_batch, loss
        if (
            iteration not in self._iterations
            or iteration >= self.config.trainer.max_iter
            or iteration % self.config.checkpoint.save_iter == 0
        ):
            return
        # Every rank uses the existing full-state writer with the live training objects.
        self.trainer.checkpointer.save(
            model,
            self.trainer.optimizer,
            self.trainer.scheduler,
            self.trainer.grad_scaler,
            iteration=iteration,
        )
