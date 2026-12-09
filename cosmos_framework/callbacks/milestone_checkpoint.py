# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# -----------------------------------------------------------------------------

"""Keep selected early checkpoints alongside the usual rolling checkpoint policy."""

from typing import Any

import torch

from cosmos_framework.callbacks.wall_clock_checkpoint import WallClockCheckpoint
from cosmos_framework.trainer.pipelines.base import PipelineBase


class MilestoneCheckpoint(WallClockCheckpoint):
    """Use the standard saver without tagging explicit milestones for rolling deletion."""

    def __init__(self, iterations: tuple[int, ...], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.iterations: tuple[int, ...] = tuple(iterations)

    def on_training_step_end(
        self,
        model: PipelineBase,
        data_batch: dict[str, torch.Tensor],
        output_batch: dict[str, torch.Tensor],
        loss: torch.Tensor,  # []
        iteration: int = 0,
    ) -> None:
        if iteration in self.iterations and iteration != self._last_checkpoint_iteration:
            # Save all training state on every rank. on_save_checkpoint_start resets
            # the rolling timer; no rolling marker is created for this explicit save.
            self.trainer.checkpointer.save(
                model, self.trainer.optimizer, self.trainer.scheduler, self.trainer.grad_scaler, iteration=iteration
            )
            return
        super().on_training_step_end(model, data_batch, output_batch, loss, iteration=iteration)
