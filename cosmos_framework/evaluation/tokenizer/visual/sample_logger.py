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

"""Training sample visualization logger (evaluation member of the source ``uniae/models/utils.py``)."""

from __future__ import annotations

from typing import Any

import torch
from torchvision.utils import make_grid

try:
    import wandb

    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False

# =============================================================================
# Logging
# =============================================================================
# Note: calculate_psnr has been moved to projects.cosmos3.tokenizer.uniae.evaluation.reconstruction_metrics
# =============================================================================


class SampleLogger:
    """Logger for visualizing samples during training."""

    def __init__(self, log_every_n: int = 10, max_samples: int = 1) -> None:
        """Initialize sample logger.

        Args:
            log_every_n: Log every n samples.
            max_samples: Maximum samples to log.
        """
        self.task_counts: dict[str, int] = {}
        self.log_every_n = log_every_n
        self.max_samples = max_samples

    def should_log(self, task_type: str) -> bool:
        """Check if we should log for this task type.

        Args:
            task_type: Type of task.

        Returns:
            True if should log.
        """
        if task_type not in self.task_counts:
            self.task_counts[task_type] = 0

        should_log = self.task_counts[task_type] % self.log_every_n == 0
        self.task_counts[task_type] += 1
        return should_log

    def log_visuals(
        self,
        original: torch.Tensor | list[torch.Tensor],
        reconstruction: torch.Tensor | list[torch.Tensor],
        trainer: Any,
        tag: str = "train",
    ) -> None:
        """Log original and reconstructed visuals.

        Args:
            original: Original tensor(s).
            reconstruction: Reconstructed tensor(s).
            trainer: Training context with accelerator and logger.
            tag: Tag for logging.
        """
        # Handle lists of tensors
        if isinstance(original, list) and isinstance(reconstruction, list):
            for i in range(min(self.max_samples, len(original))):
                self.log_visuals(original[i][None], reconstruction[i][None], trainer, tag)
            return

        B = min(self.max_samples, original.shape[0])

        if original.shape[1] == 1:
            self.log_image(original[:B], reconstruction[:B], trainer, tag)
        elif original.shape[1] > 1:
            self.log_video(original[:B], reconstruction[:B], trainer, tag)
        else:
            raise ValueError("Invalid shape for logging")

    def log_video(
        self,
        original: torch.Tensor,
        reconstruction: torch.Tensor | None,
        trainer: Any,
        tag: str = "train",
        fps: int = 24,
    ) -> None:
        """Log original and reconstructed videos side by side.

        Args:
            original: Original video tensor.
            reconstruction: Reconstructed video tensor.
            trainer: Training context.
            tag: Tag for logging.
            fps: Frames per second.
        """
        if not trainer.accelerator.is_main_process:
            return

        if reconstruction is None:
            combined = original
        else:
            combined = torch.cat([original, reconstruction], dim=-1)

        if combined.ndim == 4:
            self._tracker_log_video(f"{tag}_vis/video_0", combined, fps, trainer)
        else:
            for i in range(combined.shape[0]):
                self._tracker_log_video(f"{tag}_vis/video_{i}", combined[i][None], fps, trainer)

    @staticmethod
    def _tracker_log_video(name: str, video: torch.Tensor, fps: int, trainer: Any) -> None:
        """Log video to tracker.

        Args:
            name: Log name.
            video: Video tensor.
            fps: Frames per second.
            trainer: Training context.
        """
        for tracker in trainer.accelerator.trackers:
            if tracker.name == "tensorboard":
                tracker.writer.add_video(name, video, trainer.global_step, fps=fps)
            elif tracker.name == "wandb" and HAS_WANDB:
                tracker.log(
                    {name: wandb.Video((video.cpu().numpy()[0] * 255).astype("uint8"), fps=fps)},
                    step=trainer.global_step,
                )
            else:
                trainer.logger.warning("video logging not implemented for %s", tracker.name)

    def log_image(
        self,
        original: torch.Tensor,
        reconstruction: torch.Tensor,
        trainer: Any,
        tag: str = "train",
    ) -> None:
        """Log original and reconstructed images.

        Args:
            original: Original image tensor.
            reconstruction: Reconstructed image tensor.
            trainer: Training context.
            tag: Tag for logging.
        """
        original = original.squeeze(1)
        reconstruction = reconstruction.squeeze(1)

        combined = torch.cat([original, reconstruction], dim=-1)

        if combined.ndim == 3:
            grid = combined
        else:
            grid = make_grid(combined, nrow=4, padding=2, normalize=False)

        for tracker in trainer.accelerator.trackers:
            if tracker.name == "tensorboard":
                tracker.writer.add_images(
                    f"{tag}_vis/images",
                    grid[None],
                    trainer.global_step,
                    dataformats="NCHW",
                )
            elif tracker.name == "wandb" and HAS_WANDB:
                tracker.log_images(
                    {f"{tag}_vis/images": [wandb.Image(image) for image in grid[None].cpu()]},
                    step=trainer.global_step,
                )
            else:
                trainer.logger.warning("image logging not implemented for %s", tracker.name)
