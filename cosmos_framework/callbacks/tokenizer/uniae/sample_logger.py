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
    distributed,
    make_grid,
    torch,
    wandb,
)


class SampleLogger:
    """Logger for visual samples during training.

    Args:
        log_every_n: Log every n samples per task type.
        max_samples: Maximum number of samples to log.
    """

    def __init__(self, log_every_n: int = 10, max_samples: int = 1) -> None:
        self.task_counts: dict[str, int] = {}
        self.log_every_n = log_every_n
        self.max_samples = max_samples

    def should_log(self, task_type: str) -> bool:
        """Check if we should log for this task type.

        Args:
            task_type: The task type string.

        Returns:
            True if we should log.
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
        global_step: int,
        tag: str = "train",
    ) -> None:
        """Log original and reconstructed images/videos.

        Args:
            original: Original images/videos (B, T, C, H, W) or list of tensors.
            reconstruction: Reconstructed images/videos.
            global_step: Current training step.
            tag: Tag prefix for logging.
        """
        if not HAS_WANDB or wandb.run is None:
            return

        if not distributed.is_rank0():
            return

        # Handle lists of tensors
        if isinstance(original, list) and isinstance(reconstruction, list):
            for i in range(min(self.max_samples, len(original))):
                self.log_visuals(
                    original[i][None] if original[i].dim() == 4 else original[i],
                    reconstruction[i][None] if reconstruction[i].dim() == 4 else reconstruction[i],
                    global_step,
                    tag,
                )
            return

        # Expect 5D tensor (B, T, C, H, W), shape[1] = T (temporal dimension)
        B = min(self.max_samples, original.shape[0])

        if original.shape[1] == 1:
            self._log_image(original[:B], reconstruction[:B], global_step, tag)
        elif original.shape[1] > 1:
            self._log_video(original[:B], reconstruction[:B], global_step, tag)

    def _log_image(
        self,
        original: torch.Tensor,
        reconstruction: torch.Tensor,
        global_step: int,
        tag: str,
    ) -> None:
        """Log image reconstructions.

        Args:
            original: Original images (B, 1, C, H, W).
            reconstruction: Reconstructed images.
            global_step: Current training step.
            tag: Tag prefix.
        """
        # Squeeze temporal dimension
        original = original.squeeze(1)  # (B, C, H, W)
        reconstruction = reconstruction.squeeze(1)

        # Concatenate side by side
        combined = torch.cat([original, reconstruction], dim=-1)

        # Create grid
        if combined.dim() == 3:
            grid = combined
        else:
            grid = make_grid(
                combined,
                nrow=min(4, combined.shape[0]),
                padding=2,
                normalize=False,
            )

        # Log to wandb
        if HAS_WANDB and wandb.run is not None:
            # Convert to (H, W, C) for wandb
            grid_np = grid.permute(1, 2, 0).cpu().numpy()
            wandb_key = tag if tag.startswith("vis/") else f"{tag}_vis"
            wandb.log(
                {wandb_key: wandb.Image(grid_np)},
                step=global_step,
            )

    def _log_video(
        self,
        original: torch.Tensor,
        reconstruction: torch.Tensor,
        global_step: int,
        tag: str,
        fps: int = 24,
    ) -> None:
        """Log video reconstructions.

        Args:
            original: Original videos (B, T, C, H, W).
            reconstruction: Reconstructed videos.
            global_step: Current training step.
            tag: Tag prefix.
            fps: Frames per second for video.
        """
        if reconstruction is None:
            combined = original
        else:
            combined = torch.cat([original, reconstruction], dim=-1)

        # Log each video
        video_tag = tag if tag.startswith("vis/") else tag.replace("rec_images", "rec_videos")
        if combined.ndim == 4:
            video = combined  # (T, C, H, W)
            video_np = (video.cpu().numpy() * 255).astype("uint8")
            if HAS_WANDB and wandb.run is not None:
                wandb.log(
                    {video_tag: wandb.Video(video_np, fps=fps, format="gif")},
                    step=global_step,
                )
        else:
            for i in range(combined.shape[0]):
                video = combined[i][None]  # (1, T, C, H, W)
                video_np = (video.cpu().numpy()[0] * 255).astype("uint8")
                if HAS_WANDB and wandb.run is not None:
                    wandb_key = video_tag if combined.shape[0] == 1 else f"{video_tag}/video_{i}"
                    wandb.log(
                        {wandb_key: wandb.Video(video_np, fps=fps, format="gif")},
                        step=global_step,
                    )


__all__ = ["SampleLogger"]
