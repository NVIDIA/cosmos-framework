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

"""Training callbacks for LiDAR tokenizer."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from cosmos_framework.callbacks.base import Callback
from cosmos_framework.callbacks.tokenizer.uniae.metrics import MetricsLoggingCallback
from cosmos_framework.data.tokenizer.lidar.preprocessing import (
    crop_range_video_width,
)

from cosmos_framework.parallelism import context as distributed
from cosmos_framework.runtime.logging import log

try:
    import wandb

    _HAS_WANDB = True
except ImportError:
    wandb = None  # type: ignore[assignment]
    _HAS_WANDB = False


class LidarMetricsLoggingCallback(MetricsLoggingCallback):
    """LiDAR metrics logger with pickle-free distributed key gathering."""

    @staticmethod
    def _collective_device() -> torch.device:
        if not (dist.is_available() and dist.is_initialized()):
            return torch.device("cpu")
        if str(dist.get_backend()).lower() == "nccl" and torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        return torch.device("cpu")

    @staticmethod
    def _encode_string_set(keys: set[str]) -> bytes:
        parts: list[bytes] = []
        for key in sorted(keys):
            encoded = key.encode("utf-8")
            parts.extend((len(encoded).to_bytes(4, "big"), encoded))
        return b"".join(parts)

    @staticmethod
    def _decode_string_set(payload: bytes) -> set[str]:
        keys: set[str] = set()
        offset = 0
        while offset < len(payload):
            if offset + 4 > len(payload):
                raise ValueError("Truncated length prefix while decoding LiDAR metric keys")
            key_length = int.from_bytes(payload[offset : offset + 4], "big")
            offset += 4
            if offset + key_length > len(payload):
                raise ValueError("Truncated payload while decoding LiDAR metric keys")
            keys.add(payload[offset : offset + key_length].decode("utf-8"))
            offset += key_length
        return keys

    @staticmethod
    def _all_gather_string_set(local_keys: set[str]) -> set[str]:
        device = LidarMetricsLoggingCallback._collective_device()
        payload = LidarMetricsLoggingCallback._encode_string_set(local_keys)
        local_size = torch.tensor([len(payload)], dtype=torch.int64, device=device)
        gathered_sizes = [torch.empty_like(local_size) for _ in range(dist.get_world_size())]
        dist.all_gather(gathered_sizes, local_size)
        sizes = [int(size.item()) for size in gathered_sizes]
        max_size = max(sizes, default=0)
        if max_size == 0:
            return set()

        local_tensor = torch.zeros(max_size, dtype=torch.uint8, device=device)
        if payload:
            local_tensor[: len(payload)] = torch.tensor(tuple(payload), dtype=torch.uint8, device=device)
        gathered = [torch.empty_like(local_tensor) for _ in sizes]
        dist.all_gather(gathered, local_tensor)
        return set().union(
            *(
                LidarMetricsLoggingCallback._decode_string_set(bytes(tensor[:size].cpu().tolist()))
                for tensor, size in zip(gathered, sizes, strict=True)
                if size
            )
        )

    @staticmethod
    def _resolve_batched_reduce_keys(value_maps: list[dict[str, torch.Tensor]]) -> list[str]:
        local_keys = {key for values in value_maps for key in values}
        if dist.is_available() and dist.is_initialized():
            return sorted(LidarMetricsLoggingCallback._all_gather_string_set(local_keys))
        return sorted(local_keys)


class LidarSampleVisualizationCallback(Callback):
    """Log range-view, intensity, and BEV GIFs every ``vis_interval`` steps.

    Range / intensity GIFs stack input → recon → abs error using the same
    range-view display convention as model training. Near and full-range BEV
    GIFs show input | recon top-down point clouds (height-colored). The single
    ``lidar_bev`` panel uses the configured LiDAR ``max_range``. Rank 0 only.
    """

    def __init__(
        self,
        vis_interval: int = 1000,
        *,
        max_samples: int = 1,
        fps: float = 10.0,
        colormap: str = "viridis",
        bev_colormap: str = "turbo",
        log_to_wandb: bool = True,
        drop_prepended_frame: bool = True,
        color_min_range: float | None = None,
        color_max_range: float | None = None,
        log_bev: bool = True,
        bev_size_px: int = 512,
    ) -> None:
        super().__init__()
        if vis_interval < 1:
            raise ValueError(f"vis_interval must be >= 1, got {vis_interval}")
        if max_samples < 1:
            raise ValueError(f"max_samples must be >= 1, got {max_samples}")
        self.vis_interval = int(vis_interval)
        self.max_samples = int(max_samples)
        self.fps = float(fps)
        self.colormap = colormap
        self.bev_colormap = bev_colormap
        self.log_to_wandb = bool(log_to_wandb)
        self.drop_prepended_frame = bool(drop_prepended_frame)
        self.color_min_range = None if color_min_range is None else float(color_min_range)
        self.color_max_range = None if color_max_range is None else float(color_max_range)
        self.log_bev = bool(log_bev)
        self.bev_size_px = int(bev_size_px)
        self._pending: dict[str, torch.Tensor] | None = None

    def on_training_step_batch_end(
        self,
        model: Any,
        data_batch: dict[str, torch.Tensor],
        output_batch: dict[str, Any],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        del loss, iteration
        if not distributed.is_rank0():
            return
        video = output_batch.get("inputs")
        if video is None:
            video = output_batch.get("video")
        recons = output_batch.get("reconstructions")
        if video is None or recons is None:
            return
        video = crop_range_video_width(video, semantic_width=int(recons.shape[-1]))
        self._pending = {
            "video": video.detach().float().cpu(),
            "reconstructions": recons.detach().float().cpu(),
            "min_range": model.min_range.detach().float().cpu(),
            "max_range": model.max_range.detach().float().cpu(),
        }

    def on_training_step_end(
        self,
        model: Any,
        data_batch: dict[str, torch.Tensor],
        output_batch: dict[str, Any],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        del model, data_batch, output_batch, loss
        if not distributed.is_rank0():
            return
        if iteration < 1 or iteration % self.vis_interval != 0:
            return
        if self._pending is None:
            log.info(f"[LidarVis] Iter {iteration}: no cached batch yet")
            return

        video = self._pending["video"]
        recons = self._pending["reconstructions"]
        min_range = float(self._pending["min_range"].item())
        max_range = float(self._pending["max_range"].item())
        self._pending = None

        n = min(int(video.shape[0]), self.max_samples)
        if not (self.log_to_wandb and _HAS_WANDB and wandb is not None and getattr(wandb, "run", None) is not None):
            log.info(f"[LidarVis] Iter {iteration}: W&B is not active; skipping visualization")
            return

        # The LiDAR renderers are internal; the public release logs and returns here.
        log.info(f"[LidarVis] Iter {iteration}: LiDAR renderers are not part of the public release; skipping")
        return
