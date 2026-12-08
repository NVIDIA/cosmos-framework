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

"""LiDAR tokenizer training pipeline: the registered TransformerVAE, loss module and latent-stat buffers.

The state owner of the split training/model.py LidarTokenizerModel (OWNERSHIP_MAP M-6.3); its objective, steps and
optimizer construction are LidarTokenizerExecutor's (executor.py, M-6.4).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from cosmos_framework.checkpoint.tokenizer_lidar import warm_start_network
from cosmos_framework.configs.core import instantiate
from cosmos_framework.data.tokenizer.lidar.preprocessing import network_range_to_metric
from cosmos_framework.data.tokenizer.lidar.range_projection import LidarRangeProjectionConfig
from cosmos_framework.model.tokenizer.lidar.geometry import pandar128_ray_directions
from cosmos_framework.model.tokenizer.lidar.normalization import metric_lidar_to_network
from cosmos_framework.runtime.io import easy_io
from cosmos_framework.runtime.io.tokenizer.lidar_paths import s3_backend_args
from cosmos_framework.runtime.logging import log
from cosmos_framework.runtime.manifests.lidar_tokenizer_v1 import DEFAULT_LATENT_CH, TransformerVAE
from cosmos_framework.trainer.optimization.ema import PowerEMATracker
from cosmos_framework.trainer.pipelines.base import PipelineBase
from cosmos_framework.trainer.pipelines.tokenizer.lidar.config import LidarTokenizerModelConfig
from cosmos_framework.trainer.pipelines.tokenizer.lidar.loss import LidarVAELoss


class LidarTokenizerPipeline(PipelineBase):
    """Trainable LiDAR tokenizer: TransformerVAE + LidarVAELoss."""

    def __init__(self, config: LidarTokenizerModelConfig | Mapping[str, Any] | None = None) -> None:
        super().__init__()
        if config is None:
            config = LidarTokenizerModelConfig()
        elif isinstance(config, Mapping):
            config_values = dict(config)
            range_projection = config_values.get("range_projection")
            if isinstance(range_projection, Mapping):
                config_values["range_projection"] = LidarRangeProjectionConfig.from_dict(range_projection)
            config = LidarTokenizerModelConfig(**config_values)
        self.config = config
        self.ema = None
        self.range_projection = config.range_projection
        self.semantic_width = self.range_projection.semantic_width

        network_kwargs = dict(config.network)
        network_kwargs["freeze_encoder"] = bool(config.freeze_encoder)
        self.network = TransformerVAE(**network_kwargs)
        if config.init_from_checkpoint:
            report = warm_start_network(
                self.network,
                config.init_from_checkpoint,
                backend_args=s3_backend_args(),
            )
            log.info(
                f"Warm started the network from {config.init_from_checkpoint}: "
                f"{len(report['copied'])} tensors copied, "
                f"{len(report['resized'])} resampled across azimuth {report['resized']}, "
                f"{len(report['skipped'])} incompatible {report['skipped']}, "
                f"{len(report['missing'])} absent from the checkpoint {report['missing']}"
            )
        self.loss_fn: LidarVAELoss = config.loss if isinstance(config.loss, LidarVAELoss) else instantiate(config.loss)

        z_dim = int(network_kwargs.get("z_dim", DEFAULT_LATENT_CH))
        self.latent_stats_ema_momentum = float(config.latent_stats_ema_momentum)
        self.register_buffer("latent_mean", torch.zeros(1, z_dim, 1, 1, 1), persistent=True)
        self.register_buffer("latent_std", torch.ones(1, z_dim, 1, 1, 1), persistent=True)
        self.register_buffer("_latent_stats_initialized", torch.tensor(False, dtype=torch.bool), persistent=True)
        min_range = torch.tensor(self.range_projection.min_range_m)  # []
        self.register_buffer("min_range", min_range, persistent=True)
        max_range = torch.tensor(self.range_projection.max_range_m)  # []
        self.register_buffer("max_range", max_range, persistent=True)
        if self.loss_fn.needs_points:
            ray_directions = torch.from_numpy(
                pandar128_ray_directions(range_projection=self.range_projection)
            )  # [H,W,3]
            self.register_buffer("ray_directions", ray_directions[None, None], persistent=False)  # [1,1,H,W,3]

        precision = str(config.precision).lower()
        if precision in {"bf16", "bfloat16"}:
            self._autocast_dtype = torch.bfloat16
        elif precision in {"fp16", "float16"}:
            self._autocast_dtype = torch.float16
        else:
            self._autocast_dtype = None

        # Built last, and after the warm start in particular: the tracker clones
        # the trainable parameters it finds once and never revisits that set, so
        # a parameter created later would be missing from the average and one
        # created earlier would seed it with the values the warm start then
        # overwrote. ``EMAModelCallback`` drives the updates from there, so a
        # recipe that enables this must also register that callback.
        #
        # Power EMA, matching the DiT trainer, rather than a fixed decay: its
        # averaging window is a constant fraction of the steps taken, roughly
        # ``iteration / 7.9`` at rate 0.1, so it tracks the weights while they
        # improve quickly and only smooths once progress flattens. A fixed
        # ``beta`` cannot do both -- V1.2 ran at 0.9999, whose window is 10k
        # steps from the first update and whose seed decays only as
        # ``beta ** iteration`` (37% of the warm start still present at 10k,
        # 5% at 30k), and its average scored worse than the live weights at
        # every checkpoint of that 64k run. Here the seed's weight is the
        # telescoping ``(iteration + 1) ** -7.9``, which is gone by step 10.
        if config.ema.enabled:
            self.ema = PowerEMATracker(self, s=config.ema.s)

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        """Load latent-stat initialization state, including legacy checkpoints."""
        state_dict.setdefault(f"{prefix}min_range", self.min_range.detach().clone())
        state_dict.setdefault(f"{prefix}max_range", self.max_range.detach().clone())
        initialized_key = f"{prefix}_latent_stats_initialized"
        if initialized_key not in state_dict:
            mean_key = f"{prefix}latent_mean"
            std_key = f"{prefix}latent_std"
            # Older checkpoints predate the persistent flag. If their latent
            # buffers are present, preserve them as an initialized EMA instead
            # of replacing them with statistics from the first resumed batch.
            if mean_key in state_dict and std_key in state_dict:
                state_dict[initialized_key] = torch.tensor(True, dtype=torch.bool)
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def _prepare_batch(self, data_batch: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        video = data_batch["video"]
        if video.ndim != 5 or video.shape[1] != 3:
            raise ValueError(f"Expected video [B,3,T,H,W], got {tuple(video.shape)}")
        target = data_batch.get("target", video[:, :2])
        valid_mask = data_batch.get("valid_mask", video[:, 2:3])
        device = next(self.parameters()).device
        video = video.to(device=device, non_blocking=True)
        target = target.to(device=device, non_blocking=True)
        valid_mask = valid_mask.to(device=device, non_blocking=True)
        normalized_video, _ = metric_lidar_to_network(
            video,
            min_range=self.min_range,
            max_range=self.max_range,
        )
        normalized_target, normalized_valid = metric_lidar_to_network(
            torch.cat((target, valid_mask), dim=1),
            min_range=self.min_range,
            max_range=self.max_range,
        )
        return normalized_video, normalized_target[:, :2], normalized_valid

    def _range_to_points(self, normalized_range: torch.Tensor) -> torch.Tensor:
        """Unproject a normalized range channel ``[B,1,T,H,W]`` to metric XYZ ``[B,T,H,W,3]``.

        Rays outside the sensor's metric band collapse to the origin. A
        prediction that overshoots is first clamped back to the band edge and
        then dropped, so it cannot drag the point loss toward a range the
        tokenizer could never have encoded. The same rule applies to the target,
        which parks its dropped rays at the near edge.

        Held in float32 regardless of the autocast dtype: at 100 m, float16
        steps in ~6 cm, which is the scale of the residual this term exists to
        resolve.
        """
        metric = network_range_to_metric(
            normalized_range[:, 0].float(),  # [B,T,H,W]
            min_range=self.min_range,
            max_range=self.max_range,
        )  # [B,T,H,W]
        inside = (metric > self.min_range) & (metric < self.max_range)  # [B,T,H,W]
        depth = torch.where(inside, metric, torch.zeros_like(metric))  # [B,T,H,W]
        return self.ray_directions * depth[..., None]  # [B,T,H,W,3]

    @torch.inference_mode()
    def forward(self, video: torch.Tensor) -> dict[str, torch.Tensor]:
        normalized, _ = metric_lidar_to_network(
            video.to(device=next(self.parameters()).device),
            min_range=self.min_range,
            max_range=self.max_range,
        )
        return self.network(normalized)

    def export_latent_stats(self, path: str | Path) -> None:
        payload = {
            "mean": self.latent_mean.detach().float().cpu().reshape(-1),
            "std": self.latent_std.detach().float().cpu().reshape(-1),
            "min_range": float(self.min_range.item()),
            "max_range": float(self.max_range.item()),
        }
        if "://" in str(path):
            easy_io.dump(payload, str(path), file_format="pt")
        else:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(payload, path)
