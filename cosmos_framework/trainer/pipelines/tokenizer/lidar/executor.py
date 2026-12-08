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

"""LiDAR tokenizer training executor: the objective, the training and validation steps, the optimizer
construction and the latent-stat EMA update of the split training/model.py LidarTokenizerModel (OWNERSHIP_MAP
M-6.3, M-6.4). It owns no parameters: the network, the registered loss module and the latent-stat buffers stay on
LidarTokenizerPipeline under the source attribute names (RF-024T F4).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.distributed as dist

from cosmos_framework.data.tokenizer.lidar.preprocessing import crop_range_video_width
from cosmos_framework.trainer.executor import Executor
from cosmos_framework.trainer.pipelines.tokenizer.lidar.pipeline import LidarTokenizerPipeline


class LidarTokenizerExecutor(Executor):
    """Objective of LidarTokenizerPipeline: VAE reconstruction loss and the latent-stat EMA."""

    pipeline: LidarTokenizerPipeline

    def __init__(self, pipeline: LidarTokenizerPipeline, config: Any = None) -> None:
        # The source wrapper read every setting at construction, so the settings stay on the pipeline's config.
        super().__init__(pipeline, config)

    def init_optimizer_scheduler(
        self, optimizer_config: Any, scheduler_config: Any
    ) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
        # Accept either LazyCall configs or plain dicts with lr.
        if hasattr(optimizer_config, "_target_") or (
            isinstance(optimizer_config, Mapping) and "_target_" in dict(optimizer_config)
        ):
            return super().init_optimizer_scheduler(optimizer_config, scheduler_config)

        opt_dict = dict(optimizer_config) if isinstance(optimizer_config, Mapping) else {}
        lr = float(opt_dict.get("lr", 1e-4))
        betas = tuple(opt_dict.get("betas", (0.9, 0.999)))
        weight_decay = float(opt_dict.get("weight_decay", 0.0))
        eps = float(opt_dict.get("eps", 1e-8))
        params = [p for p in self.pipeline.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=lr, betas=betas, weight_decay=weight_decay, eps=eps)

        sched_dict = dict(scheduler_config) if isinstance(scheduler_config, Mapping) else {}
        warmup = int(sched_dict.get("warmup_steps", 100))
        total = int(sched_dict.get("total_steps", 10_000))
        end_lr = float(sched_dict.get("end_lr", lr * 0.1))

        def lr_lambda(step: int) -> float:
            if step < warmup:
                return float(step + 1) / float(max(warmup, 1))
            progress = min(1.0, float(step - warmup) / float(max(total - warmup, 1)))
            return (end_lr / lr) + (1.0 - end_lr / lr) * (1.0 - progress)

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        return optimizer, scheduler

    @torch.no_grad()
    def _update_latent_stats_ema(self, latent: torch.Tensor) -> None:
        if self.pipeline.latent_stats_ema_momentum <= 0:
            return
        reduce_dims = (0, 2, 3, 4)
        latent_float = latent.float()
        latent_sum = latent_float.sum(dim=reduce_dims, keepdim=True)
        latent_squared_sum = latent_float.square().sum(dim=reduce_dims, keepdim=True)
        sample_count = torch.tensor(
            latent_float.numel() // latent_float.shape[1],
            dtype=torch.float32,
            device=latent.device,
        )
        if dist.is_available() and dist.is_initialized():
            moments = torch.stack((latent_sum, latent_squared_sum))
            dist.all_reduce(moments, op=dist.ReduceOp.SUM)
            dist.all_reduce(sample_count, op=dist.ReduceOp.SUM)
            latent_sum, latent_squared_sum = moments.unbind(0)
        batch_mean = latent_sum / sample_count
        batch_var = (latent_squared_sum / sample_count - batch_mean.square()).clamp_min(0.0)
        batch_std = (batch_var + 1e-6).sqrt()
        if not bool(self.pipeline._latent_stats_initialized.item()):
            self.pipeline.latent_mean.copy_(batch_mean)
            self.pipeline.latent_std.copy_(batch_std)
            self.pipeline._latent_stats_initialized.fill_(True)
            return
        m = self.pipeline.latent_stats_ema_momentum
        self.pipeline.latent_mean.mul_(m).add_((1.0 - m) * batch_mean)
        self.pipeline.latent_std.mul_(m).add_((1.0 - m) * batch_std)

    def training_step(self, data_batch: dict[str, Any], iteration: int) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        del iteration
        video, target, valid_mask = self.pipeline._prepare_batch(data_batch)
        device_type = video.device.type
        autocast_enabled = self.pipeline._autocast_dtype is not None and device_type == "cuda"
        with torch.autocast(device_type=device_type, dtype=self.pipeline._autocast_dtype, enabled=autocast_enabled):
            outputs = self.pipeline.network(video)
            reconstructions = crop_range_video_width(
                outputs["reconstructions"],
                semantic_width=self.pipeline.semantic_width,
            )
            validity_logits = outputs.get("validity_logits")
            if validity_logits is not None:
                validity_logits = crop_range_video_width(
                    validity_logits,
                    semantic_width=self.pipeline.semantic_width,
                )
            recon_points: torch.Tensor | None = None
            target_points: torch.Tensor | None = None
            if self.pipeline.loss_fn.needs_points:
                recon_points = self.pipeline._range_to_points(reconstructions[:, :1])  # [B,T,H,W,3]
                target_points = self.pipeline._range_to_points(target[:, :1])  # [B,T,H,W,3]
            loss, metrics = self.pipeline.loss_fn(
                reconstructions=reconstructions,
                target=target,
                posteriors=outputs["posteriors"],
                valid_mask=valid_mask,
                validity_logits=validity_logits,
                recon_points=recon_points,
                target_points=target_points,
            )
        if self.pipeline.network.training:
            self._update_latent_stats_ema(outputs["latent"].detach())
        range_mae_meters = metrics["loss_range_recon"] * (self.pipeline.max_range - self.pipeline.min_range) * 0.5
        loss_dict = {
            "train-video_rec/reconstruction_loss": metrics["loss_recon"],
            "train-video_rec/range_reconstruction_loss": metrics["loss_range_recon"],
            "train-video_rec/intensity_reconstruction_loss": metrics["loss_intensity_recon"],
            "train-video_rec/range_mae_meters": range_mae_meters,
            "train-video_rec/kl_loss": metrics["loss_kl"],
            "train-video_rec/validity_loss": metrics["loss_validity"],
            "train-video_rec/point_loss": metrics["loss_point"],
            "train-video_rec/gradient_loss": metrics["loss_gradient"],
        }
        output_batch = {
            "inputs": crop_range_video_width(video, semantic_width=self.pipeline.semantic_width).detach(),
            "video": video.detach(),
            "reconstructions": reconstructions.detach(),
            "latent": outputs["latent"].detach(),
            "task_type": "video_rec",
            "loss_dict": loss_dict,
            **metrics,
        }
        return output_batch, loss

    @torch.no_grad()
    def validation_step(
        self, data_batch: dict[str, Any], iteration: int
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        was_training = self.pipeline.network.training
        self.pipeline.network.eval()
        try:
            return self.training_step(data_batch, iteration)
        finally:
            self.pipeline.network.train(was_training)
