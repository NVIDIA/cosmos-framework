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

"""Radar tokenizer training executor: the objective, the training and validation steps, the optimizer
construction and the latent-stat EMA update of the split training/model.py RadarTokenizerModel (OWNERSHIP_MAP M-6.15,
in the form of the LiDAR executor of RF-024T P2). It owns no parameters: the network, the registered loss module and
the latent-stat buffers stay on RadarTokenizerPipeline under the source attribute names (RF-024T F4).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.distributed as dist

from cosmos_framework.data.tokenizer.radar.doppler_phase_plus_a import REPRESENTATION as PHASE_PLUS_A
from cosmos_framework.data.tokenizer.radar.doppler_phase_plus_a import (
    phase_to_plus_a,
    plus_a_to_phase,
    plus_a_training_diagnostics,
)
from cosmos_framework.data.tokenizer.radar.grid import MASK, NUM_CHANNELS
from cosmos_framework.trainer.executor import Executor
from cosmos_framework.trainer.pipelines.tokenizer.radar.diagnostics import reconstruction_diagnostics
from cosmos_framework.trainer.pipelines.tokenizer.radar.pipeline import RadarTokenizerPipeline


class RadarTokenizerExecutor(Executor):
    """Objective of RadarTokenizerPipeline: VAE reconstruction and validity loss and the latent-stat EMA."""

    pipeline: RadarTokenizerPipeline

    def __init__(self, pipeline: RadarTokenizerPipeline, config: Any = None) -> None:
        # The source wrapper read every setting at construction, so the settings stay on the pipeline's config.
        super().__init__(pipeline, config)

    def init_optimizer_scheduler(
        self, optimizer_config: Any, scheduler_config: Any
    ) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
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
        momentum = self.pipeline.latent_stats_ema_momentum
        self.pipeline.latent_mean.mul_(momentum).add_((1.0 - momentum) * batch_mean)
        self.pipeline.latent_std.mul_(momentum).add_((1.0 - momentum) * batch_std)

    def training_step(self, data_batch: dict[str, Any], iteration: int) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        # ``compile_start_iteration``: the network compiles itself at the first training step at or after it.
        start_compile_if_due = getattr(self.pipeline.network, "start_compile_if_due", None)
        if start_compile_if_due is not None:
            start_compile_if_due(iteration)
        video, target, valid_mask = self.pipeline._prepare_batch(data_batch)
        native_video = video
        plus_a = self.pipeline._representation == PHASE_PLUS_A
        ambiguity = data_batch.get("doppler_ambiguity")
        ambiguity_target = None
        if plus_a:
            # Channel 6 = normalised per-scan A on occupied cells; channels 0..5 unchanged.
            video = phase_to_plus_a(video, ambiguity)
            ambiguity_target = video[:, NUM_CHANNELS : NUM_CHANNELS + 1]
        device_type = video.device.type
        autocast_enabled = self.pipeline._autocast_dtype is not None and device_type == "cuda"
        with torch.autocast(device_type=device_type, dtype=self.pipeline._autocast_dtype, enabled=autocast_enabled):
            outputs = self.pipeline.network(video)
            reconstructions = outputs["reconstructions"]  # [B,6,T,H,W]
            validity_logits = outputs.get("validity_logits")
            if validity_logits is None and reconstructions.shape[1] >= NUM_CHANNELS:
                validity_logits = reconstructions[:, MASK : MASK + 1]  # [B,1,T,H,W]
            loss, metrics = self.pipeline.loss_fn(
                reconstructions=reconstructions,
                target=target,
                posteriors=outputs["posteriors"],
                valid_mask=valid_mask,
                validity_logits=validity_logits,
                **({} if ambiguity_target is None else {"ambiguity_target": ambiguity_target}),
            )
        if self.pipeline.network.training:
            # With latent_stats_exclude_noise the running stats skip the training latent noise (the DiT never sees it).
            pre_noise = getattr(self.pipeline.network, "pre_noise_latent", None)
            if pre_noise is not None:
                self.pipeline.network.pre_noise_latent = None
            self._update_latent_stats_ema(
                (outputs["latent"] if pre_noise is None else pre_noise).detach()
            )  # [B,C,T,h,w]
        loss_dict = {
            "train-video_rec/reconstruction_loss": metrics["loss_recon"],
            "train-video_rec/kl_loss": metrics["loss_kl"],
            "train-video_rec/validity_loss": metrics["loss_validity"],
            # Split the occupancy term: focal reports per-cell calibration while
            # Dice reports set overlap, and only the latter shows a collapse to
            # the all-empty grid clearly.
            "train-video_rec/validity_focal_loss": metrics["loss_validity_focal"],
            "train-video_rec/validity_dice_loss": metrics["loss_validity_dice"],
            "train-video_rec/gradient_loss": metrics["loss_gradient"],
        }
        if "loss_validity_focalbal" in metrics:
            loss_dict["train-video_rec/validity_focalbal_loss"] = metrics["loss_validity_focalbal"]
        for key, value in metrics.items():
            if key.startswith("loss_") and key.endswith("_recon") and key != "loss_recon":
                loss_dict[f"train-video_rec/{key.removeprefix('loss_')}"] = value
            elif key.startswith("hardex_"):
                # Hard-example weight statistics exist only when enabled.
                loss_dict[f"train-video_rec/debug_{key}"] = value
        # getattr: models built without __init__ (test stubs, old pickles) have no diagnostics switch.
        if getattr(self.pipeline, "loss_diagnostics", False):
            loss_dict.update(
                reconstruction_diagnostics(
                    reconstructions, valid_mask, metrics, self.pipeline.loss_fn, data_batch.get("modality")
                )
            )
        if plus_a:
            loss_dict["train-video_rec/ambiguity_channel_loss"] = metrics["loss_ambiguity_channel"]
            loss_dict.update(plus_a_training_diagnostics(reconstructions.detach(), valid_mask, ambiguity))
        # Visualization and downstream callbacks always see the native six channels.
        display = plus_a_to_phase(reconstructions.detach()) if plus_a else reconstructions.detach()
        output_batch = {
            "inputs": native_video.detach(),
            "video": native_video.detach(),
            "reconstructions": display,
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
