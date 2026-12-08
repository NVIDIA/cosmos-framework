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

import torch

from cosmos_framework.contracts.inference import DiTSamplingStatePort
from cosmos_framework.generation.diffusion.solvers.unipc import FlowUniPCMultistepScheduler


def _make_generation_latents(
    self: DiTSamplingStatePort,
    batch_size: int,
    seed: int | list[int] | None,
) -> torch.Tensor:  # returns [B,C,1,H_lat,W_lat]
    resolution = self._get_resolution_int()
    latent_h = resolution // self.config.latent_downsample_factor
    latent_w = resolution // self.config.latent_downsample_factor
    latent_shape = (1, self.config.state_ch, 1, latent_h, latent_w)
    device = self.tensor_kwargs["device"] if hasattr(self, "tensor_kwargs") else "cuda"

    if isinstance(seed, list):
        if len(seed) != batch_size:
            raise ValueError(f"Expected {batch_size} seeds, got {len(seed)}.")
        latents = []
        for sample_seed in seed:
            generator = torch.Generator(device=device)
            generator.manual_seed(int(sample_seed))
            latent = torch.randn(
                latent_shape,
                generator=generator,
                device=device,
                dtype=torch.float32,
            )  # [1,C,1,H_lat,W_lat]
            latents.append(latent)
        return torch.cat(latents, dim=0)  # [B,C,1,H_lat,W_lat]

    if seed is None:
        return torch.randn(
            batch_size,
            self.config.state_ch,
            1,
            latent_h,
            latent_w,
            device=device,
            dtype=torch.float32,
        )  # [B,C,1,H_lat,W_lat]

    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))
    return torch.randn(
        batch_size,
        self.config.state_ch,
        1,
        latent_h,
        latent_w,
        generator=generator,
        device=device,
        dtype=torch.float32,
    )  # [B,C,1,H_lat,W_lat]


def _prepare_generation_class_ids(self: DiTSamplingStatePort, class_ids: list[int] | torch.Tensor) -> torch.Tensor:
    device = self.tensor_kwargs["device"] if hasattr(self, "tensor_kwargs") else "cuda"
    if isinstance(class_ids, torch.Tensor):
        prepared = class_ids.flatten().to(device=device, dtype=torch.long)  # [B]
    else:
        prepared = torch.tensor([int(class_id) for class_id in class_ids], device=device, dtype=torch.long)  # [B]
    if prepared.numel() == 0:
        raise ValueError("generate_image requires at least one class id.")
    if int(prepared.min().item()) < 0 or int(prepared.max().item()) >= self.config.num_classes:
        raise ValueError(f"class ids must be in [0, {self.config.num_classes - 1}], got {prepared.tolist()}.")
    return prepared


def _build_generation_sigmas(
    self: DiTSamplingStatePort, num_steps: int, device: torch.device | str
) -> torch.Tensor:  # returns [S+1]
    base_sigmas = torch.linspace(1.0, 0.0, num_steps + 1, device=device, dtype=torch.float32)  # [S+1]
    shift = self.config.rectified_flow_training_config.shift
    if not isinstance(shift, int):
        raise ValueError("DiTPretrainModel v1 supports only integer rectified-flow shift.")
    shift_value = torch.tensor(float(shift), device=device, dtype=torch.float32)  # []
    return shift_value * base_sigmas / (1.0 + (shift_value - 1.0) * base_sigmas)  # [S+1]


def _apply_classifier_free_guidance(
    velocity_cond: torch.Tensor,  # [B,C,1,H_lat,W_lat]
    velocity_uncond: torch.Tensor,  # [B,C,1,H_lat,W_lat]
    cfg_scale: float,
    cfg_guidance_channels: int | None,
) -> torch.Tensor:  # returns [B,C,1,H_lat,W_lat]
    if cfg_guidance_channels is None:
        return velocity_uncond + cfg_scale * (velocity_cond - velocity_uncond)  # [B,C,1,H_lat,W_lat]

    num_channels = velocity_cond.shape[1]
    if cfg_guidance_channels <= 0 or cfg_guidance_channels > num_channels:
        raise ValueError(f"cfg_guidance_channels must be in [1, {num_channels}] or None, got {cfg_guidance_channels}.")
    guided_velocity = velocity_cond.clone()  # [B,C,1,H_lat,W_lat]
    guided_velocity[:, :cfg_guidance_channels] = velocity_uncond[:, :cfg_guidance_channels] + cfg_scale * (
        velocity_cond[:, :cfg_guidance_channels] - velocity_uncond[:, :cfg_guidance_channels]
    )  # [B,N_cfg,1,H_lat,W_lat]
    return guided_velocity  # [B,C,1,H_lat,W_lat]


@torch.no_grad()
def _evaluate_velocity_at_sigma(
    self: DiTSamplingStatePort,
    latents: torch.Tensor,
    sigma: torch.Tensor,
    class_ids: torch.Tensor,
    null_class_ids: torch.Tensor,
    cfg_scale: float,
    cfg_interval_lo: float,
    cfg_interval_hi: float,
    num_train_timesteps: int,
    cfg_guidance_channels: int | None,
) -> torch.Tensor:  # returns [B,C,1,H_lat,W_lat]
    """Evaluate the RF velocity at one shifted noise level."""
    batch_size = latents.shape[0]
    device = latents.device
    sigma_value = float(sigma.item())
    apply_cfg = cfg_interval_lo <= sigma_value <= cfg_interval_hi
    timesteps = torch.full(
        (batch_size,),
        float(sigma_value * num_train_timesteps),
        device=device,
        dtype=torch.float32,
    )  # [B]
    if apply_cfg:
        model_latents = torch.cat([latents, latents], dim=0)  # [2B,C,1,H_lat,W_lat]
        model_timesteps = torch.cat([timesteps, timesteps], dim=0)  # [2B]
        model_class_ids = torch.cat([class_ids, null_class_ids], dim=0)  # [2B]
        with torch.amp.autocast(device.type, dtype=self.precision, enabled=device.type == "cuda"):
            velocity_pair = self.net(
                noisy_latents=model_latents.to(dtype=self.precision),
                timesteps=model_timesteps,
                class_ids=model_class_ids,
            )  # [2B,C,1,H_lat,W_lat]
        velocity_cond, velocity_uncond = velocity_pair.float().chunk(2, dim=0)  # [B,C,1,H_lat,W_lat] each
        return _apply_classifier_free_guidance(
            velocity_cond=velocity_cond,
            velocity_uncond=velocity_uncond,
            cfg_scale=cfg_scale,
            cfg_guidance_channels=cfg_guidance_channels,
        )  # [B,C,1,H_lat,W_lat]

    with torch.amp.autocast(device.type, dtype=self.precision, enabled=device.type == "cuda"):
        return self.net(
            noisy_latents=latents.to(dtype=self.precision),
            timesteps=timesteps,
            class_ids=class_ids,
        ).float()  # [B,C,1,H_lat,W_lat]


@torch.no_grad()
def _sample_latents_with_unipc(
    self: DiTSamplingStatePort,
    latents: torch.Tensor,  # [B,C,1,H_lat,W_lat]
    sigmas: torch.Tensor,  # [S+1]
    class_ids: torch.Tensor,  # [B]
    null_class_ids: torch.Tensor,  # [B]
    cfg_scale: float,
    cfg_interval_lo: float,
    cfg_interval_hi: float,
    num_train_timesteps: int,
    cfg_guidance_channels: int | None,
) -> torch.Tensor:  # returns [B,C,1,H_lat,W_lat]
    """Sample with the Flow-UniPC multistep solver using RF velocity predictions."""
    device = latents.device
    # The shared Euler/Heun schedule passed in `sigmas` starts at exact sigma=1.0.
    # UniPC's log-SNR update evaluates log(1 - sigma), so rebuild from the scheduler-compatible
    # max sigma to avoid the singular first step while keeping the requested step count.
    num_unipc_steps = sigmas.shape[0] - 1
    max_base_sigma = torch.tensor(
        1.0 - 1.0 / float(num_train_timesteps),
        device=device,
        dtype=torch.float32,
    )  # []
    shift = self.config.rectified_flow_training_config.shift
    if not isinstance(shift, int):
        raise ValueError("DiTPretrainModel v1 supports only integer rectified-flow shift.")
    shift_value = torch.tensor(float(shift), device=device, dtype=torch.float32)  # []
    base_sigmas = torch.linspace(max_base_sigma, 0.0, num_unipc_steps + 1, device=device, dtype=torch.float32)[
        :-1
    ]  # [S]
    custom_sigmas_tensor = shift_value * base_sigmas / (1.0 + (shift_value - 1.0) * base_sigmas)  # [S]
    custom_sigmas = custom_sigmas_tensor.detach().cpu().numpy()  # [S]
    scheduler = FlowUniPCMultistepScheduler(
        num_train_timesteps=num_train_timesteps,
        solver_order=2,
        prediction_type="flow_prediction",
        shift=1.0,
        thresholding=False,
        predict_x0=True,
        solver_type="bh2",
        lower_order_final=True,
        final_sigmas_type="zero",
    )
    scheduler.set_timesteps(
        num_inference_steps=custom_sigmas.shape[0],
        device=device,
        sigmas=custom_sigmas,
        shift=1.0,
    )
    for step_idx, timestep in enumerate(scheduler.timesteps):  # timestep: []
        sigma = scheduler.sigmas[step_idx].to(device=device, dtype=torch.float32)  # []
        velocity = _evaluate_velocity_at_sigma(
            self,
            latents,
            sigma,
            class_ids,
            null_class_ids,
            cfg_scale,
            cfg_interval_lo,
            cfg_interval_hi,
            num_train_timesteps,
            cfg_guidance_channels,
        )  # [B,C,1,H_lat,W_lat]
        latents = scheduler.step(
            model_output=velocity,
            timestep=timestep,
            sample=latents,
            return_dict=False,
        )[0].float()  # [B,C,1,H_lat,W_lat]
    return latents  # [B,C,1,H_lat,W_lat]


@torch.no_grad()
def _sample_latents_from_class_ids(
    self: DiTSamplingStatePort,
    class_ids: torch.Tensor,
    num_steps: int,
    cfg_scale: float,
    seed: int | list[int] | None,
    cfg_interval_lo: float = 0.0,
    cfg_interval_hi: float = 1.0,
    sampler: str = "euler",
    cfg_guidance_channels: int | None = None,
) -> torch.Tensor:  # returns [B,C,1,H_lat,W_lat]
    if num_steps <= 0:
        raise ValueError(f"num_steps must be positive, got {num_steps}.")
    if not 0.0 <= cfg_interval_lo <= cfg_interval_hi <= 1.0:
        raise ValueError(
            f"Expected 0 <= cfg_interval_lo <= cfg_interval_hi <= 1, got [{cfg_interval_lo}, {cfg_interval_hi}]."
        )
    if sampler not in self.SUPPORTED_SAMPLERS:
        raise ValueError(f"Unknown sampler '{sampler}'. Choose from {self.SUPPORTED_SAMPLERS}.")
    if cfg_guidance_channels is not None and cfg_guidance_channels <= 0:
        raise ValueError(f"cfg_guidance_channels must be positive or None, got {cfg_guidance_channels}.")

    self.eval()
    batch_size = class_ids.shape[0]
    latents = _make_generation_latents(self, batch_size, seed)  # [B,C,1,H_lat,W_lat]
    device = latents.device
    class_ids = class_ids.to(device=device, dtype=torch.long)  # [B]
    null_class_ids = torch.full_like(class_ids, self.config.null_class_id)  # [B]

    num_train_timesteps = self.rectified_flow_image.noise_scheduler.config.num_train_timesteps
    sigmas = _build_generation_sigmas(self, num_steps, device)  # [S+1]
    if sampler == "unipc":
        return _sample_latents_with_unipc(
            self,
            latents,
            sigmas,
            class_ids,
            null_class_ids,
            cfg_scale,
            cfg_interval_lo,
            cfg_interval_hi,
            num_train_timesteps,
            cfg_guidance_channels,
        )  # [B,C,1,H_lat,W_lat]

    for step_idx in range(num_steps):
        sigma = sigmas[step_idx]  # []
        next_sigma = sigmas[step_idx + 1]  # []
        dt = next_sigma - sigma  # []
        velocity = _evaluate_velocity_at_sigma(
            self,
            latents,
            sigma,
            class_ids,
            null_class_ids,
            cfg_scale,
            cfg_interval_lo,
            cfg_interval_hi,
            num_train_timesteps,
            cfg_guidance_channels,
        )  # [B,C,1,H_lat,W_lat]
        if sampler == "heun" and float(next_sigma.item()) > 0.0:
            latents_pred = latents + dt * velocity  # [B,C,1,H_lat,W_lat]
            velocity_corr = _evaluate_velocity_at_sigma(
                self,
                latents_pred,
                next_sigma,
                class_ids,
                null_class_ids,
                cfg_scale,
                cfg_interval_lo,
                cfg_interval_hi,
                num_train_timesteps,
                cfg_guidance_channels,
            )  # [B,C,1,H_lat,W_lat]
            velocity = 0.5 * (velocity + velocity_corr)  # [B,C,1,H_lat,W_lat]
        latents = latents + dt * velocity.float()  # [B,C,1,H_lat,W_lat]
    return latents  # [B,C,1,H_lat,W_lat]


@torch.no_grad()
def generate_image(
    self: DiTSamplingStatePort,
    class_ids: list[int] | torch.Tensor,
    num_steps: int = 50,
    cfg_scale: float = 1.0,
    seed: int | list[int] | None = None,
    cfg_interval_lo: float = 0.0,
    cfg_interval_hi: float = 1.0,
    sampler: str = "euler",
    cfg_guidance_channels: int | None = None,
) -> torch.Tensor:  # returns [B,3,H,W]
    """Generate class-conditioned images."""
    prepared_class_ids = _prepare_generation_class_ids(self, class_ids)  # [B]
    latents = _sample_latents_from_class_ids(
        self,
        prepared_class_ids,
        num_steps=num_steps,
        cfg_scale=cfg_scale,
        seed=seed,
        cfg_interval_lo=cfg_interval_lo,
        cfg_interval_hi=cfg_interval_hi,
        sampler=sampler,
        cfg_guidance_channels=cfg_guidance_channels,
    )  # [B,C,1,H_lat,W_lat]
    decoded = self.tokenizer_vision_gen.decode(latents.to(dtype=self.precision))  # [B,3,1,H,W]
    images = ((decoded.squeeze(2).float() + 1.0) / 2.0).clamp(0.0, 1.0)  # [B,3,H,W]
    return images
