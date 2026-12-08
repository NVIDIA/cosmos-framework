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

"""Inference coordination for jointly evaluated components with separate UniPC schedules."""

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch

from cosmos_framework.generation.diffusion.solvers.unipc import FlowUniPCMultistepScheduler
from cosmos_framework.inference.sampling.diffusion_policy import UniPCSamplerConfig
from cosmos_framework.runtime.profiling.progress_bar import progress_bar


@dataclass(frozen=True)
class ComponentSchedule:
    """Shared component shifts and the corresponding sizes in each flat sample."""

    shifts: tuple[float, ...]
    lengths: list[tuple[int, ...]]


def _check_plateau_shifts(cfg: UniPCSamplerConfig, shifts: tuple[float, ...]) -> None:
    """The plateau schedule ignores ``shift``, so per-component shifts (radar, actions) would silently collapse."""
    if cfg.validated_plateau_schedule() is not None and len(set(shifts)) > 1:
        raise ValueError(
            f"plateau_schedule does not support per-component shifts (got {shifts}); "
            "unset plateau_schedule or give every component the same shift"
        )


def _component_scheduler(
    cfg: UniPCSamplerConfig, shift: float, num_steps: int, device: torch.device
) -> FlowUniPCMultistepScheduler:
    """One component's native UniPC scheduler on the ``shift``-warped grid of ``num_steps`` base steps."""
    scheduler = FlowUniPCMultistepScheduler(
        num_train_timesteps=cfg.num_train_timesteps,
        shift=cfg.shift,
        use_dynamic_shifting=False,
    )
    scheduler.set_timesteps(num_steps, device=device, shift=shift, plateau_schedule=cfg.validated_plateau_schedule())
    return scheduler


def component_timestep_grids(
    cfg: UniPCSamplerConfig, shifts: tuple[float, ...], num_steps: int, device: torch.device
) -> list[torch.Tensor]:  # K x [num_steps]
    """The timestep grid each component steps through in :func:`sample_component_unipc`.

    Every grid warps the same ``num_steps`` base steps by its own shift, so step ``k`` is the
    same base time for every component. Callers use this to log or check the schedules.
    """
    _check_plateau_shifts(cfg, shifts)
    return [_component_scheduler(cfg, shift, num_steps, device).timesteps.clone() for shift in shifts]


@torch.no_grad()
def sample_component_unipc(
    velocity_fn: Callable[[list[torch.Tensor], list[torch.Tensor]], list[torch.Tensor]],
    noise: list[torch.Tensor],  # B x [N_i]
    *,
    cfg: UniPCSamplerConfig,
    schedule: ComponentSchedule,
    num_steps: int,
    step_callback: Callable[[int, int], None] | None = None,
) -> list[torch.Tensor]:  # B x [N_i]
    """Advance generic flat components with one joint velocity evaluation per step.

    The caller defines component boundaries and adapts the component-ordered
    timesteps (each [1,1]) to its velocity function. Each sample/component owns
    an unchanged UniPC scheduler, including its sigma grid and multistep history.
    No common-clock derivative approximation or additional model call is used.
    """
    if num_steps <= 0:
        raise ValueError("num_steps must be positive")
    if cfg.use_dynamic_shifting:
        raise ValueError("Component UniPC schedules require fixed shifts")
    if not schedule.shifts or any(not math.isfinite(value) or value <= 0 for value in schedule.shifts):
        raise ValueError("Component shifts must be positive and finite")
    _check_plateau_shifts(cfg, schedule.shifts)
    if not noise or len(noise) != len(schedule.lengths):
        raise ValueError("Component sampler sample metadata lengths differ")

    schedulers: list[list[FlowUniPCMultistepScheduler]] = []
    for sample, lengths in zip(noise, schedule.lengths, strict=True):
        if (
            sample.ndim != 1
            or len(lengths) != len(schedule.shifts)
            or any(length <= 0 for length in lengths)
            or sum(lengths) != sample.numel()
        ):
            raise ValueError("Component lengths must partition each flat sample into nonempty components")
        schedulers.append([_component_scheduler(cfg, shift, num_steps, sample.device) for shift in schedule.shifts])

    latent = noise  # B x [N_i]
    for step_index in progress_bar(range(num_steps), desc="Sampling", total=num_steps):
        if step_callback is not None:
            step_callback(step_index, num_steps)
        timesteps = [scheduler.timesteps[step_index].reshape(1, 1) for scheduler in schedulers[0]]  # K x [1,1]
        predictions = velocity_fn(latent, timesteps)  # B x [N_i]
        if len(predictions) != len(latent):
            raise ValueError("Component sampler prediction batch length differs")
        updated: list[torch.Tensor] = []
        for sample, prediction, lengths, sample_schedulers in zip(
            latent, predictions, schedule.lengths, schedulers, strict=True
        ):
            if prediction.shape != sample.shape:
                raise ValueError("Component sampler prediction shape differs from its sample")
            sample_parts = sample.split(lengths)  # K x [N_ik]
            prediction_parts = prediction.split(lengths)  # K x [N_ik]
            parts: list[torch.Tensor] = []
            for scheduler, part, velocity in zip(sample_schedulers, sample_parts, prediction_parts, strict=True):
                # Native UniPC's multistep einsums require a leading batch dimension.
                parts.append(
                    scheduler.step(
                        model_output=velocity,
                        timestep=scheduler.timesteps[step_index],
                        sample=part.unsqueeze(0),  # [1,N_ik]
                        return_dict=False,
                    )[0].squeeze(0)  # [N_ik]
                )
            updated.append(torch.cat(parts))  # [N_i]
        latent = updated  # B x [N_i]
    return latent
