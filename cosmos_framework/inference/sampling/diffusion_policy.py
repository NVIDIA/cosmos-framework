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

from collections.abc import Callable
from typing import Callable as TypingCallable
from typing import List, Optional, Union

import attrs
import torch
from tqdm.auto import tqdm as progress_bar

from cosmos_framework.configs.core.config import make_freezable
from cosmos_framework.generation.diffusion.solvers.edm import (
    SolverConfig,
    differential_equation_solver,
    is_multi_step_fn_supported,
    is_runge_kutta_fn_supported,
)
from cosmos_framework.generation.diffusion.solvers.unipc import FlowUniPCMultistepScheduler
from cosmos_framework.generation.diffusion.solvers.utils import run_multiseed


@make_freezable
@attrs.define(slots=False)
class UniPCSamplerConfig:
    num_train_timesteps: int = 1000
    shift: float = 1.0
    use_dynamic_shifting: bool = False
    # ``[clean_edge, noisy_edge]`` or ``[clean_edge, noisy_edge, start_logit]`` in logit(sigma): sample on the
    # log-SNR plateau grid with continuous timesteps, ignoring ``shift``
    # (``FlowUniPCMultistepScheduler.set_timesteps(plateau_schedule=...)``). None keeps the shifted uniform grid.
    plateau_schedule: Optional[List[float]] = None

    def validated_plateau_schedule(self) -> tuple[float, ...] | None:
        if self.plateau_schedule is None:
            return None
        if len(self.plateau_schedule) not in (2, 3):
            raise ValueError(
                f"plateau_schedule needs [clean_edge, noisy_edge] or [clean_edge, noisy_edge, start_logit], "
                f"got {self.plateau_schedule}"
            )
        return tuple(float(value) for value in self.plateau_schedule)


class UniPCSampler(torch.nn.Module):
    def __init__(self, cfg: Optional[UniPCSamplerConfig] = None, tensor_kwargs: Optional[dict] = None) -> None:
        super().__init__()
        if cfg is None:
            cfg = UniPCSamplerConfig()
        self.cfg = cfg
        self.tensor_kwargs = tensor_kwargs

    @torch.no_grad()
    def forward(
        self,
        velocity_fn: Callable,
        noise: torch.Tensor | list[torch.Tensor],
        num_steps: int = 35,
        shift: float | None = None,
        seed: int | list[int] | None = None,
        step_callback: Callable[[int, int], None] | None = None,
    ) -> torch.Tensor | list[torch.Tensor]:
        """Run the UniPC multi-step sampling loop.

        ``noise`` and ``seed`` must both be single values or both be lists
        (of the same length).  When lists are provided, each element
        corresponds to one independent sample with its own RNG generator
        and scheduler; the return value is then a list of denoised tensors.
        When single values are provided, a single tensor is returned.

        Args:
            velocity_fn: ``velocity_fn(noise=..., timestep=...) -> velocity``.
            noise: Initial noise.  Either a single ``torch.Tensor`` of shape
                ``(C, T, H, W)`` or a ``list[torch.Tensor]`` where each
                element has shape ``(C, T, H, W)``.
            seed: RNG seed.  Either a single ``int`` or a ``list[int]`` with
                the same length as ``noise``.
            num_steps: Number of denoising steps.
            shift: Flow-matching shift factor.  Defaults to ``self.cfg.shift``.

        Returns:
            Denoised sample(s).  A single ``torch.Tensor`` when ``noise`` is a
            tensor, or a ``list[torch.Tensor]`` when ``noise`` is a list.
        """
        if shift is None:
            shift = self.cfg.shift
        assert isinstance(shift, float), "Shift must be a float"

        def _init_sample_scheduler(seed: int | None) -> tuple[torch.Generator, FlowUniPCMultistepScheduler]:
            seed_g = torch.Generator(device=self.tensor_kwargs["device"])
            if seed is not None:
                seed_g.manual_seed(seed)
            sample_scheduler = FlowUniPCMultistepScheduler(
                num_train_timesteps=self.cfg.num_train_timesteps,
                shift=self.cfg.shift,
                use_dynamic_shifting=self.cfg.use_dynamic_shifting,
            )
            sample_scheduler.set_timesteps(
                num_steps,
                device=self.tensor_kwargs["device"],
                shift=shift,
                plateau_schedule=self.cfg.validated_plateau_schedule(),
            )
            return seed_g, sample_scheduler

        seed_g, sample_scheduler = run_multiseed(_init_sample_scheduler, seed=seed)

        timesteps = sample_scheduler[0].timesteps if isinstance(sample_scheduler, list) else sample_scheduler.timesteps
        latent = noise

        for step_index, timestep in enumerate(progress_bar(timesteps, desc="Sampling", total=len(timesteps))):
            if step_callback is not None:
                step_callback(step_index, len(timesteps))
            velocity_pred = velocity_fn(latent, timestep.reshape(1, 1))

            def _scheduler_step(
                seed_g: torch.Generator,
                sample_scheduler: FlowUniPCMultistepScheduler,
                velocity_pred: torch.Tensor,
                latent: torch.Tensor,
            ) -> torch.Tensor:
                # multistep_uni_p_bh_update and multistep_uni_c_bh_update both use einsum patterns
                # like "k,bkc...->bc...", which expect the tensor to have at least shape
                # [B, C, ...] — where b is the batch dimension. Therefore, we need to unsqueeze
                # the latent tensor to [B, C, ...] before passing it to the scheduler.
                return sample_scheduler.step(
                    model_output=velocity_pred,
                    timestep=timestep,
                    sample=latent.unsqueeze(0),
                    return_dict=False,
                    generator=seed_g,
                )[0].squeeze(0)

            latent = run_multiseed(
                _scheduler_step,
                seed_g=seed_g,
                sample_scheduler=sample_scheduler,
                velocity_pred=velocity_pred,
                latent=latent,
            )

        return latent


@make_freezable
@attrs.define(slots=False)
class SolverTimestampConfig:
    nfe: int = 50
    t_min: float = 0.002
    t_max: float = 80.0
    order: float = 7.0
    is_forward: bool = False  # whether generate forward or backward timestamps


@make_freezable
@attrs.define(slots=False)
class EDMSamplerConfig:
    solver: SolverConfig = attrs.field(factory=SolverConfig)
    timestamps: SolverTimestampConfig = attrs.field(factory=SolverTimestampConfig)
    sample_clean: bool = True  # whether run one last step to generate clean image
    convert_sigmas_to_rf: bool = True  # whether convert sigmas to RF sigmas


def get_rev_ts(
    t_min: float, t_max: float, num_steps: int, ts_order: Union[int, float], is_forward: bool = False
) -> torch.Tensor:
    """
    Generate a sequence of reverse time steps.

    Args:
        t_min (float): The minimum time value.
        t_max (float): The maximum time value.
        num_steps (int): The number of time steps to generate.
        ts_order (Union[int, float]): The order of the time step progression.
        is_forward (bool, optional): If True, returns the sequence in forward order. Defaults to False.

    Returns:
        torch.Tensor: A tensor containing the generated time steps in reverse or forward order.

    Raises:
        ValueError: If `t_min` is not less than `t_max`.
        TypeError: If `ts_order` is not an integer or float.
    """
    if t_min >= t_max:
        raise ValueError("t_min must be less than t_max")

    if not isinstance(ts_order, (int, float)):
        raise TypeError("ts_order must be an integer or float")

    step_indices = torch.arange(num_steps + 1, dtype=torch.float64)  # [num_steps+1]
    time_steps = (
        t_max ** (1 / ts_order) + step_indices / num_steps * (t_min ** (1 / ts_order) - t_max ** (1 / ts_order))
    ) ** ts_order  # [num_steps+1]

    if is_forward:
        return time_steps.flip(dims=(0,))  # [num_steps+1]

    return time_steps  # [num_steps+1]


class EDMSampler(torch.nn.Module):
    def __init__(self, cfg: Optional[EDMSamplerConfig] = None):
        super().__init__()
        if cfg is None:
            cfg = EDMSamplerConfig()
        self.cfg = cfg

    @torch.no_grad()
    def forward(
        self,
        x0_fn: TypingCallable,
        x_sigma_max: torch.Tensor,  # [B,StateShape]
        num_steps: int = 35,
        sigma_min: float = 0.002,
        sigma_max: float = 80,
        rho: float = 7,
        S_churn: float = 0,
        S_min: float = 0,
        S_max: float = float("inf"),
        S_noise: float = 1,
        solver_option: str = "2ab",
        step_callback: Optional[TypingCallable[[int, int], None]] = None,
    ) -> torch.Tensor:  # [B,StateShape]
        in_dtype = x_sigma_max.dtype

        def float64_x0_fn(x_B_StateShape: torch.Tensor, t_B: torch.Tensor) -> torch.Tensor:
            return x0_fn(x_B_StateShape.to(in_dtype), t_B.to(in_dtype)).to(torch.float64)

        is_multistep = is_multi_step_fn_supported(solver_option)
        is_rk = is_runge_kutta_fn_supported(solver_option)
        assert is_multistep or is_rk, f"Only support multistep or Runge-Kutta method, got {solver_option}"

        solver_cfg = SolverConfig(
            s_churn=S_churn,
            s_t_max=S_max,
            s_t_min=S_min,
            s_noise=S_noise,
            is_multi=is_multistep,
            rk=solver_option,
            multistep=solver_option,
        )
        timestamps_cfg = SolverTimestampConfig(nfe=num_steps, t_min=sigma_min, t_max=sigma_max, order=rho)
        sampler_cfg = EDMSamplerConfig(solver=solver_cfg, timestamps=timestamps_cfg, sample_clean=True)

        return self._forward_impl(float64_x0_fn, x_sigma_max, sampler_cfg, step_callback=step_callback).to(in_dtype)

    @torch.no_grad()
    def _forward_impl(
        self,
        denoiser_fn: TypingCallable[[torch.Tensor, torch.Tensor], torch.Tensor],
        noisy_input_B_StateShape: torch.Tensor,
        sampler_cfg: Optional[EDMSamplerConfig] = None,
        callback_fns: Optional[List[TypingCallable]] = None,
        step_callback: Optional[TypingCallable[[int, int], None]] = None,
    ) -> torch.Tensor:
        """
        Internal implementation of the forward pass.

        Args:
            denoiser_fn: Function to denoise the input.
            noisy_input_B_StateShape: Input tensor with noise.
            sampler_cfg: Configuration for the sampler.
            callback_fns: List of callback functions to be called during sampling.
            step_callback: Optional callback invoked once per denoising step,
                before that step's model evaluation(s), as
                ``step_callback(step_index, num_steps)``.

        Returns:
            torch.Tensor: Denoised output tensor.
        """
        sampler_cfg = self.cfg if sampler_cfg is None else sampler_cfg
        solver_order = 1 if sampler_cfg.solver.is_multi else int(sampler_cfg.solver.rk[0])
        num_timestamps = sampler_cfg.timestamps.nfe // solver_order

        sigmas_L = get_rev_ts(
            sampler_cfg.timestamps.t_min, sampler_cfg.timestamps.t_max, num_timestamps, sampler_cfg.timestamps.order
        ).to(noisy_input_B_StateShape.device)  # [L]

        if self.cfg.convert_sigmas_to_rf:
            sigmas_L = sigmas_L / (1 + sigmas_L)  # [L]

        denoised_output = differential_equation_solver(
            denoiser_fn, sigmas_L, sampler_cfg.solver, callback_fns=callback_fns, step_callback=step_callback
        )(noisy_input_B_StateShape)  # [B,StateShape]

        if sampler_cfg.sample_clean:
            # Override denoised_output with fully denoised version
            ones = torch.ones(
                denoised_output.size(0), device=denoised_output.device, dtype=denoised_output.dtype
            )  # [B]
            denoised_output = denoiser_fn(denoised_output, sigmas_L[-1] * ones)  # [B,StateShape]

        return denoised_output  # [B,StateShape]
