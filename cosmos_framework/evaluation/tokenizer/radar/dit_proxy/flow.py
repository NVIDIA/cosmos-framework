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

"""Rectified-flow objective and Euler sampler with the Cosmos3 conventions.

``x_t = t * noise + (1 - t) * x`` (``t = 1`` is pure noise, ``x_0``/``x_1`` naming of
``cosmos3.diffusion.rectified_flow.RectifiedFlow.get_interpolation``), velocity target ``noise - x``,
training ``t`` from Cosmos3's ``TrainTimeSampler`` (logit-normal) warped by ``shift``
(``t' = s t / (1 + (s - 1) t)``; ``RectifiedFlowTrainingConfig.shift`` default 5).

Clean-prefix conditioning: frames ``[:prefix]`` of a sample are given clean with ``t = 0`` and are
excluded from the loss; the remaining frames are noised with the sample's ``t``.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

# rectified_flow -> algorithm.loss -> flow_matching -> rectified_flow is circular on main when rectified_flow is
# imported first; importing the loss package first (as the Cosmos3 model does) resolves it. The shadow owners have no
# such cycle and no single package for algorithm.loss, so the shadow copy drops that legacy-only import.
from cosmos_framework.generation.diffusion.schedules import TrainTimeSampler  # isort: skip


def shift_time(t: torch.Tensor, shift: float) -> torch.Tensor:
    return shift * t / (1 + (shift - 1) * t)


def sample_train_time(
    batch: int, shift: float, generator: torch.Generator | None = None, distribution: str = "logitnormal"
) -> torch.Tensor:
    """``[B]`` flow times in ``[0, 1]`` exactly as Cosmos3 draws them (sampler + per-sample shift)."""
    sampler = TrainTimeSampler(distribution)
    return sampler(batch, generator=generator, shifts=torch.full((batch,), float(shift)))


def frame_times(t: torch.Tensor, prefix: torch.Tensor, frames: int) -> torch.Tensor:
    """Per-frame times ``[B, T]``: ``t[b]`` on generated frames, 0 on the first ``prefix[b]`` frames."""
    index = torch.arange(frames, device=t.device)[None, :]
    return torch.where(index < prefix.to(t.device)[:, None], torch.zeros_like(t)[:, None], t[:, None]).to(t.dtype)


def flow_loss(
    model: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    prefix: torch.Tensor,
    t: torch.Tensor,
    noise: torch.Tensor,
) -> torch.Tensor:
    """Mean squared velocity error over generated frames only. ``x`` ``[B,C,T,H,W]``, ``prefix``/``t`` ``[B]``."""
    frames = x.shape[2]
    tf = frame_times(t, prefix, frames)  # [B, T]
    tb = tf[:, None, :, None, None].to(x.dtype)
    x_t = tb * noise + (1 - tb) * x
    target = noise - x
    pred = model(x_t, tf)
    generated = (tf > 0).to(x.dtype)[:, None, :, None, None]  # t > 0 only on generated frames
    # t can be exactly 0 for a generated frame only with probability 0 under the logit-normal sampler.
    err = ((pred.float() - target.float()) ** 2) * generated
    denom = generated.sum() * x.shape[1] * x.shape[3] * x.shape[4]
    return err.sum() / denom.clamp_min(1)


def sampling_times(steps: int, shift: float) -> torch.Tensor:
    """``steps + 1`` decreasing times from 1 to 0 on the shifted schedule (FlowMatchEulerDiscreteScheduler)."""
    return shift_time(torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float64), shift)


@torch.no_grad()
def euler_sample(
    model: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    clean: torch.Tensor,
    prefix: int,
    steps: int,
    shift: float,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Generate frames ``[prefix:]`` of ``clean`` ``[B,C,T,H,W]`` given its clean first ``prefix`` frames.

    Only the prefix of ``clean`` is read. Returns the full ``[B,C,T,H,W]`` with the prefix copied through.
    """
    b, _, frames, _, _ = clean.shape
    noise = torch.randn(clean.shape, generator=generator, dtype=torch.float32).to(device=clean.device)
    x = noise.to(clean.dtype)
    keep = torch.zeros(frames, dtype=torch.bool, device=clean.device)
    keep[:prefix] = True
    keep5 = keep[None, None, :, None, None]
    prefix_t = torch.full((b,), prefix, device=clean.device)
    times = sampling_times(steps, shift)
    for current, following in zip(times[:-1], times[1:], strict=True):
        x = torch.where(keep5, clean, x)
        tf = frame_times(torch.full((b,), float(current), device=clean.device), prefix_t, frames)
        velocity = model(x, tf.to(clean.dtype))
        x = x + float(following - current) * velocity.to(x.dtype)
    return torch.where(keep5, clean, x)


# --- [v2 2026-10-23] known-frame masks (infill task) ---------------------------------------------------------------------------
# A per-sample boolean mask ``known`` [B, T] generalises the clean prefix: known frames are given clean with t = 0 and excluded
# from the loss; every other frame is generated. ``prefix`` conditioning is the special case known[:, :prefix] = True.


def alternate_mask(frames: int, known_parity: int = 0) -> torch.Tensor:
    """``[T]`` bool: frames whose index has parity ``known_parity`` are known (default 0, 2, 4, ...; generated 1, 3, 5, ...)."""
    return torch.arange(frames) % 2 == known_parity


def masked_frame_times(t: torch.Tensor, known: torch.Tensor) -> torch.Tensor:
    """Per-frame times ``[B, T]``: ``t[b]`` on generated frames, 0 on known frames."""
    known = known.to(t.device)
    return torch.where(known, torch.zeros_like(t)[:, None], t[:, None].expand(-1, known.shape[1])).to(t.dtype)


def masked_flow_loss(
    model: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    known: torch.Tensor,
    t: torch.Tensor,
    noise: torch.Tensor,
) -> torch.Tensor:
    """Mean squared velocity error over generated (not known) frames. ``known`` ``[B, T]`` bool."""
    tf = masked_frame_times(t, known)
    tb = tf[:, None, :, None, None].to(x.dtype)
    x_t = tb * noise + (1 - tb) * x
    pred = model(x_t, tf)
    generated = (~known.to(x.device)).to(x.dtype)[:, None, :, None, None]
    err = ((pred.float() - (noise - x).float()) ** 2) * generated
    denom = generated.sum() * x.shape[1] * x.shape[3] * x.shape[4]
    return err.sum() / denom.clamp_min(1)


@torch.no_grad()
def masked_euler_sample(
    model: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    clean: torch.Tensor,
    known: torch.Tensor,
    steps: int,
    shift: float,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Generate the frames of ``clean`` ``[B,C,T,H,W]`` where ``known`` ``[T]`` is False, given the known frames (only those of
    ``clean`` are read). Returns the full window with the known frames copied through."""
    b, _, frames, _, _ = clean.shape
    known = known.to(clean.device)
    x = torch.randn(clean.shape, generator=generator, dtype=torch.float32).to(device=clean.device).to(clean.dtype)
    keep5 = known[None, None, :, None, None]
    known_b = known[None].expand(b, -1)
    for current, following in zip(*(lambda s: (s[:-1], s[1:]))(sampling_times(steps, shift)), strict=True):
        x = torch.where(keep5, clean, x)
        tf = masked_frame_times(torch.full((b,), float(current), device=clean.device), known_b)
        x = x + float(following - current) * model(x, tf.to(clean.dtype)).to(x.dtype)
    return torch.where(keep5, clean, x)
