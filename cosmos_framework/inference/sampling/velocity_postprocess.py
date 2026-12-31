# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1


from __future__ import annotations

import dataclasses
from typing import Callable

import torch


@dataclasses.dataclass(frozen=True)
class VelocityPostprocess:
    """A velocity transform that declares its CFG branches before execution."""

    apply: Callable[[list[torch.Tensor], list[torch.Tensor], torch.Tensor, float], list[torch.Tensor]]
    cfg_branches: Callable[[torch.Tensor], tuple[str, ...]]
    """Return the CFG branch names this postprocessor will execute, in order, at timestep [B,1]."""
    check: Callable[[torch.Tensor, float], None] | None = None
    """Raise ``ValueError`` if the step at timestep [B,1] and this text guidance scale cannot run. Called before the
    step's first forward, so every rank that shares its forward collectives refuses the step together."""

    def __call__(
        self,
        velocity: list[torch.Tensor],  # list[[D]]
        noise_x: list[torch.Tensor],  # list[[D]]
        timestep: torch.Tensor,  # [B,1]
        text_guidance_scale: float,
    ) -> list[torch.Tensor]:  # list[[D]]
        return self.apply(velocity, noise_x, timestep, text_guidance_scale)
