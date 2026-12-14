# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Shared timestep schedules for interactive configs."""


def _apply_timestep_shift(timestep: float, shift: float) -> float:
    return shift * timestep / (1 + (shift - 1) * timestep)


def get_t_list(shift: int, num_steps: int = 4) -> list[float]:
    """Return shifted uniform timesteps for distilled rollout schedules."""
    if num_steps <= 0:
        raise ValueError(f"num_steps must be positive, got {num_steps}")
    if shift <= 0:
        raise ValueError(f"shift must be positive, got {shift}")
    return [_apply_timestep_shift((num_steps - step_idx) / num_steps, float(shift)) for step_idx in range(num_steps)]
