# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""FSDP-safe aggregate gradient monitoring for native post-training."""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist

from cosmos_framework.posttrain.callbacks.base import Callback


def _local_tensor(tensor: torch.Tensor) -> torch.Tensor:  # tensor: [*], returns [*local]
    to_local = getattr(tensor, "to_local", None)
    return to_local() if callable(to_local) else tensor  # [*local]


class GradientMonitorCallback(Callback):
    """Attach rank-identical trainable-parameter and gradient statistics."""

    def __init__(self, every_n: int = 1) -> None:
        if isinstance(every_n, bool) or not isinstance(every_n, int) or every_n < 1:
            raise ValueError(f"gradient monitor every_n must be a positive integer, got {every_n!r}")
        self.every_n = every_n

    def on_before_optimizer_step(self, trainer: Any, metrics: dict[str, Any]) -> None:
        step = int(trainer.iteration()) + 1
        if step % self.every_n:
            return

        model = trainer.model.net
        device = trainer.device
        # [parameter squared sum, parameter count, gradient squared sum,
        #  gradient count, gradient nonzero count]
        local_sums = torch.zeros(5, device=device, dtype=torch.float32)  # [5]
        local_maxima = torch.zeros(2, device=device, dtype=torch.float32)  # [2]
        for parameter in model.parameters():
            if not parameter.requires_grad or parameter.grad is None:
                continue
            parameter_local = _local_tensor(parameter.detach()).reshape(-1)  # [P_local]
            gradient_local = _local_tensor(parameter.grad.detach()).reshape(-1)  # [P_local]
            parameter_fp32 = parameter_local.float()  # [P_local]
            gradient_fp32 = gradient_local.float()  # [P_local]
            local_sums[0] += parameter_fp32.square().sum()  # []
            local_sums[1] += parameter_fp32.numel()
            local_sums[2] += gradient_fp32.square().sum()  # []
            local_sums[3] += gradient_fp32.numel()
            local_sums[4] += torch.count_nonzero(gradient_fp32)  # []
            if parameter_fp32.numel():
                local_maxima[0] = torch.maximum(local_maxima[0], parameter_fp32.abs().max())  # []
            if gradient_fp32.numel():
                local_maxima[1] = torch.maximum(local_maxima[1], gradient_fp32.abs().max())  # []

        if dist.is_initialized() and dist.get_world_size() > 1:
            dist.all_reduce(local_sums, op=dist.ReduceOp.SUM)
            dist.all_reduce(local_maxima, op=dist.ReduceOp.MAX)
        if local_sums[1] <= 0 or local_sums[3] <= 0:
            raise RuntimeError("gradient monitor found no trainable parameters with gradients")

        parameter_rms = torch.sqrt(local_sums[0] / local_sums[1])  # []
        gradient_rms = torch.sqrt(local_sums[2] / local_sums[3])  # []
        metrics["train/gradient_monitor/parameter_rms"] = float(parameter_rms)
        metrics["train/gradient_monitor/parameter_abs_max"] = float(local_maxima[0])
        metrics["train/gradient_monitor/gradient_rms"] = float(gradient_rms)
        metrics["train/gradient_monitor/gradient_abs_max"] = float(local_maxima[1])
        metrics["train/gradient_monitor/gradient_nonzero_fraction"] = float(local_sums[4] / local_sums[3])
        metrics["train/gradient_monitor/gradient_to_parameter_rms"] = float(
            gradient_rms / parameter_rms.clamp_min(torch.finfo(torch.float32).tiny)  # []
        )


__all__ = ["GradientMonitorCallback"]
