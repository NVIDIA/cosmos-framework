# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Flow matching on packed target tokens, with optional reference tokens after the target."""

import torch
import torch.nn.functional as F


def flow_inputs(clean: torch.Tensor, noise: torch.Tensor, sigma: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """clean/noise [B,N,C], sigma [B,1,1]; return noisy target and velocity [B,N,C]."""
    return (1 - sigma) * clean + sigma * noise, noise - clean  # [B,N,C], [B,N,C]


def target_loss(prediction: torch.Tensor, velocity: torch.Tensor) -> torch.Tensor:
    """prediction [B,Ntarget+Nreferences,C], velocity [B,Ntarget,C]; return scalar loss."""
    return F.mse_loss(prediction[:, : velocity.shape[1]].float(), velocity.float())  # []
