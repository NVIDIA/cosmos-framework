# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Language NFT's binary token kernel, independent of rollout and model ownership.

Reference: NVlabs/NFT b358faeb691391b500bfdabe667f9450aab6e70f,
dp_actor.py:322-375 (normalize=1, neg_weight=1). The negative floor is
straight-through: a zero loss value does NOT imply a zero derivative.
"""

import torch

REFERENCE_REVISION = "b358faeb691391b500bfdabe667f9450aab6e70f"


def token_loss(
    current: torch.Tensor,
    behavior: torch.Tensor,
    rewards: torch.Tensor,
    success_rates: torch.Tensor,
) -> torch.Tensor:
    """Return unreduced losses [N] for selected completion tokens of mixed groups.

    All arguments are aligned one-dimensional vectors. Rewards and group rates
    are frozen reward-stage facts, never advantages or microbatch statistics.
    Degenerate groups are rejected: collection must use the bounded mixed-group
    gate. Masking, normalization, and distributed reduction belong to the caller.
    """
    values = (current, behavior, rewards, success_rates)
    if current.dtype not in (torch.float32, torch.float64) or any(value.dtype != current.dtype for value in values):
        raise ValueError("language NFT requires a shared float32 or float64 logprob dtype")
    if current.ndim != 1 or any(value.shape != current.shape for value in values):
        raise ValueError("language NFT requires aligned [N] token vectors")
    if any(not value.is_floating_point() or not bool(torch.isfinite(value).all()) for value in values):
        raise ValueError("language NFT requires finite floating-point inputs")
    if any(value.device != current.device for value in values):
        raise ValueError("language NFT token vectors must share a device")
    if not bool(((rewards == 0) | (rewards == 1)).all()):
        raise ValueError("language NFT rewards must be exactly binary")
    if not bool(((success_rates > 0) & (success_rates < 1)).all()):
        raise ValueError("language NFT requires frozen success rates of strictly mixed groups")
    ratio = (current - behavior.detach()).clamp(max=10).exp()  # [N]
    p = success_rates.detach().clamp(0.02, 0.98)  # [N]
    negative_ratio = (1 - p * ratio) / (1 - p)  # [N]
    negative = negative_ratio + (negative_ratio.clamp(min=1) - negative_ratio).detach()  # [N]
    # The reference's zero positive floor is inert for exp except underflow. Fail
    # closed instead of accepting inf/NaN gradients from an underflowed ratio.
    if not bool((ratio > 0).all()):
        raise ValueError("language NFT likelihood ratio underflow")
    r = rewards.detach()  # [N]
    return -(1 - p) * (r * ratio.log() + (1 - r) * negative.log())  # [N]
