# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""FireRed LoRA warmup-cosine learning-rate schedule (moved from models/image_editing/firered_lora.py, OWNERSHIP_MAP M-1.54)."""

import math
from functools import partial

import torch


def learning_rate_factor(step: int, warmup: int, total: int, minimum_factor: float = 0.0) -> float:
    if warmup < 1 or total <= warmup:
        raise ValueError("Require 0 < warmup < total steps")
    if not 0.0 <= minimum_factor <= 1.0:
        raise ValueError("Require 0 <= minimum_factor <= 1")
    if step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, (step - warmup) / (total - warmup))
    return minimum_factor + (1 - minimum_factor) * 0.5 * (1 + math.cos(math.pi * progress))


def build_scheduler(
    optimizer: torch.optim.Optimizer, warmup: int, total: int, minimum_factor: float = 0.0
) -> torch.optim.lr_scheduler.LambdaLR:
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, partial(learning_rate_factor, warmup=warmup, total=total, minimum_factor=minimum_factor)
    )
