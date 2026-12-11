# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class LossStatistics:
    """Detached local numerators and denominators for exact validation aggregation."""

    objective_numerator: torch.Tensor
    objective_denominator: torch.Tensor
    global_objective_denominator: torch.Tensor
    token_ce_sum: torch.Tensor
    valid_token_count: torch.Tensor
    per_sample_objective_numerator: torch.Tensor
    per_sample_objective_denominator: torch.Tensor
    per_sample_token_ce_sum: torch.Tensor
    per_sample_valid_token_count: torch.Tensor
