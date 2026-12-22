# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Preserve the posttrain CE kernel while Reasoner owns weighting and reduction."""

import torch

from cosmos_framework.posttrain.algorithm.sft import _masked_cross_entropy


def token_cross_entropy(logits: torch.Tensor, shifted_labels: torch.Tensor, ignore_index: int) -> torch.Tensor:
    """Return FP32 losses for shifted targets, without normalizing or shifting logits."""
    valid = shifted_labels != ignore_index
    selected = _masked_cross_entropy(logits, shifted_labels, valid)
    return torch.zeros(shifted_labels.shape, device=logits.device, dtype=torch.float32).masked_scatter(valid, selected)
