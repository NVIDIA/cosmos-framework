# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Pytest fixtures and resource-selection policy for cosmos3 tokenizer tests."""

from __future__ import annotations

import pytest
import torch


@pytest.fixture
def device():
    """Return available device (CUDA if available, else CPU)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture
def sample_sparse_tensor(device):
    """Create a sample SparseTensor for testing.

    Creates a sparse tensor with 2 batches:
        - Batch 0: 8 points (2x2x2 grid)
        - Batch 1: 4 points (2x2x1 grid)

    Coords format: [batch, t, h, w, z] (5 columns)
    """
    from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import SparseTensor

    # Batch 0: 8 points in a 2x2x2 grid
    # Format: [batch, t, h, w, z]
    coords0 = torch.tensor(
        [
            [0, 0, 0, 0, 0],
            [0, 0, 0, 1, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 1, 1, 0],
            [0, 1, 0, 0, 0],
            [0, 1, 0, 1, 0],
            [0, 1, 1, 0, 0],
            [0, 1, 1, 1, 0],
        ],
        dtype=torch.int32,
        device=device,
    )

    # Batch 1: 4 points in a 2x2x1 grid
    coords1 = torch.tensor(
        [
            [1, 0, 0, 0, 0],
            [1, 0, 1, 0, 0],
            [1, 1, 0, 0, 0],
            [1, 1, 1, 0, 0],
        ],
        dtype=torch.int32,
        device=device,
    )

    coords = torch.cat([coords0, coords1], dim=0)

    # Features: 16 channels
    num_channels = 16
    feats = torch.randn(coords.shape[0], num_channels, device=device)

    return SparseTensor(feats, coords)
