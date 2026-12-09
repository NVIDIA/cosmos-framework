# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# -----------------------------------------------------------------------------

"""Network-space layout for the 6-channel radar/map tokenizer.

The rasterizer already writes elevation / SNR / RCS through the piecewise-linear
map in ``radar_preprocessing.md``, and sin/cos of Doppler phase natively in
``[-1, 1]``. This module only composes that tensor for the network: mask stays
``{0, 1}`` (same convention as the LiDAR tokenizer), empty cells are
don't-care, and decode zeros data channels the validity cut rejects.
"""

from __future__ import annotations

import torch

from cosmos_framework.data.tokenizer.radar.grid import MASK, NUM_CHANNELS
from cosmos_framework.model.tokenizer.lidar.validity_math import (
    DEFAULT_VALIDITY_THRESHOLD,
    resolved_validity_channel,
    validity_mask,
)

INVALID_EMPTY_VALUE = 0.0


def radar_to_network(video: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate a raster clip and return ``(network_video, valid_mask)``.

    ``video`` is ``[B,6,T,H,W]``: five data channels already in ``[-1, 1]`` plus
    a ``{0, 1}`` mask. Empty cells may hold anything; the mask is what the loss
    reads.
    """
    if video.ndim != 5 or video.shape[1] != NUM_CHANNELS:
        raise ValueError(f"Expected radar/map [B,{NUM_CHANNELS},T,H,W], got {tuple(video.shape)}")
    valid = validity_mask(video[:, MASK : MASK + 1])  # [B,1,T,H,W]
    mask = valid.to(dtype=video.dtype)  # [B,1,T,H,W]
    return video.to(dtype=video.dtype), mask  # [B,6,T,H,W], [B,1,T,H,W]


def network_to_radar_clip(
    reconstruction: torch.Tensor,
    validity: torch.Tensor,
    *,
    apply_validity_mask: bool = True,
    validity_threshold: float = DEFAULT_VALIDITY_THRESHOLD,
) -> torch.Tensor:
    """Public decode payload ``[B,6,T,H,W]`` matching the rasterizer layout.

    Channel 5 is the resolved ``{0, 1}`` mask. Data channels of rejected cells
    are zeroed, which is the empty-grid fill the rasterizer writes.
    """
    if reconstruction.ndim != 5 or reconstruction.shape[1] < NUM_CHANNELS:
        raise ValueError(f"Expected reconstruction [B,{NUM_CHANNELS},T,H,W], got {tuple(reconstruction.shape)}")
    data = reconstruction[:, :MASK].clone()  # [B,5,T,H,W]
    if apply_validity_mask:
        valid = validity_mask(validity, threshold=validity_threshold)
        fill = torch.full_like(data, INVALID_EMPTY_VALUE)
        data = torch.where(valid, data, fill)
        channel = valid.to(dtype=validity.dtype)
    else:
        channel = resolved_validity_channel(validity, should_mask=False, threshold=validity_threshold)
    return torch.cat((data, channel), dim=1)  # [B,6,T,H,W]


def data_and_mask(video: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Split a 6-channel radar tensor into data channels and mask."""
    if video.ndim == 5 and video.shape[1] == NUM_CHANNELS:
        return video[:, :MASK], video[:, MASK : MASK + 1]  # [B,5,T,H,W], [B,1,T,H,W]
    if video.ndim == 4 and video.shape[0] == NUM_CHANNELS:
        return video[:MASK], video[MASK : MASK + 1]  # [5,T,H,W], [1,T,H,W]
    raise ValueError(f"Expected a 6-channel radar tensor, got {tuple(video.shape)}")
