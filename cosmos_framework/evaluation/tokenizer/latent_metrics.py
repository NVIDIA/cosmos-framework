# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Metrics for the spatial structure of tokenizer latent representations."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _overlap_slices(size: int, offset: int) -> tuple[slice, slice]:
    """Return aligned source and target slices for one signed offset."""
    if offset >= 0:
        return slice(0, size - offset), slice(offset, size)
    return slice(-offset, size), slice(0, size + offset)


@torch.no_grad()
def compute_video_correlation_decay_slope(
    latent: torch.Tensor,  # [B,C,T,H,W]
    *,
    dmax: int = 8,
    eps: float = 1e-8,
) -> torch.Tensor:  # [B]
    """Compute video-weighted spatial Correlation-Decay Slope (CDS).

    CDS fits a line to mean cosine similarity versus 2D Manhattan distance and
    returns the negative slope. It is computed independently on every latent
    time slice, then averaged across time to produce one score per video. The
    signed-offset implementation is mathematically equivalent to selecting
    distance bands from a full token Gram matrix while avoiding its quadratic
    memory cost.

    Args:
        latent: Normalized posterior-mean latent in ``[B,C,T,H,W]`` layout.
        dmax: Maximum 2D Manhattan distance included in the line fit.
        eps: Epsilon used when normalizing each spatial token over channels.

    Returns:
        One CDS value per input video in a tensor of shape ``[B]``.
    """
    if latent.ndim != 5:
        raise ValueError(f"Expected latent with shape [B,C,T,H,W], got {tuple(latent.shape)}.")
    if dmax <= 0:
        raise ValueError(f"dmax must be positive, got {dmax}.")
    if eps <= 0:
        raise ValueError(f"eps must be positive, got {eps}.")

    batch_size, _, latent_time, latent_height, latent_width = latent.shape
    if batch_size == 0 or latent_time == 0:
        raise ValueError(f"CDS requires a nonempty batch and time axis, got {tuple(latent.shape)}.")

    maximum_distance = latent_height + latent_width - 2
    effective_dmax = min(dmax, maximum_distance)
    if effective_dmax <= 0:
        return torch.zeros(batch_size, device=latent.device, dtype=torch.float32)  # [B]

    normalized = F.normalize(latent.to(torch.float32), dim=1, eps=eps)  # [B,C,T,H,W]
    distance_similarities: list[torch.Tensor] = []
    distances: list[int] = []

    for distance in range(1, effective_dmax + 1):
        similarity_sum = torch.zeros(
            (batch_size, latent_time),
            device=normalized.device,
            dtype=normalized.dtype,
        )  # [B,T]
        pair_count = 0
        for height_offset in range(-distance, distance + 1):
            width_magnitude = distance - abs(height_offset)
            width_offsets = (0,) if width_magnitude == 0 else (-width_magnitude, width_magnitude)
            for width_offset in width_offsets:
                if abs(height_offset) >= latent_height or abs(width_offset) >= latent_width:
                    continue
                source_height, target_height = _overlap_slices(latent_height, height_offset)
                source_width, target_width = _overlap_slices(latent_width, width_offset)
                source = normalized[:, :, :, source_height, source_width]  # [B,C,T,H',W']
                target = normalized[:, :, :, target_height, target_width]  # [B,C,T,H',W']
                pair_similarities = (source * target).sum(dim=1)  # [B,T,H',W']
                similarity_sum = similarity_sum + pair_similarities.sum(dim=(-2, -1))  # [B,T]
                pair_count += pair_similarities.shape[-2] * pair_similarities.shape[-1]

        if pair_count > 0:
            distance_similarities.append(similarity_sum / pair_count)  # [B,T]
            distances.append(distance)

    if not distance_similarities:
        return torch.zeros(batch_size, device=latent.device, dtype=torch.float32)  # [B]

    similarities = torch.stack(distance_similarities, dim=-1)  # [B,T,K]
    distance_axis = torch.tensor(distances, device=latent.device, dtype=similarities.dtype)  # [K]
    centered_distance = distance_axis - distance_axis.mean()  # [K]
    denominator = centered_distance.square().sum().clamp_min(1e-12)  # []
    centered_similarities = similarities - similarities.mean(dim=-1, keepdim=True)  # [B,T,K]
    slopes = (centered_similarities * centered_distance).sum(dim=-1) / denominator  # [B,T]
    return -slopes.mean(dim=1)  # [B]


__all__ = [
    "compute_video_correlation_decay_slope",
]
