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

"""Tests for tokenizer latent-space metrics."""

import pytest
import torch
import torch.nn.functional as F

from cosmos_framework.evaluation.tokenizer.latent_metrics import compute_video_correlation_decay_slope

pytestmark = [pytest.mark.L1, pytest.mark.CPU]


def _reference_irepa_cds(latent: torch.Tensor, dmax: int) -> torch.Tensor:  # latent: [B,C,T,H,W], returns [B]
    """Compute CDS through the quadratic Gram-matrix formulation from iREPA."""
    batch_size, channels, latent_time, latent_height, latent_width = latent.shape
    normalized = F.normalize(latent.to(torch.float32), dim=1, eps=1e-8)  # [B,C,T,H,W]
    tokens = normalized.permute(0, 2, 3, 4, 1).reshape(
        batch_size * latent_time,
        latent_height * latent_width,
        channels,
    )  # [B*T,N,C]
    gram = torch.einsum("bnc,bmc->bnm", tokens, tokens)  # [B*T,N,N]
    rows, columns = torch.meshgrid(
        torch.arange(latent_height),
        torch.arange(latent_width),
        indexing="ij",
    )  # [H,W], [H,W]
    coordinates = torch.stack((rows.flatten(), columns.flatten()), dim=-1)  # [N,2]
    manhattan_distance = (coordinates[:, None] - coordinates[None, :]).abs().sum(dim=-1)  # [N,N]

    similarities: list[torch.Tensor] = []
    distances: list[int] = []
    for distance in range(1, dmax + 1):
        distance_mask = manhattan_distance == distance  # [N,N]
        if distance_mask.any():
            similarities.append(gram[:, distance_mask].mean(dim=-1))  # [B*T]
            distances.append(distance)

    if not similarities:
        return torch.zeros(batch_size, dtype=torch.float32)  # [B]

    similarity_by_distance = torch.stack(similarities, dim=-1)  # [B*T,K]
    distance_axis = torch.tensor(distances, dtype=similarity_by_distance.dtype)  # [K]
    centered_distance = distance_axis - distance_axis.mean()  # [K]
    denominator = centered_distance.square().sum().clamp_min(1e-12)  # []
    centered_similarity = similarity_by_distance - similarity_by_distance.mean(dim=-1, keepdim=True)  # [B*T,K]
    slope = (centered_similarity * centered_distance).sum(dim=-1) / denominator  # [B*T]
    return -slope.reshape(batch_size, latent_time).mean(dim=1)  # [B]


def test_video_cds_matches_irepa_gram_matrix_reference() -> None:
    """The memory-bounded kernel must preserve the published CDS formula."""
    generator = torch.Generator().manual_seed(1234)
    latent = torch.randn(2, 5, 3, 4, 6, generator=generator)  # [B,C,T,H,W]

    expected = _reference_irepa_cds(latent, dmax=8)  # [B]
    actual = compute_video_correlation_decay_slope(latent, dmax=8)  # [B]

    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_video_cds_returns_zero_for_one_spatial_token() -> None:
    """A one-token grid has no spatial distances and therefore zero slope."""
    latent = torch.ones(2, 4, 3, 1, 1)  # [B,C,T,H,W]

    actual = compute_video_correlation_decay_slope(latent)  # [B]

    torch.testing.assert_close(actual, torch.zeros(2))


def test_video_cds_rejects_non_video_latents() -> None:
    """CDS should fail clearly when the dense latent layout is ambiguous."""
    latent = torch.ones(2, 4, 3, 3)  # [B,C,H,W]

    try:
        compute_video_correlation_decay_slope(latent)
    except ValueError as error:
        assert "[B,C,T,H,W]" in str(error)
    else:
        raise AssertionError("Expected an invalid latent shape to raise ValueError.")
