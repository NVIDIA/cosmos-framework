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

"""Latent-denoising noise interpolation (source ``uniae/models/latent_denoising.py``).

The latent-normalization checkpoint loader of the same source module stays pending on the
UniAE checkpoint identity owner (M-5.5).
"""

import torch


def interpolate_latent_noise(
    clean_latent: torch.Tensor,  # [N,C]
    noise: torch.Tensor,  # [N,C]
    corruption_level: torch.Tensor,  # [B]
    batch_indices: torch.Tensor,  # [N]
) -> torch.Tensor:  # returns [N,C]
    """Interpolate normalized clean latents toward Gaussian noise."""
    if clean_latent.shape != noise.shape:
        raise ValueError(
            f"clean_latent and noise must have identical shapes, got {clean_latent.shape} and {noise.shape}."
        )
    if clean_latent.ndim != 2:
        raise ValueError(f"clean_latent must have shape [N,C], got {tuple(clean_latent.shape)}.")
    if corruption_level.ndim != 1:
        raise ValueError(f"corruption_level must have shape [B], got {tuple(corruption_level.shape)}.")
    if batch_indices.ndim != 1 or batch_indices.shape[0] != clean_latent.shape[0]:
        raise ValueError(f"batch_indices must have shape ({clean_latent.shape[0]},), got {tuple(batch_indices.shape)}.")
    if batch_indices.numel() > 0:
        min_batch_index = int(batch_indices.min())
        max_batch_index = int(batch_indices.max())
        if min_batch_index < 0 or max_batch_index >= corruption_level.shape[0]:
            raise ValueError("batch_indices contains a sample index outside the corruption-level batch.")

    token_level = corruption_level.index_select(0, batch_indices).to(dtype=clean_latent.dtype)[:, None]  # [N,1]
    return (1.0 - token_level) * clean_latent + token_level * noise  # [N,C]
