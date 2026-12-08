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

"""Runtime preflight shared by Cosmos3 high-resolution inference entry points."""

import math
from collections.abc import Mapping
from typing import Any

from cosmos_framework.data.sequence_packing.common.modality import compute_text_split_length
from cosmos_framework.runtime.manifests.wan2pt2 import Wan2pt2VAEInterface


def compute_high_resolution_vision_tokens(
    size: tuple[int, int],
    *,
    num_frames: int,
    spatial_compression_factor: int,
    temporal_compression_factor: int,
    patch_spatial: int,
) -> int:
    """Return the Generator-tower visual-token count for a width-by-height target."""
    factors = (num_frames, spatial_compression_factor, temporal_compression_factor, patch_spatial)
    if any(value <= 0 for value in factors):
        raise ValueError(f"High-resolution token-count inputs must be positive, got {factors}.")
    width, height = size
    if height % spatial_compression_factor or width % spatial_compression_factor:
        raise ValueError(
            f"High-resolution size {width}x{height} must be divisible by the VAE spatial compression factor "
            f"{spatial_compression_factor}."
        )
    latent_frames = 1 + (num_frames - 1) // temporal_compression_factor
    latent_height = height // spatial_compression_factor
    latent_width = width // spatial_compression_factor
    return latent_frames * math.ceil(latent_height / patch_spatial) * math.ceil(latent_width / patch_spatial)


def validate_high_resolution_tokenizer_route(model: Any, *, tokenizer_resolution: str) -> Wan2pt2VAEInterface:
    """Validate and return the high-resolution vision tokenizer route."""
    tokenizer = model.tokenizer_vision_gen
    if not isinstance(tokenizer, Wan2pt2VAEInterface):
        raise ValueError("High-resolution output requires the Wan2.2 vision tokenizer.")
    encode_chunk_frames = tokenizer.encode_chunk_frames
    if not isinstance(encode_chunk_frames, Mapping) or tokenizer_resolution not in encode_chunk_frames:
        raise ValueError(f"High-resolution tokenizer route {tokenizer_resolution!r} is not available at runtime.")
    return tokenizer


def validate_high_resolution_runtime(
    model: Any,
    *,
    tokenizer_resolution: str,
    num_vision_tokens: int,
) -> int:
    """Validate the tokenizer route and packed-token lower bound before allocation."""
    validate_high_resolution_tokenizer_route(model, tokenizer_resolution=tokenizer_resolution)

    minimum_packed_tokens = num_vision_tokens + compute_text_split_length(
        0,
        model.llm_special_tokens,
        has_generation=True,
    )
    if model._derive_include_end_of_generation_token():
        minimum_packed_tokens += 1
    max_packed_tokens = model.config.max_num_tokens_after_packing
    if max_packed_tokens >= 0 and minimum_packed_tokens > max_packed_tokens:
        raise ValueError(
            f"High-resolution output requires at least {minimum_packed_tokens} packed tokens, "
            f"which exceeds max_num_tokens_after_packing={max_packed_tokens}."
        )
    return minimum_packed_tokens
