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

from collections.abc import Mapping
from typing import Any

import torch

from cosmos_framework.model.tokenizer.visual.uniae.frame_math import (
    get_uniae_latent_num_frames,
    get_uniae_latent_temporal_positions,
    get_uniae_pixel_num_frames,
    normalize_resolution_int_mapping,
)


def initialize_noncausal_metadata(
    self: Any,
    *,
    device: str,
    chunk_size: int | Mapping[str, int],
    pad_frames: int,
    encode_chunk_batch_size: int | Mapping[str, int],
    dtype: torch.dtype,
    z_dim: int,
    pixel_trim: bool,
) -> dict[str, int]:
    if torch.device(device).type == "meta":
        raise ValueError("UniAEVAE requires a concrete CPU or CUDA device; device='meta' is not supported.")
    chunk_size = normalize_resolution_int_mapping(chunk_size, name="chunk_size")
    if any(chunk_frames % 4 != 0 for chunk_frames in chunk_size.values()):
        raise ValueError("chunk_size values must be multiples of 4.")
    if any(chunk_frames <= 2 * pad_frames for chunk_frames in chunk_size.values()):
        raise ValueError(f"chunk_size values must be greater than 2 * pad_frames, got {chunk_size=} and {pad_frames=}.")
    encode_chunk_batch_size = normalize_resolution_int_mapping(
        encode_chunk_batch_size,
        name="encode_chunk_batch_size",
        default_keys=chunk_size.keys(),
        required_keys=chunk_size.keys(),
    )
    if any(batch_size < 1 for batch_size in encode_chunk_batch_size.values()):
        raise ValueError("encode_chunk_batch_size values must be >= 1.")
    self.chunk_size = chunk_size
    self.encode_chunk_batch_size = encode_chunk_batch_size
    self.dtype = dtype
    self.device = device
    self.z_dim = z_dim
    self._pad_frames = pad_frames
    self._pixel_trim = pixel_trim
    self._spatial_compression_factor = 16
    self._temporal_compression_factor = 4
    return chunk_size


def set_noncausal_latent_stats(self: Any, *, mean: torch.Tensor, inv_std: torch.Tensor, z_dim: int) -> None:
    self._latent_mean = mean.view(1, z_dim, 1, 1, 1)  # [1,C,1,1,1]
    self._latent_inv_std = inv_std.view(1, z_dim, 1, 1, 1)  # [1,C,1,1,1]


def validate_noncausal_compression(*, spatial_compression_factor: int, temporal_compression_factor: int) -> None:
    if spatial_compression_factor != 16:
        raise ValueError(f"UniAEVAEInterface requires spatial_compression_factor=16, got {spatial_compression_factor}.")
    if temporal_compression_factor != 4:
        raise ValueError(
            f"UniAEVAEInterface requires temporal_compression_factor=4, got {temporal_compression_factor}."
        )


def initialize_noncausal_interface_metadata(
    self: Any,
    *,
    causal: bool,
    spatial_compression_factor: int,
    temporal_compression_factor: int,
    encode_chunk_frames: int | Mapping[str, int],
    pad_frames: int,
    encode_chunk_batch_size: int | Mapping[str, int],
) -> None:
    self._causal = causal
    assert not self._causal, "UniAEVAEInterface is a non-causal tokenizer; causal must be False."
    self._spatial_compression_factor = spatial_compression_factor
    self._temporal_compression_factor = temporal_compression_factor
    encode_chunk_frames = normalize_resolution_int_mapping(encode_chunk_frames, name="encode_chunk_frames")
    if any(chunk_frames % temporal_compression_factor != 0 for chunk_frames in encode_chunk_frames.values()):
        raise ValueError("encode_chunk_frames values must be multiples of temporal_compression_factor.")
    if any(chunk_frames <= 2 * pad_frames for chunk_frames in encode_chunk_frames.values()):
        raise ValueError(
            f"encode_chunk_frames values must be greater than 2 * pad_frames, "
            f"got {encode_chunk_frames=} and {pad_frames=}."
        )
    self.encode_chunk_frames = encode_chunk_frames
    encode_chunk_batch_size = normalize_resolution_int_mapping(
        encode_chunk_batch_size,
        name="encode_chunk_batch_size",
        default_keys=encode_chunk_frames.keys(),
        required_keys=encode_chunk_frames.keys(),
    )
    if any(batch_size < 1 for batch_size in encode_chunk_batch_size.values()):
        raise ValueError("encode_chunk_batch_size values must be >= 1.")
    self.encode_chunk_batch_size = encode_chunk_batch_size
    # unused parameter
    self.use_streaming_encode = False


def normalize_noncausal_moments(self: Any, *, moments: torch.Tensor) -> torch.Tensor:
    # Take mean for deterministic encoding; convert to [B, z_dim, T_p, H_p, W_p]
    mean, _ = moments.chunk(2, dim=-1)
    latent = mean.permute(0, 4, 1, 2, 3).contiguous()
    # Normalize per-channel: (z - mean) * inv_std
    latent = (latent - self._latent_mean) * self._latent_inv_std
    return latent


def prepare_noncausal_latent(self: Any, *, latent: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # Denormalize per-channel: z / inv_std + mean
    latent = latent / self._latent_inv_std + self._latent_mean
    # Convert to channels-last [B, T_p, H_p, W_p, z_dim]
    latent_cl = latent.permute(0, 2, 3, 4, 1).contiguous().to(dtype=self.dtype)
    return (latent, latent_cl)


def finish_noncausal_decode(*, decoded: torch.Tensor) -> torch.Tensor:
    # Convert to [B, C, T, H, W] and clamp
    video = decoded.permute(0, 4, 1, 2, 3).contiguous()
    return video.clamp(-1, 1).float()


def count_param(self: Any) -> int:
    return sum(p.numel() for p in self.dense_runtime.parameters())


def get_latent_num_frames(self: Any, num_pixel_frames: int, resolution: str | None = None) -> int:
    return get_uniae_latent_num_frames(
        num_pixel_frames,
        self.chunk_size,
        pad_frames=self._pad_frames,
        temporal_compression_factor=self._temporal_compression_factor,
        resolution=resolution,
        missing_resolution_message=(
            f"resolution must be provided when UniAE uses mixed encode_chunk_frames; got chunk_size={self.chunk_size}."
        ),
        invalid_frame_message_prefix="UniAE frame count is not valid for noncausal chunking",
    )


def get_pixel_num_frames(self: Any, num_latent_frames: int, resolution: str | None = None) -> int:
    return get_uniae_pixel_num_frames(
        num_latent_frames,
        self.chunk_size,
        pad_frames=self._pad_frames,
        temporal_compression_factor=self._temporal_compression_factor,
        resolution=resolution,
        missing_resolution_message=(
            f"resolution must be provided when UniAE uses mixed encode_chunk_frames; got chunk_size={self.chunk_size}."
        ),
    )


# fmt: off
def get_latent_temporal_positions(self: Any, num_pixel_frames: int, resolution: str | None=None, num_latent_frames: int | None=None) -> torch.Tensor:
    """Return UniAE latent temporal coordinates in source-frame / tcf units.

        UniAE keeps noncausal padded boundary latents. Those latents should not be
        assigned uniformly increasing temporal IDs, because each latent summarizes
        the right edge of its padded temporal patch.
        """
    positions = get_uniae_latent_temporal_positions(
        num_pixel_frames,
        self.chunk_size,
        pad_frames=self._pad_frames,
        temporal_compression_factor=self._temporal_compression_factor,
        resolution=resolution,
        missing_resolution_message=(
            f"resolution must be provided when UniAE uses mixed encode_chunk_frames; got chunk_size={self.chunk_size}."
        ),
        num_latent_frames=num_latent_frames,
    )
    return torch.tensor(positions, dtype=torch.float32)  # [T_latent]
# fmt: on


def interface_reset_dtype(self: Any) -> None:
    pass


def interface_encode(self: Any, state: torch.Tensor) -> torch.Tensor:
    return self.vae.encode(state)


def interface_decode(self: Any, latent: torch.Tensor) -> torch.Tensor:
    return self.vae.decode(latent)


def interface_get_latent_num_frames(self: Any, num_pixel_frames: int, resolution: str | None = None) -> int:
    return self.vae.get_latent_num_frames(num_pixel_frames, resolution=resolution)


def interface_get_pixel_num_frames(self: Any, num_latent_frames: int, resolution: str | None = None) -> int:
    return self.vae.get_pixel_num_frames(num_latent_frames, resolution=resolution)


def interface_get_latent_temporal_positions(
    self: Any, num_pixel_frames: int, resolution: str | None = None, num_latent_frames: int | None = None
) -> torch.Tensor:
    return self.vae.get_latent_temporal_positions(
        num_pixel_frames=num_pixel_frames,
        resolution=resolution,
        num_latent_frames=num_latent_frames,
    )


def interface_spatial_compression_factor(self: Any) -> int:
    return self._spatial_compression_factor


def interface_temporal_compression_factor(self: Any) -> int:
    return self._temporal_compression_factor


def interface_spatial_resolution(self: Any) -> Any:
    raise NotImplementedError(
        "spatial_resolution is deprecated for UniAEVAEInterface (resolution is input-dependent). "
        "Will be removed in a future MR."
    )


def interface_pixel_chunk_duration(self: Any) -> Any:
    raise NotImplementedError(
        "pixel_chunk_duration is deprecated for UniAEVAEInterface (chunk size is resolution-dependent). "
        "Use encode_chunk_frames[res_key] directly. Will be removed in a future MR."
    )


def interface_latent_chunk_duration(self: Any) -> Any:
    raise NotImplementedError(
        "latent_chunk_duration is deprecated for UniAEVAEInterface (chunk size is resolution-dependent). "
        "Use encode_chunk_frames[res_key] // temporal_compression_factor. Will be removed in a future MR."
    )


def interface_pad_frames(self: Any) -> int:
    return self.vae._pad_frames


def interface_latent_ch(self: Any) -> int:
    return self.vae.z_dim
