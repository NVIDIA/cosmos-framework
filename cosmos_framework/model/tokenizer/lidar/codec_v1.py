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

"""LiDAR V1 codec defaults, architecture math and encode/decode methods.

Construction, checkpoint loading and credentials belong to the runtime manifest
``LidarTokenizerV1Interface``, which inherits these methods unchanged.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from cosmos_framework.model.tokenizer.lidar.normalization import (
    metric_lidar_to_network,
    network_lidar_to_metric_clip,
)
from cosmos_framework.model.tokenizer.lidar.range_math import INVALID_NORMALIZED_VALUE
from cosmos_framework.model.tokenizer.lidar.validity_math import (
    resolved_validity_channel,
    validate_validity_threshold,
    validity_probability,
)

# =============================================================================
# Defaults (3-channel range + intensity + mask tokenizer)
# =============================================================================

DEFAULT_EXPERIMENT_NAME = "lidar_tokenizer_v1"
DEFAULT_INPUT_RESOLUTION = (128, 3600)  # (H, W) native range-map width
DEFAULT_LATENT_SPATIAL = (16, 225)  # H/8, W/16
DEFAULT_SPATIAL_COMPRESSION = (8, 16)  # (H, W)
DEFAULT_IN_CHANNELS = 3  # range, intensity, mask
DEFAULT_OUT_CHANNELS = 3  # range, intensity, mask (mask channel trained as logits)
DEFAULT_LATENT_CH = 128

# Spatial: patch 2x4 + 2 merges -> 8x16. Temporal: no downsample -> 1x.
DEFAULT_NETWORK_CONFIG: dict[str, Any] = {
    "resolution": list(DEFAULT_INPUT_RESOLUTION),
    "in_channels": DEFAULT_IN_CHANNELS,
    "out_channels": DEFAULT_OUT_CHANNELS,
    "z_dim": DEFAULT_LATENT_CH,
    "base_channels": 128,
    "patch_size": [2, 4],
    "window_size": [5, 45],
    "depths": [3, 3, 3],
    "num_heads": [4, 4, 8],
    "dilation": [1, 1, 1],
    "temporal_downsample": [False, False],
    "temporal_upsample": [False, False],
    "mlp_ratio": 3.0,
    "mapping_depth": 2,
    "positional_embedding": "learnable_embedding",
    "formulation": "VAE",
    # Mask is already channel 2 of the input tensor (not derived inside encode).
    # Reconstructed as output channel 2 (logits); no extra validity head.
    "mask_as_input": False,
    "bottleneck_3d": True,
    "bottleneck_3d_max_t": 32,
    "bottleneck_3d_causal_time": True,
    "bottleneck_3d_rope": True,
}


def infer_lidar_compression(network_config: Mapping[str, Any]) -> tuple[tuple[int, int], int]:
    """Infer ``((height, width), time)`` compression from a TransformerVAE config."""
    patch_size = tuple(int(value) for value in network_config["patch_size"])
    depths = tuple(network_config["depths"])
    temporal_downsample = tuple(bool(value) for value in network_config["temporal_downsample"])
    if len(patch_size) != 2 or any(value <= 0 for value in patch_size):
        raise ValueError(f"patch_size must contain two positive values, got {patch_size}")
    if not depths:
        raise ValueError("depths must contain at least one level")
    expected_merges = len(depths) - 1
    if len(temporal_downsample) != expected_merges:
        raise ValueError(
            "temporal_downsample must have one entry per encoder merge, got "
            f"{len(temporal_downsample)} entries for {len(depths)} levels"
        )
    spatial_merge_factor = 2**expected_merges
    spatial = (patch_size[0] * spatial_merge_factor, patch_size[1] * spatial_merge_factor)
    temporal = 2 ** sum(temporal_downsample)
    return spatial, temporal


class LidarTokenizerV1Adapter:
    """V1 LiDAR encode/decode, streaming, validity and bookkeeping methods."""

    # -------------------------------------------------------------------------
    # Encode / decode
    # -------------------------------------------------------------------------

    def reset_dtype(self) -> None:
        self.model.to(device=self.device, dtype=self.dtype)
        self.latent_mean = self.latent_mean.to(device=self.device, dtype=self.dtype)
        self.latent_std = self.latent_std.to(device=self.device, dtype=self.dtype)

    @torch.inference_mode()
    def encode(self, state: torch.Tensor) -> torch.Tensor:
        """Encode metric range, unit intensity, and mask to normalized latents."""
        if self.streaming_chunk_frames is not None:
            return self.encode_streaming(state, chunk_frames=self.streaming_chunk_frames)
        state = state.to(device=self.device, dtype=self.dtype)
        normalized, _ = metric_lidar_to_network(state, min_range=self.min_range, max_range=self.max_range)
        return self.encode_normalized(normalized)

    @torch.inference_mode()
    def encode_normalized(self, state: torch.Tensor) -> torch.Tensor:
        """Encode legacy normalized ``[B,3,T,H,W]`` tensors."""
        if (
            state.ndim != 5
            or state.shape[1] != DEFAULT_IN_CHANNELS
            or tuple(state.shape[-2:]) != self._input_resolution
        ):
            raise ValueError(
                f"Expected [B,{DEFAULT_IN_CHANNELS},T,"
                f"{self._input_resolution[0]},{self._input_resolution[1]}], "
                f"got {tuple(state.shape)}"
            )

        state = state.to(device=self.device, dtype=self.dtype)
        sample, (posterior_mean, _) = self.model.encode(state)
        latent = sample if self.sample_posterior else posterior_mean
        latent = latent.to(dtype=self.dtype)

        return (latent - self.latent_mean) / self.latent_std

    @torch.inference_mode()
    def encode_streaming(self, state: torch.Tensor, *, chunk_frames: int | None = None) -> torch.Tensor:
        """Chunked metric-input encode for long videos."""
        state = state.to(device=self.device, dtype=self.dtype)
        normalized, _ = metric_lidar_to_network(state, min_range=self.min_range, max_range=self.max_range)
        return self.encode_streaming_normalized(normalized, chunk_frames=chunk_frames)

    @torch.inference_mode()
    def encode_streaming_normalized(self, state: torch.Tensor, *, chunk_frames: int | None = None) -> torch.Tensor:
        """Chunked encode for legacy normalized tensors."""
        if (
            state.ndim != 5
            or state.shape[1] != DEFAULT_IN_CHANNELS
            or tuple(state.shape[-2:]) != self._input_resolution
        ):
            raise ValueError(
                f"Expected [B,{DEFAULT_IN_CHANNELS},T,"
                f"{self._input_resolution[0]},{self._input_resolution[1]}], "
                f"got {tuple(state.shape)}"
            )
        chunk = self.pixel_chunk_duration if chunk_frames is None else int(chunk_frames)
        state = state.to(device=self.device, dtype=self.dtype)
        latent = self.model.encode_streaming(
            state,
            chunk_frames=chunk,
            context_frames=self.streaming_context_frames,
            sample_posterior=self.sample_posterior,
        )
        return (latent.to(dtype=self.dtype) - self.latent_mean) / self.latent_std

    def _resolve_validity_threshold(self, override: float | None) -> float:
        """Per-call probability cut, falling back to the configured one."""
        return self.validity_threshold if override is None else validate_validity_threshold(override)

    def _split_decode_output(self, output: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Split decoder output into data(+mask logits) and sigmoid validity."""
        if output.shape[1] < 3:
            raise ValueError(f"Expected >=3 decode channels, got {tuple(output.shape)}")
        validity = validity_probability(output[:, 2:3].to(dtype=output.dtype))
        return output, validity

    @torch.inference_mode()
    def decode_normalized(
        self,
        latent: torch.Tensor,
        *,
        return_validity: bool = False,
        apply_mask: bool | None = None,
        validity_threshold: float | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        """Decode to the legacy normalized range/intensity representation."""
        if latent.ndim != 5 or latent.shape[1] != self.latent_ch:
            raise ValueError(f"Expected [B,{self.latent_ch},T,H,W], got {tuple(latent.shape)}")

        latent = latent.to(device=self.device, dtype=self.dtype)
        denormalized = latent * self.latent_std + self.latent_mean

        # Align decode crop target with this latent's T (1x temporal compression).
        self.model._input_T = int(latent.shape[2])
        output = self.model.decode(denormalized, return_validity=False)
        output, validity = self._split_decode_output(output)

        should_mask = self.apply_validity_mask if apply_mask is None else apply_mask
        threshold = self._resolve_validity_threshold(validity_threshold)
        output = output.clone()
        if should_mask:
            output[:, :2] = output[:, :2].masked_fill(validity < threshold, INVALID_NORMALIZED_VALUE)
        output[:, 2:3] = resolved_validity_channel(validity, should_mask=should_mask, threshold=threshold)

        if return_validity:
            return output, validity
        return output

    @torch.inference_mode()
    def decode(
        self,
        latent: torch.Tensor,
        *,
        return_validity: bool = False,
        apply_mask: bool | None = None,
        validity_threshold: float | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        """Decode to metric range, unit intensity, and resolved mask."""
        if self.streaming_chunk_frames is not None:
            return self.decode_streaming(
                latent,
                chunk_frames=self.streaming_chunk_frames,
                return_validity=return_validity,
                apply_mask=apply_mask,
                validity_threshold=validity_threshold,
            )
        normalized, validity = self.decode_normalized(latent, return_validity=True, apply_mask=False)
        assert validity is not None
        should_mask = self.apply_validity_mask if apply_mask is None else apply_mask
        threshold = self._resolve_validity_threshold(validity_threshold)
        output = network_lidar_to_metric_clip(
            normalized,
            validity,
            min_range=self.min_range,
            max_range=self.max_range,
            apply_validity_mask=should_mask,
            validity_threshold=threshold,
        )
        if return_validity:
            return output, validity
        return output

    @torch.inference_mode()
    def decode_streaming_normalized(
        self,
        latent: torch.Tensor,
        *,
        chunk_frames: int | None = None,
        return_validity: bool = False,
        apply_mask: bool | None = None,
        validity_threshold: float | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        """Chunked decode to the legacy normalized representation."""
        if latent.ndim != 5 or latent.shape[1] != self.latent_ch:
            raise ValueError(f"Expected [B,{self.latent_ch},T,H,W], got {tuple(latent.shape)}")
        chunk = self.latent_chunk_duration if chunk_frames is None else int(chunk_frames)
        latent = latent.to(device=self.device, dtype=self.dtype)
        denormalized = latent * self.latent_std + self.latent_mean
        self.model._input_T = int(latent.shape[2])
        output = self.model.decode_streaming(
            denormalized,
            chunk_frames=chunk,
            context_frames=self.streaming_context_frames,
            return_validity=False,
        )
        output, validity = self._split_decode_output(output)
        should_mask = self.apply_validity_mask if apply_mask is None else apply_mask
        threshold = self._resolve_validity_threshold(validity_threshold)
        output = output.clone()
        if should_mask:
            output[:, :2] = output[:, :2].masked_fill(validity < threshold, INVALID_NORMALIZED_VALUE)
        output[:, 2:3] = resolved_validity_channel(validity, should_mask=should_mask, threshold=threshold)
        if return_validity:
            return output, validity
        return output

    @torch.inference_mode()
    def decode_streaming(
        self,
        latent: torch.Tensor,
        *,
        chunk_frames: int | None = None,
        return_validity: bool = False,
        apply_mask: bool | None = None,
        validity_threshold: float | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        """Chunked decode to metric range, unit intensity, and resolved mask."""
        normalized, validity = self.decode_streaming_normalized(
            latent,
            chunk_frames=chunk_frames,
            return_validity=True,
            apply_mask=False,
        )
        assert validity is not None
        should_mask = self.apply_validity_mask if apply_mask is None else apply_mask
        threshold = self._resolve_validity_threshold(validity_threshold)
        output = network_lidar_to_metric_clip(
            normalized,
            validity,
            min_range=self.min_range,
            max_range=self.max_range,
            apply_validity_mask=should_mask,
            validity_threshold=threshold,
        )
        if return_validity:
            return output, validity
        return output

    # -------------------------------------------------------------------------
    # Frame / compression bookkeeping
    # -------------------------------------------------------------------------

    def get_latent_num_frames(self, num_pixel_frames: int) -> int:
        return num_pixel_frames

    def get_pixel_num_frames(self, num_latent_frames: int, **kwargs: Any) -> int:
        del kwargs
        return num_latent_frames

    @property
    def spatial_compression_factor(self) -> int:
        """Height compression (interface API is a single int). Prefer :meth:`spatial_compression`."""
        return self._spatial_compression_factor

    @property
    def spatial_compression(self) -> tuple[int, int]:
        """``(H, W)`` spatial compression factors (8, 16)."""
        return self._spatial_compression

    @property
    def temporal_compression_factor(self) -> int:
        return self._temporal_compression_factor

    @property
    def spatial_resolution(self) -> int:
        return self._input_resolution[0]

    @property
    def input_resolution(self) -> tuple[int, int]:
        return self._input_resolution

    @property
    def latent_spatial(self) -> tuple[int, int]:
        return self._latent_spatial

    @property
    def pixel_chunk_duration(self) -> int:
        return self._pixel_chunk_duration

    @property
    def latent_chunk_duration(self) -> int:
        return self._pixel_chunk_duration

    @property
    def latent_ch(self) -> int:
        return DEFAULT_LATENT_CH

    @property
    def name(self) -> str:
        return DEFAULT_EXPERIMENT_NAME
