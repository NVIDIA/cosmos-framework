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

"""LiDAR V0 codec defaults and encode/decode methods.

Construction, checkpoint loading and credentials belong to the runtime manifest
``LidarTokenizerV0Interface``, which inherits these methods unchanged.
"""

from __future__ import annotations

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
# Defaults (must match the published 16x checkpoint)
# =============================================================================

DEFAULT_EXPERIMENT_NAME = "lidar_tokenizer_v0"
DEFAULT_INPUT_RESOLUTION = (128, 1024)  # (H, W)
DEFAULT_LATENT_CH = 128

# Spatial: patch 2x2 + 3 merges -> 16x. Temporal: no downsample -> 1x.
DEFAULT_NETWORK_CONFIG: dict[str, Any] = {
    "resolution": list(DEFAULT_INPUT_RESOLUTION),
    "in_channels": 2,  # range + derived validity mask (concatenated in encode)
    "out_channels": 1,  # reconstructed range
    "z_dim": DEFAULT_LATENT_CH,
    "base_channels": 128,
    "patch_size": [2, 2],
    "window_size": [5, 45],
    "depths": [3, 3, 3, 3],
    "num_heads": [4, 4, 8, 8],
    "dilation": [1, 1, 1, 1],
    "temporal_downsample": [False, False, False],
    "temporal_upsample": [False, False, False],
    "mlp_ratio": 3.0,
    "mapping_depth": 2,
    "positional_embedding": "learnable_embedding",
    "formulation": "VAE",
    "mask_as_input": True,
    "predict_validity": True,
    "bottleneck_3d": True,
    "bottleneck_3d_max_t": 32,
    "bottleneck_3d_causal_time": True,
    "bottleneck_3d_rope": True,
}


class LidarTokenizerV0Adapter:
    """V0 LiDAR encode/decode, streaming, validity and bookkeeping methods."""

    # -------------------------------------------------------------------------
    # Encode / decode
    # -------------------------------------------------------------------------

    def _resolve_validity_threshold(self, override: float | None) -> float:
        """Per-call probability cut, falling back to the configured one."""
        return self.validity_threshold if override is None else validate_validity_threshold(override)

    def _range_channel(self, state: torch.Tensor) -> torch.Tensor:
        """Take the V0 range channel, ignoring an empty intensity slot if present."""
        if state.ndim != 5 or state.shape[1] not in (1, 2) or tuple(state.shape[-2:]) != DEFAULT_INPUT_RESOLUTION:
            raise ValueError(f"Expected [B,1|2,T,128,1024], got {tuple(state.shape)}")
        return state[:, :1]

    def _prepare_encoder_input(self, state: torch.Tensor) -> torch.Tensor:
        """Map a public clip to the V0 network's range+mask input.

        Three-channel metric clips use the same range/intensity/mask normalization
        as V1; only the frozen 2-channel network is V0-specific, so intensity is
        dropped after that shared step. Legacy 1- or 2-channel clips are already
        normalized and keep the range-sentinel mask the V0 checkpoint trained with.
        """
        if state.ndim != 5 or tuple(state.shape[-2:]) != DEFAULT_INPUT_RESOLUTION:
            raise ValueError(f"Expected [B,C,T,128,1024], got {tuple(state.shape)}")
        state = state.to(device=self.device, dtype=self.dtype)
        if state.shape[1] == 3:
            normalized, valid = metric_lidar_to_network(
                state,
                min_range=self.min_range,
                max_range=self.max_range,
            )  # normalized: [B,3,T,H,W] range+intensity+mask in network space
            # Intensity is mapped by the shared step, then dropped: the frozen V0 net is range+mask.
            return torch.cat((normalized[:, :1], valid.to(dtype=state.dtype)), dim=1)  # [B,2,T,H,W]
        if state.shape[1] not in (1, 2):
            raise ValueError(f"Expected [B,1|2|3,T,128,1024], got {tuple(state.shape)}")
        range_ch = self._range_channel(state)  # [B,1,T,H,W]
        threshold = self.model.mask_input_min_value + self.model.mask_input_eps
        valid = (range_ch > threshold).to(state.dtype)  # [B,1,T,H,W]
        return torch.cat((range_ch, valid), dim=1)  # [B,2,T,H,W]

    def reset_dtype(self) -> None:
        self.model.to(device=self.device, dtype=self.dtype)
        self.latent_mean = self.latent_mean.to(device=self.device, dtype=self.dtype)
        self.latent_std = self.latent_std.to(device=self.device, dtype=self.dtype)

    @torch.inference_mode()
    def encode(self, state: torch.Tensor) -> torch.Tensor:
        """Encode ``[B,1|2|3,T,128,1024]`` range video to ``[B,128,T,8,64]`` latents."""
        if self.streaming_chunk_frames is not None:
            return self.encode_streaming(state, chunk_frames=self.streaming_chunk_frames)
        model_input = self._prepare_encoder_input(state)  # [B,2,T,H,W]

        sample, (posterior_mean, _) = self.model.encode(model_input)
        latent = sample if self.sample_posterior else posterior_mean
        latent = latent.to(dtype=self.dtype)

        return (latent - self.latent_mean) / self.latent_std

    @torch.inference_mode()
    def encode_streaming(self, state: torch.Tensor, *, chunk_frames: int | None = None) -> torch.Tensor:
        """WAN-style chunked encode for long videos (default chunk = pixel_chunk_duration)."""
        model_input = self._prepare_encoder_input(state)  # [B,2,T,H,W]
        chunk = self.pixel_chunk_duration if chunk_frames is None else int(chunk_frames)
        latent = self.model.encode_streaming(
            model_input,
            chunk_frames=chunk,
            context_frames=self.streaming_context_frames,
            sample_posterior=self.sample_posterior,
        )
        return (latent.to(dtype=self.dtype) - self.latent_mean) / self.latent_std

    def _denormalize_latent(self, latent: torch.Tensor) -> torch.Tensor:
        """Undo the encode-side latent standardization and pin the decode crop target."""
        if latent.ndim != 5 or latent.shape[1] != self.latent_ch:
            raise ValueError(f"Expected [B,{self.latent_ch},T,H,W], got {tuple(latent.shape)}")
        latent = latent.to(device=self.device, dtype=self.dtype)
        # Align decode crop target with this latent's T (1x temporal compression).
        self.model._input_T = int(latent.shape[2])
        return latent * self.latent_std + self.latent_mean

    def _validity_or_all_valid(
        self,
        logits: torch.Tensor | None,
        output: torch.Tensor,
        *,
        should_mask: bool,
    ) -> tuple[torch.Tensor, bool]:
        """Per-ray keep probability, plus whether a cut can still be applied.

        The streaming decoder may report no mask logits. Channel 2 of a decoded clip
        is always resolved, so having nothing to cut is expressed as every ray valid
        rather than as an absent channel.
        """
        if logits is None:
            return torch.ones_like(output.narrow(1, 0, 1)), False
        return validity_probability(logits.to(dtype=output.dtype)), should_mask

    def _normalized_clip(
        self,
        range_normalized: torch.Tensor,
        validity: torch.Tensor,
        *,
        should_mask: bool,
        threshold: float,
    ) -> torch.Tensor:
        """Lay the V0 network's range out in the same normalized layout V1 emits.

        The frozen network predicts range and a mask but no intensity, so that channel
        carries ``INVALID_NORMALIZED_VALUE`` -- the fill the shared encode writes for a
        channel with no information, and the value the shared inverse maps to zero
        intensity, which is the empty slot V0 consumers already read.
        """
        if should_mask:
            range_normalized = range_normalized.masked_fill(validity < threshold, INVALID_NORMALIZED_VALUE)
        return torch.cat(
            (
                range_normalized,
                torch.full_like(range_normalized, INVALID_NORMALIZED_VALUE),
                resolved_validity_channel(validity, should_mask=should_mask, threshold=threshold),
            ),
            dim=1,
        )  # [B,3,T,H,W]

    @torch.inference_mode()
    def decode_normalized(
        self,
        latent: torch.Tensor,
        *,
        return_validity: bool = False,
        apply_mask: bool | None = None,
        validity_threshold: float | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        """Decode ``[B,128,T,8,64]`` latents to the normalized range representation."""
        denormalized = self._denormalize_latent(latent)
        output, logits = self.model.decode(denormalized, return_validity=True)
        should_mask = self.apply_validity_mask if apply_mask is None else apply_mask
        threshold = self._resolve_validity_threshold(validity_threshold)
        validity, should_mask = self._validity_or_all_valid(logits, output, should_mask=should_mask)
        clip = self._normalized_clip(output, validity, should_mask=should_mask, threshold=threshold)
        if return_validity:
            return clip, validity  # validity remains [B,1,T,128,1024]
        return clip

    @torch.inference_mode()
    def decode(
        self,
        latent: torch.Tensor,
        *,
        return_validity: bool = False,
        apply_mask: bool | None = None,
        validity_threshold: float | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        """Decode to metric range, zero intensity, and resolved mask ``[B,3,T,128,1024]``."""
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
        """WAN-style chunked decode to the normalized range representation."""
        denormalized = self._denormalize_latent(latent)
        chunk = self.latent_chunk_duration if chunk_frames is None else int(chunk_frames)
        output, logits = self.model.decode_streaming(
            denormalized,
            chunk_frames=chunk,
            context_frames=self.streaming_context_frames,
            return_validity=True,
        )
        should_mask = self.apply_validity_mask if apply_mask is None else apply_mask
        threshold = self._resolve_validity_threshold(validity_threshold)
        validity, should_mask = self._validity_or_all_valid(logits, output, should_mask=should_mask)
        clip = self._normalized_clip(output, validity, should_mask=should_mask, threshold=threshold)
        if return_validity:
            return clip, validity
        return clip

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
        """WAN-style chunked decode to metric range, zero intensity, and resolved mask."""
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
        return self._spatial_compression_factor

    @property
    def temporal_compression_factor(self) -> int:
        return self._temporal_compression_factor

    @property
    def spatial_resolution(self) -> int:
        return DEFAULT_INPUT_RESOLUTION[0]

    @property
    def input_resolution(self) -> tuple[int, int]:
        return DEFAULT_INPUT_RESOLUTION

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
