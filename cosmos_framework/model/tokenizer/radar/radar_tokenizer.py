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

"""Radar codec defaults, architecture math and encode/decode methods.

Construction, checkpoint loading and credentials belong to the runtime manifest
``RadarTokenizerInterface``, which inherits these methods unchanged.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

from cosmos_framework.data.tokenizer.radar.doppler_phase_plus_a import REPRESENTATION as PHASE_PLUS_A
from cosmos_framework.data.tokenizer.radar.doppler_phase_plus_a import phase_to_plus_a, plus_a_to_phase
from cosmos_framework.data.tokenizer.radar.grid import (
    DEFAULT_INPUT_RESOLUTION,
    MASK,
    NUM_CHANNELS,
)
from cosmos_framework.model.tokenizer.lidar.validity_math import (
    resolved_validity_channel,
    validate_validity_threshold,
    validity_probability,
)
from cosmos_framework.model.tokenizer.radar.normalization import (
    network_to_radar_clip,
    radar_to_network,
)


def _resize_per_stage(values: Sequence[Any], length: int) -> list[Any]:
    """Fit a per-stage list to *length*, extending it by repeating its last entry."""
    resized = list(values)
    if not resized:
        raise ValueError("per-stage list must not be empty")
    if length <= len(resized):
        return resized[:length]
    return resized + [resized[-1]] * (length - len(resized))


def _extend_num_heads(values: Sequence[Any], length: int) -> list[int]:
    """Fit the per-stage head counts to *length*, doubling the count on each added stage.

    Stage width doubles with depth (``base_channels << i``), so repeating the last head
    count would double the head dimension on every stage that gets added. Fused attention
    kernels leave their fast path above a 128-wide head, which costs far more than the
    added stage saves, so each added stage doubles the head count instead and holds the
    head dimension at the last configured value.
    """
    resized = [int(value) for value in values]
    if not resized:
        raise ValueError("per-stage list must not be empty")
    if length <= len(resized):
        return resized[:length]
    for _ in range(length - len(resized)):
        resized.append(resized[-1] * 2)
    return resized


def scale_radar_spatial_compression(network_config: Mapping[str, Any], spatial_compression: int) -> dict[str, Any]:
    """Return a copy of *network_config* whose spatial compression is *spatial_compression*.

    Compression is ``patch_size * 2 ** (len(depths) - 1)``, so the factor changes by adding
    or removing encoder stages rather than by growing the patch. That keeps the patch
    embedding, and with it the finest structure the encoder can resolve, while each added
    stage halves the latent grid: 16 gives a ``64×64`` latent on the ``1024×1024`` ARS 620
    grid, 32 gives ``32×32``.

    Per-stage lists are extended by repeating their last entry, except ``num_heads``, which
    doubles per added stage to hold the head dimension fixed as the stage width doubles. The
    temporal lists stay one entry shorter than ``depths`` because one entry describes each
    merge.
    """
    config = dict(network_config)
    patch_size = tuple(int(value) for value in config["patch_size"])
    if len(patch_size) != 2 or patch_size[0] != patch_size[1]:
        raise ValueError(f"spatial scaling assumes a square patch, got {patch_size}")
    if spatial_compression < patch_size[0] or spatial_compression % patch_size[0]:
        raise ValueError(f"spatial_compression {spatial_compression} must be a multiple of patch size {patch_size[0]}")
    merge_factor = spatial_compression // patch_size[0]
    if merge_factor & (merge_factor - 1):
        raise ValueError(f"spatial_compression {spatial_compression} must be patch size times a power of two")
    merges = merge_factor.bit_length() - 1
    for key in ("depths", "dilation"):
        config[key] = _resize_per_stage(config[key], merges + 1)
    config["num_heads"] = _extend_num_heads(config["num_heads"], merges + 1)
    for key in ("temporal_downsample", "temporal_upsample"):
        config[key] = _resize_per_stage(config[key], merges)
    return config


def infer_radar_compression(network_config: Mapping[str, Any]) -> tuple[tuple[int, int], int]:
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


DEFAULT_EXPERIMENT_NAME = "radar_tokenizer"
DEFAULT_LATENT_CH = 128
DEFAULT_SPATIAL_COMPRESSION = (16, 16)
DEFAULT_LATENT_SPATIAL = (
    DEFAULT_INPUT_RESOLUTION[0] // DEFAULT_SPATIAL_COMPRESSION[0],
    DEFAULT_INPUT_RESOLUTION[1] // DEFAULT_SPATIAL_COMPRESSION[1],
)
DEFAULT_IN_CHANNELS = NUM_CHANNELS
DEFAULT_OUT_CHANNELS = NUM_CHANNELS
DEFAULT_VALIDITY_THRESHOLD = 0.5

# Roles a joint transfer sample's radar items play: the radar target scans and the HD-map control
# scans (one VAE encodes both, so pooled payload statistics fit neither well).
ROLE_LATENT_STATS_ROLES = ("radar", "map")
# Per-role latent statistics ship as tokenizer metadata: a JSON file next to the published checkpoint, named after it
# (``iter_000010000_ema.pt`` -> ``iter_000010000_latent_stats.json``, as published for v8) or, in the older layout of
# one checkpoint per directory, ``latent_stats.json``.
ROLE_LATENT_STATS_SUFFIX = "_latent_stats.json"
ROLE_LATENT_STATS_FILENAME = "latent_stats.json"
ROLE_LATENT_STATS_FORMAT = "radar_role_latent_stats/v1"
LATENT_STATS_MODES = ("payload", "role", "role_if_present")

# Spatial: patch 2x2 + three 2x2 merges → 16x16. Temporal: no downsample → 1x.
DEFAULT_NETWORK_CONFIG: dict[str, Any] = {
    "resolution": list(DEFAULT_INPUT_RESOLUTION),
    "in_channels": DEFAULT_IN_CHANNELS,
    "out_channels": DEFAULT_OUT_CHANNELS,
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
    "mask_as_input": False,
    "bottleneck_3d": True,
    "bottleneck_3d_max_t": 32,
    "bottleneck_3d_causal_time": True,
    "bottleneck_3d_rope": True,
}


class RadarTokenizerAdapter:
    """Radar encode/decode, streaming, validity and bookkeeping methods."""

    def has_role_latent_stats(self) -> bool:
        return bool(self._role_stats)

    def latent_stats(self, role: str | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """``(mean, std)`` ``[1,z,1,1,1]`` that normalise latents of ``role`` (payload stats without a role file)."""
        if role is not None and role not in ROLE_LATENT_STATS_ROLES:
            raise ValueError(f"role must be one of {ROLE_LATENT_STATS_ROLES} or None, got {role!r}")
        if role is not None and role in self._role_stats:
            return self._role_stats[role]
        return self.latent_mean, self.latent_std

    def reset_dtype(self) -> None:
        self.model.to(device=self.device, dtype=self.dtype)
        self.latent_mean = self.latent_mean.to(device=self.device, dtype=self.dtype)
        self.latent_std = self.latent_std.to(device=self.device, dtype=self.dtype)
        self._role_stats = {
            role: (mean.to(device=self.device, dtype=self.dtype), std.to(device=self.device, dtype=self.dtype))
            for role, (mean, std) in self._role_stats.items()
        }

    def _allowed_input_resolutions(self) -> set[tuple[int, int]]:
        return {self._input_resolution}

    def _check_video(self, state: torch.Tensor) -> torch.Tensor:
        spatial = tuple(int(size) for size in state.shape[-2:]) if state.ndim >= 2 else ()
        allowed = self._allowed_input_resolutions()
        if state.ndim != 5 or state.shape[1] != DEFAULT_IN_CHANNELS or spatial not in allowed:
            known = ", ".join(f"{height}x{width}" for height, width in sorted(allowed))
            raise ValueError(
                f"Expected [B,{DEFAULT_IN_CHANNELS},T,H,W] with HxW in {{{known}}}, got {tuple(state.shape)}"
            )
        if any(size % factor for size, factor in zip(spatial, self._spatial_compression, strict=True)):
            raise ValueError(f"spatial size {spatial} must be divisible by compression {self._spatial_compression}")
        return state.to(device=self.device, dtype=self.dtype)

    def _split_decode_output(self, output: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if output.shape[1] < NUM_CHANNELS:
            raise ValueError(f"Expected >=6 decode channels, got {tuple(output.shape)}")
        validity = validity_probability(output[:, MASK : MASK + 1].to(dtype=output.dtype))
        return output, validity

    def _resolve_validity_threshold(self, override: float | None) -> float:
        return self.validity_threshold if override is None else validate_validity_threshold(override)

    def _doppler_representation(self) -> str:
        return getattr(self.model, "doppler_representation", "phase")

    def _to_model_channels(self, normalized: torch.Tensor, doppler_ambiguity: torch.Tensor | None) -> torch.Tensor:
        if self._doppler_representation() == PHASE_PLUS_A:
            return phase_to_plus_a(normalized, doppler_ambiguity)
        return normalized

    def _from_model_channels(self, output: torch.Tensor) -> torch.Tensor:
        if self._doppler_representation() == PHASE_PLUS_A:
            self.last_raw_reconstruction = output.detach()
            return plus_a_to_phase(output)
        return output

    @torch.inference_mode()
    def encode(
        self, state: torch.Tensor, *, doppler_ambiguity: torch.Tensor | None = None, role: str | None = None
    ) -> torch.Tensor:
        """``doppler_ambiguity`` ``[B,T]`` (m/s) is required by a phase_plus_a network and ignored otherwise.
        ``role`` ("radar" / "map") selects per-role latent statistics when the interface has them (``latent_stats``)."""
        if self.streaming_chunk_frames is not None:
            return self.encode_streaming(
                state, chunk_frames=self.streaming_chunk_frames, doppler_ambiguity=doppler_ambiguity, role=role
            )
        normalized, _ = radar_to_network(self._check_video(state))
        normalized = self._to_model_channels(normalized, doppler_ambiguity)
        sample, (posterior_mean, _) = self.model.encode(normalized)
        latent = sample if self.sample_posterior else posterior_mean
        mean, std = self.latent_stats(role)
        return (latent.to(dtype=self.dtype) - mean) / std

    @torch.inference_mode()
    def encode_streaming(
        self,
        state: torch.Tensor,
        *,
        chunk_frames: int | None = None,
        doppler_ambiguity: torch.Tensor | None = None,
        role: str | None = None,
    ) -> torch.Tensor:
        normalized, _ = radar_to_network(self._check_video(state))
        normalized = self._to_model_channels(normalized, doppler_ambiguity)
        chunk = self.pixel_chunk_duration if chunk_frames is None else int(chunk_frames)
        latent = self.model.encode_streaming(
            normalized,
            chunk_frames=chunk,
            context_frames=self.streaming_context_frames,
            sample_posterior=self.sample_posterior,
        )
        mean, std = self.latent_stats(role)
        return (latent.to(dtype=self.dtype) - mean) / std

    @torch.inference_mode()
    def decode(
        self,
        latent: torch.Tensor,
        *,
        return_validity: bool = False,
        apply_mask: bool | None = None,
        validity_threshold: float | None = None,
        role: str | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        """``role`` selects per-role latent statistics as in ``encode``."""
        if self.streaming_chunk_frames is not None:
            return self.decode_streaming(
                latent,
                chunk_frames=self.streaming_chunk_frames,
                return_validity=return_validity,
                apply_mask=apply_mask,
                validity_threshold=validity_threshold,
                role=role,
            )
        if latent.ndim != 5 or latent.shape[1] != self.latent_ch:
            raise ValueError(f"Expected [B,{self.latent_ch},T,H,W], got {tuple(latent.shape)}")
        latent = latent.to(device=self.device, dtype=self.dtype)
        mean, std = self.latent_stats(role)
        denormalized = latent * std + mean
        self.model._input_T = int(latent.shape[2])
        output = self.model.decode(denormalized, return_validity=False)
        output = self._from_model_channels(output)
        output, validity = self._split_decode_output(output)
        should_mask = self.apply_validity_mask if apply_mask is None else apply_mask
        threshold = self._resolve_validity_threshold(validity_threshold)
        clip = network_to_radar_clip(
            output,
            validity,
            apply_validity_mask=should_mask,
            validity_threshold=threshold,
        )
        clip[:, MASK : MASK + 1] = resolved_validity_channel(validity, should_mask=should_mask, threshold=threshold)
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
        role: str | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        if latent.ndim != 5 or latent.shape[1] != self.latent_ch:
            raise ValueError(f"Expected [B,{self.latent_ch},T,H,W], got {tuple(latent.shape)}")
        chunk = self.latent_chunk_duration if chunk_frames is None else int(chunk_frames)
        latent = latent.to(device=self.device, dtype=self.dtype)
        mean, std = self.latent_stats(role)
        denormalized = latent * std + mean
        self.model._input_T = int(latent.shape[2])
        output = self.model.decode_streaming(
            denormalized,
            chunk_frames=chunk,
            context_frames=self.streaming_context_frames,
            return_validity=False,
        )
        output = self._from_model_channels(output)
        output, validity = self._split_decode_output(output)
        should_mask = self.apply_validity_mask if apply_mask is None else apply_mask
        threshold = self._resolve_validity_threshold(validity_threshold)
        clip = network_to_radar_clip(
            output,
            validity,
            apply_validity_mask=should_mask,
            validity_threshold=threshold,
        )
        clip[:, MASK : MASK + 1] = resolved_validity_channel(validity, should_mask=should_mask, threshold=threshold)
        if return_validity:
            return clip, validity
        return clip

    def get_latent_num_frames(self, num_pixel_frames: int) -> int:
        return num_pixel_frames

    def get_pixel_num_frames(self, num_latent_frames: int, **kwargs: Any) -> int:
        del kwargs
        return num_latent_frames

    @property
    def spatial_compression_factor(self) -> int:
        return self._spatial_compression_factor

    @property
    def spatial_compression(self) -> tuple[int, int]:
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
        return int(self.model.z_dim) if hasattr(self.model, "z_dim") else DEFAULT_LATENT_CH

    @property
    def name(self) -> str:
        return DEFAULT_EXPERIMENT_NAME
