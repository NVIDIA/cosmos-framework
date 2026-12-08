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

"""Checkpoint-compatible LiDAR TransformerVAE inference interface (16x)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from cosmos_framework.checkpoint.tokenizer_lidar import (
    load_artifact,
    load_model_checkpoint,
    parse_latent_stats,
    resolve_artifact_path,
)
from cosmos_framework.configs.base.defaults.tokenizer_assets import (
    DEFAULT_CHECKPOINT,
    DEFAULT_LATENT_STATS,
)
from cosmos_framework.data.tokenizer.lidar.range_projection import (
    V0_TRANSFER_RANGE_PROJECTION,
    LidarRangeProjectionConfig,
)

# The V0 module's public defaults keep their source names here.
from cosmos_framework.model.tokenizer.lidar.codec_v0 import (
    DEFAULT_EXPERIMENT_NAME,  # noqa: F401
    DEFAULT_INPUT_RESOLUTION,
    DEFAULT_LATENT_CH,  # noqa: F401
    DEFAULT_NETWORK_CONFIG,
    LidarTokenizerV0Adapter,
)
from cosmos_framework.model.tokenizer.lidar.dtypes import as_torch_dtype
from cosmos_framework.model.tokenizer.lidar.network.transformer_vae import TransformerVAE
from cosmos_framework.model.tokenizer.lidar.validity_math import (
    DEFAULT_VALIDITY_THRESHOLD,
    validate_validity_threshold,
)
from cosmos_framework.runtime.io.tokenizer.lidar_paths import is_remote_uri, resolve_credential_path
from cosmos_framework.runtime.manifests.tokenizer_interfaces import VideoTokenizerInterface

# =============================================================================
# Interface
# =============================================================================


class LidarTokenizerV0Interface(LidarTokenizerV0Adapter, VideoTokenizerInterface):
    """V0 frozen LiDAR range-video tokenizer.

    Input: ``[B, 1|2, T, 128, 1024]`` already-normalized range, or ``[B, 3, T, 128, 1024]``
    metric range + unit intensity + mask (the same layout V1 encode consumes).
    Metric clips go through the shared ``metric_lidar_to_network`` step; the V0
    network then sees range plus mask and ignores intensity.
    Latent: ``[B, 128, T, 8, 64]`` (16x spatial, 1x temporal).
    Decode: ``[B, 3, T, 128, 1024]`` metric range, intensity, and resolved mask --
    the same public payload V1 returns, so a consumer reads a decoded clip without
    knowing which version produced it. The frozen network predicts no intensity, so
    that channel is zero. ``decode_normalized`` exposes the network's own space.

    A clip is encoded and decoded in one call, so ``bottleneck_3d_max_t`` must
    cover its frame count; the joint 3D bottleneck raises otherwise. Sizing that
    cap through ``network_config`` is safe because only the 3D RoPE frequency
    cache depends on it — no parameter or persistent buffer does — but its causal
    mask is dense in ``(T * H * W)``, so memory grows quadratically with the clip
    length. Temporal compression is 1x.
    """

    def __init__(
        self,
        vae_path: str = DEFAULT_CHECKPOINT,
        latent_stats_path: str = DEFAULT_LATENT_STATS,
        *,
        object_store_credential_path_pretrained: str | None = None,
        bucket_name: str = "",
        device: str | torch.device = "cuda",
        dtype: str | torch.dtype = torch.float32,
        sample_posterior: bool = False,
        apply_validity_mask: bool = True,
        validity_threshold: float = DEFAULT_VALIDITY_THRESHOLD,
        range_projection: LidarRangeProjectionConfig | Mapping[str, Any] | None = None,
        network_config: Mapping[str, Any] | None = None,
        spatial_compression_factor: int = 16,
        temporal_compression_factor: int = 1,
        streaming_chunk_frames: int | None = None,
        streaming_context_frames: int | None = None,
    ) -> None:
        # Resolve object-store credentials when either artifact is remote.
        if object_store_credential_path_pretrained is None and (
            is_remote_uri(vae_path) or is_remote_uri(latent_stats_path)
        ):
            object_store_credential_path_pretrained = resolve_credential_path()
        super().__init__(object_store_credential_path_pretrained)

        self.device = torch.device(device)
        self.dtype = as_torch_dtype(dtype)
        self.sample_posterior = sample_posterior
        self.apply_validity_mask = apply_validity_mask
        self.validity_threshold = validate_validity_threshold(validity_threshold)
        if isinstance(range_projection, Mapping):
            range_projection = LidarRangeProjectionConfig.from_dict(range_projection)
        if range_projection is None:
            range_projection = V0_TRANSFER_RANGE_PROJECTION
        if (range_projection.native_height, range_projection.model_width) != DEFAULT_INPUT_RESOLUTION:
            raise ValueError(
                "Range projection dimensions do not match the V0 tokenizer architecture: "
                f"projection={(range_projection.native_height, range_projection.model_width)}, "
                f"network={DEFAULT_INPUT_RESOLUTION}"
            )
        self.range_projection = range_projection
        self.min_range = range_projection.min_range_m
        self.max_range = range_projection.max_range_m
        if streaming_chunk_frames is not None and streaming_chunk_frames < 1:
            raise ValueError(f"streaming_chunk_frames must be positive, got {streaming_chunk_frames}")
        if streaming_context_frames is not None and streaming_context_frames < 1:
            raise ValueError(f"streaming_context_frames must be positive, got {streaming_context_frames}")
        if (
            streaming_chunk_frames is not None
            and streaming_context_frames is not None
            and streaming_context_frames < streaming_chunk_frames
        ):
            raise ValueError("streaming_context_frames must be at least streaming_chunk_frames")
        self.streaming_chunk_frames = streaming_chunk_frames
        self.streaming_context_frames = streaming_context_frames

        # VideoTokenizerInterface / DiT bookkeeping.
        self._causal = True
        # The frozen architecture fixes these; they are constructor arguments only
        # so configs can expose them for interpolation by token-budget consumers.
        if spatial_compression_factor <= 0 or temporal_compression_factor <= 0:
            raise ValueError(
                "compression factors must be positive, got "
                f"spatial={spatial_compression_factor}, temporal={temporal_compression_factor}"
            )
        self._spatial_compression_factor = spatial_compression_factor
        self._temporal_compression_factor = temporal_compression_factor
        self._pixel_chunk_duration = 9  # 8 sweeps + prepended frame 0

        # Build network, load weights, freeze for inference.
        config = dict(DEFAULT_NETWORK_CONFIG)
        if network_config is not None:
            config.update(network_config)
        self.model = TransformerVAE(**config)
        load_model_checkpoint(
            self.model,
            resolve_artifact_path(vae_path, bucket_name),
            backend_args=self.backend_args,
        )
        self.model.eval().requires_grad_(False)
        self.model.to(device=self.device, dtype=self.dtype)

        # Per-channel latent mean/std used to normalize encode outputs (and
        # denormalize before decode). Broadcast as [1, C, 1, 1, 1].
        stats = load_artifact(
            resolve_artifact_path(latent_stats_path, bucket_name),
            backend_args=self.backend_args,
        )
        latent_mean, latent_std = parse_latent_stats(stats)
        if latent_mean.numel() != self.latent_ch or latent_std.numel() != self.latent_ch:
            raise ValueError(
                "Latent statistics must have one value per channel: "
                f"expected {self.latent_ch}, got mean={latent_mean.numel()} and std={latent_std.numel()}"
            )
        if torch.any(latent_std <= 0):
            raise ValueError("Latent standard deviations must be positive")

        stats_shape = (1, self.latent_ch, 1, 1, 1)
        self.latent_mean = latent_mean.to(device=self.device, dtype=self.dtype).reshape(stats_shape)
        self.latent_std = latent_std.to(device=self.device, dtype=self.dtype).reshape(stats_shape)
