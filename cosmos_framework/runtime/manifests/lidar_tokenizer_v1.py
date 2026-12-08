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

"""LiDAR TransformerVAE inference interface (range + intensity + mask)."""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from cosmos_framework.checkpoint.tokenizer_lidar import (
    load_model_checkpoint,
    parse_lidar_checkpoint_stats,
    resolve_artifact_path,
)
from cosmos_framework.configs.core.flags import TRAINING
from cosmos_framework.data.tokenizer.lidar.range_projection import LidarRangeProjectionConfig

# The V1 module's public defaults and architecture math keep their source names here.
from cosmos_framework.model.tokenizer.lidar.codec_v1 import (
    DEFAULT_EXPERIMENT_NAME,  # noqa: F401
    DEFAULT_IN_CHANNELS,  # noqa: F401
    DEFAULT_INPUT_RESOLUTION,  # noqa: F401
    DEFAULT_LATENT_CH,  # noqa: F401
    DEFAULT_LATENT_SPATIAL,  # noqa: F401
    DEFAULT_NETWORK_CONFIG,
    DEFAULT_OUT_CHANNELS,  # noqa: F401
    DEFAULT_SPATIAL_COMPRESSION,  # noqa: F401
    LidarTokenizerV1Adapter,
    infer_lidar_compression,
)
from cosmos_framework.model.tokenizer.lidar.dtypes import as_torch_dtype
from cosmos_framework.model.tokenizer.lidar.network.transformer_vae import TransformerVAE
from cosmos_framework.model.tokenizer.lidar.range_math import MAX_RANGE_METERS, MIN_RANGE_METERS
from cosmos_framework.model.tokenizer.lidar.validity_math import validate_validity_threshold
from cosmos_framework.runtime.io.tokenizer.lidar_paths import is_remote_uri, resolve_credential_path
from cosmos_framework.runtime.manifests.tokenizer_interfaces import VideoTokenizerInterface

# =============================================================================
# Interface
# =============================================================================


class LidarTokenizerV1Interface(LidarTokenizerV1Adapter, VideoTokenizerInterface):
    """V1 LiDAR range+intensity+mask tokenizer (H/8 × W/16 spatial / 1× temporal).

    Input: ``[B, 3, T, 128, 3600]`` (metric range, unit intensity, mask).
    Latent: ``[B, 128, T, 16, 225]`` (H/8, W/16).
    Decode: ``[B, 3, T, 128, 3600]`` (metric range, unit intensity, mask).

    The decoded mask channel matches the input convention: ``{0, 1}`` once the
    validity cut is applied, and the underlying probability when it is not. The
    raw logits never leave this class.
    """

    def __init__(
        self,
        vae_path: str | None = None,
        *,
        object_store_credential_path_pretrained: str | None = None,
        bucket_name: str = "",
        device: str | torch.device = "cuda",
        dtype: str | torch.dtype = torch.float32,
        sample_posterior: bool = False,
        apply_validity_mask: bool = True,
        network_config: Mapping[str, Any] | None = None,
        load_checkpoint: bool = True,
        spatial_compression_factor: int | None = None,
        spatial_compression: Sequence[int] | None = None,
        temporal_compression_factor: int | None = None,
        range_projection: LidarRangeProjectionConfig | Mapping[str, Any] | None = None,
        streaming_chunk_frames: int | None = None,
        streaming_context_frames: int | None = None,
    ) -> None:
        # Resolve object-store credentials when loading remote artifacts.
        needs_remote = load_checkpoint and vae_path is not None and is_remote_uri(vae_path)
        if object_store_credential_path_pretrained is None and needs_remote:
            object_store_credential_path_pretrained = resolve_credential_path()
        super().__init__(object_store_credential_path_pretrained)

        self.device = torch.device(device)
        # Exported configs serialize torch dtypes as strings (for example, "float32").
        self.dtype: torch.dtype = as_torch_dtype(dtype)
        self.sample_posterior = sample_posterior
        self.apply_validity_mask = apply_validity_mask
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

        # Derive compression from the effective architecture. Explicit metadata
        # remains available to config interpolation, but cannot silently drift.
        config = dict(DEFAULT_NETWORK_CONFIG)
        if network_config is not None:
            config.update(network_config)
        inferred_spatial, inferred_temporal = infer_lidar_compression(config)
        input_resolution = tuple(int(value) for value in config["resolution"])
        if len(input_resolution) != 2 or any(value <= 0 for value in input_resolution):
            raise ValueError(f"resolution must contain two positive values, got {input_resolution}")
        if any(size % factor for size, factor in zip(input_resolution, inferred_spatial, strict=True)):
            raise ValueError(
                f"resolution {input_resolution} must be divisible by spatial compression {inferred_spatial}"
            )
        self._input_resolution = input_resolution
        self._latent_spatial = tuple(
            size // factor for size, factor in zip(input_resolution, inferred_spatial, strict=True)
        )
        spatial_compression = inferred_spatial if spatial_compression is None else tuple(spatial_compression)
        spatial_compression_factor = (
            inferred_spatial[0] if spatial_compression_factor is None else int(spatial_compression_factor)
        )
        temporal_compression_factor = (
            inferred_temporal if temporal_compression_factor is None else int(temporal_compression_factor)
        )
        if (
            spatial_compression_factor != inferred_spatial[0]
            or spatial_compression != inferred_spatial
            or temporal_compression_factor != inferred_temporal
        ):
            raise ValueError(
                "Compression metadata does not match the network architecture: "
                f"expected factor={inferred_spatial[0]}, spatial={inferred_spatial}, temporal={inferred_temporal}; "
                f"got factor={spatial_compression_factor}, spatial={spatial_compression}, "
                f"temporal={temporal_compression_factor}"
            )

        # VideoTokenizerInterface / DiT bookkeeping.
        self._causal = True
        self._spatial_compression_factor = spatial_compression_factor
        self._spatial_compression = spatial_compression
        self._temporal_compression_factor = temporal_compression_factor
        self._pixel_chunk_duration = 9

        # Build network (optionally override architecture for experiments).
        self.model = TransformerVAE(**config)

        # Checkpoint is optional so smoke tests can run with random weights.
        checkpoint_payload: Mapping[str, Any] | None = None
        if load_checkpoint:
            if vae_path is None:
                raise ValueError("vae_path is required when load_checkpoint=True")
            checkpoint_payload = load_model_checkpoint(
                self.model,
                resolve_artifact_path(vae_path, bucket_name),
                backend_args=self.backend_args,
                broadcast_weights=TRAINING,
                error_prefix="Incompatible LiDAR tokenizer checkpoint",
            )
        self.model.eval().requires_grad_(False)
        self.model.to(device=self.device, dtype=self.dtype)

        # Latent mean/std ride in the checkpoint, so the affine and the weights
        # it belongs to can never be paired wrongly. Without a checkpoint the
        # affine is the identity, for untrained / smoke-test runs.
        if load_checkpoint:
            assert checkpoint_payload is not None
            latent_mean, latent_std, stored_min_range, stored_max_range = parse_lidar_checkpoint_stats(
                checkpoint_payload
            )
        else:
            latent_mean = torch.zeros(self.latent_ch)
            latent_std = torch.ones(self.latent_ch)
            stored_min_range = stored_max_range = None

        if isinstance(range_projection, Mapping):
            range_projection = LidarRangeProjectionConfig.from_dict(range_projection)
        if range_projection is None:
            min_range = stored_min_range
            max_range = stored_max_range
        else:
            min_range = range_projection.min_range_m
            max_range = range_projection.max_range_m
            if stored_min_range is not None and stored_min_range != min_range:
                raise ValueError(
                    f"Configured min_range_m {min_range} does not match checkpoint value {stored_min_range}"
                )
            if stored_max_range is not None and stored_max_range != max_range:
                raise ValueError(
                    f"Configured max_range_m {max_range} does not match checkpoint value {stored_max_range}"
                )
        if min_range is None or max_range is None:
            if load_checkpoint:
                warnings.warn(
                    f"LiDAR range metadata is absent; assuming the default "
                    f"[{MIN_RANGE_METERS}, {MAX_RANGE_METERS}] m span. "
                    "Pass range_projection for checkpoints trained on another span.",
                    stacklevel=2,
                )
            min_range = MIN_RANGE_METERS if min_range is None else min_range
            max_range = MAX_RANGE_METERS if max_range is None else max_range
        if range_projection is None:
            range_projection = LidarRangeProjectionConfig(
                semantic_width=input_resolution[1],
                model_width=input_resolution[1],
                min_range_m=min_range,
                max_range_m=max_range,
            )
        if (range_projection.native_height, range_projection.model_width) != input_resolution:
            raise ValueError(
                "Range projection dimensions do not match the tokenizer architecture: "
                f"projection={(range_projection.native_height, range_projection.model_width)}, "
                f"network={input_resolution}"
            )
        self.range_projection = range_projection
        self.min_range = range_projection.min_range_m
        self.max_range = range_projection.max_range_m
        self.validity_threshold = validate_validity_threshold(range_projection.validity_threshold)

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
