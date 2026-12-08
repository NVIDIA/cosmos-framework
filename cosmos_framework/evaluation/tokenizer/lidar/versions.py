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

"""The published LiDAR tokenizer versions this benchmark compares.

Each entry pins one published checkpoint together with the range-view contract
and network architecture it was trained under. Those three travel together: the
V1.1 and V1.2 checkpoints differ in azimuth canvas *and* encoder depth, so a
checkpoint loaded against the wrong architecture either fails to load or decodes
against the wrong metric affine.

The architectures are re-derived here from the same recipe parameters the
training configs pass to ``build_lidar_range_bin_config``, rather than being
copied as literal dictionaries, so a recipe change surfaces as a compression
mismatch instead of silently scoring a different network.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Literal

import torch

from cosmos_framework.checkpoint.tokenizer_lidar import resolve_artifact_path
from cosmos_framework.configs.base.defaults.tokenizer_assets import (
    DEFAULT_CHECKPOINT,
    DEFAULT_LATENT_STATS,
    R105_B1800_SYMMETRIC_CHECKPOINT,
)
from cosmos_framework.data.tokenizer.lidar.range_projection import (
    V0_TRANSFER_RANGE_PROJECTION,
    V1_TRANSFER_RANGE_PROJECTION,
    V1P2_TRANSFER_RANGE_PROJECTION,
    LidarRangeProjectionConfig,
)
from cosmos_framework.evaluation.tokenizer.lidar.ema import apply_ema_weights
from cosmos_framework.model.tokenizer.lidar.codec_v1 import (
    DEFAULT_NETWORK_CONFIG,
    infer_lidar_compression,
)
from cosmos_framework.runtime.io.tokenizer.lidar_paths import R105_B1800_V1P2_CHECKPOINT
from cosmos_framework.runtime.manifests.lidar_tokenizer_v0 import LidarTokenizerV0Interface
from cosmos_framework.runtime.manifests.lidar_tokenizer_v1 import LidarTokenizerV1Interface


def v1_network_config(
    *,
    model_width: int,
    patch_size: tuple[int, int],
    depths: tuple[int, ...],
    num_heads: tuple[int, ...],
    window_width: int,
) -> dict[str, Any]:
    """Rebuild a V1-family architecture from its recipe parameters.

    Mirrors the derivation in
    ``configs/experiment/_lidar_range_bin.build_lidar_range_bin_config``: the
    network wants one dilation per level and one temporal flag per merge, and a
    mismatch there is only caught once the model is built. Training-only
    settings such as gradient checkpointing are deliberately left off.
    """
    if len(num_heads) != len(depths):
        raise ValueError(f"num_heads must have one entry per level, got {num_heads} for depths {depths}")
    config = dict(DEFAULT_NETWORK_CONFIG)
    config.update(
        {
            "resolution": [128, model_width],
            "patch_size": list(patch_size),
            "window_size": [5, window_width],
            "depths": list(depths),
            "num_heads": list(num_heads),
            "dilation": [1] * len(depths),
            "temporal_downsample": [False] * (len(depths) - 1),
            "temporal_upsample": [False] * (len(depths) - 1),
        }
    )
    return config


@dataclass(frozen=True)
class TokenizerVersion:
    """One published tokenizer plus everything needed to score it.

    ``network_config`` is ``None`` for V0, whose frozen architecture is owned by
    its own interface and is not recipe-derived.
    """

    key: str
    label: str
    checkpoint: str
    range_projection: LidarRangeProjectionConfig
    network_config: dict[str, Any] | None = None
    notes: str = ""
    # Required only for a version whose architecture is not recipe-derived, so
    # there is no ``network_config`` to infer the compression from.
    spatial_compression_override: tuple[int, int] | None = None
    # Which of a training checkpoint's two weight sets to score. A published
    # artifact carries only ``"live"``; a training checkpoint carries both.
    weights: Literal["live", "ema"] = "live"

    def __post_init__(self) -> None:
        if self.network_config is None and self.spatial_compression_override is None:
            raise ValueError(f"{self.key}: needs a network_config or a spatial_compression_override")
        if self.weights not in ("live", "ema"):
            raise ValueError(f"{self.key}: weights must be 'live' or 'ema', got {self.weights!r}")

    @property
    def spatial_compression(self) -> tuple[int, int]:
        """``(height, width)`` compression factors of this version's network."""
        if self.spatial_compression_override is not None:
            return self.spatial_compression_override
        assert self.network_config is not None
        return infer_lidar_compression(self.network_config)[0]

    @property
    def model_resolution(self) -> tuple[int, int]:
        """``(height, width)`` of the canvas the network reads."""
        return (
            self.range_projection.native_height,
            self.range_projection.model_width,
        )

    @property
    def latent_spatial(self) -> tuple[int, int]:
        """``(height, width)`` of one frame's latent grid."""
        height, width = self.model_resolution
        vertical, horizontal = self.spatial_compression
        if height % vertical or width % horizontal:
            raise ValueError(
                f"{self.key}: canvas {(height, width)} is not divisible by compression {(vertical, horizontal)}"
            )
        return height // vertical, width // horizontal

    @property
    def latent_tokens_per_frame(self) -> int:
        """Token budget one frame costs, which is what the scores trade against."""
        height, width = self.latent_spatial
        return height * width

    def build(
        self,
        *,
        device: str | torch.device,
        dtype: torch.dtype,
        streaming_chunk_frames: int | None = None,
    ) -> LidarTokenizerV0Interface | LidarTokenizerV1Interface:
        """Load this version's checkpoint onto ``device``.

        Both interfaces are constructed with ``apply_validity_mask=False`` so a
        decode returns every ray's range prediction alongside the mask head's
        probability. The benchmark applies the validity cut itself, which is how
        one decode serves both the range metrics and Chamfer.

        For ``weights="ema"`` the interface first loads the live weights as
        usual and the EMA copies are then swapped in. Latent statistics and the
        metric range bounds are read from the same checkpoint either way, since
        both weight sets share the affine they were trained under.
        """
        if self.network_config is None:
            tokenizer: LidarTokenizerV0Interface | LidarTokenizerV1Interface = LidarTokenizerV0Interface(
                self.checkpoint,
                # V0's interface reads no statistics from its checkpoint, so it
                # takes the published sidecar. The V1 family embeds its own.
                DEFAULT_LATENT_STATS,
                device=device,
                dtype=dtype,
                sample_posterior=False,
                apply_validity_mask=False,
                range_projection=self.range_projection,
                streaming_chunk_frames=streaming_chunk_frames,
            )
        else:
            tokenizer = LidarTokenizerV1Interface(
                self.checkpoint,
                device=device,
                dtype=dtype,
                sample_posterior=False,
                apply_validity_mask=False,
                range_projection=self.range_projection,
                network_config=self.network_config,
                streaming_chunk_frames=streaming_chunk_frames,
            )
        if self.weights == "ema":
            apply_ema_weights(
                tokenizer.model,
                resolve_artifact_path(self.checkpoint),
                backend_args=tokenizer.backend_args,
            )
        return tokenizer

    def variant(
        self,
        *,
        key: str,
        checkpoint: str,
        weights: Literal["live", "ema"] = "live",
        label: str | None = None,
        notes: str = "",
    ) -> TokenizerVersion:
        """This version's architecture and canvas pointed at another checkpoint.

        Used to score a fresh training checkpoint against the published
        baseline it was fine-tuned from. The latent affine and the metric range
        bounds come from the new checkpoint's own payload, not the baseline's.
        """
        if self.network_config is None:
            # Only the V1 interface reads latent statistics out of a checkpoint
            # payload. V0 requires a separate published stats artifact, so a V0
            # variant would silently score a new checkpoint against the old
            # affine.
            raise ValueError(f"{self.key}: cannot base a variant on a version without a recipe-derived network")
        return replace(
            self,
            key=key,
            label=label or f"{key} ({self.label}, {weights} weights)",
            checkpoint=checkpoint,
            weights=weights,
            notes=notes,
        )


# V0's 1024-column canvas is a nearest resize of a 1200-ray pooled grid, so its
# scores sit on 1200 physical rays while V1.1 and V1.2 sit on 1800. Chamfer is
# metric and reads one shared 128x1800 reference, so it stays comparable across
# all three; the per-ray range metrics are each measured against the rays their
# own tokenizer was handed.
TOKENIZER_VERSIONS: tuple[TokenizerVersion, ...] = (
    TokenizerVersion(
        key="v0",
        label="V0 (16x, range-only, 1024 canvas)",
        checkpoint=DEFAULT_CHECKPOINT,
        range_projection=V0_TRANSFER_RANGE_PROJECTION,
        notes="Frozen legacy tokenizer. Predicts no intensity; 1200 semantic rays.",
        spatial_compression_override=(16, 16),
    ),
    TokenizerVersion(
        key="v1.1",
        label="V1.1 (8x8, 1800 canvas)",
        checkpoint=R105_B1800_SYMMETRIC_CHECKPOINT,
        range_projection=V1_TRANSFER_RANGE_PROJECTION,
        network_config=v1_network_config(
            model_width=1800,
            patch_size=(2, 2),
            depths=(3, 3, 3),
            num_heads=(4, 4, 8),
            window_width=45,
        ),
        notes="Range+intensity+mask, finetuned jointly on LiDAR and HD map.",
    ),
    TokenizerVersion(
        key="v1.2",
        label="V1.2 (16x16, 1808 canvas)",
        checkpoint=R105_B1800_V1P2_CHECKPOINT,
        range_projection=V1P2_TRANSFER_RANGE_PROJECTION,
        network_config=v1_network_config(
            model_width=1808,
            patch_size=(2, 2),
            depths=(3, 3, 3, 3),
            num_heads=(4, 4, 8, 8),
            window_width=45,
        ),
        notes="V1.1's rays on a circular-padded canvas, LiDARGen objective.",
    ),
)

VERSIONS_BY_KEY: dict[str, TokenizerVersion] = {version.key: version for version in TOKENIZER_VERSIONS}


def resolve_versions(keys: list[str] | None) -> list[TokenizerVersion]:
    """Select versions by key, preserving the registry's order."""
    if keys is None:
        return list(TOKENIZER_VERSIONS)
    unknown = [key for key in keys if key not in VERSIONS_BY_KEY]
    if unknown:
        raise ValueError(f"unknown tokenizer versions {unknown}; expected from {sorted(VERSIONS_BY_KEY)}")
    selected = {key for key in keys}
    return [version for version in TOKENIZER_VERSIONS if version.key in selected]
