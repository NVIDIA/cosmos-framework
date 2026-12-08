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

"""Radar TransformerVAE inference interface (6-channel polar grid)."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from cosmos_framework.checkpoint.tokenizer_lidar import (
    load_model_checkpoint,
    parse_lidar_checkpoint_stats,
    resolve_artifact_path,
)
from cosmos_framework.configs.core.flags import TRAINING
from cosmos_framework.data.tokenizer.radar.doppler_phase_plus_a import validate_plus_a_checkpoint
from cosmos_framework.model.tokenizer.lidar.validity_math import validate_validity_threshold

# The radar module's public defaults and architecture math keep their source names here.
from cosmos_framework.model.tokenizer.radar.radar_tokenizer import (
    DEFAULT_EXPERIMENT_NAME,  # noqa: F401
    DEFAULT_IN_CHANNELS,  # noqa: F401
    DEFAULT_INPUT_RESOLUTION,  # noqa: F401
    DEFAULT_LATENT_CH,  # noqa: F401
    DEFAULT_LATENT_SPATIAL,  # noqa: F401
    DEFAULT_NETWORK_CONFIG,
    DEFAULT_OUT_CHANNELS,  # noqa: F401
    DEFAULT_SPATIAL_COMPRESSION,  # noqa: F401
    DEFAULT_VALIDITY_THRESHOLD,
    LATENT_STATS_MODES,
    ROLE_LATENT_STATS_FILENAME,
    ROLE_LATENT_STATS_FORMAT,
    ROLE_LATENT_STATS_ROLES,
    ROLE_LATENT_STATS_SUFFIX,
    RadarTokenizerAdapter,
    infer_radar_compression,
    scale_radar_spatial_compression,  # noqa: F401
)
from cosmos_framework.runtime.io import easy_io
from cosmos_framework.runtime.io.tokenizer.lidar_paths import is_remote_uri, resolve_credential_path
from cosmos_framework.runtime.logging import log
from cosmos_framework.runtime.manifests.tokenizer_interfaces import VideoTokenizerInterface

# The radar root package marker (``radar_tokenizer/__init__.py``, "Radar/map polar-grid tokenizer.") keeps its lazy
# export of the interface here, beside the construction share it names (OWNERSHIP_MAP M-6.19a).
__all__ = ["RadarTokenizerInterface"]


def __getattr__(name: str) -> Any:
    if name == "RadarTokenizerInterface":
        from cosmos_framework.runtime.manifests.radar_tokenizer import (
            RadarTokenizerInterface,
        )

        return RadarTokenizerInterface
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def role_latent_stats_sidecars(vae_path: str) -> tuple[str, str]:
    """Where a published checkpoint's per-role latent statistics may live, in lookup order: named after the checkpoint
    (``<stem without _ema>_latent_stats.json``), then ``<checkpoint dir>/latent_stats.json``. Works for object-store
    URIs too."""
    directory, name = os.path.split(vae_path)
    stem = os.path.splitext(name)[0].removesuffix("_ema")
    return os.path.join(directory, stem + ROLE_LATENT_STATS_SUFFIX), os.path.join(directory, ROLE_LATENT_STATS_FILENAME)


def load_role_latent_stats(
    path: str, latent_ch: int, backend_args: dict[str, Any] | None = None
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Read a ``radar_role_latent_stats/v1`` JSON: ``{"format", "roles": {role: {"mean": [z], "std": [z], ...}},
    provenance...}``. Raw-latent (pre-normalisation) per-channel statistics. Every role present must carry
    ``latent_ch`` finite values with positive std; unknown roles or formats are rejected. An object-store ``path`` is
    read with ``backend_args``."""
    if is_remote_uri(path):
        payload = json.loads(easy_io.get(path, backend_args=backend_args))
    else:
        with open(path) as handle:
            payload = json.load(handle)
    if not isinstance(payload, Mapping) or payload.get("format") != ROLE_LATENT_STATS_FORMAT:
        raise ValueError(f"{path}: expected format {ROLE_LATENT_STATS_FORMAT!r}")
    roles = payload.get("roles")
    if not isinstance(roles, Mapping) or not roles:
        raise ValueError(f"{path}: no role statistics found")
    stats: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for role, entry in roles.items():
        if role not in ROLE_LATENT_STATS_ROLES:
            raise ValueError(f"{path}: unknown role {role!r}; expected {ROLE_LATENT_STATS_ROLES}")
        mean = torch.as_tensor(entry["mean"], dtype=torch.float32).reshape(-1)  # [z]
        std = torch.as_tensor(entry["std"], dtype=torch.float32).reshape(-1)  # [z]
        if mean.numel() != latent_ch or std.numel() != latent_ch:
            raise ValueError(f"{path}: role {role!r} needs {latent_ch} values, got {mean.numel()} / {std.numel()}")
        if not (torch.isfinite(mean).all() and torch.isfinite(std).all()) or bool((std <= 0).any()):
            raise ValueError(f"{path}: role {role!r} statistics must be finite with positive std")
        stats[role] = (mean, std)
    return stats


class RadarTokenizerInterface(RadarTokenizerAdapter, VideoTokenizerInterface):
    """Radar/map tokenizer (16×16 spatial / 1× temporal).

    Input is one native ARS 620 grid ``[B, 6, T, 1024, 1024]``. Latent is
    ``[B, 128, T, 64, 64]``. Decode returns the same spatial size, with a
    resolved ``{0, 1}`` mask.

    A ``doppler_representation="phase_plus_a"`` network (7 network channels) also takes the
    6-channel clip and needs the per-scan ``doppler_ambiguity`` ``[B,T]`` (m/s) at encode
    (written into channel 6); decode returns the native 6 channels and keeps the raw 7-channel
    output in ``last_raw_reconstruction`` (``doppler_phase_plus_a.decode_ambiguity`` gives ``A_hat``).
    The DiT pipeline's ``A_hat`` read (``MoTPipeline.decoded_radar_ambiguity``) releases it again.
    """

    # Raw phase_plus_a decoder output (7 channels) of the latest decode, for A_hat evaluation; None
    # once the DiT pipeline has read A_hat from it.
    last_raw_reconstruction: torch.Tensor | None = None

    def __init__(
        self,
        vae_path: str | None = None,
        *,
        object_store_credential_path_pretrained: str | None = None,
        bucket_name: str = "",
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.float32,
        sample_posterior: bool = False,
        apply_validity_mask: bool = True,
        network_config: Mapping[str, Any] | None = None,
        load_checkpoint: bool = True,
        spatial_compression_factor: int | None = None,
        spatial_compression: Sequence[int] | None = None,
        temporal_compression_factor: int | None = None,
        streaming_chunk_frames: int | None = None,
        streaming_context_frames: int | None = None,
        validity_threshold: float = DEFAULT_VALIDITY_THRESHOLD,
        latent_stats_mode: str = "payload",
        role_latent_stats_path: str | None = None,
    ) -> None:
        needs_remote = (
            (load_checkpoint or latent_stats_mode != "payload") and vae_path is not None and is_remote_uri(vae_path)
        )
        needs_remote = needs_remote or (role_latent_stats_path is not None and is_remote_uri(role_latent_stats_path))
        if object_store_credential_path_pretrained is None and needs_remote:
            object_store_credential_path_pretrained = resolve_credential_path()
        super().__init__(object_store_credential_path_pretrained)

        self.device = torch.device(device)
        self.dtype = dtype
        self.sample_posterior = sample_posterior
        self.apply_validity_mask = apply_validity_mask
        self.validity_threshold = validate_validity_threshold(validity_threshold)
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

        config = dict(DEFAULT_NETWORK_CONFIG)
        if network_config is not None:
            config.update(network_config)
        inferred_spatial, inferred_temporal = infer_radar_compression(config)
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

        self._causal = True
        self._spatial_compression_factor = spatial_compression_factor
        self._spatial_compression = spatial_compression
        self._temporal_compression_factor = temporal_compression_factor
        self._pixel_chunk_duration = 9

        from cosmos_framework.model.tokenizer.radar.network import RadarTransformerVAE

        self.model = RadarTransformerVAE(**config)
        checkpoint_payload: Mapping[str, Any] | None = None
        if load_checkpoint:
            if vae_path is None:
                raise ValueError("vae_path is required when load_checkpoint=True")
            checkpoint_payload = load_model_checkpoint(
                self.model,
                resolve_artifact_path(vae_path, bucket_name),
                backend_args=self.backend_args,
                broadcast_weights=TRAINING,
                error_prefix="Incompatible radar tokenizer checkpoint",
            )
            # load_model_checkpoint drops keys the model lacks, so check the raw payload's representation too.
            validate_plus_a_checkpoint(checkpoint_payload, self._doppler_representation())
        self.model.eval().requires_grad_(False)
        self.model.to(device=self.device, dtype=self.dtype)

        if load_checkpoint:
            assert checkpoint_payload is not None
            latent_mean, latent_std, _, _ = parse_lidar_checkpoint_stats(checkpoint_payload)
        else:
            latent_mean = torch.zeros(self.latent_ch)
            latent_std = torch.ones(self.latent_ch)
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
        # Per-role statistics (tokenizer metadata next to the checkpoint, see role_latent_stats_sidecars): for latents
        # of a given role ("radar" target scans / "map" control scans) the payload's pooled statistics are
        # replaced by that role's own raw-latent mean/std. latent_stats_mode: "payload" (legacy: pooled
        # statistics only), "role" (the metadata must exist), "role_if_present" (use it when published; a
        # fallback to the payload statistics is logged). An explicit role_latent_stats_path must exist in either
        # mode. Object-store paths are read with the tokenizer's credentials. Calls without a role keep the payload's.
        if latent_stats_mode not in LATENT_STATS_MODES:
            raise ValueError(f"latent_stats_mode must be one of {LATENT_STATS_MODES}, got {latent_stats_mode!r}")
        if latent_stats_mode == "payload" and role_latent_stats_path is not None:
            raise ValueError("role_latent_stats_path needs latent_stats_mode 'role' or 'role_if_present'")
        self.latent_stats_mode = latent_stats_mode
        self.role_latent_stats_path: str | None = None
        self._role_stats: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        if latent_stats_mode != "payload":
            if role_latent_stats_path is not None:
                if not self._artifact_exists(role_latent_stats_path):
                    raise FileNotFoundError(f"role_latent_stats_path {role_latent_stats_path} does not exist")
                self.role_latent_stats_path = role_latent_stats_path
            else:
                if vae_path is None:
                    raise ValueError("per-role latent statistics need a vae_path or role_latent_stats_path")
                candidates = role_latent_stats_sidecars(resolve_artifact_path(vae_path, bucket_name))
                self.role_latent_stats_path = next((p for p in candidates if self._artifact_exists(p)), None)
                if self.role_latent_stats_path is None:
                    if latent_stats_mode == "role":
                        raise FileNotFoundError(f"latent_stats_mode='role' but none of {candidates} exists")
                    log.warning(
                        f"latent_stats_mode='role_if_present': no per-role latent statistics at {candidates}; "
                        "using the payload's pooled statistics"
                    )
        if self.role_latent_stats_path is not None:
            role_stats = load_role_latent_stats(
                self.role_latent_stats_path, self.latent_ch, self._remote_args(self.role_latent_stats_path)
            )
            for role, (mean, std) in role_stats.items():
                self._role_stats[role] = (
                    mean.to(device=self.device, dtype=self.dtype).reshape(stats_shape),
                    std.to(device=self.device, dtype=self.dtype).reshape(stats_shape),
                )

    def _remote_args(self, path: str | None) -> dict[str, Any] | None:
        """Object-store backend args for reading tokenizer metadata (refuses a remote path without credentials)."""
        if path is not None and is_remote_uri(path) and self.backend_args is None:
            raise ValueError(f"{path}: reading per-role latent statistics from object storage needs credentials")
        return self.backend_args

    def _artifact_exists(self, path: str) -> bool:
        if is_remote_uri(path):
            return bool(easy_io.exists(path, backend_args=self._remote_args(path)))
        return os.path.exists(path)
