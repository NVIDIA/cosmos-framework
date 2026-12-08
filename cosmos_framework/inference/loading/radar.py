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

"""Load the snapshot's native radar tokenizer without an object-store fallback (the radar twin of ``loading/lidar.py``).

The model's declared tokenizer (``model.config.radar_tokenizer``) and the bundled ``radar_vae/config.json`` must describe
the same sensor; the network/codec math remains owned by ``runtime.manifests.radar_tokenizer``, this module only checks
the receiving document and binds its local weight file. The bundle is written by ``tools/export/radar_vae_export.py``
(through ``tools/export/hf_snapshot.py --radar-tokenizer-checkpoint``); a checkpoint that declares ``radar_state_ch``
without the bundle fails here by name (retirement map item 3a, row 14).

The bundle's ``dtype`` is the codec's compute dtype: float32, or bfloat16 for a DiT trained on bfloat16 radar latents
(the GTC Berlin Nano + front radar run). The weights themselves are stored in float32 either way.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

    from cosmos_framework.checkpoint.formats.diffusers import DiffusersSnapshot
    from cosmos_framework.runtime.manifests.radar_tokenizer import RadarTokenizerInterface

RADAR_BUNDLE_DIRECTORY = "radar_vae"
# The codec compute dtypes a bundle may declare; the DiT must be read with the dtype it was trained on.
RADAR_CODEC_DTYPES = ("float32", "bfloat16")
_RADAR_TARGETS = {
    "radar_tokenizer_interface",
    "cosmos_framework.runtime.manifests.radar_tokenizer.RadarTokenizerInterface",
}
_TRANSPORT_KEYS = {"_target", "_target_", "_type"}
# The constructor fields the bundle may carry (RadarTokenizerInterface.__init__), copied as declared.
_CONSTRUCTOR_FIELDS = (
    "network_config",
    "sample_posterior",
    "apply_validity_mask",
    "spatial_compression_factor",
    "spatial_compression",
    "temporal_compression_factor",
    "streaming_chunk_frames",
    "streaming_context_frames",
    "validity_threshold",
    "latent_stats_mode",
)


def _mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"Published radar settings must provide a mapping for {label}.")
    return dict(value)


def _normalized(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _normalized(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalized(item) for item in value]
    return value


@dataclass
class RadarSnapshotSettings:
    """Validated local artifact binding; no instantiated network or request state."""

    weights: Path
    constructor: dict[str, Any]
    latent_channels: int
    fps: float
    dtype: str


def published_radar_tokenizer_settings(snapshot: DiffusersSnapshot) -> RadarSnapshotSettings:
    """Resolve the bundled radar codec and reject contradictory architecture/sensor declarations."""
    model = _mapping(snapshot.config.get("model"), "model")
    config = _mapping(model.get("config"), "model.config")
    settings = _mapping(config.get("radar_tokenizer"), "model.config.radar_tokenizer")
    if settings.get("load_checkpoint", True) is not True:
        raise ValueError("Published radar inference requires real checkpoint loading, not random-weight construction.")
    for key in _TRANSPORT_KEYS:
        if key in settings and settings[key] not in _RADAR_TARGETS:
            raise ValueError(
                f"Unsupported published radar tokenizer {settings[key]!r}; expected the native radar codec."
            )
    directory = snapshot.path / RADAR_BUNDLE_DIRECTORY
    metadata_path, weights = directory / "config.json", directory / "diffusion_pytorch_model.safetensors"
    if not metadata_path.is_file() or not weights.is_file():
        raise FileNotFoundError(
            f"Radar generation requires {RADAR_BUNDLE_DIRECTORY}/config.json and diffusion_pytorch_model.safetensors in "
            "the snapshot; this checkpoint publishes no radar tokenizer bundle."
        )
    bundle = _mapping(json.loads(metadata_path.read_text()), f"{RADAR_BUNDLE_DIRECTORY}/config.json")
    dtype = str(bundle.get("dtype", "float32"))
    if dtype not in RADAR_CODEC_DTYPES:
        raise ValueError(
            f"Published native radar inference requires a float32 or bfloat16 codec policy, got {dtype!r}."
        )
    network = _mapping(bundle.get("network_config"), f"{RADAR_BUNDLE_DIRECTORY}.network_config")
    latent_channels = int(bundle["latent_channels"])
    if network.get("z_dim", latent_channels) != latent_channels or config.get("radar_state_ch") != latent_channels:
        raise ValueError("Published radar latent channels disagree between model and bundled tokenizer.")
    fps = float(bundle["fps"])
    if (
        not math.isfinite(fps)
        or fps <= 0
        or (config.get("radar_fps") is not None and float(config["radar_fps"]) != fps)
    ):
        raise ValueError("Published radar fps disagrees between model and bundled tokenizer.")
    for field in (*_CONSTRUCTOR_FIELDS, "dtype", "fps", "latent_channels"):
        if field in settings and _normalized(settings[field]) != _normalized(bundle.get(field)):
            raise ValueError(f"Published radar model tokenizer.{field} disagrees with the bundled tokenizer.")
    constructor = {key: deepcopy(bundle[key]) for key in _CONSTRUCTOR_FIELDS if key in bundle}
    return RadarSnapshotSettings(weights, constructor, latent_channels, fps, dtype)


def load_snapshot_radar_tokenizer(
    snapshot: DiffusersSnapshot, *, device: str | torch.device = "cuda"
) -> RadarTokenizerInterface:
    """Load the native radar codec from local HF files in its declared compute dtype (float32 or bfloat16)."""
    import torch

    from cosmos_framework.runtime.manifests.radar_tokenizer import RadarTokenizerInterface

    settings = published_radar_tokenizer_settings(snapshot)
    codec = RadarTokenizerInterface(
        vae_path=str(settings.weights),
        bucket_name="",
        object_store_credential_path_pretrained=None,
        device=device,
        dtype=getattr(torch, settings.dtype),
        **settings.constructor,
    )
    if codec.latent_ch != settings.latent_channels:
        raise ValueError("Loaded radar tokenizer latent channels do not match the snapshot.")
    return codec
