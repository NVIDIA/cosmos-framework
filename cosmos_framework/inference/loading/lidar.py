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

"""Load the snapshot's native V1 LiDAR tokenizer without an object-store fallback.

The model's declared tokenizer, exported ``multiview.lidar`` metadata and bundled
``lidar_vae/config.json`` must describe the same sensor. The network/codec math
remains owned by ``runtime.manifests.lidar_tokenizer_v1``; this module only checks
the receiving document and binds its local weight file.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cosmos_framework.data.tokenizer.lidar.range_projection import LidarRangeProjectionConfig

if TYPE_CHECKING:
    import torch

    from cosmos_framework.checkpoint.formats.diffusers import DiffusersSnapshot
    from cosmos_framework.runtime.manifests.lidar_tokenizer_v1 import LidarTokenizerV1Interface

_V1_TARGETS = {
    "lidar_tokenizer_v1_interface",
    "cosmos_framework.runtime.manifests.lidar_tokenizer.LidarTokenizerV1Interface",
    "cosmos_framework.runtime.manifests.lidar_tokenizer_v1.LidarTokenizerV1Interface",
}
_TRANSPORT_KEYS = {"_target", "_target_", "_type"}


def _mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"Published {label} must be an object.")
    return dict(value)


def projection_from_config(value: Any) -> LidarRangeProjectionConfig:
    """Read projection fields from a training or exported-tokenizer configuration."""
    values = _mapping(value, "LiDAR range_projection")
    for key in _TRANSPORT_KEYS:
        values.pop(key, None)
    return LidarRangeProjectionConfig.from_dict(values)


def _normalized(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _normalized(item) for key, item in value.items() if key not in _TRANSPORT_KEYS}
    if isinstance(value, (tuple, list)):
        return [_normalized(item) for item in value]
    return value


@dataclass(frozen=True)
class LidarSnapshotSettings:
    """Validated local artifact binding; no instantiated network or request state."""

    weights: Path
    constructor: dict[str, Any]
    latent_channels: int
    fps: float
    range_projection: LidarRangeProjectionConfig
    camera_keys: tuple[str, ...]


def published_lidar_tokenizer_settings(
    snapshot: DiffusersSnapshot,
    *,
    expected_training_cameras: Sequence[str] | None = None,
) -> LidarSnapshotSettings:
    """Resolve the bundled codec and reject contradictory architecture/sensor declarations.

    ``expected_training_cameras`` names the complete ordered export/training rig,
    not a request's valid camera subset. It prevents using an unrelated base's
    eleven-camera metadata for a differently trained seven-camera student.
    """
    model = _mapping(snapshot.config.get("model"), "model")
    config = _mapping(model.get("config"), "model.config")
    settings = _mapping(config.get("lidar_tokenizer"), "model.config.lidar_tokenizer")
    if settings.get("load_checkpoint", True) is not True:
        raise ValueError("Published LiDAR inference requires real checkpoint loading, not random-weight construction.")
    for key in _TRANSPORT_KEYS:
        if key in settings and settings[key] not in _V1_TARGETS:
            raise ValueError(f"Unsupported published LiDAR tokenizer {settings[key]!r}; expected the native V1 codec.")
    directory = snapshot.path / "lidar_vae"
    metadata_path, weights = directory / "config.json", directory / "diffusion_pytorch_model.safetensors"
    if not metadata_path.is_file() or not weights.is_file():
        raise FileNotFoundError(
            "LiDAR generation requires lidar_vae/config.json and diffusion_pytorch_model.safetensors in the snapshot."
        )
    bundle = _mapping(json.loads(metadata_path.read_text()), "lidar_vae/config.json")
    if bundle.get("dtype") != "float32":
        raise ValueError("Published native V1 LiDAR inference requires the float32 codec policy.")
    network = _mapping(bundle.get("network_config"), "lidar_vae.network_config")
    projection = projection_from_config(bundle.get("range_projection"))
    latent_channels = int(bundle["latent_channels"])
    if network.get("in_channels") != 3 or network.get("out_channels") != 3:
        raise ValueError("Published V1 LiDAR tokenizer must carry metric range, unit intensity and validity channels.")
    if network.get("z_dim") != latent_channels or config.get("lidar_state_ch") != latent_channels:
        raise ValueError("Published LiDAR latent channels disagree between model and bundled tokenizer.")
    if tuple(network.get("resolution", ())) != (projection.native_height, projection.model_width):
        raise ValueError("Published LiDAR network resolution disagrees with its range projection.")
    fps = float(bundle["fps"])
    if (
        not math.isfinite(fps)
        or fps <= 0
        or (config.get("lidar_fps") is not None and float(config["lidar_fps"]) != fps)
    ):
        raise ValueError("Published LiDAR fps disagrees between model and bundled tokenizer.")
    multiview = _mapping(snapshot.transformer.get("multiview", {}), "transformer.multiview")
    declarations = [("model tokenizer", settings)]
    if multiview.get("lidar") is not None:
        declarations.append(("transformer.multiview.lidar", _mapping(multiview["lidar"], "multiview.lidar")))
    fields = (
        "dtype",
        "sample_posterior",
        "apply_validity_mask",
        "fps",
        "latent_channels",
        "spatial_compression",
        "temporal_compression_factor",
        "streaming_chunk_frames",
        "streaming_context_frames",
    )
    for label, declared in declarations:
        for field in fields:
            if field in declared and _normalized(declared[field]) != _normalized(bundle.get(field)):
                raise ValueError(f"Published LiDAR {label}.{field} disagrees with the bundled tokenizer.")
        if "range_projection" in declared and projection_from_config(declared["range_projection"]) != projection:
            raise ValueError(f"Published LiDAR {label}.range_projection disagrees with the bundled tokenizer.")
        if "network_config" in declared:
            for key, value in _mapping(declared["network_config"], label + ".network_config").items():
                if _normalized(value) != _normalized(network.get(key)):
                    raise ValueError(
                        f"Published LiDAR {label}.network_config.{key} disagrees with the bundled tokenizer."
                    )
    cameras = tuple(multiview.get("cameras", ()))
    if not all(isinstance(key, str) for key in cameras) or len(cameras) != len(set(cameras)):
        raise ValueError("Published multiview cameras must be distinct camera-key strings.")
    if expected_training_cameras is not None and tuple(expected_training_cameras) != cameras:
        raise ValueError("Published snapshot camera rig does not match the expected training rig.")
    rig = multiview.get("rig_view_embedding")
    if rig is not None:
        rig = _mapping(rig, "multiview.rig_view_embedding")
        ids = _mapping(rig.get("camera_ids"), "multiview.rig_view_embedding.camera_ids")
        count, lidar_id = rig.get("num_embeddings"), rig.get("lidar_id")
        if not isinstance(count, int) or count <= 0 or not isinstance(lidar_id, int) or not 0 <= lidar_id < count:
            raise ValueError("Published LiDAR rig embedding dimensions are invalid.")
        if any(key not in ids for key in cameras) or any(
            not isinstance(value, int) or not 0 <= value < count or value == lidar_id for value in ids.values()
        ):
            raise ValueError("Published camera and LiDAR rig IDs are missing, out of bounds or overlapping.")
        expert = _mapping(config.get("diffusion_expert_config", {}), "model.config.diffusion_expert_config")
        if "num_view_embeddings" in expert and expert["num_view_embeddings"] != count:
            raise ValueError("Published model and multiview rig embedding dimensions disagree.")
    constructor = {
        key: deepcopy(bundle[key])
        for key in (
            "network_config",
            "dtype",
            "sample_posterior",
            "apply_validity_mask",
            "spatial_compression",
            "temporal_compression_factor",
            "streaming_chunk_frames",
            "streaming_context_frames",
        )
        if key in bundle
    }
    constructor["range_projection"] = projection
    return LidarSnapshotSettings(weights, constructor, latent_channels, fps, projection, cameras)


def load_snapshot_lidar_tokenizer(
    snapshot: DiffusersSnapshot,
    *,
    device: str | torch.device = "cuda",
    expected_training_cameras: Sequence[str] | None = None,
) -> LidarTokenizerV1Interface:
    """Load the native codec from local HF files; preserve its declared float32 policy."""
    from cosmos_framework.runtime.manifests.lidar_tokenizer_v1 import LidarTokenizerV1Interface

    settings = published_lidar_tokenizer_settings(snapshot, expected_training_cameras=expected_training_cameras)
    codec = LidarTokenizerV1Interface(
        vae_path=str(settings.weights),
        bucket_name="",
        object_store_credential_path_pretrained=None,
        device=device,
        **settings.constructor,
    )
    if codec.latent_ch != settings.latent_channels:
        raise ValueError("Loaded LiDAR tokenizer latent channels do not match the snapshot.")
    return codec
