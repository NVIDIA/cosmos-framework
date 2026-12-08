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

"""Bundle a trained radar tokenizer as the snapshot's ``radar_vae/`` component (the radar twin of ``lidar_vae_export``).

The inference route loads a radar model's codec only from the snapshot (``inference/loading/radar.py``, no object-store
fallback), so a radar snapshot must carry::

    radar_vae/
      config.json                          # constructor settings, latent channels, scan rate, codec dtype
      diffusion_pytorch_model.safetensors  # network state + latent_mean / latent_std (FP32)

The weights are read once through the radar tokenizer's own strict loader (``RadarTokenizerInterface``: every network
key present with its shape, the ``phase_plus_a`` signature checked, the embedded latent statistics parsed), then written
as one flat FP32 safetensors file. The written bundle is read back with the inference loader before the export returns,
so a bundle the route cannot load is never left behind.

``dtype`` is the codec's compute dtype at inference, not the storage dtype (weights stay FP32): it must be the dtype the
DiT was trained with, because the DiT learned the latents that encode produced and decode reads. The GTC Berlin Nano +
front radar run encodes its radar in bfloat16 (``nano_auto_release_radar_joint.RADAR_ENCODE_DTYPE``).
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from cosmos_framework.inference.loading.radar import RADAR_BUNDLE_DIRECTORY, RADAR_CODEC_DTYPES
from cosmos_framework.runtime.io.tokenizer.radar_paths import (
    DEFAULT_CHECKPOINT_CREDENTIAL_PATH,
    is_remote_uri,
    s3_backend_args,
)

RADAR_VAE_SUBFOLDER = RADAR_BUNDLE_DIRECTORY
RADAR_VAE_WEIGHTS = "diffusion_pytorch_model.safetensors"
# The constructor fields a registered radar tokenizer config may carry, copied into the bundle as declared
# (the inference loader's ``loading/radar._CONSTRUCTOR_FIELDS``).
_BUNDLED_FIELDS = (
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


def _plain(value: Any) -> Any:
    """JSON-ready copy of a config value (tuples -> lists, DictConfig / ListConfig -> containers)."""
    from omegaconf import OmegaConf

    if OmegaConf.is_config(value):
        value = OmegaConf.to_container(value, resolve=True)
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def registered_radar_tokenizer_config(name: str) -> dict[str, Any]:
    """The constructor settings of a registered ``radar_tokenizer`` config (``configs/base/defaults/tokenizer.py``)."""
    from cosmos_framework.configs.base.defaults import tokenizer as registered

    configs = {
        "radar_tokenizer": registered.RadarTokenizerConfig,
        "radar_tokenizer_v1": registered.RadarTokenizerV1Config,
        "radar_tokenizer_v8": registered.RadarTokenizerV8Config,
    }
    if name not in configs:
        raise ValueError(f"Unknown radar tokenizer config {name!r}; expected one of {sorted(configs)}.")
    return {str(key): _plain(value) for key, value in configs[name].items() if not str(key).startswith("_")}


def radar_vae_config(tokenizer_config: Mapping[str, Any], *, fps: float, dtype: str) -> dict[str, Any]:
    """The bundle's ``config.json``: the full network constructor (defaults resolved), the declared constructor fields,
    ``latent_channels``, the scan rate the DiT places radar on and the codec dtype."""
    from cosmos_framework.model.tokenizer.radar.radar_tokenizer import DEFAULT_NETWORK_CONFIG

    if dtype not in RADAR_CODEC_DTYPES:
        raise ValueError(f"Radar codec dtype must be one of {RADAR_CODEC_DTYPES}, got {dtype!r}.")
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError(f"Radar scan rate must be positive and finite, got {fps!r}.")
    network = dict(DEFAULT_NETWORK_CONFIG)
    network.update(_plain(tokenizer_config.get("network_config") or {}))
    config: dict[str, Any] = {
        "network_config": _plain(network),
        "latent_channels": int(network["z_dim"]),
        "fps": float(fps),
        "dtype": dtype,
    }
    for key in _BUNDLED_FIELDS:
        if key in tokenizer_config and tokenizer_config[key] is not None:
            config[key] = _plain(tokenizer_config[key])
    if config.get("latent_stats_mode", "payload") != "payload":
        raise ValueError(
            "The bundle carries the checkpoint's pooled latent statistics only; per-role statistics "
            f"(latent_stats_mode={config['latent_stats_mode']!r}) are not bundled."
        )
    return config


def radar_model_declarations(config: Mapping[str, Any]) -> dict[str, Any]:
    """The root ``model.config`` fields that declare the bundled codec: what ``loading/radar.py`` and
    ``joint_sensor_requests.snapshot_joint_sensor_codecs`` read, in the published alias form."""
    tokenizer = {"_target": "radar_tokenizer_interface", "load_checkpoint": True}
    for key in ("network_config", "dtype", "fps", "latent_channels", *_BUNDLED_FIELDS):
        if key in config:
            tokenizer[key] = config[key]
    return {
        "radar_state_ch": int(config["latent_channels"]),
        "radar_fps": float(config["fps"]),
        "radar_tokenizer": tokenizer,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def export_radar_vae(
    checkpoint_path: Path,
    output_path: Path,
    *,
    tokenizer_config: Mapping[str, Any],
    fps: float,
    dtype: str,
    log: Any = print,
) -> dict[str, Any]:
    """Write ``<output_path>/radar_vae/`` from a local radar tokenizer checkpoint; returns the bundle's config.json.

    ``tokenizer_config`` holds the constructor settings (``registered_radar_tokenizer_config``); its ``vae_path`` is
    ignored, ``checkpoint_path`` names the local weights (no object store on the route).
    """
    import torch
    from safetensors.torch import save_file

    from cosmos_framework.runtime.manifests.radar_tokenizer import RadarTokenizerInterface

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Radar tokenizer checkpoint {checkpoint_path} is not a local file.")
    folder = output_path / RADAR_VAE_SUBFOLDER
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"{folder} already exists and is not empty; use a new output directory.")
    config = radar_vae_config(tokenizer_config, fps=fps, dtype=dtype)
    constructor = {key: config[key] for key in _BUNDLED_FIELDS if key in config}
    log(f"Loading the radar tokenizer {checkpoint_path} with its strict checkpoint validation ...")
    tokenizer = RadarTokenizerInterface(
        vae_path=str(checkpoint_path),
        bucket_name="",
        object_store_credential_path_pretrained=None,
        device="cpu",
        dtype=torch.float32,
        network_config=config["network_config"],
        **constructor,
    )
    if tokenizer.latent_ch != config["latent_channels"]:
        raise ValueError(
            f"Radar tokenizer has {tokenizer.latent_ch} latent channels, config says {config['latent_channels']}."
        )
    state = {
        key: (value.detach().cpu().float() if value.is_floating_point() else value.detach().cpu()).contiguous()
        for key, value in tokenizer.model.state_dict().items()
    }
    for name in ("latent_mean", "latent_std"):
        if name in state:
            raise ValueError(f"The radar network state already holds {name!r}; refusing to overwrite it.")
        state[name] = getattr(tokenizer, name).detach().cpu().float().reshape(-1).contiguous()  # [C]
    if not (torch.isfinite(state["latent_mean"]).all() and torch.isfinite(state["latent_std"]).all()):
        raise ValueError("Radar latent statistics must be finite.")
    folder.mkdir(parents=True, exist_ok=True)
    save_file(state, str(folder / RADAR_VAE_WEIGHTS))
    config["source_checkpoint"] = {"name": checkpoint_path.name, "sha256": _sha256(checkpoint_path)}
    (folder / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    validate_radar_vae(output_path, tokenizer)
    log(f"Wrote {folder}: {len(state)} tensors, {config['latent_channels']} latent channels, {fps} Hz, {dtype} codec.")
    return config


def export_configured_radar_vae(
    tokenizer_config: Mapping[str, Any], output_path: Path, radar_config: Mapping[str, Any]
) -> None:
    """Bundle the codec selected by the resolved experiment, including S3-hosted tokenizers."""
    # Metadata-only conversion does not need the checkpoint I/O dependencies.
    from cosmos_framework.checkpoint.tokenizer_lidar import resolve_artifact_path

    vae_path = tokenizer_config.get("vae_path")
    if not vae_path:
        raise ValueError("Radar checkpoint export requires radar_tokenizer.vae_path.")
    uri = resolve_artifact_path(str(vae_path), tokenizer_config.get("bucket_name") or "")
    options = {
        "tokenizer_config": tokenizer_config,
        "fps": radar_config["fps"],
        "dtype": radar_config["dtype"],
    }
    if not is_remote_uri(uri):
        export_radar_vae(Path(uri).expanduser(), output_path, **options)
        return

    from cosmos_framework.runtime.io import easy_io

    credential = tokenizer_config.get("object_store_credential_path_pretrained") or DEFAULT_CHECKPOINT_CREDENTIAL_PATH
    with TemporaryDirectory(prefix="cosmos3-radar-vae-") as directory:
        checkpoint = easy_io.copyfile_to_local(uri, directory, dst_type="dir", backend_args=s3_backend_args(credential))
        export_radar_vae(Path(checkpoint), output_path, **options)


def validate_radar_vae(output_path: Path, reference: Any) -> None:
    """Read the bundle back with the inference loader and prove it is the reference codec, tensor for tensor."""
    import torch

    from cosmos_framework.inference.loading.radar import load_snapshot_radar_tokenizer

    snapshot = _BundleOnlySnapshot(output_path)
    loaded = load_snapshot_radar_tokenizer(snapshot, device="cpu")  # type: ignore[arg-type]
    expected = reference.model.state_dict()
    actual = loaded.model.state_dict()
    if set(expected) != set(actual):
        raise ValueError(f"Bundled radar network keys differ: {sorted(set(expected) ^ set(actual))[:8]}.")
    # The loader holds the codec in its declared compute dtype; the reference was loaded in FP32.
    for key, tensor in expected.items():
        mine = actual[key].cpu()
        if not torch.equal(mine, tensor.cpu().to(mine.dtype)):
            raise ValueError(f"Bundled radar tensor {key!r} does not round-trip.")
    for name in ("latent_mean", "latent_std"):
        mine = getattr(loaded, name).cpu().reshape(-1)
        if not torch.equal(mine, getattr(reference, name).cpu().reshape(-1).to(mine.dtype)):
            raise ValueError(f"Bundled radar {name} does not round-trip.")


class _BundleOnlySnapshot:
    """The two members ``loading/radar.py`` reads, for checking a bundle before the root config.json exists."""

    def __init__(self, path: Path) -> None:
        self.path = path
        bundle = json.loads((path / RADAR_VAE_SUBFOLDER / "config.json").read_text())
        self.config = {"model": {"config": radar_model_declarations(bundle)}}
        self.transformer: dict[str, Any] = {}
