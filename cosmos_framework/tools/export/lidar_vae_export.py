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

"""Export and validate the complete V1.2 LiDAR VAE without runtime integration."""

from __future__ import annotations

import inspect
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cosmos_framework.tools.export.export_config_utils import load_json_object
from cosmos_framework.tools.export.multiview_export import (
    _config_value,
    _plain_metadata,
    _save_json_object,
)

if TYPE_CHECKING:
    import torch

LIDAR_VAE_SUBFOLDER = "lidar_vae"
LIDAR_VAE_WEIGHTS = "diffusion_pytorch_model.safetensors"
_REEXPORT_MESSAGE = "Re-run cosmos_framework.tools.export.export_model from the DCP checkpoint to export the complete V1.2 lidar_vae."


def validate_lidar_vae_destination(output_path: Path) -> None:
    """Prevent a unified export from leaving obsolete split components behind."""
    for name in ("lidar_encoder", "lidar_decoder"):
        legacy = output_path / name
        if legacy.exists() or legacy.is_symlink():
            raise ValueError(f"Legacy LiDAR component at {legacy}; use a fresh output directory for lidar_vae export.")


def _resolve_network_config(network_config: dict[str, Any]) -> dict[str, Any]:
    from cosmos_framework.model.tokenizer.lidar.network.transformer_vae import TransformerVAE

    arguments = inspect.signature(TransformerVAE).bind(**network_config)
    arguments.apply_defaults()
    return _plain_metadata(arguments.arguments)


def _load_lidar_tokenizer(model_config: Any) -> tuple[Any, dict[str, Any]]:
    from cosmos_framework.configs.core import instantiate as lazy_instantiate
    from cosmos_framework.model.tokenizer.lidar.codec_v1 import DEFAULT_NETWORK_CONFIG

    tokenizer_config = dict(_config_value(model_config, "lidar_tokenizer"))
    tokenizer_config.update(device="cpu", dtype="float32", load_checkpoint=True)
    # Match the interface's defaults before freezing the network constructor defaults.
    network_config = dict(DEFAULT_NETWORK_CONFIG)
    network_config.update(_plain_metadata(tokenizer_config["network_config"]))
    return lazy_instantiate(tokenizer_config), _resolve_network_config(network_config)


def _validate_metadata(config: dict[str, Any], deployment_config: dict[str, Any]) -> None:
    from cosmos_framework.data.tokenizer.lidar.range_projection import LidarRangeProjectionConfig

    for key, expected in deployment_config.items():
        if key == "network_config":
            # The component additionally spells out constructor defaults absent from
            # the experiment metadata; every explicit experiment setting must agree.
            if not isinstance(config.get(key), dict) or any(
                config[key].get(name) != value for name, value in expected.items()
            ):
                raise ValueError("LiDAR VAE network_config disagrees with transformer deployment metadata.")
        elif config.get(key) != expected:
            raise ValueError(f"LiDAR VAE {key} disagrees with transformer deployment metadata.")
    if missing := deployment_config.keys() - config.keys():
        raise ValueError(f"Incomplete LiDAR VAE metadata: {sorted(missing)}.")
    if unknown := config.keys() - deployment_config.keys():
        raise ValueError(f"Unknown LiDAR VAE metadata fields: {sorted(unknown)}.")
    if config.get("dtype") != "float32" or config.get("sample_posterior") is not False:
        raise ValueError("LiDAR VAE requires V1.2, FP32, and posterior-mean encoding.")
    if not isinstance(config.get("apply_validity_mask"), bool):
        raise ValueError("LiDAR VAE apply_validity_mask must be boolean.")
    network = config["network_config"]
    if _resolve_network_config(network) != network:
        raise ValueError("LiDAR VAE network_config must include resolved constructor defaults.")
    if (
        network["resolution"] != [128, 1808]
        or network["patch_size"] != [2, 2]
        or len(network["depths"]) != 4
        or network["in_channels"] != 3
        or network["out_channels"] != 3
        or network["predict_validity"]
        or network["mask_as_input"]
        or network["formulation"] != "VAE"
        or network["z_dim"] != config["latent_channels"]
        or any(network["temporal_downsample"])
        or any(network["temporal_upsample"] or [])
        or any(network["decoder_temporal_upsample"] or [])
        or config["spatial_compression"] != [16, 16]
        or config["temporal_compression_factor"] != 1
        or [
            size * 2 ** (len(network["decoder_depths"] or network["depths"]) - 1)
            for size in (network["out_patch_size"] or network["patch_size"])
        ]
        != [16, 16]
    ):
        raise ValueError("LiDAR VAE architecture does not match the production V1.2 geometry and channel layout.")
    projection = LidarRangeProjectionConfig.from_dict(config["range_projection"])
    if (
        (projection.native_height, projection.semantic_width, projection.model_width) != (128, 1800, 1808)
        or projection.model_width_transform != "circular_pad"
        or not all(math.isfinite(value) for value in (projection.min_range_m, projection.max_range_m, config["fps"]))
        or config["fps"] <= 0
    ):
        raise ValueError("LiDAR VAE requires V1.2 circular padding, finite range bounds, and positive finite FPS.")
    chunk, context = config["streaming_chunk_frames"], config["streaming_context_frames"]
    if type(chunk) is not int or chunk < 1 or (context is not None and (type(context) is not int or context < chunk)):
        raise ValueError("LiDAR VAE streaming context must be at least the positive chunk length.")


def _expected_state(config: dict[str, Any]) -> dict[str, torch.Tensor]:
    import torch
    from accelerate import init_empty_weights

    from cosmos_framework.model.tokenizer.lidar.network.transformer_vae import TransformerVAE

    # Keep shape arithmetic and coordinate buffers on CPU: the reference constructor
    # calls .tolist() on geometry tensors, which a blanket meta-device context forbids.
    with init_empty_weights(include_buffers=False):
        model = TransformerVAE(**config["network_config"]).float()
    state = model.state_dict()
    for name in ("latent_mean", "latent_std"):
        state[name] = torch.empty(1, config["latent_channels"], 1, 1, 1, device="meta", dtype=torch.float32)
    return state


def _validate_statistics(mean: torch.Tensor, std: torch.Tensor) -> None:
    import torch

    if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std <= 0).any():
        raise ValueError("LiDAR latent statistics must be finite with positive standard deviations.")


def validate_lidar_vae(checkpoint_path: Path, deployment_config: dict[str, Any]) -> Path:
    """Validate a component before loading the transformer; read only headers and stats."""
    from safetensors import SafetensorError, safe_open

    folder = checkpoint_path / LIDAR_VAE_SUBFOLDER
    if not all((folder / name).is_file() for name in ("config.json", LIDAR_VAE_WEIGHTS)):
        raise ValueError(
            f"Incomplete joint HF artifact: {folder}/config.json and {LIDAR_VAE_WEIGHTS} are required. {_REEXPORT_MESSAGE}"
        )
    try:
        config = load_json_object(folder / "config.json")
        _validate_metadata(config, deployment_config)
        expected = _expected_state(config)
        with safe_open(folder / LIDAR_VAE_WEIGHTS, framework="pt", device="cpu") as weights:
            actual_keys = set(weights.keys())
            if actual_keys != set(expected):
                raise ValueError(
                    f"LiDAR VAE tensor inventory mismatch: missing={sorted(set(expected) - actual_keys)}, "
                    f"unexpected={sorted(actual_keys - set(expected))}."
                )
            for name, tensor in expected.items():
                header = weights.get_slice(name)
                if tuple(header.get_shape()) != tuple(tensor.shape):
                    raise ValueError(
                        f"LiDAR VAE tensor {name} has shape {header.get_shape()}, expected {list(tensor.shape)}."
                    )
                if tensor.is_floating_point() and header.get_dtype() != "F32":
                    raise ValueError(f"LiDAR VAE tensor {name} must be FP32, got {header.get_dtype()}.")
            _validate_statistics(weights.get_tensor("latent_mean"), weights.get_tensor("latent_std"))
    except (KeyError, TypeError, ValueError, SafetensorError) as exc:
        raise ValueError(f"Invalid LiDAR VAE artifact: {exc} {_REEXPORT_MESSAGE}") from exc
    return folder


def export_lidar_vae(model_config: Any, output_path: Path, config: dict[str, Any]) -> None:
    """Load with reference checkpoint validation; export the complete inference VAE and stats."""
    from safetensors.torch import save_file

    validate_lidar_vae_destination(output_path)
    tokenizer, network_config = _load_lidar_tokenizer(model_config)
    vae_config = dict(config, network_config=network_config)
    _validate_metadata(vae_config, config)
    state = {
        key: (value.detach().cpu().float() if value.is_floating_point() else value.detach().cpu()).contiguous()
        for key, value in tokenizer.model.state_dict().items()
    }
    for name in ("latent_mean", "latent_std"):
        state[name] = getattr(tokenizer, name).detach().cpu().float().contiguous()
    _validate_statistics(state["latent_mean"], state["latent_std"])
    folder = output_path / LIDAR_VAE_SUBFOLDER
    folder.mkdir(parents=True, exist_ok=True)
    save_file(state, folder / LIDAR_VAE_WEIGHTS)
    _save_json_object(vae_config, folder / "config.json")
    validate_lidar_vae(output_path, config)
