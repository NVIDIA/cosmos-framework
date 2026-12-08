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

"""Build and persist the vLLM-Omni Cosmos3 multiview deployment contract."""

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, TypeGuard

import attrs
from omegaconf import OmegaConf

from cosmos_framework.configs.base.defaults.multiview_attention import (
    FRONT_RADAR,
    RADARS,
    upgrade_saved_multiview_attention,
)
from cosmos_framework.data.sequence_packing.common.spatial_patch import normalize_spatial_patch_hw
from cosmos_framework.datasets.generator.multiview.camera_attributes import MADS_CAMERA_VIEW_MAPPING
from cosmos_framework.inference.config.caption_layout import (
    PER_VIEW_CAPTION_TASK_KEY,
    PER_VIEW_CAPTIONS_KEY,
    separate_view_text_caption_streams,
)
from cosmos_framework.tools.export.export_config_utils import load_json_object
from cosmos_framework.tools.export.radar_vae_export import radar_vae_config

COSMOS3_MULTIVIEW_BACKBONE_TYPE = "cosmos3_multiview"
COSMOS3_MULTIVIEW_PIPELINE_CLASS = "Cosmos3MultiviewPipeline"
SHARED_SLOT_ACTION_PROJECTOR = "shared_slot_linear"


def _config_value(config: Any, key: str, default: Any = None) -> Any:
    if isinstance(config, Mapping):
        return config.get(key, default)
    return getattr(config, key, default)


def shared_slot_action_export_config(model_config: Any) -> dict[str, Any] | None:
    network = _config_value(model_config, "network_config_kwargs")
    streams = _config_value(network, "cam_uva_action_streams")
    if streams is None or not _config_value(model_config, "action_gen", False):
        return None

    layout = _config_value(streams, "projector_layout")
    if layout != SHARED_SLOT_ACTION_PROJECTOR:
        raise ValueError(f"Unsupported CAM UVA action projector layout {layout!r}.")

    # The source assigns stream IDs in this order; the JSON export must keep that ID ordering explicit.
    names = ("camera_pose", "gripper")
    widths = _config_value(streams, "stream_input_widths")
    if (
        not isinstance(widths, Mapping)
        or tuple(widths) != names
        or any(type(widths[name]) is not int or widths[name] <= 0 for name in names)
    ):
        raise ValueError(f"CAM UVA stream_input_widths must give positive widths in {names!r} ID order.")

    stream_widths = [widths[name] for name in names]
    if max(stream_widths) != _config_value(model_config, "max_action_dim"):
        raise ValueError("CAM UVA's widest stream must match max_action_dim.")

    source_aliases = _config_value(streams, "type_id_aliases", {})
    if not isinstance(source_aliases, Mapping):
        raise ValueError("CAM UVA type_id_aliases must map integer IDs to stream names.")
    aliases: dict[str, int] = {}
    for alias, name in source_aliases.items():
        key = str(alias)
        if not key.isascii() or not key.isdecimal() or name not in names:
            raise ValueError(f"Invalid CAM UVA action type alias {alias!r} -> {name!r}.")
        alias_id = int(key)
        key = str(alias_id)
        if alias_id < len(names) or key in aliases:
            raise ValueError(f"CAM UVA action type alias {alias!r} shadows an existing ID.")
        aliases[key] = names.index(name)
    return {"action_stream_widths": stream_widths, "action_type_id_aliases": aliases}


def _required_config_value(config: Any, key: str, path: str) -> Any:
    value = _config_value(config, key)
    if value is None:
        raise ValueError(f"Cosmos3 multiview export requires experiment config `{path}`.")
    return value


def _required_optional_config_value(config: Any, key: str, path: str) -> Any:
    """Read a required field whose explicit value may be ``None``."""
    if isinstance(config, Mapping):
        if key not in config:
            raise ValueError(f"Cosmos3 multiview export requires experiment config `{path}`.")
        return config[key]
    if not hasattr(config, key):
        raise ValueError(f"Cosmos3 multiview export requires experiment config `{path}`.")
    return getattr(config, key)


def _require_bool(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"Cosmos3 multiview export requires `{path}` to be boolean, got {value!r}.")
    return value


def _is_finite_number(value: Any) -> TypeGuard[int | float]:
    return not isinstance(value, bool) and isinstance(value, int | float) and math.isfinite(value)


def _require_temporal_window(value: Any, path: str) -> float:
    """Convert explicit signed training bounds (-W, 0) to the deployment lookback."""
    if (
        not isinstance(value, Sequence)
        or isinstance(value, str | bytes)
        or len(value) != 2
        or not all(_is_finite_number(bound) for bound in value)
        or value[0] > 0
        or value[1] != 0
    ):
        raise ValueError(
            f"Cosmos3 multiview export requires `{path}` to be finite past-only bounds (-W, 0), got {value!r}."
        )
    return abs(float(value[0]))


def _multiview_attention_config(model_config: Any) -> Any:
    """Normalize a copy of the supported bidirectional multiview attention config."""
    if _config_value(model_config, "causal_training_strategy", "none") != "none":
        raise ValueError("Cosmos3 multiview export requires causal_training_strategy='none'.")
    if _config_value(model_config, "video_temporal_causal", False) is not False:
        raise ValueError("Cosmos3 multiview export requires bidirectional same-view attention.")
    if _config_value(model_config, "joint_attn_implementation") != "multiview":
        raise ValueError("Cosmos3 multiview export requires joint_attn_implementation='multiview'.")
    # Upgrade a copy: export must not rewrite the training config or its causal replay policy.
    attention = _required_config_value(model_config, "multiview_attention", "model.config.multiview_attention")
    attention = OmegaConf.create(attrs.asdict(attention) if attrs.has(type(attention)) else attention)
    upgrade_saved_multiview_attention(attention)
    mask = _required_config_value(attention, "mask", "model.config.multiview_attention.mask")
    if _config_value(mask, "attention_scope") != "decomposed":
        raise ValueError("Cosmos3 multiview export requires attention_scope='decomposed'.")
    expert = _required_config_value(model_config, "diffusion_expert_config", "model.config.diffusion_expert_config")
    # Current packers always repeat temporal positions across camera views.
    if _config_value(expert, "align_temporal_positions_across_views", True) is not True:
        raise ValueError("Cosmos3 multiview export requires align_temporal_positions_across_views=true.")
    return attention


def _multiview_attention_contract(model_config: Any) -> dict[str, Any]:
    """Apply Nano's stricter attention contract to the shared training config."""
    if _config_value(model_config, "causal_training_strategy") != "none":
        raise ValueError("Cosmos3-Nano-Transfer-Auto requires causal_training_strategy='none'.")
    attention = _multiview_attention_config(model_config)
    mask = attention.mask
    window = _require_temporal_window(
        mask.cross_view.temporal_window_bounds,
        "model.config.multiview_attention.mask.cross_view.temporal_window_bounds",
    )
    if _config_value(mask.cross_view, "attends_first_frame", False) is not False:
        raise ValueError("Cosmos3-Nano-Transfer-Auto does not express cross-view attends_first_frame=true.")
    # A control query always attends its own view's sensor tokens, so only the caption rule is checked here.
    if _config_value(mask, "lidar_attends_captions") is not True:
        raise ValueError("Cosmos3-Nano-Transfer-Auto requires lidar_attends_captions=true.")
    backend = _config_value(attention, "backend")
    if backend not in {"auto", "flex_triton", "flex_flash", "maskless"}:
        raise ValueError(f"Unsupported multiview training backend {backend!r}.")
    return {"cross_view_past_window_seconds": window}


def _positive_int(value: Any, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"Cosmos3 multiview export requires `{path}` to be a positive integer, got {value!r}.")
    return value


def build_rig_view_embedding_config(model_config: Any, cameras: Sequence[str]) -> dict[str, Any]:
    """Describe physical camera rows and the reserved LiDAR row shared by Auto models."""
    expert = _required_config_value(model_config, "diffusion_expert_config", "model.config.diffusion_expert_config")
    num_embeddings = _positive_int(
        _config_value(expert, "num_view_embeddings"), "diffusion_expert_config.num_view_embeddings"
    )
    # The camera IDs the reference joint inference and the MADS training datasets assign;
    # rows 0..N-2 are cameras and row N-1 is LiDAR (see models/utils/rig_view_embedding.py).
    unknown = [camera for camera in cameras if camera not in MADS_CAMERA_VIEW_MAPPING]
    if unknown:
        raise ValueError(f"Rig view embeddings require known MADS camera keys, got {unknown}.")
    camera_ids = {camera: MADS_CAMERA_VIEW_MAPPING[camera] for camera in cameras}
    if num_embeddings < 2 or max(camera_ids.values()) >= num_embeddings - 1:
        raise ValueError(
            f"num_view_embeddings={num_embeddings} must reserve all camera rows {camera_ids} and a final LiDAR row."
        )
    return {
        "num_embeddings": num_embeddings,
        "camera_ids": camera_ids,
        "lidar_id": num_embeddings - 1,
    }


def validate_rig_view_embedding(rig: Any, cameras: Sequence[str]) -> None:
    """Validate the embedding table independently of the causal/bidirectional attention contract."""
    if not isinstance(rig, dict) or set(rig) != {"num_embeddings", "camera_ids", "lidar_id"}:
        raise ValueError("Incomplete or unknown rig_view_embedding fields.")
    count = _positive_int(rig["num_embeddings"], "rig_view_embedding.num_embeddings")
    ids = rig["camera_ids"]
    if (
        count < 2
        or not isinstance(ids, dict)
        or set(ids) != set(cameras)
        or any(type(row) is not int or not 0 <= row < count - 1 for row in ids.values())
        or len(set(ids.values())) != len(ids)
    ):
        raise ValueError("Invalid rig_view_embedding.camera_ids.")
    if type(rig["lidar_id"]) is not int or rig["lidar_id"] != count - 1:
        raise ValueError("rig_view_embedding.lidar_id must be the final row.")


def _lidar_patch_size(patch: Any) -> list[int]:
    """Expand a square patch or preserve the configured height/width pair."""
    if isinstance(patch, int) and not isinstance(patch, bool):
        patch = [patch, patch]
    if not isinstance(patch, Sequence) or isinstance(patch, str | bytes) or len(patch) != 2:
        raise ValueError(f"LiDAR patch size must be (height, width), got {patch!r}.")
    return [_positive_int(side, "diffusion_expert_config.lidar_patch_spatial_hw") for side in patch]


def _sensor_embedding_contract(model_config: Any, cameras: Sequence[str], *, has_lidar: bool) -> dict[str, Any]:
    """Describe required physical rig rows and independent transformer patches over LiDAR latents."""
    expert = _required_config_value(model_config, "diffusion_expert_config", "model.config.diffusion_expert_config")
    contract: dict[str, Any] = {"rig_view_embedding": build_rig_view_embedding_config(model_config, cameras)}
    if has_lidar:
        patch = _required_config_value(
            expert, "lidar_patch_spatial_hw", "model.config.diffusion_expert_config.lidar_patch_spatial_hw"
        )
        contract["lidar_latent_patch_size_hw"] = _lidar_patch_size(patch)
    return contract


def _active_multiview_layouts(
    training_config: Any,
) -> tuple[dict[tuple[tuple[str, ...], bool], list[str]], list[str]]:
    """Return the active camera layouts plus the active dataloaders skipped for lacking camera_keys."""
    dataloader_train = _required_config_value(training_config, "dataloader_train", "dataloader_train")
    dataloaders = _required_config_value(
        dataloader_train,
        "dataloaders",
        "dataloader_train.dataloaders",
    )
    if not isinstance(dataloaders, Mapping):
        raise ValueError("Cosmos3 multiview export requires `dataloader_train.dataloaders` to be a mapping.")

    layouts: dict[tuple[tuple[str, ...], bool], list[str]] = {}
    skipped: list[str] = []
    for name, entry in dataloaders.items():
        ratio = _config_value(entry, "ratio", 0)
        if isinstance(ratio, bool) or not isinstance(ratio, int | float):
            raise ValueError(f"Dataloader {name!r} has a non-numeric ratio {ratio!r}.")
        if ratio <= 0:
            continue

        dataloader = _config_value(entry, "dataloader")
        dataset = _config_value(dataloader, "dataset")
        camera_keys = _config_value(dataset, "camera_keys")
        if camera_keys is None:
            # Non-multiview dataloaders (image, single-view video) legitimately have no
            # camera_keys, so this is not an error. Record the name anyway: a misnested
            # config resolves to the same `None` and would otherwise vanish silently.
            skipped.append(str(name))
            continue
        if not isinstance(camera_keys, Sequence) or isinstance(camera_keys, str | bytes) or not camera_keys:
            raise ValueError(f"Active multiview dataloader {name!r} must define a non-empty camera_keys sequence.")
        if not all(isinstance(camera, str) and camera for camera in camera_keys):
            raise ValueError(f"Active multiview dataloader {name!r} contains an invalid camera key.")

        cameras = tuple(camera_keys)
        if len(cameras) != len(set(cameras)):
            raise ValueError(f"Active multiview dataloader {name!r} contains duplicate camera keys.")
        if _config_value(dataset, "enable_per_camera_vae_encoding", False) is not True:
            raise ValueError(f"Active multiview dataloader {name!r} must set enable_per_camera_vae_encoding=true.")

        if _config_value(dataset, "separate_view_text_tokenization") is not True:
            raise ValueError(f"Active multiview dataloader {name!r} requires per-camera captions.")
        share_temporal_positions = _config_value(dataset, "share_vision_temporal_positions", True)
        if not isinstance(share_temporal_positions, bool):
            raise ValueError(
                f"Active multiview dataloader {name!r} has a non-boolean "
                f"share_vision_temporal_positions={share_temporal_positions!r}."
            )
        layouts.setdefault((cameras, share_temporal_positions), []).append(str(name))
    return layouts, skipped


def build_multiview_export_config(training_config: Any) -> dict[str, Any]:
    """Derive vLLM-Omni multiview metadata from a resolved training experiment."""
    model = _required_config_value(training_config, "model", "model")
    model_config = _required_config_value(model, "config", "model.config")
    attention_contract = _multiview_attention_contract(model_config)
    if not separate_view_text_caption_streams(training_config):
        raise ValueError("Cosmos3-Nano-Transfer-Auto requires per-camera captions.")
    layouts, skipped = _active_multiview_layouts(training_config)
    if not layouts:
        message = "Cosmos3 multiview export could not find an active dataloader with camera_keys in the experiment."
        if skipped:
            message += (
                f" Skipped active dataloaders without camera_keys: {skipped};"
                " check that each is nested as <name>.dataloader.dataset.camera_keys."
            )
        raise ValueError(message)
    # Use a rig that was trained jointly, independently of dataloader ordering.
    # Combining unrelated rigs would invent both a camera order and a view cap.
    cameras = max((layout for layout, _ in layouts), key=len)
    for (layout, _), names in layouts.items():
        selected = set(layout)
        if tuple(camera for camera in cameras if camera in selected) != layout:
            raise ValueError(
                "Cosmos3 multiview export requires camera layouts to be ordered subsets of one active training rig; "
                f"dataloaders {names} use {layout}, incompatible with largest rig {cameras}."
            )
    share_temporal_positions = all(share for _, share in layouts)
    if not share_temporal_positions:
        raise ValueError("vLLM-Omni Cosmos3 multiview requires share_vision_temporal_positions=true.")

    export_config = {
        **attention_contract,
        "cameras": list(cameras),
        "inference_defaults": {
            "resolution": "480",
            "fps": 30.0,
            "num_steps": 35,
            "guidance": 6.0,
            "shift": 10.0,
            "control_guidance": 1.0,
            "emphasize_control_in_prompt": True,
            "guidance_interval": None,
            "control_guidance_interval": None,
            "normalize_cfg": False,
        },
    }
    lidar_tokenizer = _config_value(model_config, "lidar_tokenizer")
    if _config_value(model_config, "lidar_state_ch") is not None and lidar_tokenizer is None:
        raise ValueError("Joint checkpoints require a complete V1.2 lidar_tokenizer configuration.")
    if lidar_tokenizer is not None:
        export_config["lidar"] = build_lidar_export_config(model_config)
    export_config.update(_sensor_embedding_contract(model_config, cameras, has_lidar=lidar_tokenizer is not None))
    validate_multiview_export_config(export_config)
    return export_config


def _plain_metadata(value: Any) -> Any:
    """Remove OmegaConf/LazyConfig containers before writing portable JSON."""
    if isinstance(value, Mapping):
        return {str(key): _plain_metadata(child) for key, child in value.items() if not str(key).startswith("_")}
    if isinstance(value, Sequence) and not isinstance(value, str | bytes):
        return [_plain_metadata(child) for child in value]
    if value is None or isinstance(value, str | bool | int | float):
        return value
    raise ValueError(f"LiDAR deployment metadata must be JSON serializable, got {type(value).__name__}.")


def build_lidar_export_config(model_config: Any) -> dict[str, Any]:
    """Persist the full V1.2 architecture and physical/streaming input contract."""
    tokenizer = _required_config_value(model_config, "lidar_tokenizer", "model.config.lidar_tokenizer")
    network = _plain_metadata(_required_config_value(tokenizer, "network_config", "lidar_tokenizer.network_config"))
    projection = _required_config_value(tokenizer, "range_projection", "lidar_tokenizer.range_projection")
    if hasattr(projection, "to_dict"):
        projection = projection.to_dict()
    projection = _plain_metadata(projection)
    if not isinstance(network, dict) or not isinstance(projection, dict):
        raise ValueError("LiDAR network_config and range_projection must be objects.")
    if _config_value(tokenizer, "sample_posterior", False):
        raise ValueError("LiDAR deployment requires posterior-mean encoding.")
    dtype = str(_config_value(tokenizer, "dtype", "float32"))
    if dtype not in {"float32", "torch.float32"}:
        raise ValueError("LiDAR deployment requires FP32 VAE execution.")
    channels = _required_config_value(model_config, "lidar_state_ch", "model.config.lidar_state_ch")
    if network.get("z_dim") != channels:
        raise ValueError("LiDAR projection width does not match the tokenizer latent channels.")
    fps = _required_config_value(model_config, "lidar_fps", "model.config.lidar_fps")
    if not _is_finite_number(fps) or fps <= 0:
        raise ValueError("LiDAR FPS must be finite and positive.")
    metadata = {
        "dtype": "float32",
        "sample_posterior": False,
        "apply_validity_mask": _require_bool(
            _config_value(tokenizer, "apply_validity_mask", True), "lidar_tokenizer.apply_validity_mask"
        ),
        "fps": float(fps),
        "latent_channels": channels,
        "temporal_compression_factor": 1,
        "spatial_compression": [16, 16],
        "network_config": network,
        "range_projection": projection,
        "streaming_chunk_frames": _required_config_value(
            tokenizer, "streaming_chunk_frames", "lidar_tokenizer.streaming_chunk_frames"
        ),
        "streaming_context_frames": _required_optional_config_value(
            tokenizer, "streaming_context_frames", "lidar_tokenizer.streaming_context_frames"
        ),
    }

    validate_lidar_export_config(metadata)
    return metadata


def validate_lidar_export_config(metadata: dict[str, Any]) -> None:
    """Validate the production tokenizer through architecture and physical input fields."""
    fields = {
        "dtype",
        "sample_posterior",
        "apply_validity_mask",
        "fps",
        "latent_channels",
        "temporal_compression_factor",
        "spatial_compression",
        "network_config",
        "range_projection",
        "streaming_chunk_frames",
        "streaming_context_frames",
    }
    if not isinstance(metadata, dict) or set(metadata) != fields:
        raise ValueError("Incomplete or unknown lidar metadata fields.")
    if metadata["dtype"] != "float32" or metadata["sample_posterior"] is not False:
        raise ValueError("LiDAR requires FP32 execution and posterior-mean encoding.")
    _require_bool(metadata["apply_validity_mask"], "lidar.apply_validity_mask")
    _positive_int(metadata["latent_channels"], "lidar.latent_channels")
    network, projection = metadata["network_config"], metadata["range_projection"]
    if not isinstance(network, dict) or not isinstance(projection, dict):
        raise ValueError("LiDAR network_config and range_projection must be objects.")
    if (
        network.get("resolution") != [128, 1808]
        or network.get("patch_size") != [2, 2]
        or not isinstance(network.get("depths"), list)
        or len(network["depths"]) != 4
        or network.get("in_channels") != 3
        or network.get("z_dim") != metadata["latent_channels"]
        or network.get("temporal_downsample") != [False, False, False]
        or metadata["spatial_compression"] != [16, 16]
        or type(metadata["temporal_compression_factor"]) is not int
        or metadata["temporal_compression_factor"] != 1
    ):
        raise ValueError("LiDAR architecture does not match the production tokenizer.")
    expected = {
        "semantic_width": 1800,
        "model_width": 1808,
        "native_height": 128,
        "model_width_transform": "circular_pad",
        "intensity_encoding": "unit",
    }
    if any(projection.get(key) != value for key, value in expected.items()):
        raise ValueError("LiDAR requires the 128x1800 metric/unit-intensity grid with circular padding to 1808.")
    minimum, maximum = projection.get("min_range_m"), projection.get("max_range_m")
    if not _is_finite_number(minimum) or not _is_finite_number(maximum) or minimum >= maximum:
        raise ValueError("LiDAR requires finite min_range_m < max_range_m.")
    fps = metadata["fps"]
    if not _is_finite_number(fps) or fps <= 0:
        raise ValueError("LiDAR FPS must be finite and positive.")
    chunk, context = metadata["streaming_chunk_frames"], metadata["streaming_context_frames"]
    _positive_int(chunk, "lidar.streaming_chunk_frames")
    if context is not None and (type(context) is not int or context < chunk):
        raise ValueError("LiDAR streaming context must be at least the positive chunk length.")


def _save_json_object(payload: dict[str, Any], path: Path) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")




def write_multiview_diffusers_metadata(
    output_path: Path, multiview_config: dict[str, Any], *, per_view_captions: bool
) -> None:
    """Add multiview transformer and pipeline metadata to a converted checkpoint."""
    if not isinstance(per_view_captions, bool):
        raise ValueError("Root config.per_view_captions must be boolean; re-export the checkpoint.")
    if per_view_captions is not True:
        raise ValueError("Cosmos3-Nano-Transfer-Auto requires root per_view_captions=true.")
    validate_multiview_export_config(multiview_config)
    transformer_config_path = output_path / "transformer" / "config.json"
    transformer_config = load_json_object(transformer_config_path)
    transformer_config["backbone_type"] = COSMOS3_MULTIVIEW_BACKBONE_TYPE
    transformer_config["multiview"] = multiview_config
    _save_json_object(transformer_config, transformer_config_path)

    model_index_path = output_path / "model_index.json"
    model_index = load_json_object(model_index_path)
    model_index["_class_name"] = COSMOS3_MULTIVIEW_PIPELINE_CLASS
    _save_json_object(model_index, model_index_path)


def validate_multiview_export_config(deployment: dict[str, Any]) -> None:
    """Reject incomplete and obsolete deployment metadata without migration."""
    if not isinstance(deployment, dict):
        raise ValueError("multiview must be a JSON object.")
    required = {"cameras", "cross_view_past_window_seconds", "rig_view_embedding", "inference_defaults"}
    allowed = required | {"lidar", "lidar_latent_patch_size_hw"}
    if missing := required - deployment.keys():
        raise ValueError(f"Incomplete multiview metadata: {sorted(missing)}.")
    if unknown := deployment.keys() - allowed:
        raise ValueError(f"Unknown multiview fields: {sorted(unknown)}.")
    window = deployment["cross_view_past_window_seconds"]
    if not _is_finite_number(window) or window < 0:
        raise ValueError("cross_view_past_window_seconds must be finite and non-negative.")
    cameras = deployment["cameras"]
    if (
        not isinstance(cameras, list)
        or not cameras
        or not all(isinstance(v, str) and v for v in cameras)
        or len(set(cameras)) != len(cameras)
    ):
        raise ValueError("cameras must contain unique nonempty camera keys.")
    validate_rig_view_embedding(deployment["rig_view_embedding"], cameras)
    defaults = deployment["inference_defaults"]
    fields = {
        "resolution",
        "fps",
        "num_steps",
        "guidance",
        "shift",
        "control_guidance",
        "emphasize_control_in_prompt",
        "guidance_interval",
        "control_guidance_interval",
        "normalize_cfg",
    }
    if not isinstance(defaults, dict) or set(defaults) != fields:
        raise ValueError("Incomplete or unknown inference_defaults fields.")
    if defaults["resolution"] not in ("480", "720"):
        raise ValueError("inference_defaults.resolution must be 480 or 720.")
    for name in ("fps", "guidance", "shift", "control_guidance"):
        if not _is_finite_number(defaults[name]) or defaults[name] < 0:
            raise ValueError(f"inference_defaults.{name} must be finite and non-negative.")
    _positive_int(defaults["num_steps"], "inference_defaults.num_steps")
    if defaults["fps"] == 0 or defaults["shift"] == 0:
        raise ValueError("inference_defaults requires positive FPS and shift.")
    for name in ("emphasize_control_in_prompt", "normalize_cfg"):
        _require_bool(defaults[name], f"inference_defaults.{name}")
    for name in ("guidance_interval", "control_guidance_interval"):
        interval = defaults[name]
        if interval is not None and (
            not isinstance(interval, list | tuple)
            or len(interval) != 2
            or not all(_is_finite_number(v) for v in interval)
            or interval[0] >= interval[1]
        ):
            raise ValueError(f"inference_defaults.{name} must be two finite increasing bounds or null.")
    if "lidar" in deployment:
        validate_lidar_export_config(deployment["lidar"])
        patch = deployment.get("lidar_latent_patch_size_hw")
        if not isinstance(patch, list) or len(patch) != 2:
            raise ValueError("LiDAR requires explicit lidar_latent_patch_size_hw.")
        for side in patch:
            _positive_int(side, "lidar_latent_patch_size_hw")
    elif "lidar_latent_patch_size_hw" in deployment:
        raise ValueError("lidar_latent_patch_size_hw requires lidar metadata.")


def validate_multiview_attention_metadata(deployment: dict[str, Any], model: dict[str, Any]) -> None:
    """Reject stale HF attention and sensor metadata before copying weights to Diffusers."""
    validate_multiview_export_config(deployment)
    config = _required_config_value(model, "config", "model.config")
    expected = _multiview_attention_contract(config)
    has_lidar = _config_value(config, "lidar_tokenizer") is not None
    if (_config_value(config, "lidar_state_ch") is not None or "lidar" in deployment) and not has_lidar:
        raise ValueError("Joint checkpoints require complete source lidar_tokenizer metadata.")
    expected.update(_sensor_embedding_contract(config, deployment["cameras"], has_lidar=has_lidar))
    if has_lidar:
        expected["lidar"] = build_lidar_export_config(config)
    for key, value in expected.items():
        if deployment.get(key) != value:
            raise ValueError(
                f"Stale multiview metadata: {key}={deployment.get(key)!r}, source requires {value!r}. Re-export through DCP -> HF -> Diffusers."
            )


def carry_exported_caption_metadata(config_dict: dict[str, Any], exported_config: Mapping[str, Any]) -> None:
    """Copy the caption-layout keys from an exported config into a converted one.

    ``export_model`` records the layout at the top level of its ``config.json``, but the diffusers
    converter rebuilds that file from the VLM config it copies in and then overwrites only a
    handful of keys, so everything else the export recorded is dropped. Serving reads
    ``per_view_captions`` from the top level of whichever config it opens, and its default is
    ``False``: a per-camera-caption checkpoint that arrives without the key is served as one merged
    prompt, which is wrong and silent. ``per_view_caption_task`` names the system prompt those
    captions carried, and losing it swaps the opening turn of every caption just as quietly.

    Keys absent from the export stay absent here. A checkpoint exported before these keys existed
    has no layout to carry, and inventing ``False`` for it would claim knowledge the export does
    not have.
    """
    for key in (PER_VIEW_CAPTIONS_KEY, PER_VIEW_CAPTION_TASK_KEY):
        if key in exported_config:
            config_dict[key] = exported_config[key]
