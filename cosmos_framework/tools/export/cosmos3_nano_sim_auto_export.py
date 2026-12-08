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

"""Cosmos3-Nano-Sim-Auto export contract: the rolling causal multiview student for vLLM-Omni.

Stage 1 (``export_model.py --cosmos3-nano-sim-auto``) derives one strict manifest
from a resolved student training selector with explicit rolling inference overrides
and the materialized checkpoint: the sensor clock and chunk
partition, the KV ring, the replay visibility policy, the segmented prompt policy,
mRoPE constants, the fixed-step student schedule and the V1.2 LiDAR tokenizer
contract. Stage 2 (``convert_model_to_diffusers.py``) embeds it under
``transformer/config.json["cosmos3_nano_sim_auto"]`` and names the
``Cosmos3NanoSimAutoPipeline``. The same field set is validated on both sides, so a
manifest that vLLM-Omni cannot consume fails here first.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from cosmos_framework.inference.preprocessing.omni_requests import MADS_CANONICAL_INFERENCE_VIEWS
from cosmos_framework.tools.export.cosmos3_nano_sim_bimanual_action_contract import canonical_sha256
from cosmos_framework.tools.export.cosmos3_nano_sim_bimanual_export import (
    inspect_safetensors,
    sha256_checkpoint,
)
from cosmos_framework.tools.export.multiview_export import (
    COSMOS3_MULTIVIEW_BACKBONE_TYPE,
    build_lidar_export_config,
    build_rig_view_embedding_config,
    validate_rig_view_embedding,
)

SIM_AUTO_SCHEMA_VERSION = 1
SIM_AUTO_ARTIFACT_KEY = "cosmos3_nano_sim_auto"
SIM_AUTO_PIPELINE_CLASS = "Cosmos3NanoSimAutoPipeline"
SIM_AUTO_MANIFEST_FILENAME = "cosmos3_nano_sim_auto_manifest.json"
SIM_AUTO_ARTIFACT_FILENAME = "cosmos3_nano_sim_auto_artifact.json"
# Seven framed MADS captions (system prompt, rig header, caption) can exceed 8192 tokens;
# vLLM-Omni rejects requests above this capacity, so keep a margin.
DEFAULT_TEXT_CACHE_MAX_LEN = 16384

#: The replay/prompt policy the vLLM-Omni planner implements. Anything else is a different model.
_REQUIRED_REPLAY = {
    "control_visibility": "causal",
    "controls_read_strict_past_clean_rgb": True,
    "clean_pass_causality": "chunk",
    "attention_scope": "decomposed",
    "deduplicate_cross_view": True,
}
_REQUIRED_PROMPT = {
    "policy": "segmented",
    "text_position_mode": "fixed",
    "context_before": 0,
    "context_after": 0,
    "media_text_extent": None,
    "media_rope_scale": 1.0,
    "sink_age_cap_seconds": None,
}

_ARTIFACT_FIELDS = {
    "schema_version",
    "checkpoint_id",
    "checkpoint_iteration",
    "checkpoint_hash",
    "attention_mode",
    "video_temporal_causal",
    "cameras",
    "rig_view_embedding",
    "rgb",
    "lidar",
    "lidar_latent_patch_size_hw",
    "chunk",
    "ring",
    "replay",
    "prompt",
    "mrope",
    "fixed_step_sampler_config",
    "inference_defaults",
}
_RGB_FIELDS = {"latent_channels", "latent_patch_size", "vae_spatial_compression_factor", "temporal_compression_factor"}
_CHUNK_FIELDS = {"frames_per_chunk"}
_RING_FIELDS = {"cache_chunks", "sink_chunks"}
_REPLAY_FIELDS = {
    *_REQUIRED_REPLAY,
    "cross_view_past_window_seconds",
    "lidar_attends_captions",
}
_PROMPT_FIELDS = {
    *_REQUIRED_PROMPT,
    "text_sink_tokens",
    "use_first_chunk_only",
    "system_prompt_rgb",
    "system_prompt_joint",
    "fractional_duration",
    "emphasize_control_in_prompt",
    "text_cache_max_len",
}
_MROPE_FIELDS = {"temporal_modality_margin", "reset_spatial_ids", "base_fps", "enable_fps_modulation"}
_SAMPLER_FIELDS = {"t_list", "sample_type", "num_train_timesteps"}
_DEFAULTS_FIELDS = {"resolution", "fps", "guidance", "control_guidance"}

# Generation weights every Sim-Auto diffusers export must carry (same MoT layout as Cosmos3).
_DIFFUSERS_REQUIRED_GROUPS: dict[str, str] = {
    "generation q projection": ".add_q_proj.",
    "generation k projection": ".add_k_proj.",
    "generation v projection": ".add_v_proj.",
    "generation output projection": ".to_add_out.",
    "generation q norm": ".norm_added_q.",
    "generation k norm": ".norm_added_k.",
    "generation MLP": ".mlp_moe_gen.",
    "time embedding": "time_embedder.",
    "video input projection": "proj_in.",
    "video output projection": "proj_out.",
}
_DIFFUSERS_LIDAR_GROUPS: dict[str, str] = {
    "LiDAR input projection": "lidar_proj_in.",
    "LiDAR output projection": "lidar_proj_out.",
}
_FORBIDDEN_TENSOR_FRAGMENTS = ("action_proj_in", "action_proj_out", "action_modality_embed")


def _value(config: Any, key: str, default: Any = None) -> Any:
    if isinstance(config, Mapping):
        return config.get(key, default)
    return getattr(config, key, default)


def _require(config: Any, key: str, path: str) -> Any:
    value = _value(config, key)
    if value is None:
        raise ValueError(f"Cosmos3-Nano-Sim-Auto export requires `{path}`.")
    return value


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _plain(child) for key, child in value.items() if not str(key).startswith("_")}
    if isinstance(value, (list, tuple)):
        return [_plain(child) for child in value]
    if hasattr(value, "__attrs_attrs__"):
        return {field.name: _plain(getattr(value, field.name)) for field in value.__attrs_attrs__}
    return value


def _exact(payload: Any, allowed: set[str], name: str) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise ValueError(f"Cosmos3-Nano-Sim-Auto manifest {name} must be an object.")
    missing = sorted(allowed - set(payload))
    unknown = sorted(set(payload) - allowed)
    if missing or unknown:
        raise ValueError(
            f"Cosmos3-Nano-Sim-Auto manifest {name} field set mismatch: missing={missing}, unknown={unknown}."
        )
    return dict(payload)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def validate_sim_auto_manifest(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Exact-field validation mirroring ``vllm_omni.diffusion.models.cosmos3_nano_sim_auto.config``."""
    # Early schema-v1 students predate rig embeddings. Absence means no table;
    # Stage 2 still checks that the tensor inventory agrees with this declaration.
    fields = _ARTIFACT_FIELDS if "rig_view_embedding" in payload else _ARTIFACT_FIELDS - {"rig_view_embedding"}
    root = _exact(payload, fields, "root")
    if root["schema_version"] != SIM_AUTO_SCHEMA_VERSION:
        raise ValueError(f"Unsupported Cosmos3-Nano-Sim-Auto schema_version={root['schema_version']!r}.")
    if not isinstance(root["checkpoint_id"], str) or not root["checkpoint_id"]:
        raise ValueError("Cosmos3-Nano-Sim-Auto manifest checkpoint_id must be a non-empty string.")
    if not _is_int(root["checkpoint_iteration"]) or root["checkpoint_iteration"] < 0:
        raise ValueError("Cosmos3-Nano-Sim-Auto manifest checkpoint_iteration must be a non-negative integer.")
    if not re.fullmatch(r"[0-9a-f]{64}", str(root["checkpoint_hash"])):
        raise ValueError("Cosmos3-Nano-Sim-Auto manifest checkpoint_hash must be a SHA-256 hex digest.")
    if root["attention_mode"] != "multiview" or root["video_temporal_causal"] is not True:
        raise ValueError(
            "Cosmos3-Nano-Sim-Auto requires joint_attn_implementation='multiview' and video_temporal_causal=true."
        )
    cameras = root["cameras"]
    known = set(MADS_CANONICAL_INFERENCE_VIEWS[max(MADS_CANONICAL_INFERENCE_VIEWS)])
    if not isinstance(cameras, list) or not cameras or len(set(cameras)) != len(cameras) or set(cameras) - known:
        raise ValueError("Cosmos3-Nano-Sim-Auto cameras must be unique MADS camera keys.")
    if root.get("rig_view_embedding") is not None:
        validate_rig_view_embedding(root["rig_view_embedding"], cameras)
    rgb = _exact(root["rgb"], _RGB_FIELDS, "rgb")
    if any(not _is_int(rgb[key]) or rgb[key] <= 0 for key in _RGB_FIELDS):
        raise ValueError("Cosmos3-Nano-Sim-Auto rgb geometry fields must be positive integers.")
    chunk = _exact(root["chunk"], _CHUNK_FIELDS, "chunk")
    if not _is_int(chunk["frames_per_chunk"]) or chunk["frames_per_chunk"] < 1:
        raise ValueError("Cosmos3-Nano-Sim-Auto chunk.frames_per_chunk must be a positive integer.")
    ring = _exact(root["ring"], _RING_FIELDS, "ring")
    if (
        not _is_int(ring["cache_chunks"])
        or not _is_int(ring["sink_chunks"])
        or not 1 <= ring["sink_chunks"] < ring["cache_chunks"]
    ):
        raise ValueError("Cosmos3-Nano-Sim-Auto ring needs integer cache_chunks > sink_chunks >= 1.")
    replay = _exact(root["replay"], _REPLAY_FIELDS, "replay")
    for key, expected in _REQUIRED_REPLAY.items():
        if replay[key] != expected:
            raise ValueError(
                f"Cosmos3-Nano-Sim-Auto replay.{key}={replay[key]!r} is unsupported; expected {expected!r}."
            )
    if not _is_number(replay["cross_view_past_window_seconds"]) or replay["cross_view_past_window_seconds"] < 0:
        raise ValueError("Cosmos3-Nano-Sim-Auto replay.cross_view_past_window_seconds must be finite and non-negative.")
    if replay["lidar_attends_captions"] is not True:
        raise ValueError("Cosmos3-Nano-Sim-Auto requires replay.lidar_attends_captions=true.")
    prompt = _exact(root["prompt"], _PROMPT_FIELDS, "prompt")
    for key, expected in _REQUIRED_PROMPT.items():
        if prompt[key] != expected:
            raise ValueError(
                f"Cosmos3-Nano-Sim-Auto prompt.{key}={prompt[key]!r} is unsupported; expected {expected!r}."
            )
    if not _is_int(prompt["text_sink_tokens"]) or prompt["text_sink_tokens"] < 0:
        raise ValueError("Cosmos3-Nano-Sim-Auto prompt.text_sink_tokens must be a non-negative integer.")
    if not _is_int(prompt["text_cache_max_len"]) or prompt["text_cache_max_len"] < 1:
        raise ValueError("Cosmos3-Nano-Sim-Auto prompt.text_cache_max_len must be a positive integer.")
    for key in ("use_first_chunk_only", "fractional_duration", "emphasize_control_in_prompt"):
        if not isinstance(prompt[key], bool):
            raise ValueError(f"Cosmos3-Nano-Sim-Auto prompt.{key} must be boolean.")
    for key in ("system_prompt_rgb", "system_prompt_joint"):
        if prompt[key] not in {"av_multiview_transfer", "av_joint_camera_lidar_transfer"}:
            raise ValueError(f"Cosmos3-Nano-Sim-Auto prompt.{key}={prompt[key]!r} is not a known system prompt id.")
    mrope = _exact(root["mrope"], _MROPE_FIELDS, "mrope")
    if not _is_int(mrope["temporal_modality_margin"]) or mrope["temporal_modality_margin"] < 0:
        raise ValueError("Cosmos3-Nano-Sim-Auto mrope.temporal_modality_margin must be a non-negative integer.")
    if not _is_number(mrope["base_fps"]) or mrope["base_fps"] <= 0:
        raise ValueError("Cosmos3-Nano-Sim-Auto mrope.base_fps must be positive.")
    if not isinstance(mrope["reset_spatial_ids"], bool) or not isinstance(mrope["enable_fps_modulation"], bool):
        raise ValueError("Cosmos3-Nano-Sim-Auto mrope flags must be boolean.")
    sampler = _exact(root["fixed_step_sampler_config"], _SAMPLER_FIELDS, "fixed_step_sampler_config")
    t_list = sampler["t_list"]
    if (
        not isinstance(t_list, list)
        or not t_list
        or any(not _is_number(value) for value in t_list)
        or t_list[0] != 1.0
        or any(later >= earlier for earlier, later in zip(t_list[:-1], t_list[1:]))
        or t_list[-1] <= 0
    ):
        raise ValueError("Cosmos3-Nano-Sim-Auto t_list must start at 1.0 and be strictly decreasing and positive.")
    if sampler["sample_type"] not in {"sde", "ode"}:
        raise ValueError("Cosmos3-Nano-Sim-Auto fixed_step_sampler_config.sample_type must be 'sde' or 'ode'.")
    if not _is_int(sampler["num_train_timesteps"]) or sampler["num_train_timesteps"] < 1:
        raise ValueError("Cosmos3-Nano-Sim-Auto num_train_timesteps must be a positive integer.")
    defaults = _exact(root["inference_defaults"], _DEFAULTS_FIELDS, "inference_defaults")
    if defaults["resolution"] not in {"480", "720"}:
        raise ValueError("Cosmos3-Nano-Sim-Auto inference_defaults.resolution must be '480' or '720'.")
    if not _is_number(defaults["fps"]) or defaults["fps"] <= 0:
        raise ValueError("Cosmos3-Nano-Sim-Auto inference_defaults.fps must be positive.")
    if defaults["guidance"] != 1.0 or defaults["control_guidance"] != 1.0:
        raise ValueError("Cosmos3-Nano-Sim-Auto students run guidance 1.0 and control guidance 1.0.")
    lidar, patch = root["lidar"], root["lidar_latent_patch_size_hw"]
    if lidar is None:
        if patch is not None:
            raise ValueError("Cosmos3-Nano-Sim-Auto lidar_latent_patch_size_hw requires a lidar block.")
    else:
        from cosmos_framework.tools.export.multiview_export import validate_lidar_export_config

        validate_lidar_export_config(dict(lidar))
        if not isinstance(patch, list) or len(patch) != 2 or any(not _is_int(side) or side <= 0 for side in patch):
            raise ValueError("Cosmos3-Nano-Sim-Auto lidar_latent_patch_size_hw must be two positive integers.")
    return json.loads(json.dumps(root))


def build_sim_auto_manifest(
    model_config: Mapping[str, Any],
    *,
    checkpoint_path: Path,
    experiment: str,
    text_cache_max_len: int = DEFAULT_TEXT_CACHE_MAX_LEN,
) -> dict[str, Any]:
    """Derive the Sim-Auto manifest from the resolved Stage 3 selector with rolling inference overrides."""
    iteration_match = re.search(r"(?:^|/)(iter_(?P<iteration>\d+))(?:/|$)", checkpoint_path.as_posix())
    if iteration_match is None:
        raise ValueError(
            f"Cosmos3-Nano-Sim-Auto checkpoint path must contain an iter_<iteration> directory, got {checkpoint_path}."
        )
    if not experiment:
        raise ValueError("Cosmos3-Nano-Sim-Auto export requires a resolved experiment name.")
    config = model_config
    strategy = _value(config, "causal_training_strategy")
    if not isinstance(strategy, str) or not strategy.startswith("teacher_forcing"):
        raise ValueError(
            f"Cosmos3-Nano-Sim-Auto requires a teacher-forcing causal student, got causal_training_strategy={strategy!r}."
        )
    if _value(config, "video_temporal_causal") is not True:
        raise ValueError("Cosmos3-Nano-Sim-Auto requires video_temporal_causal=True.")
    if _value(config, "joint_attn_implementation") != "multiview":
        raise ValueError("Cosmos3-Nano-Sim-Auto requires joint_attn_implementation='multiview'.")
    implementation = _value(config, "teacher_forcing_kv_implementation")
    if not isinstance(implementation, str) or not implementation.startswith("multiview_"):
        raise ValueError(
            f"Cosmos3-Nano-Sim-Auto requires a multiview teacher-forcing KV implementation, got {implementation!r}."
        )
    cache_chunks = _value(config, "rolling_kv_cache_chunks")
    if cache_chunks is None:
        raise ValueError(
            "Cosmos3-Nano-Sim-Auto export requires rolling inference overrides "
            "(set model.config.rolling_kv_cache_chunks, rolling_kv_sink_chunks and rolling_prompt_policy)."
        )
    if _value(config, "rolling_prompt_policy") != "segmented":
        raise ValueError("Cosmos3-Nano-Sim-Auto requires rolling_prompt_policy='segmented'.")
    if _value(config, "action_gen", False):
        raise ValueError("Cosmos3-Nano-Sim-Auto checkpoints carry no action pathway; action_gen must be off.")
    if _value(config, "fixed_step_sampler_config") is None:
        raise ValueError("Cosmos3-Nano-Sim-Auto export requires a distilled student (fixed_step_sampler_config).")

    replay = _plain(_require(config, "teacher_forcing_replay_policy", "model.config.teacher_forcing_replay_policy"))
    attention = _require(config, "multiview_attention", "model.config.multiview_attention")
    mask = _require(attention, "mask", "model.config.multiview_attention.mask")
    expert = _require(config, "diffusion_expert_config", "model.config.diffusion_expert_config")
    tokenizer = _require(config, "tokenizer", "model.config.tokenizer")
    sampler = _plain(_require(config, "fixed_step_sampler_config", "model.config.fixed_step_sampler_config"))
    rectified = _value(config, "rectified_flow_inference_config") or {}
    lidar_tokenizer = _value(config, "lidar_tokenizer")
    if _value(config, "lidar_state_ch") is not None and lidar_tokenizer is None:
        raise ValueError("Joint checkpoints require a complete V1.2 lidar_tokenizer configuration.")
    window = _value(replay, "decomposed_temporal_window_seconds")
    if window is None:
        raise ValueError(
            "Cosmos3-Nano-Sim-Auto requires teacher_forcing_replay_policy.decomposed_temporal_window_seconds."
        )
    patch_spatial = int(_require(expert, "patch_spatial", "diffusion_expert_config.patch_spatial"))
    base_fps = float(_require(expert, "base_fps", "diffusion_expert_config.base_fps"))
    lidar_patch = None
    if lidar_tokenizer is not None:
        lidar_patch = _value(expert, "lidar_patch_spatial_hw")
        # Match the network's legacy fallback only when the independent LiDAR
        # diffusion patch is unset. The LiDAR VAE patch is a separate setting.
        if lidar_patch is None:
            lidar_patch = patch_spatial
        if _is_int(lidar_patch):
            lidar_patch = [lidar_patch, lidar_patch]
        lidar_patch = _plain(lidar_patch)

    payload: dict[str, Any] = {
        "schema_version": SIM_AUTO_SCHEMA_VERSION,
        "checkpoint_id": f"{experiment}@{iteration_match.group(1)}",
        "checkpoint_iteration": int(iteration_match.group("iteration")),
        "checkpoint_hash": sha256_checkpoint(checkpoint_path),
        "attention_mode": "multiview",
        "video_temporal_causal": True,
        "cameras": list(MADS_CANONICAL_INFERENCE_VIEWS[max(MADS_CANONICAL_INFERENCE_VIEWS)]),
        "rgb": {
            "latent_channels": int(_require(config, "state_ch", "model.config.state_ch")),
            "latent_patch_size": patch_spatial,
            "vae_spatial_compression_factor": int(
                _require(tokenizer, "spatial_compression_factor", "tokenizer.spatial_compression_factor")
            ),
            "temporal_compression_factor": int(
                _require(tokenizer, "temporal_compression_factor", "tokenizer.temporal_compression_factor")
            ),
        },
        "lidar": build_lidar_export_config(config) if lidar_tokenizer is not None else None,
        "lidar_latent_patch_size_hw": lidar_patch,
        "chunk": {
            "frames_per_chunk": int(
                _require(config, "teacher_forcing_frames_per_chunk", "model.config.teacher_forcing_frames_per_chunk")
            )
        },
        "ring": {"cache_chunks": int(cache_chunks), "sink_chunks": int(_value(config, "rolling_kv_sink_chunks", 1))},
        "replay": {
            "control_visibility": _value(replay, "control_visibility"),
            "controls_read_strict_past_clean_rgb": _value(replay, "controls_read_strict_past_clean_rgb"),
            "clean_pass_causality": _value(replay, "clean_pass_causality"),
            "attention_scope": _value(replay, "multiview_attention_scope"),
            "cross_view_past_window_seconds": float(window),
            "deduplicate_cross_view": _value(replay, "deduplicate_cross_view"),
            "lidar_attends_captions": bool(_value(mask, "lidar_attends_captions", True)),
        },
        "prompt": {
            "policy": _value(config, "rolling_prompt_policy"),
            "text_sink_tokens": int(_value(config, "rolling_text_sink_tokens", 4)),
            "text_position_mode": _value(config, "rolling_text_position_mode", "fixed"),
            "context_before": int(_value(config, "rolling_prompt_context_before", 0)),
            "context_after": int(_value(config, "rolling_prompt_context_after", 0)),
            "media_text_extent": _value(config, "rolling_media_text_extent"),
            "media_rope_scale": float(_value(config, "rolling_media_rope_scale", 1.0)),
            "sink_age_cap_seconds": _value(config, "rolling_media_sink_age_cap_seconds"),
            # Reference inference defaults: one caption span held for the horizon,
            # whole-second duration metadata and no control-emphasis suffix.
            # Explicit prompts take precedence over vlm_config.use_system_prompt=False;
            # these identifiers mean the system message is always included.
            "use_first_chunk_only": True,
            "system_prompt_rgb": "av_multiview_transfer",
            "system_prompt_joint": "av_joint_camera_lidar_transfer",
            "fractional_duration": False,
            "emphasize_control_in_prompt": False,
            "text_cache_max_len": int(text_cache_max_len),
        },
        "mrope": {
            "temporal_modality_margin": int(
                _require(
                    expert,
                    "unified_3d_mrope_temporal_modality_margin",
                    "diffusion_expert_config.unified_3d_mrope_temporal_modality_margin",
                )
            ),
            "reset_spatial_ids": bool(_value(expert, "unified_3d_mrope_reset_spatial_ids", True)),
            "base_fps": base_fps,
            "enable_fps_modulation": bool(_value(expert, "enable_fps_modulation", True)),
        },
        "fixed_step_sampler_config": {
            "t_list": [float(value) for value in _require(sampler, "t_list", "fixed_step_sampler_config.t_list")],
            "sample_type": _value(sampler, "sample_type", "sde"),
            "num_train_timesteps": int(_value(rectified, "num_train_timesteps", 1000)),
        },
        "inference_defaults": {"resolution": "480", "fps": base_fps, "guidance": 1.0, "control_guidance": 1.0},
    }
    num_embeddings = _value(expert, "num_view_embeddings")
    payload["rig_view_embedding"] = (
        None
        if num_embeddings is None or (type(num_embeddings) is int and num_embeddings == 0)
        else build_rig_view_embedding_config(config, payload["cameras"])
    )
    return validate_sim_auto_manifest(payload)


def write_sim_auto_manifest(payload: Mapping[str, Any], path: Path) -> None:
    _write_json(validate_sim_auto_manifest(payload), path)


def find_sim_auto_manifest(checkpoint_path: Path) -> Path | None:
    """Stage-1 outputs carry the manifest beside ``checkpoint.json``; the converter consumes it."""
    candidate = checkpoint_path / SIM_AUTO_MANIFEST_FILENAME
    return candidate if candidate.is_file() else None


def load_sim_auto_manifest(path: Path) -> dict[str, Any]:
    return validate_sim_auto_manifest(json.loads(path.read_text()))


def _assert_groups(names: set[str], groups: Mapping[str, str]) -> None:
    missing = [label for label, fragment in groups.items() if not any(fragment in name for name in names)]
    if missing:
        raise ValueError(f"Cosmos3-Nano-Sim-Auto Diffusers transformer is missing weights for: {missing}.")


def _write_json(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def apply_sim_auto_manifest(output_dir: Path, payload: Mapping[str, Any]) -> None:
    """Publish the runtime contract into the converted Diffusers artifact (Stage 2)."""
    manifest = validate_sim_auto_manifest(payload)
    transformer_config_path = output_dir / "transformer" / "config.json"
    if not transformer_config_path.is_file():
        raise FileNotFoundError(f"Cosmos3-Nano-Sim-Auto transformer config not found: {transformer_config_path}.")
    transformer_config = json.loads(transformer_config_path.read_text())
    expected = {
        "joint_attn_implementation": "multiview",
        "video_temporal_causal": True,
        "temporal_compression_factor": manifest["rgb"]["temporal_compression_factor"],
        "latent_patch_size": manifest["rgb"]["latent_patch_size"],
        "latent_channel": manifest["rgb"]["latent_channels"],
        "base_fps": manifest["mrope"]["base_fps"],
        "action_gen": False,
    }
    conflicting = {
        field: (transformer_config[field], value)
        for field, value in expected.items()
        if transformer_config.get(field) is not None and transformer_config[field] != value
    }
    if conflicting:
        detail = ", ".join(
            f"{field}: checkpoint={found!r} vs manifest={want!r}"
            for field, (found, want) in sorted(conflicting.items())
        )
        raise ValueError(
            f"Cosmos3-Nano-Sim-Auto manifest contradicts the checkpoint-derived transformer config: {detail}."
        )
    transformer_config.update(expected)
    transformer_config["backbone_type"] = COSMOS3_MULTIVIEW_BACKBONE_TYPE
    transformer_config.pop("multiview", None)
    transformer_config[SIM_AUTO_ARTIFACT_KEY] = manifest
    _write_json(transformer_config, transformer_config_path)

    scheduler_path = output_dir / "scheduler" / "scheduler_config.json"
    if scheduler_path.is_file():
        scheduler_config = json.loads(scheduler_path.read_text())
        fixed = scheduler_config.setdefault("fixed_step_sampler_config", {})
        fixed.update(
            {
                "t_list": manifest["fixed_step_sampler_config"]["t_list"],
                "sample_type": manifest["fixed_step_sampler_config"]["sample_type"],
            }
        )
        scheduler_config["num_train_timesteps"] = manifest["fixed_step_sampler_config"]["num_train_timesteps"]
        _write_json(scheduler_config, scheduler_path)

    discovery = {
        key: manifest[key] for key in ("schema_version", "checkpoint_id", "checkpoint_iteration", "checkpoint_hash")
    }
    for index_name in ("model_index.json", "modular_model_index.json"):
        index_path = output_dir / index_name
        if not index_path.is_file():
            if index_name == "model_index.json":
                raise FileNotFoundError(f"Cosmos3-Nano-Sim-Auto {index_name} not found: {index_path}.")
            continue
        index = json.loads(index_path.read_text())
        index["_class_name"] = SIM_AUTO_PIPELINE_CLASS
        index[f"_{SIM_AUTO_ARTIFACT_KEY}"] = discovery
        _write_json(index, index_path)
    root_config_path = output_dir / "config.json"
    if root_config_path.is_file():
        root_config = json.loads(root_config_path.read_text())
        root_config[SIM_AUTO_ARTIFACT_KEY] = discovery
        root_config["backbone_type"] = COSMOS3_MULTIVIEW_BACKBONE_TYPE
        _write_json(root_config, root_config_path)

    inventory, hashes = inspect_safetensors(output_dir / "transformer")
    names = set(inventory)
    _assert_groups(names, _DIFFUSERS_REQUIRED_GROUPS)
    if manifest["lidar"] is not None:
        _assert_groups(names, _DIFFUSERS_LIDAR_GROUPS)
        patch_h, patch_w = manifest["lidar_latent_patch_size_hw"]
        lidar_width = patch_h * patch_w * manifest["lidar"]["latent_channels"]
        projection_shape = inventory.get("proj_in.weight", {}).get("shape", [])
        if len(projection_shape) != 2:
            raise ValueError("Cosmos3-Nano-Sim-Auto LiDAR projections require a matrix proj_in.weight tensor.")
        hidden_size = projection_shape[0]
        for name, shape in {
            "lidar_proj_in.weight": [hidden_size, lidar_width],
            "lidar_proj_out.weight": [lidar_width, hidden_size],
        }.items():
            if inventory.get(name, {}).get("shape") != shape:
                raise ValueError(
                    f"Cosmos3-Nano-Sim-Auto {name} must have shape {shape} to match lidar_latent_patch_size_hw."
                )
    rig = manifest.get("rig_view_embedding")
    rig_names = sorted(name for name in names if "rig_view_embed" in name)
    if rig is None:
        if rig_names:
            raise ValueError("Cosmos3-Nano-Sim-Auto rig_view_embed weights require rig_view_embedding metadata.")
    else:
        if rig_names != ["rig_view_embed.weight"]:
            raise ValueError("Cosmos3-Nano-Sim-Auto requires exactly one rig_view_embed.weight tensor.")
        projection_shape = inventory.get("proj_in.weight", {}).get("shape", [])
        if len(projection_shape) != 2:
            raise ValueError("Cosmos3-Nano-Sim-Auto rig embeddings require a matrix proj_in.weight tensor.")
        expected_shape = [rig["num_embeddings"], projection_shape[0]]
        if inventory["rig_view_embed.weight"]["shape"] != expected_shape:
            raise ValueError(f"Cosmos3-Nano-Sim-Auto rig_view_embed.weight must have shape {expected_shape}.")
    forbidden = sorted(name for name in names if any(fragment in name for fragment in _FORBIDDEN_TENSOR_FRAGMENTS))
    if forbidden:
        raise ValueError(f"Cosmos3-Nano-Sim-Auto export must not carry action tensors, found {forbidden[:8]}.")
    record = {
        "manifest": manifest,
        "manifest_sha256": canonical_sha256(manifest),
        "files": hashes,
        "tensor_inventory": inventory,
    }
    _write_json(record, output_dir / SIM_AUTO_ARTIFACT_FILENAME)
    (output_dir / SIM_AUTO_MANIFEST_FILENAME).unlink(missing_ok=True)
