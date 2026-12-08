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

"""Artifact validation and causal-manifest handoff for Cosmos3-Nano-Sim-Bimanual exports."""

from __future__ import annotations

import hashlib
import json
import math
import re
import struct
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from cosmos_framework.tools.export.cosmos3_nano_sim_bimanual_action_contract import (
    canonical_sha256,
    iter_action_normalizers,
    validate_action_schema,
)

_CAUSAL_MANIFEST_REQUIRED_KEYS = {
    "schema_version",
    "checkpoint_id",
    "checkpoint_iteration",
    "checkpoint_hash",
    "chunk_size",
    "chunk_partition",
    "window_frames",
    "sink_frames",
    "text_cache_max_len",
    "attention_mode",
    "video_temporal_causal",
    "latent_patch_size",
    "vae_spatial_compression_factor",
    "temporal_compression_factor",
    "mrope",
    "fixed_step_sampler_config",
    "conditioning",
}

_DEFAULT_WINDOW_FRAMES = 96

_CONTROL_VIDEO_CONDITIONING = {
    "mode": "control_video",
    "hints": ["edge", "blur", "depth", "seg"],
    "transfer_control_attention_mode": "causal_control_with_rgb_history",
    "share_vision_temporal_positions": True,
    "system_prompt_id": "cosmos3_transfer_v1",
    "emphasize_control_in_prompt": True,
    "no_eviction": True,
}

_SOURCE_INTERACTIVE_GROUPS: dict[str, tuple[str, ...]] = {
    "generation q projection": ("q_proj_moe_gen",),
    "generation k projection": ("k_proj_moe_gen",),
    "generation v projection": ("v_proj_moe_gen",),
    "generation output projection": ("o_proj_moe_gen",),
    "generation q norm": ("q_norm_moe_gen",),
    "generation k norm": ("k_norm_moe_gen",),
    "generation MLP": ("mlp_moe_gen",),
    "time embedding": ("time_embedder",),
    "video input projection": ("vae2llm", "proj_in"),
    "video output projection": ("llm2vae", "proj_out"),
}

_SOURCE_ACTION_GROUPS: dict[str, tuple[str, ...]] = {
    "action input projection": ("action2llm", "action_proj_in"),
    "action output projection": ("llm2action", "action_proj_out"),
    "action modality embedding": ("action_modality_embed",),
}

_DIFFUSERS_INTERACTIVE_GROUPS: dict[str, tuple[str, ...]] = {
    "generation q projection": (".add_q_proj.",),
    "generation k projection": (".add_k_proj.",),
    "generation v projection": (".add_v_proj.",),
    "generation output projection": (".to_add_out.",),
    "generation q norm": (".norm_added_q.",),
    "generation k norm": (".norm_added_k.",),
    "generation MLP": (".mlp_moe_gen.",),
    "time embedding": ("time_embedder.",),
    "video input projection": ("proj_in.",),
    "video output projection": ("proj_out.",),
}

_DIFFUSERS_ACTION_GROUPS: dict[str, tuple[str, ...]] = {
    "action input projection": ("action_proj_in.",),
    "action output projection": ("action_proj_out.",),
    "action modality embedding": ("action_modality_embed",),
}


def _require_mapping(value: Any, field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"Cosmos3-Nano-Sim-Bimanual manifest field {field!r} must be a JSON object.")
    return value


def _require_positive_int(payload: Mapping[str, Any], field: str) -> int:
    value = payload.get(field)
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(
            f"Cosmos3-Nano-Sim-Bimanual manifest field {field!r} must be a positive integer, got {value!r}."
        )
    return value


def validate_causal_manifest(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize the sole supported schema-v1 causal manifest."""

    manifest = dict(payload)
    missing = sorted(_CAUSAL_MANIFEST_REQUIRED_KEYS - set(manifest))
    unknown = sorted(set(manifest) - _CAUSAL_MANIFEST_REQUIRED_KEYS)
    if missing or unknown:
        raise ValueError(
            f"Cosmos3-Nano-Sim-Bimanual manifest fields are invalid: missing={missing}, unknown={unknown}."
        )
    if manifest.get("schema_version") != 1:
        raise ValueError(
            f"Cosmos3-Nano-Sim-Bimanual manifest schema_version must be 1, got {manifest.get('schema_version')!r}."
        )
    for field in ("checkpoint_id", "checkpoint_hash"):
        value = manifest.get(field)
        if not isinstance(value, str) or not value:
            raise ValueError(f"Cosmos3-Nano-Sim-Bimanual manifest field {field!r} must be a non-empty string.")
    checkpoint_hash = str(manifest["checkpoint_hash"])
    if len(checkpoint_hash) != 64 or any(char not in "0123456789abcdefABCDEF" for char in checkpoint_hash):
        raise ValueError("Cosmos3-Nano-Sim-Bimanual checkpoint_hash must be a 64-character SHA-256 hex digest.")
    if set(checkpoint_hash) == {"0"}:
        raise ValueError("Cosmos3-Nano-Sim-Bimanual checkpoint_hash is still the all-zero template value.")
    _require_positive_int(manifest, "checkpoint_iteration")
    chunk_size = _require_positive_int(manifest, "chunk_size")
    if manifest.get("chunk_partition") != [1, chunk_size]:
        raise ValueError(
            f"Cosmos3-Nano-Sim-Bimanual chunk_partition must encode [1, chunk_size], got {manifest.get('chunk_partition')!r}."
        )
    if manifest["window_frames"] is None:
        if manifest["sink_frames"] != 0:
            raise ValueError("Full history (window_frames=null) requires zero sinks.")
    else:
        _require_positive_int(manifest, "window_frames")
    sink_frames = manifest.get("sink_frames")
    if not isinstance(sink_frames, int) or isinstance(sink_frames, bool) or sink_frames < 0:
        raise ValueError(f"Cosmos3-Nano-Sim-Bimanual sink_frames must be a non-negative integer, got {sink_frames!r}.")
    _require_positive_int(manifest, "text_cache_max_len")
    _require_positive_int(manifest, "latent_patch_size")
    _require_positive_int(manifest, "vae_spatial_compression_factor")
    if manifest.get("attention_mode") != "three_way" or manifest.get("video_temporal_causal") is not True:
        raise ValueError(
            "Cosmos3-Nano-Sim-Bimanual manifest requires three_way attention with video_temporal_causal=true."
        )

    temporal_compression = _require_positive_int(manifest, "temporal_compression_factor")
    conditioning = _require_mapping(manifest["conditioning"], "conditioning")
    conditioning_mode = conditioning.get("mode")
    if conditioning_mode == "action":
        action_schema = {key: value for key, value in conditioning.items() if key != "mode"}
        action_tokens = _require_positive_int(action_schema, "action_tokens_per_frame")
        if action_tokens != temporal_compression:
            raise ValueError(
                "Cosmos3-Nano-Sim-Bimanual action_tokens_per_frame must equal temporal_compression_factor, "
                f"got {action_tokens} and {temporal_compression}."
            )
        manifest["conditioning"] = {"mode": "action", **validate_action_schema(action_schema)}
    elif conditioning_mode == "control_video":
        mismatched_conditioning = {
            key: (conditioning.get(key), expected)
            for key, expected in _CONTROL_VIDEO_CONDITIONING.items()
            if key in conditioning
            and (conditioning[key] != expected or (isinstance(expected, bool) and conditioning[key] is not expected))
        }
        if set(conditioning) != set(_CONTROL_VIDEO_CONDITIONING) or mismatched_conditioning:
            missing_conditioning = sorted(set(_CONTROL_VIDEO_CONDITIONING) - set(conditioning))
            unknown_conditioning = sorted(set(conditioning) - set(_CONTROL_VIDEO_CONDITIONING))
            raise ValueError(
                "Cosmos3-Nano-Sim-Transfer conditioning contract is invalid: "
                f"missing={missing_conditioning}, unknown={unknown_conditioning}, "
                f"mismatched={mismatched_conditioning}."
            )
        manifest["conditioning"] = dict(_CONTROL_VIDEO_CONDITIONING)
    else:
        raise ValueError(
            f"Cosmos3-Nano-Sim-Bimanual schema-v1 conditioning.mode must be 'action' or 'control_video', got {conditioning_mode!r}."
        )

    mrope = _require_mapping(manifest.get("mrope"), "mrope")
    _require_positive_int(mrope, "temporal_modality_margin")
    if mrope.get("reset_spatial_ids") is not True or mrope.get("enable_fps_modulation") is not True:
        raise ValueError("Cosmos3-Nano-Sim-Bimanual mRoPE requires reset_spatial_ids and enable_fps_modulation.")
    base_fps = mrope.get("base_fps")
    if (
        not isinstance(base_fps, (int, float))
        or isinstance(base_fps, bool)
        or not math.isfinite(float(base_fps))
        or float(base_fps) <= 0.0
    ):
        raise ValueError("Cosmos3-Nano-Sim-Bimanual mrope.base_fps must be positive.")

    fixed_step = _require_mapping(manifest.get("fixed_step_sampler_config"), "fixed_step_sampler_config")
    if fixed_step.get("sample_type") not in {"ode", "sde"}:
        raise ValueError("Cosmos3-Nano-Sim-Bimanual fixed-step sample_type must be ode or sde.")
    _require_positive_int(fixed_step, "num_train_timesteps")
    t_list = fixed_step.get("t_list")
    if not isinstance(t_list, list) or len(t_list) not in (2, 4):
        raise ValueError("Cosmos3-Nano-Sim-Bimanual distilled t_list must contain two or four entries.")
    if any(
        not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value))
        for value in t_list
    ):
        raise ValueError("Cosmos3-Nano-Sim-Bimanual t_list entries must be finite numbers.")
    sigmas = [float(value) for value in t_list]
    if abs(sigmas[0] - 1.0) > 1e-6 or any(left <= right for left, right in zip(sigmas, sigmas[1:])):
        raise ValueError(f"Cosmos3-Nano-Sim-Bimanual t_list must start at 1 and strictly descend, got {sigmas}.")
    if any(value <= 0.0 or value > 1.0 for value in sigmas):
        raise ValueError(f"Cosmos3-Nano-Sim-Bimanual t_list entries must lie in (0, 1], got {sigmas}.")

    return manifest


def action_schema_from_manifest(payload: Mapping[str, Any]) -> dict[str, Any] | None:
    """Return the base action schema from validated schema-v1 conditioning."""

    conditioning = payload.get("conditioning")
    if not isinstance(conditioning, Mapping) or conditioning.get("mode") != "action":
        return None
    return {key: value for key, value in conditioning.items() if key != "mode"}


def validate_manifest_against_checkpoint(
    payload: Mapping[str, Any],
    derived: Mapping[str, Any],
) -> dict[str, Any]:
    """Cross-check the manifest against checkpoint-derived ground truth.

    ``derived`` holds values the converter reads from the loaded Stage-1 model
    itself (its config and weights). A key that is absent from ``derived`` was
    not derivable and is skipped; a key that is present participates in the
    check — including an explicit ``None``, which means the checkpoint does
    not carry a setting the manifest claims. Any mismatch means the manifest
    describes a different model than the weights being exported, so the
    artifact must never ship.
    """

    manifest = validate_causal_manifest(payload)
    action_schema = action_schema_from_manifest(manifest)
    mrope = manifest["mrope"]
    fixed_step = manifest["fixed_step_sampler_config"]
    mismatches: list[str] = []

    def numbers_close(left: Any, right: Any) -> bool:
        return math.isclose(float(left), float(right), rel_tol=0.0, abs_tol=1e-6)

    def check(name: str, manifest_value: Any, checkpoint_value: Any, *, numeric: bool = False) -> None:
        if numeric:
            equal = checkpoint_value is not None and numbers_close(manifest_value, checkpoint_value)
        else:
            equal = manifest_value == checkpoint_value
        if not equal:
            mismatches.append(f"{name}: manifest={manifest_value!r}, checkpoint={checkpoint_value!r}")

    if "fixed_step_sampler_config" in derived:
        checkpoint_fixed = derived["fixed_step_sampler_config"]
        if not isinstance(checkpoint_fixed, Mapping):
            mismatches.append(
                "fixed_step_sampler_config: manifest describes a distilled checkpoint "
                f"but the checkpoint carries {checkpoint_fixed!r}"
            )
        else:
            manifest_t_list = [float(value) for value in fixed_step["t_list"]]
            checkpoint_t_list = [float(value) for value in checkpoint_fixed.get("t_list", ())]
            if len(manifest_t_list) != len(checkpoint_t_list) or not all(
                numbers_close(left, right) for left, right in zip(manifest_t_list, checkpoint_t_list)
            ):
                mismatches.append(
                    f"fixed_step_sampler_config.t_list: manifest={manifest_t_list}, checkpoint={checkpoint_t_list}"
                )
            check(
                "fixed_step_sampler_config.sample_type",
                fixed_step["sample_type"],
                checkpoint_fixed.get("sample_type"),
            )
            check(
                "fixed_step_sampler_config.num_train_timesteps",
                int(fixed_step["num_train_timesteps"]),
                checkpoint_fixed.get("num_train_timesteps"),
            )

    scalar_checks: list[tuple[str, Any, bool]] = [
        ("base_fps", mrope["base_fps"], True),
        ("enable_fps_modulation", bool(mrope["enable_fps_modulation"]), False),
        ("temporal_modality_margin", int(mrope["temporal_modality_margin"]), False),
        ("reset_spatial_ids", bool(mrope["reset_spatial_ids"]), False),
        ("latent_patch_size", int(manifest["latent_patch_size"]), False),
        ("temporal_compression_factor", int(manifest["temporal_compression_factor"]), False),
        ("spatial_compression_factor", int(manifest["vae_spatial_compression_factor"]), False),
        ("joint_attn_implementation", manifest["attention_mode"], False),
        ("video_temporal_causal", True, False),
        ("teacher_forcing_frames_per_chunk", int(manifest["chunk_size"]), False),
        ("action_gen", action_schema is not None, False),
    ]
    if action_schema is not None:
        scalar_checks.extend(
            [
                ("max_action_dim", int(action_schema["model_action_dim"]), False),
                ("action_dim", int(action_schema["model_action_dim"]), False),
                ("num_embodiment_domains", int(action_schema["num_embodiment_domains"]), False),
            ]
        )
    else:
        # Current checkpoints express Transfer connectivity through the replay
        # policy; schema v1 retains the historical mode name in its contract.
        replay_policy = derived.get("teacher_forcing_replay_policy")
        if replay_policy is not None:
            for name, expected in (
                ("control_visibility", "causal"),
                ("controls_read_strict_past_clean_rgb", True),
            ):
                value = (
                    replay_policy.get(name)
                    if isinstance(replay_policy, Mapping)
                    else getattr(replay_policy, name, None)
                )
                check(f"teacher_forcing_replay_policy.{name}", expected, value)
        # Still validate legacy checkpoints, and reject conflicting metadata
        # when a checkpoint carries both representations. Missing both fails.
        if replay_policy is None or derived.get("transfer_control_attention_mode") is not None:
            scalar_checks.append(
                (
                    "transfer_control_attention_mode",
                    str(manifest["conditioning"]["transfer_control_attention_mode"]),
                    False,
                )
            )
    for name, manifest_value, numeric in scalar_checks:
        if name not in derived:
            continue
        checkpoint_value = derived[name]
        if isinstance(manifest_value, bool) and checkpoint_value is not None:
            checkpoint_value = bool(checkpoint_value)
        elif isinstance(manifest_value, int) and not numeric and checkpoint_value is not None:
            try:
                checkpoint_value = int(checkpoint_value)
            except (TypeError, ValueError):
                pass
        check(name, manifest_value, checkpoint_value, numeric=numeric)

    known_derived_fields = {
        "fixed_step_sampler_config",
        "max_action_dim",
        "action_dim",
        "num_embodiment_domains",
        "transfer_control_attention_mode",
        "teacher_forcing_replay_policy",
        *(name for name, _, _ in scalar_checks),
    }
    unknown = sorted(set(derived) - known_derived_fields)
    if unknown:
        raise ValueError(
            f"Cosmos3-Nano-Sim-Bimanual checkpoint cross-check received unknown derived fields: {unknown}."
        )
    if mismatches:
        raise ValueError(
            "Cosmos3-Nano-Sim-Bimanual manifest disagrees with the loaded checkpoint; refusing to export: "
            + "; ".join(mismatches)
            + "."
        )
    return manifest


def find_causal_manifest(checkpoint_path: Path) -> Path | None:
    """Discover a causal handoff, rejecting legacy exports before generic conversion."""

    legacy_files = (
        "cosmos_dreams_manifest.json",
        "cosmos_dreams_artifact.json",
        "cosmos_dreams_expected_weights.json",
        "cosmos_dreams_expected_diffusers_weights.json",
        "cosmos_dreams_action_sources",
    )
    legacy_markers = [name for name in legacy_files if (checkpoint_path / name).exists()]
    for name in ("config.json", "checkpoint.json", "model_index.json", "modular_model_index.json"):
        config_path = checkpoint_path / name
        if not config_path.is_file():
            continue
        config = json.loads(config_path.read_text())
        if not isinstance(config, dict):
            continue
        model = config.get("model")
        nested_config = model.get("config") if isinstance(model, dict) else None
        roots = [config, nested_config] if isinstance(nested_config, dict) else [config]
        if any("cosmos_dreams" in root or "_cosmos_dreams" in root for root in roots):
            legacy_markers.append(name)
        if config.get("_class_name") in {
            "CosmosDreamsPipeline",
            "CosmosDreamsTransferPipeline",
            "CosmosDreamsTransferOmniPipeline",
            "Cosmos3TransferInteractivePipeline",
        }:
            legacy_markers.append(name)
    if legacy_markers:
        raise ValueError(
            f"Legacy Cosmos-Dreams export markers found in {checkpoint_path}: {sorted(set(legacy_markers))}. "
            "Re-export the original checkpoint through both cosmos-framework stages with "
            "--cosmos3-nano-sim-bimanual into fresh output directories."
        )
    manifest_path = checkpoint_path / "cosmos3_nano_sim_bimanual_manifest.json"
    return manifest_path if manifest_path.is_file() else None


def load_causal_manifest(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, dict):
        raise ValueError("Cosmos3-Nano-Sim-Bimanual causal manifest root must be a JSON object.")
    return validate_causal_manifest(payload)


def write_causal_manifest(payload: Mapping[str, Any], path: Path) -> None:
    """Validate and write a canonical manifest without config-name replacements."""

    _write_json(validate_causal_manifest(payload), path)


def build_causal_manifest(
    model_config: Mapping[str, Any],
    *,
    action_schema: Mapping[str, Any] | None,
    checkpoint_path: Path,
    experiment: str,
    window_frames: int | None = None,
) -> dict[str, Any]:
    """Build the causal artifact manifest from resolved experiment and checkpoint data."""

    iteration_match = re.search(r"(?:^|/)(iter_(?P<iteration>\d+))(?:/|$)", checkpoint_path.as_posix())
    if iteration_match is None:
        raise ValueError(
            f"Cosmos3-Nano-Sim-Bimanual checkpoint path must contain an iter_<iteration> directory, got {checkpoint_path}."
        )
    if not experiment:
        raise ValueError("Cosmos3-Nano-Sim-Bimanual export requires a resolved experiment name.")

    diffusion_expert_config = _require_mapping(
        model_config.get("diffusion_expert_config"),
        "model.config.diffusion_expert_config",
    )
    tokenizer_config = _require_mapping(model_config.get("tokenizer"), "model.config.tokenizer")
    fixed_step_config = _require_mapping(
        model_config.get("fixed_step_sampler_config"),
        "model.config.fixed_step_sampler_config",
    )
    rectified_flow_inference_config = _require_mapping(
        model_config.get("rectified_flow_inference_config"),
        "model.config.rectified_flow_inference_config",
    )
    chunk_size = model_config.get("teacher_forcing_frames_per_chunk")
    configured_window_frames = model_config.get("kv_cache_inference_size", _DEFAULT_WINDOW_FRAMES)
    resolved_window_frames = window_frames if window_frames is not None else configured_window_frames
    payload: dict[str, Any] = {
        "schema_version": 1,
        "checkpoint_id": f"{experiment}@{iteration_match.group(1)}",
        "checkpoint_iteration": int(iteration_match.group("iteration")),
        "checkpoint_hash": sha256_checkpoint(checkpoint_path),
        "chunk_size": chunk_size,
        "chunk_partition": [1, chunk_size],
        "window_frames": resolved_window_frames,
        "sink_frames": model_config.get("attention_sink_size", 0),
        "text_cache_max_len": model_config.get("ar_static_und_cache_max_len", 512),
        "attention_mode": model_config.get("joint_attn_implementation"),
        "video_temporal_causal": model_config.get("video_temporal_causal"),
        "latent_patch_size": diffusion_expert_config.get("patch_spatial"),
        "vae_spatial_compression_factor": tokenizer_config.get("spatial_compression_factor"),
        "temporal_compression_factor": tokenizer_config.get("temporal_compression_factor"),
        "mrope": {
            "temporal_modality_margin": diffusion_expert_config.get("unified_3d_mrope_temporal_modality_margin"),
            "reset_spatial_ids": diffusion_expert_config.get("unified_3d_mrope_reset_spatial_ids"),
            "base_fps": diffusion_expert_config.get("base_fps"),
            "enable_fps_modulation": diffusion_expert_config.get("enable_fps_modulation"),
        },
        "fixed_step_sampler_config": {
            "t_list": fixed_step_config.get("t_list"),
            "sample_type": fixed_step_config.get("sample_type", "sde"),
            "num_train_timesteps": rectified_flow_inference_config.get("num_train_timesteps", 1000),
        },
    }
    counts = model_config.get("sf_simulation_steps_per_frame") or []
    midpoints = model_config.get("sf_backward_timestep_schedules") or []
    if midpoints and len(midpoints) != len(counts):
        raise ValueError("SF-DMD midpoint rows must match sf_simulation_steps_per_frame.")
    if counts:
        t_list = fixed_step_config["t_list"]
        schedules = []
        for frame, count in enumerate(counts):
            if type(count) is not int or not 1 <= count <= len(t_list):
                raise ValueError("SF-DMD step counts must be positive integers within t_list.")
            row = [1.0, *midpoints[frame]] if midpoints else t_list[:count]
            if len(row) != count:
                raise ValueError("SF-DMD midpoint count must equal the step count minus one.")
            # Preserve the trained sigmas exactly; do not re-shift or truncate t_list.
            if any(sigma not in t_list for sigma in row):
                raise ValueError("SF-DMD sigmas must be present in fixed_step_sampler_config.t_list.")
            schedules.append(row)
        # Forward dynamics supplies latent frame zero as the conditioning image.
        # Export the constant schedule used by all generated frames, repeating
        # the final experiment row when only one row is configured.
        generated_schedules = schedules[1:] or schedules
        if any(row != generated_schedules[0] for row in generated_schedules):
            raise ValueError("A single exported t_list requires a constant forward-dynamics schedule.")
        payload["fixed_step_sampler_config"]["t_list"] = generated_schedules[0]
    if action_schema is not None:
        payload["conditioning"] = {"mode": "action", **dict(action_schema)}
    else:
        payload["conditioning"] = dict(_CONTROL_VIDEO_CONDITIONING)
    return validate_causal_manifest(payload)


def runtime_manifest(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Project the artifact without flattening its action contract."""

    manifest = validate_causal_manifest(payload)
    mrope = manifest["mrope"]
    runtime = {
        key: manifest[key]
        for key in (
            "schema_version",
            "checkpoint_id",
            "checkpoint_iteration",
            "checkpoint_hash",
            "chunk_size",
            "window_frames",
            "sink_frames",
            "text_cache_max_len",
            "attention_mode",
            "video_temporal_causal",
            "latent_patch_size",
            "vae_spatial_compression_factor",
            "temporal_compression_factor",
            "fixed_step_sampler_config",
        )
    }
    runtime.update(
        {
            "temporal_modality_margin": mrope["temporal_modality_margin"],
            "unified_3d_mrope_reset_spatial_ids": mrope["reset_spatial_ids"],
            "base_fps": mrope["base_fps"],
            "enable_fps_modulation": mrope["enable_fps_modulation"],
        }
    )
    runtime["conditioning"] = manifest["conditioning"]
    return runtime


def _assert_weight_groups(names: set[str], groups: Mapping[str, tuple[str, ...]], label: str) -> None:
    missing = [
        description
        for description, alternatives in groups.items()
        if not any(any(marker in name for marker in alternatives) for name in names)
    ]
    if missing:
        raise ValueError(f"Cosmos3-Nano-Sim-Bimanual {label} is missing interactive weight groups: {missing}.")


def assert_source_interactive_weights(state_dict: Mapping[str, Any], *, supports_action: bool = True) -> None:
    """Assert the selected, loaded student/EMA state retained all causal weights."""

    _assert_weight_groups(set(state_dict), _SOURCE_INTERACTIVE_GROUPS, "Stage-1 state dict")
    if supports_action:
        _assert_weight_groups(set(state_dict), _SOURCE_ACTION_GROUPS, "Stage-1 state dict")


def validate_selected_checkpoint_keys(
    checkpoint_keys: Iterable[str],
    target_model_keys: Iterable[str],
    *,
    use_ema_weights: bool,
    supports_action: bool = True,
) -> None:
    """Require the selected DCP namespace to match the export model exactly.

    DCP otherwise initializes a missing source tensor from the newly-created
    model, which can produce a structurally valid but numerically corrupt
    export.  Validate metadata before loading so every selected student/EMA
    tensor is accounted for and no extra tensor can be silently discarded.
    """

    def is_extra_state(name: str) -> bool:
        return name == "_extra_state" or name.endswith("._extra_state")

    target = {name for name in target_model_keys if not is_extra_state(name)}
    non_model_target = sorted(name for name in target if not name.startswith("net."))
    if non_model_target:
        raise ValueError(
            f"Cosmos3-Nano-Sim-Bimanual export target keys must use the net. namespace, got {non_model_target[:12]}."
        )

    source_prefix = "net_ema." if use_ema_weights else "net."
    selected_source = {name for name in checkpoint_keys if name.startswith(source_prefix) and not is_extra_state(name)}
    expected_source = {source_prefix + name.removeprefix("net.") for name in target}
    missing = sorted(expected_source - selected_source)
    unexpected = sorted(selected_source - expected_source)
    if missing or unexpected:
        selection = "EMA" if use_ema_weights else "student"
        raise ValueError(
            f"Cosmos3-Nano-Sim-Bimanual selected {selection} checkpoint namespace does not exactly match "
            f"the export model: missing={missing[:12]}, unexpected={unexpected[:12]}."
        )

    # Keep this assertion at the metadata boundary as well as after loading so
    # a checkpoint missing any required model-capability group fails early.
    assert_source_interactive_weights(dict.fromkeys(target), supports_action=supports_action)


def write_expected_source_inventory(output_dir: Path, state_dict: Mapping[str, Any]) -> None:
    """Record the selected post-load state inventory used to build Stage 2."""

    inventory: dict[str, dict[str, Any]] = {}
    for name, tensor in sorted(state_dict.items()):
        if not hasattr(tensor, "shape") or not hasattr(tensor, "dtype"):
            continue
        inventory[name] = {
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
        }
    _write_json({"weights": inventory}, output_dir / "cosmos3_nano_sim_bimanual_expected_weights.json")


def _read_safetensors_header(path: Path) -> dict[str, Any]:
    with path.open("rb") as file:
        raw_size = file.read(8)
        if len(raw_size) != 8:
            raise ValueError(f"Invalid safetensors file {path}: missing header length.")
        header_size = struct.unpack("<Q", raw_size)[0]
        header = json.loads(file.read(header_size).decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError(f"Invalid safetensors header in {path}.")
    return header


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_checkpoint(path: Path) -> str:
    """Hash a DCP file or directory using the manifest's tree-SHA256 contract.

    Directory entries are ordered by relative POSIX path. Both each path and
    its file content contribute to the digest, preventing equal-content shards
    from being silently renamed or omitted.
    """

    path = path.expanduser().resolve()
    if path.is_file():
        return _sha256_file(path)
    if not path.is_dir():
        raise FileNotFoundError(f"Cosmos3-Nano-Sim-Bimanual checkpoint path does not exist: {path}.")
    files = sorted(candidate for candidate in path.rglob("*") if candidate.is_file())
    if not files:
        raise ValueError(f"Cosmos3-Nano-Sim-Bimanual checkpoint directory is empty: {path}.")
    digest = hashlib.sha256()
    for file_path in files:
        relative = file_path.relative_to(path).as_posix().encode()
        digest.update(len(relative).to_bytes(8, "little"))
        digest.update(relative)
        with file_path.open("rb") as file:
            while chunk := file.read(8 * 1024 * 1024):
                digest.update(chunk)
    return digest.hexdigest()


_SAFETENSORS_DTYPE = {
    "torch.bool": "BOOL",
    "torch.bfloat16": "BF16",
    "torch.float16": "F16",
    "torch.float32": "F32",
    "torch.float64": "F64",
    "torch.int8": "I8",
    "torch.int16": "I16",
    "torch.int32": "I32",
    "torch.int64": "I64",
    "torch.uint8": "U8",
    "torch.uint16": "U16",
    "torch.uint32": "U32",
    "torch.uint64": "U64",
}


def write_expected_diffusers_inventory(output_dir: Path, state_dict: Mapping[str, Any]) -> None:
    """Record the exact post-remap transformer state before serialization."""

    inventory: dict[str, dict[str, Any]] = {}
    for name, tensor in sorted(state_dict.items()):
        if not hasattr(tensor, "shape") or not hasattr(tensor, "dtype"):
            continue
        dtype_name = str(tensor.dtype)
        try:
            safetensors_dtype = _SAFETENSORS_DTYPE[dtype_name]
        except KeyError as exc:
            raise ValueError(
                f"Cosmos3-Nano-Sim-Bimanual cannot inventory unsupported tensor dtype {dtype_name!r} for {name!r}."
            ) from exc
        inventory[name] = {
            "shape": list(tensor.shape),
            "dtype": safetensors_dtype,
        }
    if not inventory:
        raise ValueError("Cosmos3-Nano-Sim-Bimanual remapped Diffusers transformer inventory is empty.")
    _write_json(
        {"weights": inventory},
        output_dir / "cosmos3_nano_sim_bimanual_expected_diffusers_weights.json",
    )


def _validate_expected_diffusers_inventory(
    output_dir: Path,
    actual: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    expected_path = output_dir / "cosmos3_nano_sim_bimanual_expected_diffusers_weights.json"
    if not expected_path.is_file():
        raise FileNotFoundError(
            f"Cosmos3-Nano-Sim-Bimanual conversion did not publish its post-remap expected tensor inventory: {expected_path}."
        )
    payload = json.loads(expected_path.read_text())
    expected = payload.get("weights") if isinstance(payload, dict) else None
    if not isinstance(expected, dict) or not expected:
        raise ValueError(f"Invalid Cosmos3-Nano-Sim-Bimanual expected tensor inventory: {expected_path}.")
    missing = sorted(set(expected) - set(actual))
    unexpected = sorted(set(actual) - set(expected))
    mismatched = sorted(
        name
        for name in set(expected) & set(actual)
        if expected[name].get("shape") != actual[name].get("shape")
        or expected[name].get("dtype") != actual[name].get("dtype")
    )
    if missing or unexpected or mismatched:
        raise ValueError(
            "Cosmos3-Nano-Sim-Bimanual serialized transformer differs from the exact post-remap inventory: "
            f"missing={missing[:12]}, unexpected={unexpected[:12]}, shape/dtype={mismatched[:12]}."
        )
    return expected


def inspect_safetensors(output_dir: Path) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    inventory: dict[str, dict[str, Any]] = {}
    hashes: dict[str, str] = {}
    for path in sorted(output_dir.rglob("*.safetensors")):
        relative_path = path.relative_to(output_dir).as_posix()
        hashes[relative_path] = _sha256_file(path)
        for name, info in _read_safetensors_header(path).items():
            if name == "__metadata__":
                continue
            if name in inventory:
                raise ValueError(
                    f"Cosmos3-Nano-Sim-Bimanual tensor {name!r} appears in more than one safetensors shard."
                )
            inventory[name] = {
                "shape": list(info["shape"]),
                "dtype": str(info["dtype"]),
                "file": relative_path,
            }
    if not inventory:
        raise FileNotFoundError(f"No safetensors tensors found under {output_dir}.")
    return inventory, hashes


def apply_causal_manifest(output_dir: Path, payload: Mapping[str, Any]) -> None:
    """Publish final runtime metadata and remove the Stage-1 manifest handoff."""

    manifest = validate_causal_manifest(payload)
    runtime = runtime_manifest(manifest)
    transformer_config_path = output_dir / "transformer" / "config.json"
    if not transformer_config_path.is_file():
        raise FileNotFoundError(f"Cosmos3-Nano-Sim-Bimanual transformer config not found: {transformer_config_path}.")
    transformer_config = json.loads(transformer_config_path.read_text())
    # Verify before writing: the exported transformer config is
    # checkpoint-derived ground truth, so a manifest that contradicts it must
    # fail the export instead of silently overwriting the truthful value.
    conditioning = runtime["conditioning"]
    action_schema = action_schema_from_manifest(manifest)
    expected_transformer_fields = {
        "action_gen": action_schema is not None,
        "joint_attn_implementation": "three_way",
        "video_temporal_causal": True,
        "temporal_compression_factor": runtime["temporal_compression_factor"],
    }
    if action_schema is not None:
        expected_transformer_fields.update(
            {
                "action_dim": action_schema["model_action_dim"],
                "num_embodiment_domains": action_schema["num_embodiment_domains"],
            }
        )
    conflicting = {
        field: (transformer_config[field], expected)
        for field, expected in expected_transformer_fields.items()
        if transformer_config.get(field) is not None and transformer_config[field] != expected
    }
    if conflicting:
        detail = ", ".join(
            f"{field}: checkpoint={found!r} vs manifest={expected!r}"
            for field, (found, expected) in sorted(conflicting.items())
        )
        raise ValueError(
            "Cosmos3-Nano-Sim-Bimanual manifest contradicts the checkpoint-derived transformer config; "
            f"refusing to overwrite: {detail}."
        )
    transformer_config.update(expected_transformer_fields)
    transformer_config["cosmos3_nano_sim_bimanual"] = runtime
    _write_json(transformer_config, transformer_config_path)

    scheduler_path = output_dir / "scheduler" / "scheduler_config.json"
    if scheduler_path.is_file():
        scheduler_config = json.loads(scheduler_path.read_text())
        scheduler_config["fixed_step_sampler_config"].update(runtime["fixed_step_sampler_config"])
        _write_json(scheduler_config, scheduler_path)

    # Transformer config is the sole runtime source for conditioning behavior.
    # Pipeline indexes retain non-conditioning discovery metadata only.
    discovery_runtime = dict(runtime)
    discovery_runtime.pop("conditioning")

    pipeline_class = (
        "Cosmos3NanoSimTransferPipeline"
        if conditioning["mode"] == "control_video"
        else "Cosmos3NanoSimBimanualPipeline"
    )

    model_index_path = output_dir / "model_index.json"
    if not model_index_path.is_file():
        raise FileNotFoundError(f"Cosmos3-Nano-Sim-Bimanual model_index.json not found: {model_index_path}.")
    model_index = json.loads(model_index_path.read_text())
    model_index["_class_name"] = pipeline_class
    model_index["_cosmos3_nano_sim_bimanual"] = discovery_runtime
    _write_json(model_index, model_index_path)

    modular_index_path = output_dir / "modular_model_index.json"
    if modular_index_path.is_file():
        modular_index = json.loads(modular_index_path.read_text())
        modular_index["_class_name"] = pipeline_class
        modular_index["_cosmos3_nano_sim_bimanual"] = discovery_runtime
        _write_json(modular_index, modular_index_path)

    root_config_path = output_dir / "config.json"
    if root_config_path.is_file():
        root_config = json.loads(root_config_path.read_text())
        root_config["cosmos3_nano_sim_bimanual"] = discovery_runtime
        model_config = root_config.get("model")
        if isinstance(model_config, dict):
            internal_config = model_config.get("config")
            if isinstance(internal_config, dict):
                # The transformer component is the sole source for the full
                # action contract. Do not retain a duplicate deploy override.
                internal_config.pop("cosmos3_nano_sim_bimanual", None)
        _write_json(root_config, root_config_path)

    inventory, hashes = inspect_safetensors(output_dir / "transformer")
    _assert_weight_groups(set(inventory), _DIFFUSERS_INTERACTIVE_GROUPS, "Diffusers transformer")
    if action_schema is not None:
        _assert_weight_groups(set(inventory), _DIFFUSERS_ACTION_GROUPS, "Diffusers transformer")
    expected_inventory = _validate_expected_diffusers_inventory(output_dir, inventory)
    if action_schema is not None:
        for normalizer in iter_action_normalizers(action_schema):
            source = normalizer.get("source")
            if source is None:
                continue
            artifact_source_path = output_dir / source["artifact_path"]
            if not artifact_source_path.is_file():
                raise FileNotFoundError(
                    f"Cosmos3-Nano-Sim-Bimanual exported action statistics are missing: {artifact_source_path}."
                )
            actual_source_hash = _sha256_file(artifact_source_path)
            if actual_source_hash != source["sha256"]:
                raise ValueError(
                    f"Cosmos3-Nano-Sim-Bimanual bundled action statistics do not match provenance: {artifact_source_path}."
                )
            hashes[source["artifact_path"]] = actual_source_hash
        for sidecar_name in (
            "action_schema.json",
            "cosmos3_nano_sim_bimanual_action_schema.schema.json",
            "resolved_action_config.json",
        ):
            relative_sidecar = f"cosmos3_nano_sim_bimanual_action_sources/{sidecar_name}"
            sidecar_path = output_dir / relative_sidecar
            if not sidecar_path.is_file():
                raise FileNotFoundError(f"Cosmos3-Nano-Sim-Bimanual action sidecar is missing: {sidecar_path}.")
            hashes[relative_sidecar] = _sha256_file(sidecar_path)
    record = {
        "manifest": manifest,
        "manifest_sha256": canonical_sha256(manifest),
        "files": hashes,
        "expected_tensor_inventory": expected_inventory,
        "tensor_inventory": inventory,
    }
    _write_json(record, output_dir / "cosmos3_nano_sim_bimanual_artifact.json")
    (output_dir / "cosmos3_nano_sim_bimanual_manifest.json").unlink(missing_ok=True)


def _write_json(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(payload), indent=2, sort_keys=True) + "\n")
