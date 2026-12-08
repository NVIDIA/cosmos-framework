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

"""Versioned Cosmos3-Nano-Sim-Bimanual action contract generation and validation."""

from __future__ import annotations

import hashlib
import json
import math
import struct
import subprocess
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cosmos_framework.tools.export.cosmos3_nano_sim_bimanual_unified_contract import (
    derive_unified_action_schema,
    validate_unified_action_schema,
    validate_unified_statistics,
)

ACTION_SCHEMA_VERSION = 3
NORMALIZER_SCHEMA_VERSION = 1
AGIBOT_RAW_ACTION_DIM = 29
YAM_RAW_ACTION_DIM = 20
CAMERA_RAW_ACTION_DIM = 9
HAND_POSE_RAW_ACTION_DIM = 57
MODEL_ACTION_DIM = 64
ACTION_TOKENS_PER_FRAME = 4
NUM_EMBODIMENT_DOMAINS = 32
AGIBOT_DOMAIN_ID = 15
YAM_DOMAIN_ID = 16
CAMERA_DOMAIN_ID = 2
HAND_POSE_DOMAIN_ID = 3
RANGE_FLOOR = 1e-8
AGIBOT_LAYOUT_ID = "agibot_backward_framewise_rot6d_v1"
YAM_LAYOUT_ID = "legacy_yam_fk_backward_framewise_rot6d_v1"
CAMERA_LAYOUT_ID = "camera_pose_backward_framewise_rot6d_v1"
CAMERA_ANCHORED_LAYOUT_ID = "camera_pose_backward_chunk_anchored_16f_rot6d_v1"
HAND_POSE_LAYOUT_ID = "hand_pose_fingertips_backward_framewise_rot6d_v1"
HAND_POSE_DELTA_EQUATION = "camera/wrists: T_i^-1 @ T_{i+1}; fingertips: wrist-local at i+1"
COOKBOOK_CAMERA_PROFILE = {
    "pose_convention": "backward_chunk_anchored_16f",
    "action_normalization": "global_asinh",
    "translation_scale": 1.0,
}
ACTION_NORMALIZERS_RELATIVE_DIR = Path("projects/cosmos3/cosmos3/datasets/action/normalizers")
GLOBAL_CAMERA_STATS = ACTION_NORMALIZERS_RELATIVE_DIR / "global_asinh_v1_backward_anchored_gripper_metric.json"
_GLOBAL_CAMERA_METADATA = {
    "name": "global_asinh_v1_backward_anchored_gripper_metric",
    "method": "global_asinh",
    "version": 3,
    "action_schema": "unified_v1",
    "dim": 59,
    "allowed_pose_conventions": ["backward_anchored"],
    "rotation_format": "rot6d",
    "gripper_representation": "metric_width_m",
}
LEGACY_YAM_NORMALIZERS_RELATIVE_DIR = Path("projects/cosmos3/cosmos3/datasets/action/legacy/normalizers")

_SHARED_AGIBOT_STATS = "agibot_backward_framewise_rot6d.json"
_LEGACY_GEAR_STATS = "embodiment_c_gripper_backward_framewise_rot6d.json"
_ABC_YAM_STATS = "abc_yam_backward_framewise_rot6d.json"
_MOLMOACT2_YAM_STATS = "molmoact2_yam_backward_framewise_rot6d.json"
_XDOF_YAM_STATS = "xdof_yam_backward_framewise_rot6d.json"
_HAND_POSE_STATS = "hand_pose_backward_framewise_rot6d.json"

_SUPPORTED_ADDITIONAL_EMBODIMENTS = frozenset({"agibotworld", "camera_pose"})

_AGIBOT_LAYOUT_FIELDS: list[dict[str, Any]] = [
    {"name": "head_translation", "offset": 0, "size": 3, "unit": "meter"},
    {
        "name": "head_rotation",
        "offset": 3,
        "size": 6,
        "unit": "dimensionless",
        "representation": "rot6d_columns",
    },
    {"name": "right_translation", "offset": 9, "size": 3, "unit": "meter"},
    {
        "name": "right_rotation",
        "offset": 12,
        "size": 6,
        "unit": "dimensionless",
        "representation": "rot6d_columns",
    },
    {
        "name": "right_gripper",
        "offset": 18,
        "size": 1,
        "unit": "open_fraction",
        "closed_value": 0.0,
        "open_value": 1.0,
    },
    {"name": "left_translation", "offset": 19, "size": 3, "unit": "meter"},
    {
        "name": "left_rotation",
        "offset": 22,
        "size": 6,
        "unit": "dimensionless",
        "representation": "rot6d_columns",
    },
    {
        "name": "left_gripper",
        "offset": 28,
        "size": 1,
        "unit": "open_fraction",
        "closed_value": 0.0,
        "open_value": 1.0,
    },
]

_YAM_LAYOUT_FIELDS: list[dict[str, Any]] = [
    {"name": "left_translation", "offset": 0, "size": 3, "unit": "meter"},
    {
        "name": "left_rotation",
        "offset": 3,
        "size": 6,
        "unit": "dimensionless",
        "representation": "rot6d_columns",
    },
    {
        "name": "left_gripper",
        "offset": 9,
        "size": 1,
        "unit": "open_fraction",
        "closed_value": 0.0,
        "open_value": 1.0,
    },
    {"name": "right_translation", "offset": 10, "size": 3, "unit": "meter"},
    {
        "name": "right_rotation",
        "offset": 13,
        "size": 6,
        "unit": "dimensionless",
        "representation": "rot6d_columns",
    },
    {
        "name": "right_gripper",
        "offset": 19,
        "size": 1,
        "unit": "open_fraction",
        "closed_value": 0.0,
        "open_value": 1.0,
    },
]

_CAMERA_LAYOUT_FIELDS: list[dict[str, Any]] = [
    {"name": "camera_translation", "offset": 0, "size": 3, "unit": "meter"},
    {
        "name": "camera_rotation",
        "offset": 3,
        "size": 6,
        "unit": "dimensionless",
        "representation": "rot6d_columns",
    },
]

_HAND_POSE_LAYOUT_FIELDS: list[dict[str, Any]] = [
    *_CAMERA_LAYOUT_FIELDS,
    {"name": "right_wrist_translation", "offset": 9, "size": 3, "unit": "meter"},
    {
        "name": "right_wrist_rotation",
        "offset": 12,
        "size": 6,
        "unit": "dimensionless",
        "representation": "rot6d_columns",
    },
    *[
        {
            "name": f"right_{finger}_tip_position",
            "offset": 18 + 3 * index,
            "size": 3,
            "unit": "meter",
            "frame": "right_wrist",
        }
        for index, finger in enumerate(("thumb", "index", "middle", "ring", "pinky"))
    ],
    {"name": "left_wrist_translation", "offset": 33, "size": 3, "unit": "meter"},
    {
        "name": "left_wrist_rotation",
        "offset": 36,
        "size": 6,
        "unit": "dimensionless",
        "representation": "rot6d_columns",
    },
    *[
        {
            "name": f"left_{finger}_tip_position",
            "offset": 42 + 3 * index,
            "size": 3,
            "unit": "meter",
            "frame": "left_wrist",
        }
        for index, finger in enumerate(("thumb", "index", "middle", "ring", "pinky"))
    ],
]


@dataclass(frozen=True)
class _DatasetContractSpec:
    embodiment: str
    domain_id: int
    raw_action_dim: int
    layout_id: str
    layout_fields: list[dict[str, Any]]
    normalizers_relative_dir: Path
    default_stats_filename: str
    allowed_stats_filenames: frozenset[str]
    delta_equation: str = "T_i^-1 @ T_{i+1}"


# The resolved LazyCall records explicit arguments but not class-level defaults.
# Keep those defaults here as part of the target contract. GEAR may still opt
# into its older statistics explicitly, in which case it needs a distinct
# per-embodiment normalizer despite sharing model-domain embedding 15. The YAM
# entries intentionally point only at the frozen pre-unification modules and
# statistics; the unified classes use different coordinate semantics. Hand
# poses use the default fingertip layout only; other keypoint selections have
# different raw widths and require their own action contracts.
_SUPPORTED_DATASETS: dict[str, _DatasetContractSpec] = {
    "HandPoseDataset": _DatasetContractSpec(
        embodiment="hand_pose",
        domain_id=HAND_POSE_DOMAIN_ID,
        raw_action_dim=HAND_POSE_RAW_ACTION_DIM,
        layout_id=HAND_POSE_LAYOUT_ID,
        layout_fields=_HAND_POSE_LAYOUT_FIELDS,
        normalizers_relative_dir=ACTION_NORMALIZERS_RELATIVE_DIR,
        default_stats_filename=_HAND_POSE_STATS,
        allowed_stats_filenames=frozenset({_HAND_POSE_STATS}),
        delta_equation=HAND_POSE_DELTA_EQUATION,
    ),
    "AgiBotWorldBetaDataset": _DatasetContractSpec(
        embodiment="agibotworld",
        domain_id=AGIBOT_DOMAIN_ID,
        raw_action_dim=AGIBOT_RAW_ACTION_DIM,
        layout_id=AGIBOT_LAYOUT_ID,
        layout_fields=_AGIBOT_LAYOUT_FIELDS,
        normalizers_relative_dir=ACTION_NORMALIZERS_RELATIVE_DIR,
        default_stats_filename=_SHARED_AGIBOT_STATS,
        allowed_stats_filenames=frozenset({_SHARED_AGIBOT_STATS}),
    ),
    "EmbodimentCGripperDataset": _DatasetContractSpec(
        embodiment="embodiment_c_gripper",
        domain_id=AGIBOT_DOMAIN_ID,
        raw_action_dim=AGIBOT_RAW_ACTION_DIM,
        layout_id=AGIBOT_LAYOUT_ID,
        layout_fields=_AGIBOT_LAYOUT_FIELDS,
        normalizers_relative_dir=ACTION_NORMALIZERS_RELATIVE_DIR,
        default_stats_filename=_SHARED_AGIBOT_STATS,
        allowed_stats_filenames=frozenset({_SHARED_AGIBOT_STATS, _LEGACY_GEAR_STATS}),
    ),
    "EmbodimentCGripperExtDataset": _DatasetContractSpec(
        embodiment="embodiment_c_gripper_ext",
        domain_id=AGIBOT_DOMAIN_ID,
        raw_action_dim=AGIBOT_RAW_ACTION_DIM,
        layout_id=AGIBOT_LAYOUT_ID,
        layout_fields=_AGIBOT_LAYOUT_FIELDS,
        normalizers_relative_dir=ACTION_NORMALIZERS_RELATIVE_DIR,
        default_stats_filename=_SHARED_AGIBOT_STATS,
        allowed_stats_filenames=frozenset({_SHARED_AGIBOT_STATS, _LEGACY_GEAR_STATS}),
    ),
    "ABCYAMLeRobotDataset": _DatasetContractSpec(
        embodiment="abc_yam",
        domain_id=YAM_DOMAIN_ID,
        raw_action_dim=YAM_RAW_ACTION_DIM,
        layout_id=YAM_LAYOUT_ID,
        layout_fields=_YAM_LAYOUT_FIELDS,
        normalizers_relative_dir=LEGACY_YAM_NORMALIZERS_RELATIVE_DIR,
        default_stats_filename=_ABC_YAM_STATS,
        allowed_stats_filenames=frozenset({_ABC_YAM_STATS}),
    ),
    "MolmoAct2YAMDataset": _DatasetContractSpec(
        embodiment="molmoact2_yam",
        domain_id=YAM_DOMAIN_ID,
        raw_action_dim=YAM_RAW_ACTION_DIM,
        layout_id=YAM_LAYOUT_ID,
        layout_fields=_YAM_LAYOUT_FIELDS,
        normalizers_relative_dir=LEGACY_YAM_NORMALIZERS_RELATIVE_DIR,
        default_stats_filename=_MOLMOACT2_YAM_STATS,
        allowed_stats_filenames=frozenset({_MOLMOACT2_YAM_STATS}),
    ),
    "XDOFYAMDataset": _DatasetContractSpec(
        embodiment="xdof_yam",
        domain_id=YAM_DOMAIN_ID,
        raw_action_dim=YAM_RAW_ACTION_DIM,
        layout_id=YAM_LAYOUT_ID,
        layout_fields=_YAM_LAYOUT_FIELDS,
        normalizers_relative_dir=LEGACY_YAM_NORMALIZERS_RELATIVE_DIR,
        default_stats_filename=_XDOF_YAM_STATS,
        allowed_stats_filenames=frozenset({_XDOF_YAM_STATS}),
    ),
}

_SUPPORTED_DATASET_TARGETS: dict[str, str] = {
    "projects.cosmos3.cosmos3.datasets.action.hand_pose_dataset.HandPoseDataset": "HandPoseDataset",
    "projects.cosmos3.cosmos3.datasets.action.agibotworld_beta_dataset.AgiBotWorldBetaDataset": (
        "AgiBotWorldBetaDataset"
    ),
    "projects.cosmos3.cosmos3.datasets.action.embodiment_c_dataset.EmbodimentCGripperDataset": (
        "EmbodimentCGripperDataset"
    ),
    "projects.cosmos3.cosmos3.datasets.action.embodiment_c_dataset.EmbodimentCGripperExtDataset": (
        "EmbodimentCGripperExtDataset"
    ),
    "projects.cosmos3.cosmos3.datasets.action.legacy.abc_yam_lerobot_dataset.ABCYAMLeRobotDataset": (
        "ABCYAMLeRobotDataset"
    ),
    "projects.cosmos3.cosmos3.datasets.action.legacy.molmoact2_yam_dataset.MolmoAct2YAMDataset": (
        "MolmoAct2YAMDataset"
    ),
    "projects.cosmos3.cosmos3.datasets.action.legacy.xdof_yam_dataset.XDOFYAMDataset": "XDOFYAMDataset",
}

_ACTION_SCHEMA_KEYS = {
    "schema_version",
    "action_tokens_per_frame",
    "model_action_dim",
    "num_embodiment_domains",
    "default_embodiment",
    "embodiments",
    "padding",
    "training_config_excerpt",
    "contract_sha256",
}
_EMBODIMENT_CONTRACT_KEYS = {
    "domain_id",
    "raw_action_dim",
    "layout",
    "normalizer",
}
_NORMALIZER_KEYS = {
    "schema_version",
    "method",
    "transform",
    "derivation",
    "source",
    "training_config",
    "transform_sha256",
}
_POSE_SCALE_NORMALIZER_KEYS = _NORMALIZER_KEYS - {"source"}
_QUANTILE_DATASET_DESCRIPTOR_KEYS = {
    "dataset_class",
    "embodiment",
    "method",
    "apply_forward_clamp",
    "pose_convention",
    "rotation_format",
    "stats_filename",
}
_HAND_POSE_DESCRIPTOR_KEYS = _QUANTILE_DATASET_DESCRIPTOR_KEYS | {"keypoint_option"}
_CAMERA_DESCRIPTOR_KEYS = {
    "dataset_class",
    "embodiment",
    "method",
    "apply_forward_clamp",
    "mode",
    "pose_convention",
    "rotation_format",
    "translation_scale",
    "rotation_scale",
}


def _float32(value: Any) -> float:
    """Round a finite scalar to the precision used by training and runtime."""

    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"Action-contract numeric value must be an int or float, got {value!r}.")
    result = struct.unpack("!f", struct.pack("!f", float(value)))[0]
    if not math.isfinite(result):
        raise ValueError(f"Action-contract numeric value must be finite, got {value!r}.")
    return 0.0 if result == 0.0 else result


def _canonicalize(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _canonicalize(item) for key, item in sorted(value.items())}
    if isinstance(value, list | tuple):
        return [_canonicalize(item) for item in value]
    if isinstance(value, float):
        return _float32(value)
    return value


def canonical_sha256(payload: Mapping[str, Any]) -> str:
    """Hash semantic JSON after deterministic float32 canonicalization."""

    encoded = json.dumps(
        _canonicalize(payload),
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _require_exact_keys(payload: Mapping[str, Any], expected: set[str], field: str) -> None:
    missing = sorted(expected - set(payload))
    unknown = sorted(set(payload) - expected)
    if missing or unknown:
        raise ValueError(f"Cosmos3-Nano-Sim-Bimanual {field} fields are invalid: missing={missing}, unknown={unknown}.")


def _require_sha256(value: Any, field: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"Cosmos3-Nano-Sim-Bimanual {field} must be a lowercase SHA-256 digest.")
    return value


def _require_revision(value: Any, field: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 40
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"Cosmos3-Nano-Sim-Bimanual {field} must be a pinned 40-character Git commit.")
    return value


def _normalizer_behavior(normalizer: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": normalizer["schema_version"],
        "method": normalizer["method"],
        "transform": normalizer["transform"],
        "derivation": normalizer["derivation"],
    }


def _contract_behavior(action_schema: Mapping[str, Any]) -> dict[str, Any]:
    payload = {
        "schema_version": action_schema["schema_version"],
        "action_tokens_per_frame": action_schema["action_tokens_per_frame"],
        "model_action_dim": action_schema["model_action_dim"],
        "num_embodiment_domains": action_schema["num_embodiment_domains"],
        "default_embodiment": action_schema["default_embodiment"],
        "embodiments": {
            name: {
                "domain_id": contract["domain_id"],
                "raw_action_dim": contract["raw_action_dim"],
                "layout": contract["layout"],
                "normalizer_sha256": contract["normalizer"]["transform_sha256"],
            }
            for name, contract in sorted(action_schema["embodiments"].items())
        },
        "padding": action_schema["padding"],
    }
    if "inference_camera_profile" in action_schema:
        payload["inference_camera_profile"] = action_schema["inference_camera_profile"]
    return payload


def _validate_normalizer(
    normalizer: Mapping[str, Any],
    *,
    embodiment: str,
    raw_action_dim: int,
) -> dict[str, Any]:
    method = normalizer.get("method")
    if method not in {"quantile_rot", "pose_scale", "global_asinh"}:
        raise ValueError(f"Unsupported Cosmos3-Nano-Sim-Bimanual normalizer method: {method!r}.")
    expected_keys = _POSE_SCALE_NORMALIZER_KEYS if method == "pose_scale" else _NORMALIZER_KEYS
    _require_exact_keys(normalizer, expected_keys, f"normalizer[{embodiment!r}]")
    result = dict(normalizer)
    if result["schema_version"] != NORMALIZER_SCHEMA_VERSION:
        raise ValueError(
            "Cosmos3-Nano-Sim-Bimanual normalizer schema_version must be "
            f"{NORMALIZER_SCHEMA_VERSION}, got {result['schema_version']!r}."
        )
    transform = result["transform"]
    if not isinstance(transform, dict):
        raise ValueError("Cosmos3-Nano-Sim-Bimanual normalizer.transform must be an object.")
    transform_keys = {"type", "offset", "scale", "forward_clamp"}
    if method == "global_asinh":
        transform_keys.add("unit")
        if embodiment != "camera_pose" or raw_action_dim != 9 or transform.get("unit") != _float32(math.asinh(1)):
            raise ValueError("global_asinh requires nine camera channels and unit=float32(asinh(1)).")
    _require_exact_keys(transform, transform_keys, "normalizer.transform")
    if (
        transform["type"] != ("asinh" if method == "global_asinh" else "affine")
        or transform["forward_clamp"] is not False
    ):
        raise ValueError("Normalizer transform type/clamping disagrees with its method.")
    offset = transform["offset"]
    scale = transform["scale"]
    if not isinstance(offset, list) or not isinstance(scale, list):
        raise ValueError("Cosmos3-Nano-Sim-Bimanual normalizer offset/scale must be arrays.")
    if len(offset) != raw_action_dim or len(scale) != raw_action_dim:
        raise ValueError(
            f"Cosmos3-Nano-Sim-Bimanual normalizer offset/scale lengths must equal raw_action_dim={raw_action_dim}, "
            f"got {len(offset)} and {len(scale)}."
        )
    transform["offset"] = [_float32(value) for value in offset]
    transform["scale"] = [_float32(value) for value in scale]
    if any(value <= 0.0 for value in transform["scale"]):
        raise ValueError("Cosmos3-Nano-Sim-Bimanual normalizer scales must be strictly positive.")

    derivation = result["derivation"]
    if not isinstance(derivation, dict):
        raise ValueError("Cosmos3-Nano-Sim-Bimanual normalizer.derivation must be an object.")
    if method in {"quantile_rot", "global_asinh"}:
        derivation_keys = {"statistics_block", "low_key", "high_key", "range_floor"}
        if method == "global_asinh":
            derivation_keys.update({"source_dim", "channel_start", "channel_count"})
        _require_exact_keys(
            derivation,
            derivation_keys,
            "normalizer.derivation",
        )
        expected_derivation = {
            "statistics_block": "global" if method == "global_asinh" else "global_raw",
            "low_key": "q01",
            "high_key": "q99",
            "range_floor": _float32(RANGE_FLOOR),
        }
        if method == "global_asinh":
            expected_derivation.update(source_dim=59, channel_start=0, channel_count=9)
        derivation["range_floor"] = _float32(derivation["range_floor"])
        if derivation != expected_derivation:
            raise ValueError(
                f"Cosmos3-Nano-Sim-Bimanual target normalizer must derive from global_raw q01/q99 with range_floor={RANGE_FLOOR}."
            )

        source = result["source"]
        if not isinstance(source, dict):
            raise ValueError("Cosmos3-Nano-Sim-Bimanual normalizer.source must be an object.")
        source_keys = {"path", "artifact_path", "sha256", "repository_revision"}
        if method == "global_asinh":
            source_keys.add("pose_convention_override")
        _require_exact_keys(source, source_keys, "normalizer.source")
        if method == "global_asinh" and source["pose_convention_override"] != _camera_statistics_pose_override():
            raise ValueError("Global camera statistics require the named Framework pose-convention override.")
        if any(
            not isinstance(source[key], str) or not source[key]
            for key in ("path", "artifact_path", "repository_revision")
        ):
            raise ValueError("Cosmos3-Nano-Sim-Bimanual normalizer source provenance strings must be non-empty.")
        _require_sha256(source["sha256"], "normalizer.source.sha256")
        _require_revision(source["repository_revision"], "normalizer.source.repository_revision")
        allowed_source_paths = {
            (spec.normalizers_relative_dir / filename).as_posix()
            for spec in _SUPPORTED_DATASETS.values()
            for filename in spec.allowed_stats_filenames
        }
        if method == "global_asinh":
            allowed_source_paths = {GLOBAL_CAMERA_STATS.as_posix()}
        if source["path"] not in allowed_source_paths:
            raise ValueError(
                f"Cosmos3-Nano-Sim-Bimanual normalizer source path is not a supported target artifact: {source['path']!r}."
            )
        expected_artifact_path = f"cosmos3_nano_sim_bimanual_action_sources/{source['sha256']}.json"
        if source["artifact_path"] != expected_artifact_path:
            raise ValueError(
                "Cosmos3-Nano-Sim-Bimanual normalizer artifact_path must be content-addressed under "
                f"cosmos3_nano_sim_bimanual_action_sources/: expected {expected_artifact_path!r}."
            )
    else:
        _require_exact_keys(
            derivation,
            {"translation_scale", "rotation_scale"},
            "normalizer.derivation",
        )
        translation_scale = _float32(derivation["translation_scale"])
        rotation_scale = _float32(derivation["rotation_scale"])
        if translation_scale <= 0.0 or rotation_scale <= 0.0:
            raise ValueError("Cosmos3-Nano-Sim-Bimanual pose_scale factors must be strictly positive.")
        derivation["translation_scale"] = translation_scale
        derivation["rotation_scale"] = rotation_scale
        expected_offset = [0.0] * raw_action_dim
        expected_scale = [
            *[_float32(1.0 / translation_scale)] * 3,
            *[_float32(1.0 / rotation_scale)] * (raw_action_dim - 3),
        ]
        if transform["offset"] != expected_offset or transform["scale"] != expected_scale:
            raise ValueError(
                "Cosmos3-Nano-Sim-Bimanual pose_scale transform does not match its translation_scale/rotation_scale derivation."
            )

    training_config = result["training_config"]
    if not isinstance(training_config, dict):
        raise ValueError("Cosmos3-Nano-Sim-Bimanual normalizer.training_config must be an object.")
    _require_exact_keys(
        training_config,
        {"experiment", "resolved_sha256", "repository_revision"},
        "normalizer.training_config",
    )
    if any(
        not isinstance(training_config[key], str) or not training_config[key]
        for key in ("experiment", "repository_revision")
    ):
        raise ValueError("Cosmos3-Nano-Sim-Bimanual training-config provenance strings must be non-empty.")
    _require_sha256(training_config["resolved_sha256"], "normalizer.training_config.resolved_sha256")
    _require_revision(
        training_config["repository_revision"],
        "normalizer.training_config.repository_revision",
    )

    supplied_hash = _require_sha256(result["transform_sha256"], "normalizer.transform_sha256")
    computed_hash = canonical_sha256(_normalizer_behavior(result))
    if supplied_hash != computed_hash:
        raise ValueError(
            "Cosmos3-Nano-Sim-Bimanual normalizer transform_sha256 does not match its behavioral payload: "
            f"expected {computed_hash}, got {supplied_hash}."
        )
    return result


def validate_action_schema(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the per-embodiment action contract emitted by the exporter."""

    if payload.get("schema_version") == 5:
        return validate_unified_action_schema(payload)
    camera_override = payload.get("schema_version") == 4
    expected_keys = _ACTION_SCHEMA_KEYS | ({"inference_camera_profile"} if camera_override else set())
    _require_exact_keys(payload, expected_keys, "action_schema")
    if camera_override and payload["inference_camera_profile"] != COOKBOOK_CAMERA_PROFILE:
        raise ValueError("Action schema v4 requires the explicit cookbook camera inference profile.")
    action_schema = dict(payload)
    expected_scalars = {
        "schema_version": 4 if camera_override else ACTION_SCHEMA_VERSION,
        "action_tokens_per_frame": ACTION_TOKENS_PER_FRAME,
        "model_action_dim": MODEL_ACTION_DIM,
        "num_embodiment_domains": NUM_EMBODIMENT_DOMAINS,
    }
    for field, expected in expected_scalars.items():
        if action_schema[field] != expected:
            raise ValueError(
                f"Cosmos3-Nano-Sim-Bimanual action_schema.{field} must be {expected}, got {action_schema[field]!r}."
            )
    if action_schema["padding"] != {"stage": "after_normalization", "value": 0.0}:
        raise ValueError("Cosmos3-Nano-Sim-Bimanual action padding must be normalized-space zero after normalization.")

    training_excerpt = action_schema["training_config_excerpt"]
    if not isinstance(training_excerpt, dict):
        raise ValueError("Cosmos3-Nano-Sim-Bimanual training_config_excerpt must be an object.")
    _require_exact_keys(training_excerpt, {"datasets", "experiment"}, "training_config_excerpt")
    if not isinstance(training_excerpt["experiment"], str) or not training_excerpt["experiment"]:
        raise ValueError("Cosmos3-Nano-Sim-Bimanual training_config_excerpt.experiment must be non-empty.")
    descriptors = training_excerpt["datasets"]
    if not isinstance(descriptors, list) or not descriptors:
        raise ValueError("Cosmos3-Nano-Sim-Bimanual training_config_excerpt.datasets must be a non-empty array.")
    descriptor_by_embodiment: dict[str, dict[str, Any]] = {}
    for descriptor in descriptors:
        if not isinstance(descriptor, dict):
            raise ValueError("Cosmos3-Nano-Sim-Bimanual training dataset descriptors must be objects.")
        if descriptor.get("dataset_class") == "CameraDatasetSharded":
            _require_exact_keys(descriptor, _CAMERA_DESCRIPTOR_KEYS, "training dataset descriptor")
            if (
                descriptor["embodiment"] != "camera_pose"
                or descriptor["method"] != "pose_scale"
                or descriptor["apply_forward_clamp"] is not False
                or descriptor["mode"] != "forward_dynamics"
                or descriptor["pose_convention"] != "backward_framewise"
                or descriptor["rotation_format"] != "rot6d"
            ):
                raise ValueError(
                    "Cosmos3-Nano-Sim-Bimanual camera dataset descriptor has unsupported action semantics."
                )
            descriptor["translation_scale"] = _float32(descriptor["translation_scale"])
            descriptor["rotation_scale"] = _float32(descriptor["rotation_scale"])
            if descriptor["translation_scale"] <= 0.0 or descriptor["rotation_scale"] <= 0.0:
                raise ValueError("Cosmos3-Nano-Sim-Bimanual camera action scale factors must be strictly positive.")
        else:
            descriptor_keys = (
                _HAND_POSE_DESCRIPTOR_KEYS
                if descriptor.get("dataset_class") == "HandPoseDataset"
                else _QUANTILE_DATASET_DESCRIPTOR_KEYS
            )
            _require_exact_keys(descriptor, descriptor_keys, "training dataset descriptor")
            expected_dataset = _SUPPORTED_DATASETS.get(str(descriptor["dataset_class"]))
            if (
                expected_dataset is None
                or expected_dataset.embodiment != descriptor["embodiment"]
                or descriptor["stats_filename"] not in expected_dataset.allowed_stats_filenames
            ):
                raise ValueError(
                    "Cosmos3-Nano-Sim-Bimanual training dataset descriptor has an invalid class/embodiment/statistics association."
                )
            if (
                descriptor["dataset_class"] == "HandPoseDataset"
                and descriptor["keypoint_option"] != "wrist_plus_finger_tips"
            ):
                raise ValueError("Cosmos3-Nano-Sim-Bimanual HandPoseDataset requires wrist_plus_finger_tips.")
            if (
                descriptor["method"] != "quantile_rot"
                or descriptor["apply_forward_clamp"] is not False
                or descriptor["pose_convention"] != "backward_framewise"
                or descriptor["rotation_format"] != "rot6d"
            ):
                raise ValueError(
                    "Cosmos3-Nano-Sim-Bimanual training dataset descriptor has unsupported action semantics."
                )
        embodiment = str(descriptor["embodiment"])
        previous_descriptor = descriptor_by_embodiment.get(embodiment)
        if previous_descriptor is not None and previous_descriptor != descriptor:
            raise ValueError(
                f"Cosmos3-Nano-Sim-Bimanual embodiment {embodiment!r} resolves to conflicting dataset semantics."
            )
        descriptor_by_embodiment[embodiment] = descriptor

    embodiments = action_schema["embodiments"]
    if not isinstance(embodiments, dict) or not embodiments:
        raise ValueError("Cosmos3-Nano-Sim-Bimanual action_schema.embodiments must be a non-empty object.")
    if camera_override and "camera_pose" not in embodiments:
        raise ValueError("The cookbook inference profile requires camera_pose in the artifact.")
    if set(embodiments) != set(descriptor_by_embodiment):
        raise ValueError(
            "Cosmos3-Nano-Sim-Bimanual embodiment contracts must exactly cover the resolved dataset descriptors."
        )
    default_embodiment = action_schema["default_embodiment"]
    if not isinstance(default_embodiment, str) or default_embodiment not in embodiments:
        raise ValueError("Cosmos3-Nano-Sim-Bimanual default_embodiment must name one declared embodiment.")

    resolved_sha256 = canonical_sha256(training_excerpt)
    repository_revisions: set[str] = set()
    validated_embodiments: dict[str, dict[str, Any]] = {}
    for embodiment, raw_contract in sorted(embodiments.items()):
        if not isinstance(raw_contract, dict):
            raise ValueError(f"Cosmos3-Nano-Sim-Bimanual embodiment contract {embodiment!r} must be an object.")
        _require_exact_keys(raw_contract, _EMBODIMENT_CONTRACT_KEYS, f"embodiment contract {embodiment!r}")
        contract = dict(raw_contract)
        descriptor = descriptor_by_embodiment[embodiment]
        is_camera = descriptor["dataset_class"] == "CameraDatasetSharded"
        if is_camera:
            expected_domain_id = CAMERA_DOMAIN_ID
            expected_raw_action_dim = CAMERA_RAW_ACTION_DIM
            expected_layout_id = CAMERA_LAYOUT_ID
            expected_layout_fields = _CAMERA_LAYOUT_FIELDS
            expected_delta_equation = "T_i^-1 @ T_{i+1}"
        else:
            spec = _SUPPORTED_DATASETS[str(descriptor["dataset_class"])]
            expected_domain_id = spec.domain_id
            expected_raw_action_dim = spec.raw_action_dim
            expected_layout_id = spec.layout_id
            expected_layout_fields = spec.layout_fields
            expected_delta_equation = spec.delta_equation
        expected_layout = {
            "id": expected_layout_id,
            "pose_convention": "backward_framewise",
            "delta_equation": expected_delta_equation,
            "rotation_representation": "rot6d_columns",
            "fields": expected_layout_fields,
        }
        if is_camera and camera_override:
            expected_layout.update(
                id=CAMERA_ANCHORED_LAYOUT_ID,
                pose_convention="backward_chunk_anchored_16f",
                delta_equation="T_{16*floor(i/16)}^-1 @ T_{i+1}",
            )
        if contract["domain_id"] != expected_domain_id:
            raise ValueError(
                f"Cosmos3-Nano-Sim-Bimanual embodiment {embodiment!r} requires domain_id={expected_domain_id}, "
                f"got {contract['domain_id']!r}."
            )
        if contract["raw_action_dim"] != expected_raw_action_dim:
            raise ValueError(
                f"Cosmos3-Nano-Sim-Bimanual embodiment {embodiment!r} requires raw_action_dim={expected_raw_action_dim}, "
                f"got {contract['raw_action_dim']!r}."
            )
        if contract["layout"] != expected_layout:
            raise ValueError(f"Cosmos3-Nano-Sim-Bimanual embodiment {embodiment!r} has an invalid action layout.")
        normalizer = _validate_normalizer(
            contract["normalizer"],
            embodiment=embodiment,
            raw_action_dim=expected_raw_action_dim,
        )
        expected_method = "pose_scale" if is_camera else "quantile_rot"
        if is_camera and camera_override:
            expected_method = "global_asinh"
        if normalizer["method"] != expected_method:
            raise ValueError(
                f"Cosmos3-Nano-Sim-Bimanual embodiment {embodiment!r} requires method={expected_method!r}."
            )
        training_config = normalizer["training_config"]
        if training_config["experiment"] != training_excerpt["experiment"]:
            raise ValueError(
                f"Cosmos3-Nano-Sim-Bimanual normalizer {embodiment!r} disagrees with the training experiment."
            )
        if training_config["resolved_sha256"] != resolved_sha256:
            raise ValueError(
                f"Cosmos3-Nano-Sim-Bimanual normalizer {embodiment!r} has the wrong resolved training-config hash."
            )
        repository_revisions.add(training_config["repository_revision"])
        if is_camera and not camera_override:
            expected_derivation = {
                "translation_scale": descriptor["translation_scale"],
                "rotation_scale": descriptor["rotation_scale"],
            }
            if normalizer["derivation"] != expected_derivation:
                raise ValueError(
                    f"Cosmos3-Nano-Sim-Bimanual normalizer {embodiment!r} disagrees with its resolved camera scale config."
                )
        elif not is_camera:
            if normalizer["source"]["repository_revision"] != training_config["repository_revision"]:
                raise ValueError(
                    f"Cosmos3-Nano-Sim-Bimanual normalizer {embodiment!r} mixes source and training revisions."
                )
            spec = _SUPPORTED_DATASETS[str(descriptor["dataset_class"])]
            expected_source_path = (spec.normalizers_relative_dir / descriptor["stats_filename"]).as_posix()
            if normalizer["source"]["path"] != expected_source_path:
                raise ValueError(
                    f"Cosmos3-Nano-Sim-Bimanual normalizer {embodiment!r} source does not match its resolved dataset config."
                )
        elif normalizer["source"]["repository_revision"] != training_config["repository_revision"]:
            raise ValueError("Camera statistics and training provenance must pin the same repository revision.")
        contract["normalizer"] = normalizer
        validated_embodiments[embodiment] = contract
    if len(repository_revisions) != 1:
        raise ValueError("Cosmos3-Nano-Sim-Bimanual normalizers must come from one pinned repository revision.")
    action_schema["embodiments"] = validated_embodiments

    supplied_hash = _require_sha256(action_schema["contract_sha256"], "action_schema.contract_sha256")
    computed_hash = canonical_sha256(_contract_behavior(action_schema))
    if supplied_hash != computed_hash:
        raise ValueError(
            "Cosmos3-Nano-Sim-Bimanual action contract_sha256 does not match its behavioral payload: "
            f"expected {computed_hash}, got {supplied_hash}."
        )
    return action_schema


def iter_action_normalizers(action_schema: Mapping[str, Any]) -> Iterable[Mapping[str, Any]]:
    """Iterate the normalizers in a per-embodiment action contract."""

    if action_schema.get("schema_version") == 5:
        yield action_schema["normalizer"]
        return
    for contract in action_schema["embodiments"].values():
        yield contract["normalizer"]


def _iter_mappings(value: Any) -> Iterable[Mapping[str, Any]]:
    if isinstance(value, Mapping):
        yield value
        for child in value.values():
            yield from _iter_mappings(child)
    elif isinstance(value, list | tuple):
        for child in value:
            yield from _iter_mappings(child)


def _dataset_descriptor(node: Mapping[str, Any]) -> dict[str, Any] | None:
    target = str(node.get("_target_", node.get("target", "")))
    if "CameraDatasetSharded" in target:
        return {
            "dataset_class": "CameraDatasetSharded",
            "embodiment": node.get("embodiment_type", "camera_pose"),
            "method": "pose_scale",
            "apply_forward_clamp": False,
            "mode": node.get("mode", "forward_dynamics"),
            "pose_convention": node.get("pose_convention", "backward_framewise"),
            "rotation_format": node.get("rotation_format", "rot6d"),
            "translation_scale": node.get("translation_scale", 1.0),
            "rotation_scale": node.get("rotation_scale", 1.0),
        }
    class_name = _SUPPORTED_DATASET_TARGETS.get(target)
    if class_name is None:
        # Preserve the historical class-name matching for AgiBot configs while
        # requiring exact module targets for frozen YAM implementations. The
        # unified YAM classes deliberately have the same class names.
        class_name = next(
            (
                candidate
                for candidate, spec in _SUPPORTED_DATASETS.items()
                if spec.domain_id == AGIBOT_DOMAIN_ID and candidate in target
            ),
            None,
        )
    if class_name is None:
        return None
    spec = _SUPPORTED_DATASETS[class_name]
    descriptor = {
        "dataset_class": class_name,
        "embodiment": spec.embodiment,
        "method": node.get("action_normalization"),
        "apply_forward_clamp": node.get("apply_forward_clamp", False),
        "pose_convention": node.get("pose_convention", "backward_framewise"),
        "rotation_format": node.get("rotation_format", "rot6d"),
        "stats_filename": node.get("normalizer_filename") or spec.default_stats_filename,
    }
    if class_name == "HandPoseDataset":
        descriptor["embodiment"] = node.get("embodiment_type", spec.embodiment)
        descriptor["keypoint_option"] = node.get("keypoint_option", "wrist_plus_finger_tips")
    return descriptor


def _additional_dataset_descriptor(
    embodiment: str,
    *,
    camera_translation_scale: float,
    camera_rotation_scale: float,
) -> dict[str, Any]:
    """Build a canonical descriptor for one export-added embodiment."""

    if embodiment == "agibotworld":
        return {
            "dataset_class": "AgiBotWorldBetaDataset",
            "embodiment": "agibotworld",
            "method": "quantile_rot",
            "apply_forward_clamp": False,
            "pose_convention": "backward_framewise",
            "rotation_format": "rot6d",
            "stats_filename": _SHARED_AGIBOT_STATS,
        }
    if embodiment == "camera_pose":
        return {
            "dataset_class": "CameraDatasetSharded",
            "embodiment": "camera_pose",
            "method": "pose_scale",
            "apply_forward_clamp": False,
            "mode": "forward_dynamics",
            "pose_convention": "backward_framewise",
            "rotation_format": "rot6d",
            "translation_scale": camera_translation_scale,
            "rotation_scale": camera_rotation_scale,
        }
    raise ValueError(
        "Cosmos3-Nano-Sim-Bimanual cannot add unsupported embodiment "
        f"{embodiment!r}; expected one of {sorted(_SUPPORTED_ADDITIONAL_EMBODIMENTS)}."
    )


def _load_stats(path: Path, *, raw_action_dim: int) -> tuple[list[float], list[float]]:
    with path.open(encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, dict) or not isinstance(payload.get("global_raw"), dict):
        raise ValueError(f"Cosmos3-Nano-Sim-Bimanual statistics file lacks global_raw: {path}.")
    metadata = payload.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError(f"Cosmos3-Nano-Sim-Bimanual statistics file lacks structured metadata: {path}.")
    expected_metadata = {
        "action_dim": raw_action_dim,
        "pose_convention": "backward_framewise",
        "rotation_format": "rot6d",
    }
    mismatches = {
        field: (metadata.get(field), expected)
        for field, expected in expected_metadata.items()
        if metadata.get(field) != expected
    }
    if mismatches:
        raise ValueError(
            f"Cosmos3-Nano-Sim-Bimanual statistics metadata disagrees with the action layout in {path}: {mismatches}."
        )
    block = payload["global_raw"]
    q01 = block.get("q01")
    q99 = block.get("q99")
    if not isinstance(q01, list) or not isinstance(q99, list):
        raise ValueError(f"Cosmos3-Nano-Sim-Bimanual statistics file lacks global_raw q01/q99 arrays: {path}.")
    if len(q01) != raw_action_dim or len(q99) != raw_action_dim:
        raise ValueError(f"Cosmos3-Nano-Sim-Bimanual statistics q01/q99 must contain {raw_action_dim} values: {path}.")
    return [_float32(value) for value in q01], [_float32(value) for value in q99]


def _derive_camera_normalizer(
    descriptor: Mapping[str, Any],
    *,
    experiment: str,
    repository_revision: str,
    resolved_sha256: str,
) -> dict[str, Any]:
    """Derive one config-backed 9D camera-pose normalizer."""

    translation_scale = float(descriptor["translation_scale"])
    rotation_scale = float(descriptor["rotation_scale"])
    normalizer: dict[str, Any] = {
        "schema_version": NORMALIZER_SCHEMA_VERSION,
        "method": "pose_scale",
        "transform": {
            "type": "affine",
            "offset": [0.0] * CAMERA_RAW_ACTION_DIM,
            "scale": [
                *[_float32(1.0 / translation_scale)] * 3,
                *[_float32(1.0 / rotation_scale)] * (CAMERA_RAW_ACTION_DIM - 3),
            ],
            "forward_clamp": False,
        },
        "derivation": {
            "translation_scale": translation_scale,
            "rotation_scale": rotation_scale,
        },
        "training_config": {
            "experiment": experiment,
            "resolved_sha256": resolved_sha256,
            "repository_revision": repository_revision,
        },
    }
    normalizer["transform_sha256"] = canonical_sha256(_normalizer_behavior(normalizer))
    return normalizer


def _camera_statistics_pose_override() -> dict[str, Any]:
    """Explain the inference policy that overrides the source statistics' declaration.

    The cookbook inference profile explicitly selects chunk-anchored poses while
    the shared statistics declare only backward_anchored. Keep this policy
    in source provenance so existing behavioral hashes and transforms stay stable.
    """
    return {
        "policy": "bimanual_camera_global_asinh_v1",
        "source_allowed_pose_conventions": ["backward_anchored"],
        "effective_pose_convention": "backward_chunk_anchored_16f",
        "authority": "inference_camera_profile",
    }


def _global_camera_transform(source_payload: bytes) -> dict[str, Any]:
    payload = json.loads(source_payload)
    metadata = payload.get("metadata") if isinstance(payload, dict) else None
    if not isinstance(metadata, dict):
        raise ValueError("Global camera statistics require source metadata.")
    for key, expected in _GLOBAL_CAMERA_METADATA.items():
        if metadata.get(key) != expected:
            raise ValueError(
                f"Global camera statistics metadata.{key}={metadata.get(key)!r} does not match "
                f"{expected!r} required by bimanual_camera_global_asinh_v1."
            )
    stats = payload["global"]
    if any(not isinstance(stats[key], list) or len(stats[key]) != 59 for key in ("q01", "q99")):
        raise ValueError("Global camera statistics must contain 59 q01/q99 values.")
    lo, hi = ([_float32(value) for value in stats[key]] for key in ("q01", "q99"))
    return {
        "type": "asinh",
        "offset": [_float32(_float32(low + high) / 2) for low, high in zip(lo[:9], hi[:9], strict=True)],
        "scale": [
            _float32(max(_float32(high - low), _float32(RANGE_FLOOR)) / 2)
            for low, high in zip(lo[:9], hi[:9], strict=True)
        ],
        "unit": _float32(math.asinh(1)),
        "forward_clamp": False,
    }


def _apply_camera_inference_profile(action_schema: dict[str, Any], *, repository_root: Path) -> dict[str, Any]:
    """Pin the requested inference override without rewriting the resolved training config."""
    if "camera_pose" not in action_schema["embodiments"]:
        raise ValueError(
            "The cookbook profile requires camera_pose; include it with --cosmos3-nano-sim-bimanual-add-embodiments."
        )
    contract = action_schema["embodiments"]["camera_pose"]
    training_config = contract["normalizer"]["training_config"]
    revision = training_config["repository_revision"]
    source_path = GLOBAL_CAMERA_STATS.as_posix()
    source_payload = (repository_root / source_path).read_bytes()
    committed = subprocess.run(
        ["git", "-C", str(repository_root), "show", f"{revision}:{source_path}"],
        check=True,
        capture_output=True,
    ).stdout
    if source_payload != committed:
        raise ValueError("Global camera statistics differ from the pinned repository revision.")
    source_hash = hashlib.sha256(source_payload).hexdigest()
    normalizer = {
        "schema_version": NORMALIZER_SCHEMA_VERSION,
        "method": "global_asinh",
        "transform": _global_camera_transform(source_payload),
        "derivation": {
            "statistics_block": "global",
            "low_key": "q01",
            "high_key": "q99",
            "range_floor": _float32(RANGE_FLOOR),
            "source_dim": 59,
            "channel_start": 0,
            "channel_count": 9,
        },
        "source": {
            "path": source_path,
            "artifact_path": f"cosmos3_nano_sim_bimanual_action_sources/{source_hash}.json",
            "sha256": source_hash,
            "repository_revision": revision,
            "pose_convention_override": _camera_statistics_pose_override(),
        },
        "training_config": dict(training_config),
    }
    normalizer["transform_sha256"] = canonical_sha256(_normalizer_behavior(normalizer))
    contract["normalizer"] = normalizer
    contract["layout"].update(
        id=CAMERA_ANCHORED_LAYOUT_ID,
        pose_convention="backward_chunk_anchored_16f",
        delta_equation="T_{16*floor(i/16)}^-1 @ T_{i+1}",
    )
    action_schema["schema_version"] = 4
    action_schema["inference_camera_profile"] = dict(COOKBOOK_CAMERA_PROFILE)
    action_schema["contract_sha256"] = canonical_sha256(_contract_behavior(action_schema))
    return validate_action_schema(action_schema)


def derive_action_schema(
    resolved_training_config: Mapping[str, Any],
    *,
    repository_root: Path,
    experiment: str,
    additional_embodiments: Iterable[str] = (),
    camera_translation_scale: float = 10.0,
    camera_rotation_scale: float = 1.0,
    camera_inference_profile: str | None = None,
) -> dict[str, Any]:
    """Derive target normalizers from resolved datasets plus explicit export additions."""

    if not experiment:
        raise ValueError("Cosmos3-Nano-Sim-Bimanual action-contract generation requires an experiment.")
    if camera_inference_profile not in (None, "cookbook"):
        raise ValueError("camera_inference_profile must be 'cookbook' or omitted.")
    try:
        repository_revision = subprocess.run(
            ["git", "-C", str(repository_root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError(
            f"Cosmos3-Nano-Sim-Bimanual cannot verify the Cosmos Framework revision under {repository_root}."
        ) from exc
    _require_revision(repository_revision, "repository_revision")
    dataloader_config = resolved_training_config.get("dataloader_train", resolved_training_config)
    unified_loaders = [node for node in _iter_mappings(dataloader_config) if node.get("action_schema") == "unified_v1"]
    if unified_loaders:
        if len(unified_loaders) != 1 or tuple(additional_embodiments) or camera_inference_profile is not None:
            raise ValueError(
                "Unified production export requires one canonical loader and no legacy embodiment/profile additions."
            )
        return derive_unified_action_schema(unified_loaders[0], repository_root=repository_root, experiment=experiment)
    descriptors: list[dict[str, Any]] = []
    unsupported_action_datasets: set[str] = set()
    for node in _iter_mappings(dataloader_config):
        descriptor = _dataset_descriptor(node)
        if descriptor is not None:
            descriptors.append(descriptor)
            continue
        if node.get("action_normalization") is not None:
            target = str(node.get("_target_", node.get("target", "<unknown>")))
            unsupported_action_datasets.add(target)
    if unsupported_action_datasets:
        raise ValueError(
            "Cosmos3-Nano-Sim-Bimanual target training config contains unsupported action-normalized datasets: "
            f"{sorted(unsupported_action_datasets)}."
        )
    requested_additions = set(additional_embodiments)
    unsupported_additions = requested_additions - _SUPPORTED_ADDITIONAL_EMBODIMENTS
    if unsupported_additions:
        raise ValueError(
            "Cosmos3-Nano-Sim-Bimanual cannot add unsupported embodiments "
            f"{sorted(unsupported_additions)}; expected values from {sorted(_SUPPORTED_ADDITIONAL_EMBODIMENTS)}."
        )
    declared_embodiments = {str(descriptor["embodiment"]) for descriptor in descriptors}
    for embodiment in sorted(requested_additions - declared_embodiments):
        descriptors.append(
            _additional_dataset_descriptor(
                embodiment,
                camera_translation_scale=camera_translation_scale,
                camera_rotation_scale=camera_rotation_scale,
            )
        )
    unique_descriptors = {
        json.dumps(descriptor, sort_keys=True, separators=(",", ":")): descriptor for descriptor in descriptors
    }
    descriptors = [unique_descriptors[key] for key in sorted(unique_descriptors)]
    if not descriptors:
        raise ValueError(
            "Cosmos3-Nano-Sim-Bimanual could not find supported action datasets in the resolved training config."
        )
    for descriptor in descriptors:
        if descriptor["dataset_class"] == "CameraDatasetSharded":
            descriptor["translation_scale"] = _float32(descriptor["translation_scale"])
            descriptor["rotation_scale"] = _float32(descriptor["rotation_scale"])
            if (
                descriptor["embodiment"] != "camera_pose"
                or descriptor["mode"] != "forward_dynamics"
                or descriptor["pose_convention"] != "backward_framewise"
                or descriptor["rotation_format"] != "rot6d"
            ):
                raise ValueError(
                    "Cosmos3-Nano-Sim-Bimanual camera action layout requires camera_pose forward_dynamics with "
                    "backward_framewise rot6d semantics."
                )
            if descriptor["translation_scale"] <= 0.0 or descriptor["rotation_scale"] <= 0.0:
                raise ValueError("Cosmos3-Nano-Sim-Bimanual camera action scale factors must be strictly positive.")
            continue
        if descriptor["method"] != "quantile_rot":
            raise ValueError(
                "Cosmos3-Nano-Sim-Bimanual target datasets must use quantile_rot, got "
                f"{descriptor['method']!r} for {descriptor['dataset_class']}."
            )
        if descriptor["apply_forward_clamp"] is not False:
            raise ValueError(
                f"Cosmos3-Nano-Sim-Bimanual target dataset {descriptor['dataset_class']} enables forward clamping."
            )
        if descriptor["pose_convention"] != "backward_framewise" or descriptor["rotation_format"] != "rot6d":
            raise ValueError(
                "Cosmos3-Nano-Sim-Bimanual target action layout must use backward_framewise rot6d, got "
                f"{descriptor['pose_convention']!r}/{descriptor['rotation_format']!r}."
            )
        if (
            descriptor["dataset_class"] == "HandPoseDataset"
            and descriptor["keypoint_option"] != "wrist_plus_finger_tips"
        ):
            raise ValueError("Cosmos3-Nano-Sim-Bimanual HandPoseDataset requires wrist_plus_finger_tips.")

    config_excerpt = {"datasets": descriptors, "experiment": experiment}
    resolved_sha256 = canonical_sha256(config_excerpt)
    embodiments: dict[str, dict[str, Any]] = {}
    for descriptor in descriptors:
        embodiment = str(descriptor["embodiment"])
        if descriptor["dataset_class"] == "CameraDatasetSharded":
            normalizer = _derive_camera_normalizer(
                descriptor,
                experiment=experiment,
                repository_revision=repository_revision,
                resolved_sha256=resolved_sha256,
            )
            contract = {
                "domain_id": CAMERA_DOMAIN_ID,
                "raw_action_dim": CAMERA_RAW_ACTION_DIM,
                "layout": {
                    "id": CAMERA_LAYOUT_ID,
                    "pose_convention": "backward_framewise",
                    "delta_equation": "T_i^-1 @ T_{i+1}",
                    "rotation_representation": "rot6d_columns",
                    "fields": _CAMERA_LAYOUT_FIELDS,
                },
                "normalizer": normalizer,
            }
            previous = embodiments.get(embodiment)
            if previous is not None and previous != contract:
                raise ValueError(
                    f"Cosmos3-Nano-Sim-Bimanual embodiment {embodiment!r} resolves to conflicting action contracts."
                )
            embodiments[embodiment] = contract
            continue
        spec = _SUPPORTED_DATASETS[str(descriptor["dataset_class"])]
        normalizers_dir = (repository_root / spec.normalizers_relative_dir).resolve()
        stats_path = (normalizers_dir / str(descriptor["stats_filename"])).resolve()
        if stats_path.parent != normalizers_dir:
            raise ValueError(
                f"Cosmos3-Nano-Sim-Bimanual statistics path must stay inside {normalizers_dir}: {stats_path}."
            )
        if not stats_path.is_file():
            raise FileNotFoundError(f"Cosmos3-Nano-Sim-Bimanual action statistics not found: {stats_path}.")
        q01, q99 = _load_stats(stats_path, raw_action_dim=spec.raw_action_dim)
        offset = [_float32(_float32(low + high) / 2.0) for low, high in zip(q01, q99, strict=True)]
        scale = [
            _float32(max(_float32(high - low), _float32(RANGE_FLOOR)) / 2.0) for low, high in zip(q01, q99, strict=True)
        ]
        relative_source = stats_path.relative_to(repository_root.resolve()).as_posix()
        source_payload = stats_path.read_bytes()
        try:
            committed_source = subprocess.run(
                ["git", "-C", str(repository_root), "show", f"{repository_revision}:{relative_source}"],
                check=True,
                capture_output=True,
            ).stdout
        except (OSError, subprocess.CalledProcessError) as exc:
            raise ValueError(
                f"Cosmos3-Nano-Sim-Bimanual cannot read {relative_source} from revision {repository_revision}."
            ) from exc
        if source_payload != committed_source:
            raise ValueError(
                f"Cosmos3-Nano-Sim-Bimanual normalizer source differs from the pinned repository revision: {relative_source}."
            )
        source_sha256 = hashlib.sha256(source_payload).hexdigest()
        normalizer: dict[str, Any] = {
            "schema_version": NORMALIZER_SCHEMA_VERSION,
            "method": "quantile_rot",
            "transform": {
                "type": "affine",
                "offset": offset,
                "scale": scale,
                "forward_clamp": False,
            },
            "derivation": {
                "statistics_block": "global_raw",
                "low_key": "q01",
                "high_key": "q99",
                "range_floor": _float32(RANGE_FLOOR),
            },
            "source": {
                "path": relative_source,
                "artifact_path": f"cosmos3_nano_sim_bimanual_action_sources/{source_sha256}.json",
                "sha256": source_sha256,
                "repository_revision": repository_revision,
            },
            "training_config": {
                "experiment": experiment,
                "resolved_sha256": resolved_sha256,
                "repository_revision": repository_revision,
            },
        }
        normalizer["transform_sha256"] = canonical_sha256(_normalizer_behavior(normalizer))
        contract = {
            "domain_id": spec.domain_id,
            "raw_action_dim": spec.raw_action_dim,
            "layout": {
                "id": spec.layout_id,
                "pose_convention": "backward_framewise",
                "delta_equation": spec.delta_equation,
                "rotation_representation": "rot6d_columns",
                "fields": spec.layout_fields,
            },
            "normalizer": normalizer,
        }
        previous = embodiments.get(embodiment)
        if previous is not None and previous != contract:
            raise ValueError(
                f"Cosmos3-Nano-Sim-Bimanual embodiment {embodiment!r} resolves to conflicting action contracts."
            )
        embodiments[embodiment] = contract

    action_schema: dict[str, Any] = {
        "schema_version": ACTION_SCHEMA_VERSION,
        "action_tokens_per_frame": ACTION_TOKENS_PER_FRAME,
        "model_action_dim": MODEL_ACTION_DIM,
        "num_embodiment_domains": NUM_EMBODIMENT_DOMAINS,
        "default_embodiment": "agibotworld" if "agibotworld" in embodiments else sorted(embodiments)[0],
        "embodiments": dict(sorted(embodiments.items())),
        "padding": {"stage": "after_normalization", "value": 0.0},
        "training_config_excerpt": config_excerpt,
    }
    action_schema["contract_sha256"] = canonical_sha256(_contract_behavior(action_schema))
    validated = validate_action_schema(action_schema)
    if camera_inference_profile == "cookbook":
        return _apply_camera_inference_profile(validated, repository_root=repository_root)
    return validated


def write_action_contract_sources(
    output_dir: Path,
    action_schema: Mapping[str, Any],
    *,
    repository_root: Path,
) -> None:
    """Bundle the resolved contract and any byte-exact source artifacts."""

    validated = validate_action_schema(action_schema)
    for normalizer in iter_action_normalizers(validated):
        source = normalizer.get("source")
        if source is None:
            continue
        source_path = (repository_root / source["path"]).resolve()
        if not source_path.is_file():
            raise FileNotFoundError(f"Cosmos3-Nano-Sim-Bimanual normalizer source disappeared: {source_path}.")
        actual_sha256 = hashlib.sha256(source_path.read_bytes()).hexdigest()
        if actual_sha256 != source["sha256"]:
            raise ValueError(
                f"Cosmos3-Nano-Sim-Bimanual normalizer source changed after contract generation: {source_path}."
            )
        if normalizer["method"] == "global_asinh" and normalizer["transform"] != _global_camera_transform(
            source_path.read_bytes()
        ):
            raise ValueError("Global camera transform disagrees with its pinned statistics.")
        if normalizer["method"] == "global_asinh_unified_v1":
            validate_unified_statistics(source_path.read_bytes())
        destination = output_dir / source["artifact_path"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source_path.read_bytes())
    contract_dir = output_dir / "cosmos3_nano_sim_bimanual_action_sources"
    contract_dir.mkdir(parents=True, exist_ok=True)
    (contract_dir / "action_schema.json").write_text(
        json.dumps(validated, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (contract_dir / "resolved_action_config.json").write_text(
        json.dumps(validated["training_config_excerpt"], indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    schema_name = "cosmos3_nano_sim_bimanual_action_schema.schema.json"
    schema_path = Path(__file__).with_name(
        "cosmos3_nano_sim_bimanual_unified_schema.schema.json" if validated["schema_version"] == 5 else schema_name
    )
    if not schema_path.is_file():
        raise FileNotFoundError(f"Cosmos3-Nano-Sim-Bimanual JSON Schema is missing: {schema_path}.")
    (contract_dir / schema_name).write_bytes(schema_path.read_bytes())


def copy_action_contract_sources(
    source_dir: Path,
    output_dir: Path,
    action_schema: Mapping[str, Any],
) -> None:
    """Copy and verify the Stage-1 provenance bundle into a Stage-2 artifact."""

    validated = validate_action_schema(action_schema)
    for normalizer in iter_action_normalizers(validated):
        source = normalizer.get("source")
        if source is None:
            continue
        source_path = source_dir / source["artifact_path"]
        if not source_path.is_file():
            raise FileNotFoundError(f"Cosmos3-Nano-Sim-Bimanual Stage-1 action statistics are missing: {source_path}.")
        payload = source_path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != source["sha256"]:
            raise ValueError(f"Cosmos3-Nano-Sim-Bimanual Stage-1 action statistics were altered: {source_path}.")
        if normalizer["method"] == "global_asinh" and normalizer["transform"] != _global_camera_transform(payload):
            raise ValueError("Global camera transform disagrees with its bundled statistics.")
        if normalizer["method"] == "global_asinh_unified_v1":
            validate_unified_statistics(payload)
        destination = output_dir / source["artifact_path"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(payload)
    contract_path = output_dir / "cosmos3_nano_sim_bimanual_action_sources" / "action_schema.json"
    contract_path.parent.mkdir(parents=True, exist_ok=True)
    contract_path.write_text(
        json.dumps(validated, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    resolved_config_path = source_dir / "cosmos3_nano_sim_bimanual_action_sources" / "resolved_action_config.json"
    if not resolved_config_path.is_file():
        raise FileNotFoundError(
            f"Cosmos3-Nano-Sim-Bimanual Stage-1 resolved action config is missing: {resolved_config_path}."
        )
    resolved_config_payload = json.loads(resolved_config_path.read_text(encoding="utf-8"))
    if resolved_config_payload != validated["training_config_excerpt"]:
        raise ValueError(
            f"Cosmos3-Nano-Sim-Bimanual Stage-1 resolved action config was altered: {resolved_config_path}."
        )
    (output_dir / "cosmos3_nano_sim_bimanual_action_sources" / "resolved_action_config.json").write_bytes(
        resolved_config_path.read_bytes()
    )
    schema_name = "cosmos3_nano_sim_bimanual_action_schema.schema.json"
    schema_path = source_dir / "cosmos3_nano_sim_bimanual_action_sources" / schema_name
    if not schema_path.is_file():
        raise FileNotFoundError(f"Cosmos3-Nano-Sim-Bimanual Stage-1 JSON Schema is missing: {schema_path}.")
    (output_dir / "cosmos3_nano_sim_bimanual_action_sources" / schema_name).write_bytes(schema_path.read_bytes())
