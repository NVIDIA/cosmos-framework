# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Production unified-v1 export contract for already prepared canonical actions.

This contract deliberately does not accept native/raw actions. Canonical Lance
preparation owns FK, gripper calibration, normalization and dynamic validity.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 5
STATS_PATH = (
    "projects/cosmos3/cosmos3/datasets/action/normalizers/global_asinh_v1_backward_anchored_gripper_metric.json"
)
SOURCE_DIR = "cosmos3_nano_sim_bimanual_action_sources"
CANONICAL_MODULE = "projects.cosmos3.cosmos3.datasets.action.canonical_lance_action_datasets"
WRAPPER = "projects.cosmos3.cosmos3.datasets.action.canonical_lance_action_sampler.wrap_canonical_lance_action_dataset"
CAMERA_TARGET = "projects.cosmos3.cosmos3.datasets.action.lance.lance_camera_dataset.LanceCameraDataset"
# Explicit entry/target pairs prevent accidental native or unrelated Lance exports.
ENTRY_SPECS: dict[str, tuple[str, str, int]] = {
    "agibotworld_beta": ("CanonicalLanceAgiBotDataset", "agibotworld", 15),
    "agibotgeargripper_offshelf": ("CanonicalLanceAgiBotDataset", "embodiment_c_gripper", 15),
    "agibotgeargripper_custom": ("CanonicalLanceAgiBotDataset", "embodiment_c_gripper", 15),
    "agibotgeargripper_customext": ("CanonicalLanceAgiBotDataset", "embodiment_c_gripper_ext", 15),
    "molmoact2_yam": ("CanonicalLanceYAMDataset", "molmoact2_yam", 16),
    "xdofyam": ("CanonicalLanceYAMDataset", "xdof_yam", 16),
    "abcyam": ("CanonicalLanceYAMDataset", "abc_yam", 16),
    "embodiment_a_all": ("CanonicalLanceEmbodiment_aDataset", "hand_pose", 3),
    "behavior1k": ("CanonicalLanceBehavior1KDataset", "behavior1k_lerobot", 22),
}
DOMAIN_IDS = {embodiment: domain for _, embodiment, domain in ENTRY_SPECS.values()} | {"camera_pose": 2}
LAYOUT = {
    "id": "unified_v1",
    "pose_convention": "backward_chunk_anchored_16f",
    "rotation_representation": "rot6d_columns",
    "fields": [
        {"name": "ego_pose", "offset": 0, "size": 9},
        {"name": "right_wrist_pose", "offset": 9, "size": 9},
        {"name": "right_fingertips", "offset": 18, "size": 15},
        {"name": "right_gripper_width_m", "offset": 33, "size": 1},
        {"name": "left_wrist_pose", "offset": 34, "size": 9},
        {"name": "left_fingertips", "offset": 43, "size": 15},
        {"name": "left_gripper_width_m", "offset": 58, "size": 1},
    ],
}
INPUT_CONTRACT = {
    "action_space": "normalized_unified_v1",
    "action_dim": 59,
    "domain_routing": "scalar_or_per_action_row",
    "validity": "masked_to_zero_after_normalization_by_source",
    "runtime_normalization": False,
    "model_mode": "forward_dynamics",
}
LOADER_SETTINGS = {
    "action_schema": "unified_v1",
    "global_asinh": True,
    "metric_gripper": True,
    "format_prompt_as_json": False,
    "append_viewpoint_info": False,
    "append_action_caption_semantics": False,
    "append_duration_fps_timestamps": False,
    "append_resolution_info": False,
    "enable_mode_specific_prompt": False,
}


def _hash(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(dict(payload), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _exact(value: Mapping[str, Any], keys: set[str], label: str) -> None:
    if set(value) != keys:
        raise ValueError(f"Invalid unified {label} fields: {sorted(set(value) ^ keys)}")


def validate_unified_action_schema(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a model-ready contract; old native runtimes must reject schema 5."""
    _exact(
        payload,
        {
            "schema_version",
            "action_tokens_per_frame",
            "model_action_dim",
            "num_embodiment_domains",
            "default_embodiment",
            "embodiments",
            "padding",
            "input_contract",
            "layout",
            "normalizer",
            "training_config_excerpt",
            "contract_sha256",
        },
        "contract",
    )
    for key, expected in {
        "schema_version": 5,
        "action_tokens_per_frame": 4,
        "model_action_dim": 64,
        "num_embodiment_domains": 32,
        "input_contract": INPUT_CONTRACT,
        "layout": LAYOUT,
        "padding": {"stage": "after_normalization_and_validity_mask", "value": 0.0},
    }.items():
        if payload[key] != expected:
            raise ValueError(f"Invalid unified contract {key}.")
    embodiments = payload["embodiments"]
    if not isinstance(embodiments, dict) or not embodiments or payload["default_embodiment"] not in embodiments:
        raise ValueError("Unified contract requires declared embodiments and a valid default.")
    for name, entry in embodiments.items():
        if name not in DOMAIN_IDS or entry != {"domain_id": DOMAIN_IDS[name], "input_action_dim": 59}:
            raise ValueError(f"Invalid unified embodiment: {name}.")
    excerpt = payload["training_config_excerpt"]
    _exact(excerpt, {"experiment", "loader", "datasets"}, "training excerpt")
    if not isinstance(excerpt["experiment"], str) or not excerpt["experiment"] or excerpt["loader"] != LOADER_SETTINGS:
        raise ValueError("Unsupported unified loader or experiment.")
    if not isinstance(excerpt["datasets"], list) or not excerpt["datasets"]:
        raise ValueError("Unified contract requires source dataset descriptors.")
    declared = set()
    for descriptor in excerpt["datasets"]:
        _exact(
            descriptor,
            {"name", "target", "embodiment", "pose_convention", "rotation_format", "translation_scale", "camera_mask"},
            "dataset",
        )
        name = descriptor["name"]
        if name.startswith("camera_lance_"):
            expected_target, embodiment = CAMERA_TARGET, "camera_pose"
        elif name in ENTRY_SPECS:
            cls, embodiment, _ = ENTRY_SPECS[name]
            expected_target = f"{CANONICAL_MODULE}.{cls}"
        else:
            raise ValueError(f"Unsupported canonical dataset entry {name!r}.")
        if descriptor["target"] != expected_target or descriptor["embodiment"] != embodiment:
            raise ValueError("Unified dataset target/embodiment mismatch.")
        if (
            descriptor["pose_convention"] != LAYOUT["pose_convention"]
            or descriptor["rotation_format"] != "rot6d"
            or descriptor["translation_scale"] != 1.0
            or type(descriptor["camera_mask"]) is not bool
        ):
            raise ValueError("Unsupported unified dataset action semantics.")
        if embodiment == "hand_pose" and descriptor["camera_mask"]:
            raise ValueError("Production EMBODIMENT_A must remain manipulation-only.")
        declared.add(embodiment)
        if descriptor["camera_mask"]:
            declared.add("camera_pose")
    if declared != set(embodiments):
        raise ValueError("Unified embodiments must exactly cover training domains.")
    normalizer = payload["normalizer"]
    _exact(normalizer, {"method", "source", "runtime_application"}, "normalizer")
    if normalizer["method"] != "global_asinh_unified_v1" or normalizer["runtime_application"] is not False:
        raise ValueError("Unified sidecars are already normalized; runtime normalization is forbidden.")
    source = normalizer["source"]
    _exact(source, {"path", "artifact_path", "sha256", "repository_revision", "pose_convention_authority"}, "source")
    if not re.fullmatch(r"[0-9a-f]{64}", source["sha256"]) or not re.fullmatch(
        r"[0-9a-f]{40}", source["repository_revision"]
    ):
        raise ValueError("Invalid unified source provenance.")
    if source["path"] != STATS_PATH or source["artifact_path"] != f"{SOURCE_DIR}/{source['sha256']}.json":
        raise ValueError("Invalid unified statistics path.")
    if source["pose_convention_authority"] != "resolved_canonical_lance_training_config":
        raise ValueError("Chunk-anchored statistics use must record its training-config authority.")
    behavior = {key: value for key, value in payload.items() if key != "contract_sha256"}
    if payload["contract_sha256"] != _hash(behavior):
        raise ValueError("Unified contract_sha256 mismatch.")
    return dict(payload)


def derive_unified_action_schema(
    loader: Mapping[str, Any], *, repository_root: Path, experiment: str
) -> dict[str, Any]:
    """Derive the canonical production contract from its actual resolved wrapper."""
    if str(loader.get("_target_")) != WRAPPER:
        raise ValueError("Unified export requires the canonical mixed-domain Lance wrapper.")
    for key, expected in LOADER_SETTINGS.items():
        if loader.get(key) != expected:
            raise ValueError(f"Unified export requires {key}={expected!r}; got {loader.get(key)!r}.")
    descriptors = []
    embodiments = {}
    for entry in loader["list_of_datasets"]:
        name, dataset = entry["name"], entry["dataset"]
        target = str(dataset["_target_"])
        if target == CAMERA_TARGET and name.startswith("camera_lance_"):
            embodiment, domain_id = "camera_pose", 2
        elif name in ENTRY_SPECS:
            cls, embodiment, domain_id = ENTRY_SPECS[name]
            if target != f"{CANONICAL_MODULE}.{cls}":
                raise ValueError(f"Unexpected canonical dataset target: {target}.")
        else:
            raise ValueError(f"Unsupported canonical dataset entry: {name}.")
        if dataset.get("action_normalization") is not None or dataset.get("apply_forward_clamp", False):
            raise ValueError("Production unified actions require global normalization without native clamping.")
        if dataset.get("mode") != "forward_dynamics":
            raise ValueError("Production unified export supports forward dynamics only.")
        descriptor = {
            "name": name,
            "target": target,
            "embodiment": embodiment,
            "pose_convention": dataset.get("pose_convention"),
            "rotation_format": dataset.get("rotation_format", "rot6d"),
            "translation_scale": dataset.get("translation_scale", 1.0),
            "camera_mask": dataset.get("camera_mask", False),
        }
        descriptors.append(descriptor)
        embodiments[embodiment] = {"domain_id": domain_id, "input_action_dim": 59}
        if descriptor["camera_mask"]:
            embodiments["camera_pose"] = {"domain_id": 2, "input_action_dim": 59}
    revision = subprocess.run(
        ["git", "-C", str(repository_root), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    source_bytes = (repository_root / STATS_PATH).read_bytes()
    committed = subprocess.run(
        ["git", "-C", str(repository_root), "show", f"{revision}:{STATS_PATH}"], check=True, capture_output=True
    ).stdout
    if source_bytes != committed:
        raise ValueError("Unified action statistics differ from the pinned repository revision.")
    validate_unified_statistics(source_bytes)
    digest = hashlib.sha256(source_bytes).hexdigest()
    payload = {
        "schema_version": SCHEMA_VERSION,
        "action_tokens_per_frame": 4,
        "model_action_dim": 64,
        "num_embodiment_domains": 32,
        "default_embodiment": "agibotworld" if "agibotworld" in embodiments else sorted(embodiments)[0],
        "embodiments": embodiments,
        "input_contract": INPUT_CONTRACT,
        "layout": LAYOUT,
        "padding": {"stage": "after_normalization_and_validity_mask", "value": 0.0},
        "normalizer": {
            "method": "global_asinh_unified_v1",
            "runtime_application": False,
            "source": {
                "path": STATS_PATH,
                "artifact_path": f"{SOURCE_DIR}/{digest}.json",
                "sha256": digest,
                "repository_revision": revision,
                "pose_convention_authority": "resolved_canonical_lance_training_config",
            },
        },
        "training_config_excerpt": {"experiment": experiment, "loader": dict(LOADER_SETTINGS), "datasets": descriptors},
    }
    payload["contract_sha256"] = _hash(payload)
    return validate_unified_action_schema(payload)


def validate_unified_statistics(source_bytes: bytes) -> None:
    """Check full 59D metric-gripper statistics, not the legacy camera subset."""
    stats = json.loads(source_bytes)
    for key, value in {
        "method": "global_asinh",
        "version": 3,
        "action_schema": "unified_v1",
        "dim": 59,
        "rotation_format": "rot6d",
        "gripper_representation": "metric_width_m",
        "allowed_pose_conventions": ["backward_anchored"],
    }.items():
        if stats["metadata"].get(key) != value:
            raise ValueError(f"Invalid unified statistics metadata: {key}.")
    low, high = stats["global"]["q01"], stats["global"]["q99"]
    if len(low) != 59 or len(high) != 59:
        raise ValueError("Unified statistics require 59 dimensions.")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in low + high):
        raise ValueError("Unified statistics must be finite numbers.")
    if any(a >= b for a, b in zip(low, high)):
        raise ValueError("Unified statistics require q01 < q99.")
