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

"""Frozen-contract helpers for large-scale offline Lance packing rollouts."""

from __future__ import annotations

import dataclasses
import enum
import hashlib
import json
import numbers
import os
import platform
import re
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from cosmos_framework.data.reasoner.chat_template import resolve_chat_template_path

OFFLINE_PACK_ROLLOUT_FORMAT_VERSION = "2"
OFFLINE_PACK_LENGTH_SCAN_MODES = (
    "exact",
    "analytical_text",
    "analytical",
    "analytical_header",
    "analytical_probe",
)
_LEGACY_SEED_FIELDS = frozenset({"selection_seed", "packing_seed", "augmentation_seed"})
_MODEL_IGNORED_SUFFIXES = frozenset({".bin", ".ckpt", ".lock", ".pt", ".pth", ".pyc", ".pyo", ".safetensors"})


def published_pack_path(path: Path) -> str:
    """Serialize Cosmos shared paths using the /lustre namespace mounted in training containers."""
    resolved = path.resolve()
    return str(resolved)


def canonicalize_rollout_value(value: Any) -> Any:
    """Convert a preprocessing contract into deterministic JSON-safe values."""
    if OmegaConf.is_config(value):
        return canonicalize_rollout_value(OmegaConf.to_container(value, resolve=True))
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, enum.Enum):
        return canonicalize_rollout_value(value.value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return canonicalize_rollout_value(dataclasses.asdict(value))
    if isinstance(value, type):
        return {"python_type": f"{value.__module__}.{value.__qualname__}"}
    if isinstance(value, Mapping):
        normalized: dict[str, Any] = {}
        for key in sorted(value):
            if not isinstance(key, str):
                raise TypeError(f"Rollout contract mappings require string keys, got {type(key).__name__}.")
            normalized[key] = canonicalize_rollout_value(value[key])
        return normalized
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray, memoryview)):
        return [canonicalize_rollout_value(item) for item in value]
    if callable(value):
        module = getattr(value, "__module__", None)
        qualified_name = getattr(value, "__qualname__", None)
        if module and qualified_name:
            return {"python_callable": f"{module}.{qualified_name}"}
    raise TypeError(f"Unsupported rollout-contract value type {type(value).__name__}.")


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        canonicalize_rollout_value(value),
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def canonical_json_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def sha256_file(path: Path, *, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def chat_template_artifacts(augmentor_config: Any) -> dict[str, str]:
    """Bind external tokenizer-template overrides to their exact file bytes."""
    config = canonicalize_rollout_value(augmentor_config)
    artifacts: dict[str, str] = {}

    def visit(value: Any) -> None:
        if not isinstance(value, Mapping):
            return
        target = "cosmos_framework.datasets.generator.augmentors.reasoner.tokenize_data.TokenizeData"
        if value.get("_target_") in (target, {"python_type": target}):
            path = value.get("chat_template_path")
            if path is not None:
                artifacts[str(path)] = sha256_file(resolve_chat_template_path(str(path)))
        for child in value.values():
            visit(child)

    visit(config)
    return artifacts


def model_preprocessing_artifacts(model_path: str | Path) -> dict[str, Any]:
    """Hash processor/tokenizer/code artifacts without reading model weights."""
    root = Path(model_path).resolve()
    if not root.is_dir():
        raise ValueError(f"Model processor path {root} is not a directory.")
    files: dict[str, dict[str, int | str]] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts or path.suffix.lower() in _MODEL_IGNORED_SUFFIXES:
            continue
        relative_path = path.relative_to(root).as_posix()
        stat = path.stat()
        files[relative_path] = {"size": stat.st_size, "sha256": sha256_file(path)}
    if not files:
        raise ValueError(f"Model processor path {root} contains no non-weight artifacts.")
    return {
        "path": str(root),
        "files": files,
        "combined_sha256": canonical_json_sha256(files),
    }


def immutable_file_identity(path: str | Path) -> dict[str, int | str]:
    """Record the mounted container identity without hashing its multi-GB payload."""
    resolved = Path(path).resolve()
    if not resolved.is_file():
        raise ValueError(f"Container image {resolved} is not a file.")
    stat = resolved.stat()
    return {
        "path": str(resolved),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "inode": stat.st_ino,
    }


def container_image_reference(image: str | Path) -> str:
    """Keep digest-pinned OCI references intact; resolve local image paths.

    Registry aliases and Pyxis's ``host#repository`` spelling may locate the
    same digest. Mutable tags are insufficient for portable pack contracts.
    Explicit filesystem paths retain the existing stat-bound identity.
    """
    local = Path(image).expanduser()
    if isinstance(image, Path) or image.startswith(("/", "./", "../", "~")) or local.is_file():
        return str(local.resolve())
    host, separator, _ = image.partition("/")
    registry_like = separator and ("." in host or ":" in host or host == "localhost")
    if not registry_like and not any(marker in image for marker in ("://", "#", "@")):
        return str(local.resolve())
    reference = image.removeprefix("docker://")
    if image.strip() != image or "://" in reference or reference.count("@") != 1 or reference.count("#") > 1:
        raise ValueError("Portable container images require a registry reference pinned by @sha256:<64 lowercase hex>.")
    locator, digest = reference.rsplit("@", 1)
    host, separator, repository = locator.replace("#", "/").partition("/")
    name, tag_separator, tag = repository.partition(":")
    valid_host = re.fullmatch(r"[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?(?::[0-9]+)?", host)
    valid_name = name and all(re.fullmatch(r"[a-z0-9]+(?:[._-]+[a-z0-9]+)*", part) for part in name.split("/"))
    valid_tag = not tag_separator or re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}", tag)
    if (
        not separator
        or not valid_host
        or not valid_name
        or not valid_tag
        or not re.fullmatch(r"sha256:[0-9a-f]{64}", digest)
    ):
        raise ValueError("Portable container images require a registry reference pinned by @sha256:<64 lowercase hex>.")
    return image


def immutable_container_identity(image: str | Path) -> dict[str, int | str]:
    """Identify portable registry images by content; keep legacy file seals exact."""
    reference = container_image_reference(image)
    if reference.startswith("/"):
        return immutable_file_identity(reference)
    identity: dict[str, int | str] = {
        "kind": "oci_manifest_sha256_v1",
        "sha256": reference.rsplit("@sha256:", 1)[1],
        "platform": f"{platform.system().lower()}/{platform.machine().lower()}",
    }
    validate_container_identity(identity)
    return identity


def validate_container_identity(identity: Mapping[str, Any]) -> None:
    """Accept the versioned OCI identity or an unchanged legacy local-file seal."""
    if set(identity) == {"kind", "sha256", "platform"}:
        if (
            identity["kind"] != "oci_manifest_sha256_v1"
            or not isinstance(identity["sha256"], str)
            or not re.fullmatch(r"[0-9a-f]{64}", identity["sha256"])
        ):
            raise ValueError("Plan-native OCI container identity must contain one SHA-256 manifest digest.")
        if not isinstance(identity["platform"], str) or not re.fullmatch(
            r"[a-z0-9._-]+/[a-z0-9._-]+", identity["platform"]
        ):
            raise ValueError("Plan-native OCI container identity must pin its execution platform.")
        return
    if set(identity) != {"path", "size", "mtime_ns", "inode"}:
        raise ValueError("Plan-native runtime contract must contain one immutable container identity.")
    if not isinstance(identity["path"], str) or not identity["path"].startswith("/"):
        raise ValueError("Plan-native runtime container path must be absolute.")
    if any(not isinstance(identity[key], int) or int(identity[key]) < 0 for key in ("size", "mtime_ns", "inode")):
        raise ValueError("Plan-native runtime container stat identity is invalid.")


def clean_git_commit(repo_path: str | Path) -> str:
    """Return HEAD only when tracked and untracked rollout code is frozen."""
    repo = Path(repo_path).resolve()
    status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    if status:
        changed_paths = [line[3:] for line in status.splitlines()[:10]]
        raise ValueError(f"Rollout repository must be clean before fingerprinting; changed paths={changed_paths}.")
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def build_rollout_contract(
    *,
    repo_path: str | Path,
    container_image: str | Path,
    model_path: str | Path,
    recipe: Mapping[str, Any],
    config_path: str,
    experiment: str,
    config_overrides: Sequence[str],
    resolved_config_overrides: Sequence[str],
    augmentor_config: Any,
    context_budget: int,
    video_context_fraction: float,
    packing: Mapping[str, Any],
    torchcodec_version: str | None = None,
) -> dict[str, Any]:
    if context_budget < 1:
        raise ValueError(f"context_budget must be positive, got {context_budget}.")
    contract = {
        "format_version": OFFLINE_PACK_ROLLOUT_FORMAT_VERSION,
        "code": {"git_commit": clean_git_commit(repo_path)},
        "container": immutable_container_identity(container_image),
        "model_preprocessing_artifacts": model_preprocessing_artifacts(model_path),
        "recipe": dict(recipe),
        "preprocessing": {
            "config_path": config_path,
            "experiment": experiment,
            "config_overrides": list(config_overrides),
            "resolved_config_overrides": list(resolved_config_overrides),
            "context_budget": context_budget,
            "video_context_fraction": video_context_fraction,
            "augmentor_config": augmentor_config,
        },
        "packing": dict(packing),
    }
    templates = chat_template_artifacts(augmentor_config)
    if templates:
        contract["preprocessing"]["chat_template_artifacts"] = templates
    if torchcodec_version is not None:
        if not torchcodec_version or torchcodec_version.strip() != torchcodec_version:
            raise ValueError("TorchCodec package version must be non-empty and normalized.")
        contract["video_decoder"] = {
            "backend": "torchcodec",
            "package": "torchcodec",
            "package_version": torchcodec_version,
        }
    return canonicalize_rollout_value(contract)


def rollout_fingerprint(contract: Mapping[str, Any]) -> str:
    context_budget = int(contract["preprocessing"]["context_budget"])
    return f"nemotron3densevl2b-pai9-ctx{context_budget}-{canonical_json_sha256(contract)[:20]}"


def seal_rollout_manifest(manifest: Mapping[str, Any]) -> dict[str, Any]:
    if "manifest_sha256" in manifest:
        raise ValueError("Cannot seal a rollout manifest that already contains manifest_sha256.")
    sealed = canonicalize_rollout_value(manifest)
    sealed["manifest_sha256"] = canonical_json_sha256(sealed)
    return sealed


def validate_sealed_manifest_digest(manifest: Mapping[str, Any]) -> None:
    """Validate the canonical digest shared by all immutable manifest kinds."""
    expected = manifest.get("manifest_sha256")
    if not isinstance(expected, str) or len(expected) != 64:
        raise ValueError("Sealed manifest has no valid manifest_sha256.")
    payload = dict(manifest)
    del payload["manifest_sha256"]
    actual = canonical_json_sha256(payload)
    if actual != expected:
        raise ValueError(f"Sealed manifest digest mismatch: expected {expected}, got {actual}.")


def validate_rollout_manifest(manifest: Mapping[str, Any]) -> None:
    validate_sealed_manifest_digest(manifest)
    if manifest.get("format_version") != OFFLINE_PACK_ROLLOUT_FORMAT_VERSION:
        raise ValueError(f"Unsupported offline-pack rollout format {manifest.get('format_version')!r}.")
    contract = manifest.get("contract")
    if not isinstance(contract, Mapping):
        raise ValueError("Rollout manifest has no contract mapping.")
    if contract.get("format_version") != OFFLINE_PACK_ROLLOUT_FORMAT_VERSION:
        raise ValueError(f"Unsupported offline-pack contract format {contract.get('format_version')!r}.")
    video_decoder = contract.get("video_decoder")
    if video_decoder is not None:
        if not isinstance(video_decoder, Mapping):
            raise ValueError("Rollout video_decoder identity must be a mapping.")
        if video_decoder.get("backend") != "torchcodec" or video_decoder.get("package") != "torchcodec":
            raise ValueError("Rollout video_decoder identity must select the TorchCodec package.")
        package_version = video_decoder.get("package_version")
        if not isinstance(package_version, str) or not package_version or package_version.strip() != package_version:
            raise ValueError("Rollout video_decoder identity has no normalized package version.")
    packing = contract.get("packing")
    if not isinstance(packing, Mapping):
        raise ValueError("Rollout contract has no packing mapping.")
    legacy_seed_fields = sorted(_LEGACY_SEED_FIELDS.intersection(packing))
    if legacy_seed_fields:
        raise ValueError(f"Seed-free rollout contract contains legacy seed fields: {legacy_seed_fields}.")
    if packing.get("seed_free") is not True:
        raise ValueError("Offline-pack rollout contract must declare seed_free=true.")
    if packing.get("length_scan_mode") not in OFFLINE_PACK_LENGTH_SCAN_MODES:
        raise ValueError(
            f"Offline-pack rollout contract length_scan_mode must be one of {OFFLINE_PACK_LENGTH_SCAN_MODES}."
        )
    invalid_sample_policy = packing.get("invalid_sample_policy", "fail")
    if invalid_sample_policy not in {"fail", "quarantine"}:
        raise ValueError("Offline-pack invalid_sample_policy must be 'fail' or 'quarantine'.")
    max_invalid_samples = int(packing.get("max_invalid_samples", 0))
    max_invalid_fraction = float(packing.get("max_invalid_fraction", 0.0))
    if max_invalid_samples < 0 or not 0 <= max_invalid_fraction <= 1:
        raise ValueError("Offline-pack invalid-sample limits are invalid.")
    if manifest.get("contract_sha256") != canonical_json_sha256(contract):
        raise ValueError("Rollout manifest contract_sha256 does not match the embedded contract.")
    if manifest.get("preprocessing_fingerprint") != rollout_fingerprint(contract):
        raise ValueError("Rollout manifest preprocessing fingerprint does not match its contract.")


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with temporary.open("x") as file:
        json.dump(canonicalize_rollout_value(payload), file, indent=2, sort_keys=True)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary, path)
