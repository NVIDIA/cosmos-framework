# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Restore a pinned, trusted Inductor seed to a new trainer actor's private cache."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

from cosmos_framework.posttrain.utils.object_store import file_sha256

# Only FX graph and AOTAutograd entries. Runtime-specific locks, tuning records,
# arbitrary Python sources and Triton groups with absolute child paths stay local.
_ENTRY = re.compile(r"(?:fxgraph/[a-z2-7]{2}/f|aotautograd/a)[a-z2-7]{51}/[a-z2-7]{51}")


def cache_identity(
    image_sha256: str,
    model_path: Path,
    torch_version: str,
    capability: tuple[int, int],
    parallelism: tuple[int, int],
    cp: int,
) -> dict[str, object]:
    """Bind compiler artifacts to the image, model configuration, device architecture and trainer mesh."""
    if not re.fullmatch("[0-9a-f]{64}", image_sha256):
        raise ValueError("Expected a pinned runtime image digest")
    return {
        "version": 1,
        "image_sha256": image_sha256,
        "model_config_sha256": file_sha256(str(model_path / "config.json")),
        "torch": torch_version,
        "sm": list(capability),
        "dp": list(parallelism),
        "cp": cp,
    }


def seed_manifest(directory: Path, identity: dict[str, object]) -> bytes:
    """Index a trusted, completed trainer cache without deserializing any graph."""
    files = {}
    for subtree in ("fxgraph", "aotautograd"):
        for path in (directory / subtree).rglob("*"):
            key = path.relative_to(directory).as_posix()
            if _ENTRY.fullmatch(key) and path.is_file():
                files[key] = file_sha256(str(path))
    if not files:
        raise ValueError("No supported graphs in the donor cache")
    return json.dumps({"identity": identity, "files": files}, sort_keys=True).encode()


def restore_trainer_cache(
    target: Path, parallelism: tuple[int, int], cp: int, torch_version: str, capability: tuple[int, int]
) -> int:
    """Copy verified entries as a unit. A miss leaves the actor's original cold cache intact."""
    try:
        source = Path(os.environ["POSTTRAIN_TRAINER_CACHE_SEED"])
        expected = os.environ["POSTTRAIN_TRAINER_CACHE_SHA256"]
        if not source.is_absolute() or not re.fullmatch("[0-9a-f]{64}", expected) or any(target.iterdir()):
            return 0
        source = source.resolve(strict=True)
        index = source / "manifest.json"
        if not index.is_file() or index.is_symlink():
            return 0
        raw = index.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            return 0
        manifest = json.loads(raw)
        identity = cache_identity(
            os.environ["POSTTRAIN_IMAGE_SHA256"],
            Path(os.environ["AGENT_GRPO_MODEL_PATH"]),
            torch_version,
            capability,
            parallelism,
            cp,
        )
        if manifest["identity"] != identity:
            return 0
        files = manifest["files"]
        if not isinstance(files, dict) or not files:
            return 0
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            staging = Path(tmp)
            for key, digest in files.items():
                if not _ENTRY.fullmatch(key):
                    return 0
                src = source / key
                if not src.is_file() or src.resolve() != src:
                    return 0
                dest = staging / key
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dest)
                if file_sha256(str(dest)) != digest:
                    return 0
            # Both directories live under the same mount. Only an empty target can be replaced.
            staging.replace(target)
        return len(files)
    except (KeyError, OSError, ValueError, TypeError, RecursionError):
        return 0
