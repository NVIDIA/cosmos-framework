# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Resolve and preflight upstream Diffusers snapshots without executing repository code."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

_SUFFIXES = (".json", ".safetensors", ".txt", ".model", ".jinja", ".tiktoken")
# Diffusers reads component weights. Root-level single-file checkpoints duplicate them.
_ASSETS = (*("*" + suffix for suffix in _SUFFIXES if suffix != ".safetensors"), "*/*.safetensors", ".export-incomplete")


def _require_file(path: Path) -> None:
    if not path.is_file() or not path.stat().st_size:
        raise FileNotFoundError(f"Missing or empty Diffusers asset: {path}")


def _config(path: Path) -> dict[str, Any]:
    _require_file(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    if any(data.get(key) for key in ("auto_map", "custom_pipeline", "_module", "trust_remote_code")):
        raise ValueError(f"Custom code is disabled for Diffusers snapshots: {path}")
    return data


def _weights(directory: Path, library: str) -> None:
    basename = "model" if library == "transformers" else "diffusion_pytorch_model"
    weights = directory / f"{basename}.safetensors"
    index = directory / f"{basename}.safetensors.index.json"
    if not index.exists():
        _require_file(weights)
        return
    mapping = _config(index).get("weight_map")
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError(f"Missing weight_map in {index}")
    shards: set[str] = set()
    for filename in mapping.values():
        if not isinstance(filename, str) or not re.fullmatch(r"[\w.-]+\.safetensors", filename):
            raise ValueError(f"Invalid shard name in {index}: {filename!r}")
        shards.add(filename)
    for name in sorted(shards):
        _require_file(directory / name)


def _component(directory: Path, library: str) -> None:
    if not directory.is_dir():
        raise FileNotFoundError(f"Missing Diffusers component: {directory}")
    if any(directory.glob("*.py")):
        raise ValueError(f"Custom code is disabled for Diffusers components: {directory}")
    name = directory.name
    if name == "scheduler":
        _config(directory / "scheduler_config.json")
    elif name.startswith("tokenizer"):
        _config(directory / "tokenizer_config.json")
        for asset in ("tokenizer.json", "tokenizer.model", "spiece.model"):
            if (directory / asset).exists():
                _require_file(directory / asset)
                return
        _require_file(directory / "vocab.json")
        _require_file(directory / "merges.txt")
    elif name in ("feature_extractor", "image_processor"):
        _config(directory / "preprocessor_config.json")
    else:
        _config(directory / "config.json")
        _weights(directory, library)


def validate_snapshot(path: Path) -> None:
    """Check standard component declarations and safe weight files before model construction."""
    index = _config(path / "model_index.json")
    pipeline = index.get("_class_name")
    if not isinstance(pipeline, str) or not pipeline.isidentifier() or any(path.glob("*.py")):
        raise ValueError(f"Expected a built-in Diffusers pipeline with no custom code in {path}")
    components = 0
    for name, entry in index.items():
        if name.startswith("_") or not isinstance(entry, list) or entry == [None, None]:
            continue
        if (
            not name.isidentifier()
            or len(entry) != 2
            or entry[0] not in ("diffusers", "transformers")
            or not isinstance(entry[1], str)
            or not entry[1].isidentifier()
        ):
            raise ValueError(f"Unsupported component declaration in model_index.json: {name}={entry!r}")
        _component(path / name, entry[0])
        components += 1
    if components == 0:
        raise ValueError(f"No components declared in {path / 'model_index.json'}")


def training_snapshot_digest(path: Path) -> str:
    """Bind DCP to a validated, immutable local snapshot, including frozen components.

    Read only standard assets directly under the declared component directories.
    Cache the result on the training spec once, independently of the caller's label.
    """
    index = path / "model_index.json"
    files = [index]
    for name, entry in _config(index).items():
        if not name.startswith("_") and name.isidentifier() and isinstance(entry, list) and entry != [None, None]:
            files.extend(p for p in (path / name).iterdir() if p.suffix in _SUFFIXES)
    digest = hashlib.sha256()
    for item in sorted(files):
        content = hashlib.sha256()
        with item.open("rb") as stream:
            while data := stream.read(8 * 1024 * 1024):
                content.update(data)
        digest.update(item.relative_to(path).as_posix().encode() + b"\0" + content.digest())
    return digest.hexdigest()


def resolve_snapshot(source: str | Path, *, revision: str | None, local_files_only: bool) -> Path:
    """Resolve a local directory or a Hub repository pinned to an immutable commit."""
    if isinstance(source, str) and not source.strip():
        raise ValueError("A Diffusers snapshot or pinned Hub ID is required")
    path = Path(source).expanduser()
    # A revision always refers to Hub content, even when a matching directory exists.
    explicit_path = isinstance(source, Path) or str(source).startswith(("/", ".", "~"))
    repo = str(source).removeprefix("hf://")
    pinned = revision is not None
    if explicit_path or (not pinned and not str(source).startswith("hf://") and path.exists()):
        if pinned:
            raise ValueError("A local snapshot cannot be combined with a Hub revision")
        if not path.is_dir():
            raise FileNotFoundError(f"Diffusers snapshot directory does not exist: {path}")
    else:
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
            raise ValueError(f"Expected a local directory or Hub ID of the form owner/model, got {source!r}")
        if not revision or not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
            raise ValueError("Pin the Hub revision to a full 40-character commit SHA")
        from huggingface_hub import snapshot_download

        path = Path(
            snapshot_download(
                repo_id=repo,
                revision=revision,
                local_files_only=local_files_only,
                allow_patterns=list(_ASSETS),
            )
        )
    if (path / ".export-incomplete").exists():
        raise ValueError(f"Incomplete Diffusers export at {path}")
    validate_snapshot(path)
    return path
