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

"""Immutable external-model identity for offline semantic tokenizer probes."""

from __future__ import annotations

import atexit
import ctypes
import gc
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import torch

from cosmos_framework.evaluation.tokenizer.visual.protocol import (
    SEMANTIC_SIGLIP2_MODEL_ID,
    SEMANTIC_SIGLIP2_REQUIRED_FILE_IDENTITIES,
    SEMANTIC_SIGLIP2_REQUIRED_FILES,
    SEMANTIC_SIGLIP2_REVISION,
    SEMANTIC_SIGLIP2_TEXT_ENCODER_STATE_SHA256,
)
from cosmos_framework.runtime.io.tokenizer_hf import resolve_hf_snapshot_path

_PRIVATE_TOKENIZER_SNAPSHOT: Path | None = None
_PRIVATE_TOKENIZER_SNAPSHOT_OWNER_PID: int | None = None


def _sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of one regular file without loading it all at once."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_semantic_siglip2_snapshot(cache_dir: str | None = None) -> Path:
    """Resolve the complete pinned SigLIP2 snapshot required by semantic evaluation."""
    resolved_cache_dir = cache_dir or os.environ.get("TOKENIZER_HF_CACHE_DIR") or os.environ.get("HF_HOME")
    snapshot_path = resolve_hf_snapshot_path(
        SEMANTIC_SIGLIP2_MODEL_ID,
        resolved_cache_dir,
        required_files=SEMANTIC_SIGLIP2_REQUIRED_FILES,
        revision=SEMANTIC_SIGLIP2_REVISION,
    )
    if snapshot_path is None:
        required_files = ", ".join(SEMANTIC_SIGLIP2_REQUIRED_FILES)
        raise FileNotFoundError(
            "Offline semantic evaluation requires the complete pinned SigLIP2 snapshot "
            f"{SEMANTIC_SIGLIP2_MODEL_ID}@{SEMANTIC_SIGLIP2_REVISION} in {resolved_cache_dir!r}; "
            f"missing one or more of: {required_files}. Run "
            "`python projects/cosmos3/tokenizer/uniae/scripts/data/download_pretrained_models.py "
            f"--model {SEMANTIC_SIGLIP2_MODEL_ID} --revision {SEMANTIC_SIGLIP2_REVISION}` first."
        )
    return Path(snapshot_path).resolve()


def _validate_snapshot_files(
    snapshot_path: Path,
    required_identities: tuple[tuple[str, int, str], ...],
) -> list[dict[str, object]]:
    """Validate exact canonical size and SHA256 for selected snapshot files."""
    file_manifest: list[dict[str, object]] = []
    for relative_path, expected_size, expected_sha256 in required_identities:
        file_path = snapshot_path / relative_path
        if not file_path.is_file():
            raise FileNotFoundError(f"Pinned SigLIP2 snapshot is missing required file {file_path}.")
        observed_size = file_path.stat().st_size
        observed_sha256 = _sha256_file(file_path)
        if observed_size != expected_size or observed_sha256 != expected_sha256:
            raise ValueError(
                "Pinned SigLIP2 snapshot file does not match the canonical revision: "
                f"path={file_path}, observed_size={observed_size}, expected_size={expected_size}, "
                f"observed_sha256={observed_sha256}, expected_sha256={expected_sha256}."
            )
        file_manifest.append(
            {
                "path": relative_path,
                "sha256": observed_sha256,
                "size": observed_size,
            }
        )
    return file_manifest


def resolve_semantic_siglip2_identity(cache_dir: str | None = None) -> dict[str, object]:
    """Return a byte-exact identity for the pinned semantic text model and tokenizer."""
    snapshot_path = resolve_semantic_siglip2_snapshot(cache_dir)
    file_manifest = _validate_snapshot_files(snapshot_path, SEMANTIC_SIGLIP2_REQUIRED_FILE_IDENTITIES)
    manifest_bytes = json.dumps(
        file_manifest,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return {
        "model_id": SEMANTIC_SIGLIP2_MODEL_ID,
        "revision": SEMANTIC_SIGLIP2_REVISION,
        "snapshot_path": str(snapshot_path),
        "required_files": file_manifest,
        "tree_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
    }


def _cleanup_private_tokenizer_snapshot() -> None:
    """Remove only the process-owned private tokenizer snapshot."""
    global _PRIVATE_TOKENIZER_SNAPSHOT
    if _PRIVATE_TOKENIZER_SNAPSHOT_OWNER_PID != os.getpid() or _PRIVATE_TOKENIZER_SNAPSHOT is None:
        return
    snapshot_root = _PRIVATE_TOKENIZER_SNAPSHOT.parent
    if snapshot_root.is_dir():
        snapshot_root.chmod(0o700)
        _PRIVATE_TOKENIZER_SNAPSHOT.chmod(0o700)
        shutil.rmtree(snapshot_root, ignore_errors=True)
    _PRIVATE_TOKENIZER_SNAPSHOT = None


atexit.register(_cleanup_private_tokenizer_snapshot)


def materialize_semantic_siglip2_tokenizer_snapshot(cache_dir: str | None = None) -> Path:
    """Copy canonical tokenizer bytes into a private read-only content-addressed snapshot."""
    global _PRIVATE_TOKENIZER_SNAPSHOT, _PRIVATE_TOKENIZER_SNAPSHOT_OWNER_PID
    tokenizer_identities = tuple(
        identity for identity in SEMANTIC_SIGLIP2_REQUIRED_FILE_IDENTITIES if identity[0] != "model.safetensors"
    )
    if _PRIVATE_TOKENIZER_SNAPSHOT is not None and _PRIVATE_TOKENIZER_SNAPSHOT.is_dir():
        _validate_snapshot_files(_PRIVATE_TOKENIZER_SNAPSHOT, tokenizer_identities)
        return _PRIVATE_TOKENIZER_SNAPSHOT

    source_snapshot = resolve_semantic_siglip2_snapshot(cache_dir)
    _validate_snapshot_files(source_snapshot, tokenizer_identities)
    snapshot_root = Path(tempfile.mkdtemp(prefix="cosmos3_semantic_siglip2_tokenizer_"))
    tokenizer_manifest = [{"path": path, "sha256": sha256, "size": size} for path, size, sha256 in tokenizer_identities]
    tokenizer_tree_sha256 = hashlib.sha256(
        json.dumps(
            tokenizer_manifest,
            allow_nan=False,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    private_snapshot = snapshot_root / tokenizer_tree_sha256
    private_snapshot.mkdir(mode=0o700)
    try:
        for relative_path, _expected_size, _expected_sha256 in tokenizer_identities:
            destination = private_snapshot / relative_path
            shutil.copyfile(source_snapshot / relative_path, destination)
        _validate_snapshot_files(private_snapshot, tokenizer_identities)
        for file_path in private_snapshot.iterdir():
            file_path.chmod(0o400)
        private_snapshot.chmod(0o500)
        snapshot_root.chmod(0o500)
    except Exception:
        private_snapshot.chmod(0o700)
        snapshot_root.chmod(0o700)
        shutil.rmtree(snapshot_root, ignore_errors=True)
        raise
    _PRIVATE_TOKENIZER_SNAPSHOT = private_snapshot
    _PRIVATE_TOKENIZER_SNAPSHOT_OWNER_PID = os.getpid()
    return private_snapshot


def compute_semantic_module_state_sha256(module: torch.nn.Module) -> str:
    """Hash an exact semantic module tensor state with a domain-separated encoding."""
    state_dict = module.state_dict()
    if not state_dict:
        raise ValueError(f"Semantic module {type(module).__name__} has no tensor state to identify.")
    digest = hashlib.sha256(b"cosmos3-tokenizer-semantic-module-state-v1\0")
    for name in sorted(state_dict):
        tensor = state_dict[name]
        if not isinstance(name, str) or not isinstance(tensor, torch.Tensor):
            raise TypeError("Semantic module state must contain only string-keyed tensors.")
        if tensor.layout != torch.strided:
            raise TypeError(f"Semantic module state tensor {name!r} has unsupported layout {tensor.layout}.")
        metadata = json.dumps(
            {"dtype": str(tensor.dtype), "name": name, "shape": list(tensor.shape)},
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        digest.update(len(metadata).to_bytes(8, "big"))
        digest.update(metadata)
        tensor_bytes = tensor.detach().contiguous().reshape(-1).view(torch.uint8).cpu()  # [N_bytes]
        digest.update(int(tensor_bytes.numel()).to_bytes(8, "big"))
        digest.update(memoryview(tensor_bytes.numpy()))
    return digest.hexdigest()


def _release_semantic_model_host_memory() -> None:
    """Return transient full-model allocations before evaluation workers fork."""
    gc.collect()
    try:
        process_libc = ctypes.CDLL(None)
    except OSError:
        return
    malloc_trim = getattr(process_libc, "malloc_trim", None)
    if malloc_trim is None:
        return
    malloc_trim.argtypes = [ctypes.c_size_t]
    malloc_trim.restype = ctypes.c_int
    malloc_trim(0)


def load_semantic_siglip2_text_encoder(
    device: torch.device,
    cache_dir: str | None = None,
) -> tuple[torch.nn.Module, str]:
    """Load and verify the canonical standalone SigLIP2 text encoder."""
    from transformers import Siglip2Config, Siglip2Model

    snapshot_path = resolve_semantic_siglip2_snapshot(cache_dir)
    private_config_path = materialize_semantic_siglip2_tokenizer_snapshot(cache_dir)
    canonical_config = Siglip2Config.from_pretrained(str(private_config_path), local_files_only=True)
    pretrained_model = Siglip2Model.from_pretrained(
        str(snapshot_path),
        config=canonical_config,
        local_files_only=True,
    )
    text_encoder = pretrained_model.text_model
    del pretrained_model
    state_sha256 = compute_semantic_module_state_sha256(text_encoder)
    if state_sha256 != SEMANTIC_SIGLIP2_TEXT_ENCODER_STATE_SHA256:
        raise ValueError(
            "Loaded SigLIP2 text encoder state does not match the canonical revision: "
            f"observed={state_sha256}, expected={SEMANTIC_SIGLIP2_TEXT_ENCODER_STATE_SHA256}."
        )
    text_encoder = text_encoder.to(device)
    text_encoder.requires_grad_(False)
    text_encoder.eval()
    _release_semantic_model_host_memory()
    return text_encoder, state_sha256


__all__ = [
    "compute_semantic_module_state_sha256",
    "load_semantic_siglip2_text_encoder",
    "materialize_semantic_siglip2_tokenizer_snapshot",
    "resolve_semantic_siglip2_identity",
    "resolve_semantic_siglip2_snapshot",
]
