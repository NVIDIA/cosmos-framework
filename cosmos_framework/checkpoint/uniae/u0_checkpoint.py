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

"""Materialize one complete, immutable Unified step-zero checkpoint."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from cosmos_framework.compatibility.legacy.uniae_u0_identities import (
    UNIAE_U0_EXPERIMENT_MODULE_PREFIXES,
)
from cosmos_framework.trainer.optimization.ema import get_buffer_name

U0_CHECKPOINT_FORMAT = "tokenizer-unified-u0-v1"
U0_MANIFEST_FORMAT = "tokenizer-unified-u0-manifest-v1"
U0_DERIVATION_FORMAT = "tokenizer-unified-u0-derivation-v1"
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_GIT_COMMIT_PATTERN = re.compile(r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")
_OCI_CONTAINER_IDENTITY_PATTERN = re.compile(r"^(?:[^\s]+@)?sha256:[0-9a-fA-F]{64}$")
_LEGACY_UNIAE_EXPERIMENT_MODULE_PREFIX = UNIAE_U0_EXPERIMENT_MODULE_PREFIXES["legacy"]
_CURRENT_UNIAE_EXPERIMENT_MODULE_PREFIX = UNIAE_U0_EXPERIMENT_MODULE_PREFIXES["current"]


@dataclass(frozen=True)
class U0WarmStartContract:
    """Fail-closed key contract for the one permitted partial bootstrap."""

    source_model_state_key: str
    source_model_namespace: str
    allowed_fresh_model_key_prefixes: tuple[str, ...]
    required_loaded_model_key_prefixes: tuple[str, ...]

    def validate(self) -> None:
        """Reject ambiguous or empty bootstrap declarations."""
        if not self.source_model_state_key:
            raise ValueError("U0 source_model_state_key must be non-empty.")
        if self.source_model_namespace != "regular":
            raise ValueError(
                "U0 materialization supports only the explicit regular source namespace; "
                f"got {self.source_model_namespace!r}."
            )
        for field_name, prefixes in (
            ("allowed_fresh_model_key_prefixes", self.allowed_fresh_model_key_prefixes),
            ("required_loaded_model_key_prefixes", self.required_loaded_model_key_prefixes),
        ):
            if not prefixes or any(not prefix for prefix in prefixes):
                raise ValueError(f"U0 {field_name} must contain only non-empty prefixes.")


@dataclass(frozen=True)
class U0WarmStartReport:
    """Exact key membership observed while loading the S1 regular state."""

    source_regular_key_count: int
    target_regular_key_count: int
    loaded_regular_key_count: int
    fresh_regular_keys: tuple[str, ...]
    ignored_source_ema_keys: tuple[str, ...]


def sha256_file(path: Path, *, chunk_size: int = 16 * 1024 * 1024) -> str:
    """Return the SHA-256 digest of one local file."""
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        while chunk := file_handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def manifest_path_for_checkpoint(checkpoint_path: Path) -> Path:
    """Return the completion-manifest path paired with one U0 checkpoint."""
    return checkpoint_path.with_suffix(f"{checkpoint_path.suffix}.manifest.json")


def validate_oci_container_identity(container_identity: str) -> None:
    """Require a bare or image-qualified immutable OCI SHA-256 digest."""
    if _OCI_CONTAINER_IDENTITY_PATTERN.fullmatch(container_identity) is None:
        raise ValueError(
            "U0 container identity must be a bare sha256 digest or an OCI image qualified by "
            f"@sha256:<64 hexadecimal characters>; got {container_identity!r}."
        )


def _require_sha256(value: Any, *, label: str) -> str:
    """Return one canonical lower-case SHA-256 digest or fail closed."""
    if not isinstance(value, str) or _SHA256_PATTERN.fullmatch(value) is None:
        raise RuntimeError(f"{label} must contain exactly 64 lower-case hexadecimal characters; got {value!r}.")
    return value


def _validate_manifest_tensor_hashes(tensor_hashes: Any) -> Mapping[str, Mapping[str, Any]]:
    """Validate the compact per-tensor evidence stored in a U0 manifest."""
    if not isinstance(tensor_hashes, Mapping) or not tensor_hashes:
        raise RuntimeError("U0 manifest tensor_hashes must be a non-empty mapping.")
    for key, evidence in tensor_hashes.items():
        if not isinstance(key, str) or not isinstance(evidence, Mapping):
            raise RuntimeError("U0 manifest tensor_hashes must map string keys to evidence mappings.")
        if not isinstance(evidence.get("dtype"), str):
            raise RuntimeError(f"U0 manifest tensor evidence for {key!r} lacks a dtype string.")
        shape = evidence.get("shape")
        if not isinstance(shape, list) or any(not isinstance(dimension, int) or dimension < 0 for dimension in shape):
            raise RuntimeError(f"U0 manifest tensor evidence for {key!r} has an invalid shape.")
        _require_sha256(evidence.get("sha256"), label=f"U0 manifest tensor digest for {key!r}")
    return tensor_hashes


def _metadata_values_match(*, field_path: str, actual_value: Any, expected_value: Any) -> bool:
    """Match metadata exactly, except for the canonical UniAE package move."""
    if actual_value == expected_value:
        return True
    if field_path != "metadata.experiment_module" or not isinstance(actual_value, str):
        return False
    if not isinstance(expected_value, str) or not actual_value.startswith(_LEGACY_UNIAE_EXPERIMENT_MODULE_PREFIX):
        return False
    module_suffix = actual_value.removeprefix(_LEGACY_UNIAE_EXPERIMENT_MODULE_PREFIX)
    if not module_suffix or any(not component.isidentifier() for component in module_suffix.split(".")):
        return False
    return expected_value == f"{_CURRENT_UNIAE_EXPERIMENT_MODULE_PREFIX}{module_suffix}"


def _validate_expected_metadata(
    actual_metadata: Mapping[str, Any],
    expected_metadata: Mapping[str, Any],
    *,
    path: str = "metadata",
) -> None:
    """Require a recursively declared metadata subset while permitting informational fields."""
    for key, expected_value in expected_metadata.items():
        field_path = f"{path}.{key}"
        if key not in actual_metadata:
            raise RuntimeError(f"U0 metadata mismatch for {field_path!r}: required field is absent.")
        actual_value = actual_metadata[key]
        if isinstance(expected_value, Mapping):
            if not isinstance(actual_value, Mapping):
                raise RuntimeError(
                    f"U0 metadata mismatch for {field_path!r}: expected a mapping, got {actual_value!r}."
                )
            _validate_expected_metadata(actual_value, expected_value, path=field_path)
            continue
        if not _metadata_values_match(
            field_path=field_path,
            actual_value=actual_value,
            expected_value=expected_value,
        ):
            raise RuntimeError(
                f"U0 metadata mismatch for {field_path!r}: expected {expected_value!r}, got {actual_value!r}."
            )


def validate_completed_u0_package(
    checkpoint_path: Path,
    *,
    expected_checkpoint_sha256: str,
    expected_metadata: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate the immutable U0 checkpoint and its last-published completion marker."""
    expected_digest = _require_sha256(
        expected_checkpoint_sha256,
        label="checkpoint.required_u0_checkpoint_sha256",
    )
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Required U0 checkpoint does not exist: {checkpoint_path}")
    manifest_path = manifest_path_for_checkpoint(checkpoint_path)
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"U0 checkpoint is incomplete because its completion manifest is missing: {manifest_path}"
        )
    try:
        manifest_value = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Cannot read valid U0 completion manifest {manifest_path}: {error}") from error
    if not isinstance(manifest_value, dict):
        raise RuntimeError(f"U0 completion manifest must be a JSON object: {manifest_path}")
    manifest: dict[str, Any] = manifest_value
    if manifest.get("format") != U0_MANIFEST_FORMAT:
        raise RuntimeError(
            f"U0 manifest format mismatch: expected {U0_MANIFEST_FORMAT!r}, got {manifest.get('format')!r}."
        )
    recorded_path = manifest.get("checkpoint_path")
    if not isinstance(recorded_path, str) or not recorded_path:
        raise RuntimeError(f"U0 manifest checkpoint_path must be a non-empty informational string: {recorded_path!r}.")
    manifest_digest = _require_sha256(manifest.get("checkpoint_sha256"), label="U0 manifest checkpoint_sha256")
    if manifest_digest != expected_digest:
        raise RuntimeError(
            f"U0 checkpoint digest is not the production-pinned digest: expected {expected_digest}, "
            f"manifest records {manifest_digest}."
        )
    actual_digest = sha256_file(checkpoint_path)
    if actual_digest != expected_digest:
        raise RuntimeError(
            f"U0 checkpoint SHA-256 mismatch: expected {expected_digest}, got {actual_digest} for {checkpoint_path}."
        )

    metadata = manifest.get("metadata")
    if not isinstance(metadata, Mapping):
        raise RuntimeError("U0 manifest metadata must be a mapping.")
    if metadata.get("format") != U0_CHECKPOINT_FORMAT:
        raise RuntimeError(
            f"U0 checkpoint metadata format mismatch: expected {U0_CHECKPOINT_FORMAT!r}, "
            f"got {metadata.get('format')!r}."
        )
    _validate_expected_metadata(metadata, expected_metadata)
    _require_sha256(metadata.get("source_checkpoint_sha256"), label="U0 source checkpoint SHA-256")
    _require_sha256(metadata.get("model_state_sha256"), label="U0 model-state SHA-256")
    source_git_commit = metadata.get("source_git_commit")
    if not isinstance(source_git_commit, str) or _GIT_COMMIT_PATTERN.fullmatch(source_git_commit) is None:
        raise RuntimeError(f"U0 source_git_commit is not a full hexadecimal commit ID: {source_git_commit!r}.")
    container_identity = metadata.get("container_identity")
    if not isinstance(container_identity, str):
        raise RuntimeError("U0 container_identity must be a string.")
    validate_oci_container_identity(container_identity)
    if not isinstance(metadata.get("experiment_module"), str) or not metadata["experiment_module"]:
        raise RuntimeError("U0 experiment_module must be a non-empty string.")
    if not isinstance(metadata.get("initialization_seed"), int):
        raise RuntimeError("U0 initialization_seed must be an integer.")
    if not isinstance(metadata.get("warm_start_report"), Mapping):
        raise RuntimeError("U0 warm_start_report must be a mapping.")
    tensor_hashes = _validate_manifest_tensor_hashes(manifest.get("tensor_hashes"))
    if combined_state_sha256(tensor_hashes) != metadata["model_state_sha256"]:
        raise RuntimeError("U0 manifest tensor evidence does not match metadata.model_state_sha256.")
    if not isinstance(manifest.get("ema_parameter_count"), int) or manifest["ema_parameter_count"] <= 0:
        raise RuntimeError("U0 manifest ema_parameter_count must be a positive integer.")
    return manifest


def validate_u0_checkpoint_payload(payload: Any, manifest: Mapping[str, Any]) -> None:
    """Require the loaded Torch payload to agree with its digest-bound manifest."""
    if not isinstance(payload, Mapping):
        raise RuntimeError("U0 checkpoint payload must be a mapping.")
    if set(payload) != {"model", "u0_metadata"}:
        raise RuntimeError(
            "U0 checkpoint payload must contain exactly model and u0_metadata, "
            f"got {sorted(str(key) for key in payload)}."
        )
    model_state = payload.get("model")
    if not isinstance(model_state, Mapping):
        raise RuntimeError("U0 checkpoint model state must be a mapping.")
    metadata = manifest.get("metadata")
    payload_metadata_json = json.dumps(payload.get("u0_metadata"), sort_keys=True, separators=(",", ":"))
    manifest_metadata_json = json.dumps(metadata, sort_keys=True, separators=(",", ":"))
    if payload_metadata_json != manifest_metadata_json:
        raise RuntimeError("U0 checkpoint embedded metadata differs from its completion manifest.")
    tensor_hashes = manifest.get("tensor_hashes")
    if not isinstance(tensor_hashes, Mapping) or set(model_state) != set(tensor_hashes):
        raise RuntimeError("U0 checkpoint model keys differ from its completion-manifest tensor evidence.")


def _tensor_sha256(tensor: torch.Tensor) -> str:  # tensor: [...]
    """Hash one tensor without dtype-dependent NumPy conversion."""
    cpu_tensor = tensor.detach().cpu().contiguous()  # [...]
    byte_tensor = cpu_tensor.view(torch.uint8)  # [N_bytes]
    digest = hashlib.sha256()
    digest.update(str(cpu_tensor.dtype).encode("utf-8"))
    digest.update(json.dumps(list(cpu_tensor.shape), separators=(",", ":")).encode("utf-8"))
    digest.update(byte_tensor.numpy().tobytes())
    return digest.hexdigest()


def state_tensor_hashes(state_dict: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Return dtype, shape, and SHA-256 evidence for every state tensor."""
    hashes: dict[str, dict[str, Any]] = {}
    for key in sorted(state_dict):
        value = state_dict[key]
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"U0 model state must contain only tensors; {key!r} has type {type(value).__name__}.")
        hashes[key] = {
            "dtype": str(value.dtype),
            "shape": list(value.shape),
            "sha256": _tensor_sha256(value),  # value: [...]
        }
    return hashes


def combined_state_sha256(tensor_hashes: Mapping[str, Mapping[str, Any]]) -> str:
    """Hash the canonical per-tensor evidence map."""
    payload = json.dumps(tensor_hashes, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def extract_regular_source_state(
    checkpoint_state: Mapping[str, Any],
    contract: U0WarmStartContract,
) -> tuple[dict[str, torch.Tensor], tuple[str, ...]]:
    """Extract only the explicitly selected regular model namespace."""
    contract.validate()
    if contract.source_model_state_key not in checkpoint_state:
        raise KeyError(
            f"U0 source checkpoint lacks top-level key {contract.source_model_state_key!r}; "
            f"available keys are {sorted(checkpoint_state)}."
        )
    raw_model_state = checkpoint_state[contract.source_model_state_key]
    if not isinstance(raw_model_state, Mapping):
        raise TypeError(
            f"U0 source {contract.source_model_state_key!r} must be a mapping, got {type(raw_model_state).__name__}."
        )

    regular_state: dict[str, torch.Tensor] = {}
    ignored_ema_keys: list[str] = []
    for key, value in raw_model_state.items():
        if not isinstance(key, str):
            raise TypeError(f"U0 source model key must be a string, got {type(key).__name__}.")
        if key.startswith("ema."):
            ignored_ema_keys.append(key)
            continue
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"U0 source tensor {key!r} has unsupported type {type(value).__name__}.")
        regular_state[key] = value  # [...]
    return regular_state, tuple(sorted(ignored_ema_keys))


def validate_regular_warm_start(
    model: nn.Module,
    source_regular_state: Mapping[str, torch.Tensor],
    *,
    contract: U0WarmStartContract,
    ignored_source_ema_keys: tuple[str, ...] = (),
) -> U0WarmStartReport:
    """Validate exact shared membership and reject every shape mismatch."""
    contract.validate()
    complete_target_state = model.state_dict()
    target_regular_state = {key: value for key, value in complete_target_state.items() if not key.startswith("ema.")}
    source_keys = set(source_regular_state)
    target_keys = set(target_regular_state)
    unexpected_keys = sorted(source_keys - target_keys)
    if unexpected_keys:
        raise RuntimeError(f"U0 source has unexpected regular model keys: {unexpected_keys}.")

    fresh_keys = sorted(target_keys - source_keys)
    invalid_fresh_keys = [
        key
        for key in fresh_keys
        if not any(key.startswith(prefix) for prefix in contract.allowed_fresh_model_key_prefixes)
    ]
    if invalid_fresh_keys:
        raise RuntimeError(f"U0 source is missing non-allowlisted regular model keys: {invalid_fresh_keys}.")

    loaded_keys = sorted(source_keys & target_keys)
    shape_mismatches: list[str] = []
    for key in loaded_keys:
        source_tensor = source_regular_state[key]  # [...]
        target_tensor = target_regular_state[key]  # [...]
        if source_tensor.shape != target_tensor.shape:
            shape_mismatches.append(f"{key}: source={tuple(source_tensor.shape)}, target={tuple(target_tensor.shape)}")
    if shape_mismatches:
        raise RuntimeError("U0 source has shape-incompatible shared tensors: " + "; ".join(shape_mismatches))

    absent_required_prefixes = [
        prefix
        for prefix in contract.required_loaded_model_key_prefixes
        if not any(key.startswith(prefix) for key in loaded_keys)
    ]
    if absent_required_prefixes:
        raise RuntimeError(f"U0 source does not cover required model prefixes: {absent_required_prefixes}.")
    if not loaded_keys:
        raise RuntimeError("U0 source did not load any shared regular model tensors.")

    return U0WarmStartReport(
        source_regular_key_count=len(source_keys),
        target_regular_key_count=len(target_keys),
        loaded_regular_key_count=len(loaded_keys),
        fresh_regular_keys=tuple(fresh_keys),
        ignored_source_ema_keys=ignored_source_ema_keys,
    )


def copy_regular_parameters_to_ema(model: nn.Module) -> int:
    """Reset every tracked EMA buffer from the complete regular model."""
    ema = getattr(model, "ema", None)
    if ema is None:
        raise RuntimeError("U0 model must initialize EMA before materialization.")
    torch_compile_buffer_renaming = bool(getattr(ema, "torch_compile_buffer_renaming", False))
    copied = 0
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                continue
            buffer_name = get_buffer_name(name, torch_compile_buffer_renaming)
            if not hasattr(ema, buffer_name):
                raise RuntimeError(f"U0 EMA does not track trainable parameter {name!r}.")
            ema_buffer = getattr(ema, buffer_name)  # [...]
            ema_buffer.copy_(parameter.detach())  # [...]
            copied += 1
    return copied


def assert_regular_parameters_match_ema(model: nn.Module) -> int:
    """Require bit-exact regular-to-EMA equality at step zero."""
    ema = getattr(model, "ema", None)
    if ema is None:
        raise RuntimeError("U0 model has no EMA tracker.")
    torch_compile_buffer_renaming = bool(getattr(ema, "torch_compile_buffer_renaming", False))
    checked = 0
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        buffer_name = get_buffer_name(name, torch_compile_buffer_renaming)
        if not hasattr(ema, buffer_name):
            raise RuntimeError(f"U0 EMA does not track trainable parameter {name!r}.")
        regular_tensor = parameter.detach().to(device="cpu", dtype=torch.float32)  # [...]
        ema_tensor = getattr(ema, buffer_name).detach().to(device="cpu", dtype=torch.float32)  # [...]
        if not torch.equal(regular_tensor, ema_tensor):
            raise RuntimeError(f"U0 regular and EMA tensors differ for trainable parameter {name!r}.")
        checked += 1
    return checked


def load_regular_warm_start(
    model: nn.Module,
    source_regular_state: Mapping[str, torch.Tensor],
    *,
    contract: U0WarmStartContract,
    ignored_source_ema_keys: tuple[str, ...] = (),
) -> U0WarmStartReport:
    """Load the validated S1 regular state and reset complete U0 EMA."""
    report = validate_regular_warm_start(
        model,
        source_regular_state,
        contract=contract,
        ignored_source_ema_keys=ignored_source_ema_keys,
    )
    load_result = model.load_state_dict(dict(source_regular_state), strict=False)
    if load_result.unexpected_keys:
        raise RuntimeError(f"U0 warm start produced unexpected model keys: {load_result.unexpected_keys}.")
    invalid_missing_keys = [
        key
        for key in load_result.missing_keys
        if not key.startswith("ema.")
        and not any(key.startswith(prefix) for prefix in contract.allowed_fresh_model_key_prefixes)
    ]
    if invalid_missing_keys:
        raise RuntimeError(f"U0 warm start produced non-allowlisted missing keys: {invalid_missing_keys}.")
    copy_regular_parameters_to_ema(model)
    assert_regular_parameters_match_ema(model)
    return report


def cpu_model_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Clone the complete regular-and-EMA model state onto CPU."""
    cpu_state: dict[str, torch.Tensor] = {}
    for key, value in model.state_dict().items():
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"U0 model state must contain only tensors; {key!r} has type {type(value).__name__}.")
        cpu_state[key] = value.detach().cpu().clone()  # [...]
    return cpu_state


def _write_torch_temporary(final_path: Path, payload: Mapping[str, Any]) -> Path:
    """Write and sync a byte-stable hidden Torch payload without making it consumable."""
    final_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{final_path.name}.",
        suffix=".tmp",
        dir=final_path.parent,
    )
    temporary_path = Path(temporary_name)
    try:
        # Passing a randomized path directly to torch.save embeds that basename
        # in the ZIP records and changes the package SHA-256 on every build.
        # File-like serialization uses PyTorch's stable ``archive`` root while
        # retaining the hidden randomized path required for atomic publication.
        with os.fdopen(descriptor, "wb") as file_handle:
            torch.save(dict(payload), file_handle)
            file_handle.flush()
            os.fsync(file_handle.fileno())
        os.chmod(temporary_path, 0o644)
        return temporary_path
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def _write_json_temporary(final_path: Path, payload: Mapping[str, Any]) -> Path:
    """Write and sync hidden canonical JSON evidence."""
    final_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{final_path.name}.",
        suffix=".tmp",
        dir=final_path.parent,
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file_handle:
            json.dump(payload, file_handle, indent=2, sort_keys=True)
            file_handle.write("\n")
            file_handle.flush()
            os.fsync(file_handle.fileno())
        os.chmod(temporary_path, 0o644)
        return temporary_path
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def _publish_temporary_file(temporary_path: Path, final_path: Path) -> None:
    """Link one verified file into place without replacing prior evidence."""
    os.link(temporary_path, final_path)
    temporary_path.unlink()


def _fsync_directory(path: Path) -> None:
    """Persist directory entries after publishing an immutable U0 package."""
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def materialize_u0_checkpoint(
    model: nn.Module,
    source_regular_state: Mapping[str, torch.Tensor],
    *,
    output_path: Path,
    contract: U0WarmStartContract,
    source_checkpoint_path: str,
    source_checkpoint_sha256: str,
    initialization_seed: int,
    experiment_module: str,
    text_decoder_snapshot_revision: str,
    source_git_commit: str,
    container_identity: str,
    ignored_source_ema_keys: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Load S1 once, verify hidden U0 bytes, then publish its completion marker last."""
    manifest_path = manifest_path_for_checkpoint(output_path)
    if output_path.exists() or manifest_path.exists():
        raise FileExistsError(f"Refusing to replace an existing U0 artifact package at {output_path}.")
    validate_oci_container_identity(container_identity)
    report = load_regular_warm_start(
        model,
        source_regular_state,
        contract=contract,
        ignored_source_ema_keys=ignored_source_ema_keys,
    )
    complete_state = cpu_model_state_dict(model)
    tensor_hashes = state_tensor_hashes(complete_state)
    state_sha256 = combined_state_sha256(tensor_hashes)
    checkpoint_metadata = {
        "format": U0_CHECKPOINT_FORMAT,
        "experiment_module": experiment_module,
        "initialization_seed": initialization_seed,
        "source_checkpoint_path": source_checkpoint_path,
        "source_checkpoint_sha256": source_checkpoint_sha256,
        "source_model_state_key": contract.source_model_state_key,
        "source_model_namespace": contract.source_model_namespace,
        "text_decoder_snapshot_revision": text_decoder_snapshot_revision,
        "source_git_commit": source_git_commit,
        "container_identity": container_identity,
        "model_state_sha256": state_sha256,
        "warm_start_report": asdict(report),
    }
    checkpoint_payload = {
        "model": complete_state,
        "u0_metadata": checkpoint_metadata,
    }
    temporary_checkpoint = _write_torch_temporary(
        output_path,
        checkpoint_payload,
    )
    temporary_manifest: Path | None = None
    published_checkpoint = False
    published_manifest = False
    try:
        reloaded_payload = torch.load(temporary_checkpoint, map_location="cpu", weights_only=True)
        if not isinstance(reloaded_payload, Mapping) or not isinstance(reloaded_payload.get("model"), Mapping):
            raise RuntimeError(f"Reloaded hidden U0 checkpoint has an invalid payload at {temporary_checkpoint}.")
        reloaded_model_state = dict(reloaded_payload["model"])
        model.load_state_dict(reloaded_model_state, strict=True)
        reloaded_hashes = state_tensor_hashes(model.state_dict())
        if reloaded_hashes != tensor_hashes:
            raise RuntimeError("Strictly reloaded U0 model tensor hashes differ from the materialized state.")
        ema_parameter_count = assert_regular_parameters_match_ema(model)

        manifest = {
            "format": U0_MANIFEST_FORMAT,
            "checkpoint_path": str(output_path),
            "checkpoint_sha256": sha256_file(temporary_checkpoint),
            "ema_parameter_count": ema_parameter_count,
            "metadata": checkpoint_metadata,
            "tensor_hashes": tensor_hashes,
        }
        validate_u0_checkpoint_payload(reloaded_payload, manifest)
        temporary_manifest = _write_json_temporary(manifest_path, manifest)

        # The checkpoint becomes visible only after strict reload and hashing.
        # The manifest is the completion marker and is deliberately published last.
        _publish_temporary_file(temporary_checkpoint, output_path)
        published_checkpoint = True
        _publish_temporary_file(temporary_manifest, manifest_path)
        published_manifest = True
        _fsync_directory(output_path.parent)
    except Exception:
        temporary_checkpoint.unlink(missing_ok=True)
        if temporary_manifest is not None:
            temporary_manifest.unlink(missing_ok=True)
        if published_manifest:
            manifest_path.unlink(missing_ok=True)
        if published_checkpoint:
            output_path.unlink(missing_ok=True)
        raise
    return manifest


def materialize_derived_u0_checkpoint(
    source_checkpoint_path: Path,
    source_manifest: Mapping[str, Any],
    source_payload: Mapping[str, Any],
    transformed_model_state: Mapping[str, Any],
    *,
    output_path: Path,
    transformed_tensor_keys: tuple[str, ...],
    transform_name: str,
    transform_parameters: Mapping[str, Any],
    derivation_source_git_commit: str,
    derivation_container_identity: str,
) -> dict[str, Any]:
    """Publish a schema-preserving U0 derivation with exact changed-tensor evidence."""
    manifest_path = manifest_path_for_checkpoint(output_path)
    if output_path.exists() or manifest_path.exists():
        raise FileExistsError(f"Refusing to replace an existing derived U0 artifact package at {output_path}.")
    if not source_checkpoint_path.is_file():
        raise FileNotFoundError(f"Derived U0 source checkpoint does not exist: {source_checkpoint_path}")
    source_checkpoint_sha256 = _require_sha256(
        source_manifest.get("checkpoint_sha256"),
        label="derived U0 source checkpoint SHA-256",
    )
    completed_source_manifest = validate_completed_u0_package(
        source_checkpoint_path,
        expected_checkpoint_sha256=source_checkpoint_sha256,
        expected_metadata={},
    )
    completed_source_json = json.dumps(completed_source_manifest, sort_keys=True, separators=(",", ":"))
    supplied_source_json = json.dumps(source_manifest, sort_keys=True, separators=(",", ":"))
    if completed_source_json != supplied_source_json:
        raise RuntimeError("Derived U0 source manifest differs from its published completion evidence.")
    validate_u0_checkpoint_payload(source_payload, source_manifest)
    validate_oci_container_identity(derivation_container_identity)
    if _GIT_COMMIT_PATTERN.fullmatch(derivation_source_git_commit) is None:
        raise ValueError("Derived U0 source_git_commit must contain exactly 40 or 64 lowercase hexadecimal digits.")
    if not isinstance(transform_name, str) or not transform_name:
        raise ValueError("Derived U0 transform_name must be a non-empty string.")
    try:
        json.dumps(transform_parameters, sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError) as error:
        raise TypeError("Derived U0 transform_parameters must be JSON serializable.") from error

    source_model_state = source_payload.get("model")
    if not isinstance(source_model_state, Mapping):
        raise RuntimeError("Derived U0 source payload lacks a model-state mapping.")
    if set(transformed_model_state) != set(source_model_state):
        raise RuntimeError("Derived U0 transform changed the complete model-state key set.")
    expected_changed_keys = set(transformed_tensor_keys)
    if not expected_changed_keys or len(expected_changed_keys) != len(transformed_tensor_keys):
        raise ValueError("Derived U0 transformed_tensor_keys must be non-empty and unique.")
    if not expected_changed_keys.issubset(transformed_model_state):
        raise KeyError("Derived U0 transformed_tensor_keys contains a key absent from the model state.")

    source_tensor_hashes = _validate_manifest_tensor_hashes(source_manifest.get("tensor_hashes"))
    transformed_tensor_hashes = state_tensor_hashes(transformed_model_state)
    for key, transformed_evidence in transformed_tensor_hashes.items():
        source_evidence = source_tensor_hashes[key]
        if transformed_evidence["dtype"] != source_evidence["dtype"]:
            raise RuntimeError(f"Derived U0 transform changed dtype for {key!r}.")
        if transformed_evidence["shape"] != source_evidence["shape"]:
            raise RuntimeError(f"Derived U0 transform changed shape for {key!r}.")
    actual_changed_keys = {
        key
        for key, transformed_evidence in transformed_tensor_hashes.items()
        if transformed_evidence["sha256"] != source_tensor_hashes[key]["sha256"]
    }
    if actual_changed_keys != expected_changed_keys:
        raise RuntimeError(
            "Derived U0 changed-tensor evidence differs from its declared transform: "
            f"expected={sorted(expected_changed_keys)}, actual={sorted(actual_changed_keys)}."
        )

    source_metadata = source_manifest.get("metadata")
    if not isinstance(source_metadata, Mapping):
        raise RuntimeError("Derived U0 source manifest lacks metadata.")
    if "derivation" in source_metadata:
        raise RuntimeError("Derived U0 materialization requires the original U0 rather than a prior derivation.")
    source_model_state_sha256 = _require_sha256(
        source_metadata.get("model_state_sha256"),
        label="derived U0 source model-state SHA-256",
    )
    transformed_model_state_sha256 = combined_state_sha256(transformed_tensor_hashes)
    derivation = {
        "container_identity": derivation_container_identity,
        "format": U0_DERIVATION_FORMAT,
        "source_checkpoint_path": str(source_checkpoint_path),
        "source_checkpoint_sha256": source_checkpoint_sha256,
        "source_git_commit": derivation_source_git_commit,
        "source_model_state_sha256": source_model_state_sha256,
        "transform_name": transform_name,
        "transform_parameters": dict(transform_parameters),
        "transformed_tensor_keys": sorted(expected_changed_keys),
    }
    checkpoint_metadata = dict(source_metadata)
    checkpoint_metadata["derivation"] = derivation
    checkpoint_metadata["model_state_sha256"] = transformed_model_state_sha256
    checkpoint_payload = {
        "model": dict(transformed_model_state),
        "u0_metadata": checkpoint_metadata,
    }
    temporary_checkpoint = _write_torch_temporary(output_path, checkpoint_payload)
    temporary_manifest: Path | None = None
    published_checkpoint = False
    published_manifest = False
    try:
        reloaded_payload = torch.load(temporary_checkpoint, map_location="cpu", weights_only=True)
        if not isinstance(reloaded_payload, Mapping) or not isinstance(reloaded_payload.get("model"), Mapping):
            raise RuntimeError(f"Reloaded hidden derived U0 checkpoint is invalid: {temporary_checkpoint}.")
        reloaded_tensor_hashes = state_tensor_hashes(reloaded_payload["model"])
        if reloaded_tensor_hashes != transformed_tensor_hashes:
            raise RuntimeError("Reloaded derived U0 tensor hashes differ from the transformed model state.")
        ema_parameter_count = source_manifest.get("ema_parameter_count")
        if not isinstance(ema_parameter_count, int) or ema_parameter_count <= 0:
            raise RuntimeError("Derived U0 source manifest has an invalid EMA parameter count.")
        manifest = {
            "format": U0_MANIFEST_FORMAT,
            "checkpoint_path": str(output_path),
            "checkpoint_sha256": sha256_file(temporary_checkpoint),
            "ema_parameter_count": ema_parameter_count,
            "metadata": checkpoint_metadata,
            "tensor_hashes": transformed_tensor_hashes,
        }
        validate_u0_checkpoint_payload(reloaded_payload, manifest)
        temporary_manifest = _write_json_temporary(manifest_path, manifest)

        _publish_temporary_file(temporary_checkpoint, output_path)
        published_checkpoint = True
        _publish_temporary_file(temporary_manifest, manifest_path)
        published_manifest = True
        _fsync_directory(output_path.parent)
    except Exception:
        temporary_checkpoint.unlink(missing_ok=True)
        if temporary_manifest is not None:
            temporary_manifest.unlink(missing_ok=True)
        if published_manifest:
            manifest_path.unlink(missing_ok=True)
        if published_checkpoint:
            output_path.unlink(missing_ok=True)
        raise
    return manifest
