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

from __future__ import annotations

import hashlib
import subprocess
import tempfile
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from typing import TypeVar

from cosmos_framework.checkpoint.tokenizer_uniae import resolve_checkpoint_identity
from cosmos_framework.evaluation.tokenizer.model_runners import (
    KVAE_DEFAULT_PATCH_SHA256,
    KVAE_DEFAULT_REVISION,
    KVAE_DEFAULT_SOURCE_REVISION,
    KVAE_MODEL_ID,
    MINIMAX_H3_DEFAULT_REVISION,
    MINIMAX_H3_DEFAULT_VAE_SUBFOLDER,
    MINIMAX_H3_MODEL_ID,
    OFFLINE_EVAL_WEIGHTS_SOURCE_ATTRIBUTE,
    compute_loaded_model_state_sha256,
    load_dc_ae_runner,
    load_kvae_runner,
    load_minimax_h3_runner,
    load_uniae_model,
    load_wan2pt2_runner,
)
from cosmos_framework.evaluation.tokenizer.visual.offline.activitynet import (
    evaluate_activitynet_framewise_psnr,
)
from cosmos_framework.evaluation.tokenizer.visual.offline.common import (
    ACTIVITYNET_CREDENTIALS,
    ACTIVITYNET_PROCESS_FRAMES,
    ACTIVITYNET_START_FRAME,
    DAVIS_RECON_TASK_TO_IMAGE_SIZE,
    DCAE_SUPPORTED_RECON_TASKS,
    DEFAULT_VIDEO_ENCODE_CHUNK_SIZE_BEFORE_PADDING,
    DEFAULT_VIDEO_PAD_FRAMES,
    DEFAULT_VIDEO_PIXEL_TRIM,
    EVAL_INFERENCE_BACKEND_CHOICES,
    EVAL_RECON_MODEL_CHOICES,
    EVAL_TASK_CHOICES,
    KVAE_SUPPORTED_RECON_TASKS,
    MINIMAX_H3_SUPPORTED_RECON_TASKS,
    TOKENBENCH_RESOLUTION_RUNTIME_PRESET,
    TOKENBENCH_RUNTIME_PRESET_CHOICES,
    TOKENBENCH_RUNTIME_PRESETS,
    WAN_SUPPORTED_RECON_TASKS,
    argparse,
    configure_hf_cache_env,
    dist,
    get_default_fid_weights_path,
    get_eval_results_filename,
    get_tokenbench_boundary_padding_defaults,
    get_tokenbench_boundary_padding_defaults_for_task,
    get_tokenbench_dataset_for_task,
    get_tokenbench_runtime_preset_for_task,
    is_tokenbench_eval_task,
    json,
    logging,
    namespace_reconstruction_results,
    namespace_tokenbench_results,
    normalize_requested_tasks,
    os,
    resolve_checkpoint_cache_root,
    sys,
    torch,
)
from cosmos_framework.evaluation.tokenizer.visual.offline.dataloaders import create_eval_dataloaders
from cosmos_framework.evaluation.tokenizer.visual.offline.movirec import (
    evaluate_movirec_uniae,
    evaluate_movirec_wan2pt2,
)
from cosmos_framework.evaluation.tokenizer.visual.offline.reconstruction import (
    evaluate_reconstruction,
    evaluate_reconstruction_dc_ae,
    evaluate_reconstruction_wan2pt2,
    evaluate_tokenbench,
    evaluate_tokenbench_dc_ae,
    evaluate_tokenbench_wan2pt2,
    get_tokenbench_total_batches,
    resolve_uniae_inference_backend,
)
from cosmos_framework.evaluation.tokenizer.visual.offline.results import print_results
from cosmos_framework.evaluation.tokenizer.visual.offline.runtime import (
    apply_tokenbench_runtime_settings,
    capture_tokenbench_runtime_settings,
    get_tokenbench_runtime_settings,
    maybe_apply_restorable_tokenbench_runtime_override,
)
from cosmos_framework.evaluation.tokenizer.visual.offline.understanding import (
    evaluate_coco_retrieval,
    evaluate_imagenet_zeroshot,
    prepare_offline_semantic_text_encoder,
)
from cosmos_framework.evaluation.tokenizer.visual.offline.validation import validate_offline_results
from cosmos_framework.evaluation.tokenizer.visual.protocol import (
    ACTIVITYNET_ONLINE_ENCODE_CHUNK_SIZE_BEFORE_PADDING,
    ACTIVITYNET_ONLINE_MANIFEST_KEY,
    ACTIVITYNET_ONLINE_PAD_FRAMES,
    ACTIVITYNET_ONLINE_PIXEL_TRIM,
    ACTIVITYNET_ONLINE_PROCESS_FRAMES,
    COCO_KARPATHY_RETRIEVAL_SAMPLE_COUNTS,
    IMAGENET_VAL_SAMPLE_COUNT,
    OFFLINE_SEMANTIC_TASKS,
    SEMANTIC_SIGLIP2_TEXT_ENCODER_STATE_SHA256,
    get_image_reconstruction_metric_resize_target,
    get_tokenbench_reportable_runtime_contract,
)
from cosmos_framework.evaluation.tokenizer.visual.sample_coverage import (
    ExecutedKeyTrackingDataloader,
    build_executed_sample_manifest,
    gather_executed_keys,
    gather_executed_temporal_frame_counts,
)
from cosmos_framework.evaluation.tokenizer.visual.semantic_identity import (
    resolve_semantic_siglip2_identity,
)
from cosmos_framework.runtime.backends.precision import model_compute_autocast
from cosmos_framework.runtime.io.tokenizer.uniae_paths import resolve_repo_root

ACTIVITYNET_PROTOCOL_ONLINE = "online_400f"
ACTIVITYNET_PROTOCOL_LONG = "long_1000f"
ACTIVITYNET_PROTOCOL_CHOICES = (ACTIVITYNET_PROTOCOL_ONLINE, ACTIVITYNET_PROTOCOL_LONG)
_EvaluationResult = TypeVar("_EvaluationResult")
_EVALUATION_REQUEST_SCHEMA_VERSION = 5
_EVALUATION_ID_HEX_LENGTH = 16
_FID_EVALUATION_TASKS = frozenset({"rec_imagenet_256", *DAVIS_RECON_TASK_TO_IMAGE_SIZE})
_EVALUATION_SOURCE_DIRECTORIES = ("imaginaire", "projects/cosmos3", "scripts")
_EVALUATION_UNTRACKED_SOURCE_SUFFIXES = frozenset({".py", ".sh", ".toml", ".yaml", ".yml"})
_EVALUATION_ARGUMENT_IDENTITY_EXCLUSIONS = frozenset(
    {
        "activitynet_s3_credential",
        "checkpoint",
        "checkpoint_source",
        "config",
        "movirec_s3_credential",
        "output_dir",
        "s3_credential",
        "tasks",
        "user",
    }
)
_NATIVE_INFERENCE_BACKEND_BY_RECON_MODEL = {
    "wan2pt2": "wan_native_dense",
    "dc_ae": "dc_ae_native_dense",
    "minimax_h3": "minimax_h3_native_dense",
    "kvae": "kvae_native_dense",
}


def _canonical_json_sha256(payload: object) -> str:
    """Return a stable SHA-256 digest for one JSON-compatible payload."""
    canonical_payload = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(canonical_payload).hexdigest()


def _sha256_local_file(path: Path) -> str:
    """Hash one local source file without loading it fully into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as source_file:
        while chunk := source_file.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _read_staged_provenance_file(repo_root: Path, file_name: str) -> bytes | None:
    """Read one regular launcher-staged provenance file when present."""
    candidate = repo_root / file_name
    if not candidate.is_file() or candidate.is_symlink():
        return None
    try:
        return candidate.read_bytes()
    except OSError:
        return None


def _normalize_git_commit(value: str | None) -> str:
    """Return one full lowercase Git object ID or ``unknown``."""
    normalized = "" if value is None else value.strip()
    if len(normalized) != 40 or any(character not in "0123456789abcdef" for character in normalized):
        return "unknown"
    return normalized


def _normalize_git_dirty(value: str | None) -> bool | None:
    """Return a strict source-dirty attestation or ``None`` when unavailable."""
    normalized = "" if value is None else value.strip().lower()
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    return None


def _snapshot_source_manifest(repo_root: Path) -> tuple[int, str]:
    """Hash material source bytes in a dirty launcher snapshot without relying on Git metadata."""
    manifest: list[dict[str, object]] = []
    for relative_directory in _EVALUATION_SOURCE_DIRECTORIES:
        source_root = repo_root / relative_directory
        if source_root.is_symlink():
            raise RuntimeError(f"Evaluation source snapshot contains a symlink: {source_root}.")
        if not source_root.is_dir():
            continue
        for source_path in sorted(source_root.rglob("*")):
            if source_path.is_symlink():
                raise RuntimeError(f"Evaluation source snapshot contains a symlink: {source_path}.")
            if not source_path.is_file() or source_path.suffix.lower() not in _EVALUATION_UNTRACKED_SOURCE_SUFFIXES:
                continue
            stat_before = source_path.stat()
            sha256 = _sha256_local_file(source_path)
            stat_after = source_path.stat()
            stability_before = (stat_before.st_dev, stat_before.st_ino, stat_before.st_size, stat_before.st_mtime_ns)
            stability_after = (stat_after.st_dev, stat_after.st_ino, stat_after.st_size, stat_after.st_mtime_ns)
            if stability_before != stability_after:
                raise RuntimeError(f"Evaluation source changed while hashing: {source_path}.")
            manifest.append(
                {
                    "path": source_path.relative_to(repo_root).as_posix(),
                    "size": stat_after.st_size,
                    "sha256": sha256,
                }
            )
    return len(manifest), _canonical_json_sha256(manifest)


def _resolve_evaluation_source_identity() -> dict[str, object]:
    """Resolve the commit and any material working-tree changes before evaluation."""
    repo_root = resolve_repo_root()
    environment_commit = _normalize_git_commit(os.environ.get("TOKENIZER_SOURCE_GIT_COMMIT"))
    environment_dirty = _normalize_git_dirty(os.environ.get("TOKENIZER_SOURCE_GIT_DIRTY"))
    repository_head = "unknown"
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        pass
    else:
        repository_head = _normalize_git_commit(result.stdout)

    staged_commit_bytes = _read_staged_provenance_file(repo_root, "git_commit.txt")
    staged_commit = "unknown"
    if staged_commit_bytes is not None:
        try:
            staged_commit = _normalize_git_commit(staged_commit_bytes.decode("utf-8"))
        except UnicodeDecodeError:
            pass
    if environment_commit != "unknown":
        git_commit = environment_commit
        git_commit_source = "environment"
    elif repository_head != "unknown":
        git_commit = repository_head
        git_commit_source = "repository"
    else:
        git_commit = staged_commit
        git_commit_source = "launcher_snapshot" if staged_commit != "unknown" else "unavailable"

    source_identity: dict[str, object] = {
        "git_commit": git_commit,
        "git_commit_source": git_commit_source,
        "repository_head": repository_head,
        "launcher_snapshot_commit": staged_commit,
    }
    try:
        tracked_diff_result = subprocess.run(
            ["git", "diff", "--binary", "HEAD", "--", *_EVALUATION_SOURCE_DIRECTORIES],
            cwd=repo_root,
            check=True,
            capture_output=True,
        )
        untracked_result = subprocess.run(
            [
                "git",
                "ls-files",
                "--others",
                "--exclude-standard",
                "-z",
                "--",
                *_EVALUATION_SOURCE_DIRECTORIES,
            ],
            cwd=repo_root,
            check=True,
            capture_output=True,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        if environment_dirty is not None:
            source_identity.update(
                {
                    "worktree_state": "dirty" if environment_dirty else "clean",
                    "worktree_dirty": environment_dirty,
                    "worktree_source": "environment",
                }
            )
            return source_identity
        staged_diff = _read_staged_provenance_file(repo_root, "git_diff.txt")
        staged_status = _read_staged_provenance_file(repo_root, "git_status.txt")
        if staged_status is not None or (staged_diff is not None and bool(staged_diff.strip())):
            worktree_dirty = bool((staged_diff or b"").strip() or (staged_status or b"").strip())
            source_identity.update(
                {
                    "worktree_state": "dirty" if worktree_dirty else "clean",
                    "worktree_dirty": worktree_dirty,
                    "tracked_diff_size": len(staged_diff or b""),
                    "tracked_diff_sha256": hashlib.sha256(staged_diff).hexdigest() if staged_diff else None,
                    "git_status_size": len(staged_status or b""),
                    "git_status_sha256": hashlib.sha256(staged_status).hexdigest() if staged_status else None,
                    "worktree_source": "launcher_snapshot",
                }
            )
            if not worktree_dirty:
                return source_identity
            source_file_count, source_manifest_sha256 = _snapshot_source_manifest(repo_root)
            source_identity.update(
                {
                    "snapshot_source_file_count": source_file_count,
                    "snapshot_source_manifest_sha256": source_manifest_sha256,
                }
            )
            return source_identity
        source_identity.update(
            {
                "worktree_state": "unavailable",
                "worktree_error_type": type(error).__name__,
            }
        )
        return source_identity

    tracked_diff = tracked_diff_result.stdout
    untracked_output = untracked_result.stdout
    if not isinstance(tracked_diff, bytes) or not isinstance(untracked_output, bytes):
        raise TypeError("Git source-identity commands must return byte output.")
    untracked_manifest: list[dict[str, object]] = []
    for raw_relative_path in untracked_output.split(b"\0"):
        if not raw_relative_path:
            continue
        relative_path = Path(os.fsdecode(raw_relative_path))
        if relative_path.suffix.lower() not in _EVALUATION_UNTRACKED_SOURCE_SUFFIXES:
            continue
        source_path = repo_root / relative_path
        untracked_manifest.append(
            {
                "path": relative_path.as_posix(),
                "size": source_path.stat().st_size,
                "sha256": _sha256_local_file(source_path),
            }
        )
    untracked_manifest.sort(key=lambda item: str(item["path"]))
    worktree_dirty = bool(tracked_diff or untracked_manifest)
    source_identity.update(
        {
            "worktree_state": "dirty" if worktree_dirty else "clean",
            "worktree_dirty": worktree_dirty,
            "tracked_diff_size": len(tracked_diff),
            "tracked_diff_sha256": hashlib.sha256(tracked_diff).hexdigest() if tracked_diff else None,
            "untracked_source_file_count": len(untracked_manifest),
            "untracked_source_manifest_sha256": (
                _canonical_json_sha256(untracked_manifest) if untracked_manifest else None
            ),
            "worktree_source": "repository",
        }
    )
    return source_identity


def resolve_evaluation_source_identity() -> dict[str, object]:
    """Resolve source identity using the canonical offline evaluation contract."""
    return _resolve_evaluation_source_identity()


def _resolve_evaluation_config_identity(config_path: str | None) -> dict[str, object] | None:
    """Return the configured path plus an immutable local content digest when available."""
    if config_path is None:
        return None
    path = Path(config_path)
    identity: dict[str, object] = {"path": config_path}
    if path.is_file():
        contents = path.read_bytes()
        identity.update(
            {
                "resolved_path": str(path.resolve()),
                "size": len(contents),
                "sha256": hashlib.sha256(contents).hexdigest(),
            }
        )
    return identity


def resolve_evaluation_config_identity(config_path: str | None) -> dict[str, object] | None:
    """Resolve config identity using the canonical offline evaluation contract."""
    return _resolve_evaluation_config_identity(config_path)


def _resolve_evaluation_fid_weights_identity(requested_tasks: list[str]) -> dict[str, object] | None:
    """Resolve and hash the exact local Inception weights used by FID tasks."""
    if not _FID_EVALUATION_TASKS.intersection(requested_tasks):
        return None

    configured_path = os.environ.get("TOKENIZER_FID_WEIGHTS_PATH")
    if configured_path is None:
        raise FileNotFoundError(
            "FID evaluation requires locally resolved Inception weights before model loading. "
            "Pre-cache the torch-fidelity weights or set TOKENIZER_FID_WEIGHTS_PATH to an existing file."
        )
    weights_path = Path(configured_path).expanduser()
    try:
        resolved_path = weights_path.resolve(strict=True)
    except (FileNotFoundError, OSError) as error:
        raise FileNotFoundError(
            f"TOKENIZER_FID_WEIGHTS_PATH does not resolve to an existing file: {configured_path!r}."
        ) from error
    if not resolved_path.is_file():
        raise FileNotFoundError(f"TOKENIZER_FID_WEIGHTS_PATH is not a regular file: {str(resolved_path)!r}.")

    stat_before = resolved_path.stat()
    sha256 = _sha256_local_file(resolved_path)
    stat_after = resolved_path.stat()
    stability_fields_before = (
        stat_before.st_dev,
        stat_before.st_ino,
        stat_before.st_size,
        stat_before.st_mtime_ns,
        stat_before.st_ctime_ns,
    )
    stability_fields_after = (
        stat_after.st_dev,
        stat_after.st_ino,
        stat_after.st_size,
        stat_after.st_mtime_ns,
        stat_after.st_ctime_ns,
    )
    if stability_fields_before != stability_fields_after:
        raise RuntimeError(f"FID weights changed while hashing: {str(resolved_path)!r}.")
    return {
        "resolved_path": str(resolved_path),
        "size": stat_after.st_size,
        "sha256": sha256,
    }


def _resolve_pinned_nonfilesystem_checkpoint_identity(args: argparse.Namespace) -> dict[str, object] | None:
    """Return the immutable identity of one explicitly supported remote model repository."""
    if args.recon_model == "minimax_h3" and args.checkpoint == MINIMAX_H3_MODEL_ID:
        revision = _normalize_git_commit(args.h3_revision)
        if revision == "unknown":
            raise RuntimeError(
                "Reportable MiniMax H3 evaluation requires --h3_revision to be a full immutable Git commit."
            )
        vae_subfolder = args.h3_vae_subfolder.strip()
        if not vae_subfolder:
            raise RuntimeError("Reportable MiniMax H3 evaluation requires a non-empty --h3_vae_subfolder.")
        return {
            "kind": "huggingface_repository",
            "model_id": MINIMAX_H3_MODEL_ID,
            "revision": revision,
            "subfolder": vae_subfolder,
        }
    if args.recon_model != "kvae" or args.checkpoint != KVAE_MODEL_ID:
        return None
    revision = _normalize_git_commit(args.kvae_revision)
    if revision == "unknown":
        raise RuntimeError("Reportable KVAE evaluation requires --kvae_revision to be a full immutable Git commit.")
    return {
        "kind": "huggingface_repository",
        "model_id": KVAE_MODEL_ID,
        "revision": revision,
    }


def _summarize_evaluation_checkpoint_identity(args: argparse.Namespace) -> dict[str, object]:
    """Return a bounded immutable checkpoint identity suitable for result metadata."""
    try:
        return resolve_evaluation_checkpoint_identity(args.checkpoint, args.s3_credential)
    except RuntimeError:
        identity = _resolve_pinned_nonfilesystem_checkpoint_identity(args)
        if identity is None:
            raise

    return _summarize_resolved_checkpoint_identity(identity)


def _summarize_resolved_checkpoint_identity(identity: dict[str, object]) -> dict[str, object]:
    """Return bounded metadata for one already resolved immutable checkpoint identity."""

    summary: dict[str, object] = {
        "kind": identity.get("kind", "unknown"),
        "identity_sha256": _canonical_json_sha256(identity),
    }
    for key in (
        "bucket",
        "content_length",
        "etag",
        "key",
        "last_modified",
        "model_id",
        "path",
        "prefix",
        "revision",
        "sha256",
        "size",
        "subfolder",
        "version_id",
    ):
        if key in identity:
            summary[key] = identity[key]
    files = identity.get("files")
    objects = identity.get("objects")
    if isinstance(files, list):
        summary["file_count"] = len(files)
        # The bounded summary intentionally omits the potentially large file
        # manifest, but reportable consumers still need its byte-level digest
        # to bind a copied DCP tree to the source observed before loading.
        summary["tree_sha256"] = _canonical_json_sha256(files)
    if isinstance(objects, list):
        summary["object_count"] = len(objects)
        # Remote DCP prefixes need the same bounded byte/object identity as
        # local DCP trees. Object metadata includes each member's immutable
        # version/content identity as resolved by checkpoint_identity.py.
        summary["tree_sha256"] = _canonical_json_sha256(objects)
    return summary


def resolve_evaluation_checkpoint_identity(
    checkpoint_path: str,
    credentials_path: str | None,
) -> dict[str, object]:
    """Resolve one local or S3 checkpoint through the canonical offline evaluation contract."""
    try:
        identity = resolve_checkpoint_identity(checkpoint_path, credentials_path)
    except Exception as error:
        raise RuntimeError(
            f"Could not resolve immutable evaluation checkpoint identity for {checkpoint_path!r}; "
            "refusing to produce a reportable evaluation artifact."
        ) from error
    return _summarize_resolved_checkpoint_identity(identity)


def _capture_evaluation_provenance(
    args: argparse.Namespace,
    *,
    semantic_dependency_identity: dict[str, object] | None = None,
) -> dict[str, object]:
    """Capture every mutable evaluation input before model loading starts."""
    recorded_checkpoint_path = args.checkpoint_source or args.checkpoint
    if semantic_dependency_identity is None and OFFLINE_SEMANTIC_TASKS.intersection(
        normalize_requested_tasks(args.tasks)
    ):
        semantic_dependency_identity = resolve_semantic_siglip2_identity()
    return {
        "config": _resolve_evaluation_config_identity(args.config),
        "source": _resolve_evaluation_source_identity(),
        "fid_weights": _resolve_evaluation_fid_weights_identity(normalize_requested_tasks(args.tasks)),
        "checkpoint_recorded_path": recorded_checkpoint_path,
        "checkpoint_loaded_path": args.checkpoint,
        "checkpoint_identity": _summarize_evaluation_checkpoint_identity(args),
        "semantic_dependency_identities": (
            {"siglip2": semantic_dependency_identity} if semantic_dependency_identity is not None else {}
        ),
    }


def _verify_evaluation_provenance_unchanged(
    args: argparse.Namespace,
    expected_provenance: dict[str, object],
    *,
    include_checkpoint: bool,
    semantic_dependency_identity: dict[str, object] | None = None,
) -> None:
    """Fail instead of publishing provenance when mutable inputs changed during the run."""
    current_provenance: dict[str, object] = {
        "config": _resolve_evaluation_config_identity(args.config),
        "source": _resolve_evaluation_source_identity(),
        "fid_weights": _resolve_evaluation_fid_weights_identity(normalize_requested_tasks(args.tasks)),
        "semantic_dependency_identities": (
            {"siglip2": semantic_dependency_identity}
            if semantic_dependency_identity is not None
            else expected_provenance.get("semantic_dependency_identities", {})
        ),
    }
    verified_keys = ["config", "source", "fid_weights", "semantic_dependency_identities"]
    if include_checkpoint:
        current_provenance["checkpoint_identity"] = _summarize_evaluation_checkpoint_identity(args)
        verified_keys.append("checkpoint_identity")
    changed_keys = [key for key in verified_keys if current_provenance[key] != expected_provenance[key]]
    if changed_keys:
        raise RuntimeError(
            "Evaluation inputs changed after provenance capture; refusing to publish ambiguous results. "
            f"Changed identities: {changed_keys}."
        )


def _resolve_evaluation_runtime_identity(
    args: argparse.Namespace,
    *,
    device: torch.device,
    world_size: int,
) -> dict[str, object]:
    """Return material hardware and math-mode dimensions for result identity."""
    return {
        "gpu_type": torch.cuda.get_device_name(device),
        "world_size": world_size,
        "tf32_enabled": bool(
            args.recon_model == "uniae" and torch.backends.cuda.matmul.allow_tf32 and torch.backends.cudnn.allow_tf32
        ),
    }


def _build_evaluation_request_identity(
    args: argparse.Namespace,
    requested_tasks: list[str],
    *,
    provenance: dict[str, object],
    runtime: dict[str, object],
) -> tuple[str, dict[str, object]]:
    """Build the complete protocol/provenance identity used by metadata and result filenames."""
    protocol_arguments = {
        key: value for key, value in sorted(vars(args).items()) if key not in _EVALUATION_ARGUMENT_IDENTITY_EXCLUSIONS
    }
    recon_model = str(getattr(args, "recon_model", "uniae"))
    native_inference_backend = _NATIVE_INFERENCE_BACKEND_BY_RECON_MODEL.get(recon_model)
    if native_inference_backend is not None:
        protocol_arguments["inference_backend"] = native_inference_backend
        protocol_arguments.pop("use_ema", None)
    source = provenance["source"]
    if not isinstance(source, dict):
        raise TypeError("Captured evaluation source identity must be a dictionary.")
    semantic_dependency_identities = provenance.get("semantic_dependency_identities", {})
    if not isinstance(semantic_dependency_identities, dict):
        raise TypeError("Captured semantic dependency identities must be a dictionary.")
    path_independent_semantic_identities = {
        key: _semantic_dependency_comparison_identity(identity)
        for key, identity in semantic_dependency_identities.items()
        if isinstance(key, str) and isinstance(identity, dict)
    }
    if len(path_independent_semantic_identities) != len(semantic_dependency_identities):
        raise TypeError("Captured semantic dependency identities must map string keys to dictionaries.")
    request: dict[str, object] = {
        "schema_version": _EVALUATION_REQUEST_SCHEMA_VERSION,
        "tasks": requested_tasks,
        "protocol_arguments": protocol_arguments,
        "runtime": runtime,
        "config": provenance["config"],
        "fid_weights": provenance["fid_weights"],
        # The absolute cache path remains in result provenance, but it must not
        # make otherwise byte-identical evaluation requests produce different IDs.
        "semantic_dependency_identities": path_independent_semantic_identities,
        "semantic_text_encoder_state": provenance.get("semantic_text_encoder_state"),
        "source": source,
        "source_git_commit": source.get("git_commit", "unknown"),
        "checkpoint_recorded_path": provenance["checkpoint_recorded_path"],
        "checkpoint_loaded_path": provenance["checkpoint_loaded_path"],
        "checkpoint_identity": provenance["checkpoint_identity"],
    }
    evaluation_id = _canonical_json_sha256(request)[:_EVALUATION_ID_HEX_LENGTH]
    return evaluation_id, request


def _coordinated_resolve_evaluation_fid_weights_identity(
    args: argparse.Namespace,
    *,
    rank: int,
    is_distributed: bool,
) -> dict[str, object] | None:
    """Resolve FID weights on every rank and require one shared immutable identity."""
    requested_tasks = normalize_requested_tasks(args.tasks)
    if not _FID_EVALUATION_TASKS.intersection(requested_tasks):
        return None
    try:
        local_payload: dict[str, object] = {
            "rank": rank,
            "identity": _resolve_evaluation_fid_weights_identity(requested_tasks),
        }
    except Exception as error:
        local_payload = {
            "rank": rank,
            "error_type": type(error).__name__,
            "error_message": str(error),
        }

    if is_distributed:
        gathered_payloads: list[object] = [None] * dist.get_world_size()
        dist.all_gather_object(gathered_payloads, local_payload)
    else:
        gathered_payloads = [local_payload]
    invalid_payloads = [payload for payload in gathered_payloads if not isinstance(payload, dict)]
    if invalid_payloads:
        raise RuntimeError("Evaluation ranks returned invalid FID weights identity payloads.")
    rank_payloads = [payload for payload in gathered_payloads if isinstance(payload, dict)]
    failed_payloads = [payload for payload in rank_payloads if "error_type" in payload]
    if failed_payloads:
        failures = [
            f"rank {payload.get('rank')}: {payload.get('error_type')}: {payload.get('error_message', '')}"
            for payload in failed_payloads
        ]
        raise RuntimeError(f"Evaluation ranks could not resolve FID weights before use: {failures}.")

    first_identity = rank_payloads[0].get("identity")
    mismatched_ranks = [payload.get("rank") for payload in rank_payloads if payload.get("identity") != first_identity]
    if mismatched_ranks:
        raise RuntimeError(
            "Evaluation ranks resolved different FID weights paths or bytes; "
            f"mismatched ranks relative to rank 0: {mismatched_ranks}."
        )
    if first_identity is None:
        return None
    if not isinstance(first_identity, dict):
        raise RuntimeError("Evaluation ranks returned a non-dictionary FID weights identity.")
    resolved_path = first_identity.get("resolved_path")
    if not isinstance(resolved_path, str):
        raise RuntimeError("Evaluation ranks returned an invalid resolved FID weights path.")
    os.environ["TOKENIZER_FID_WEIGHTS_PATH"] = resolved_path
    return first_identity


def _semantic_dependency_comparison_identity(identity: dict[str, object]) -> dict[str, object]:
    """Return the path-independent fields that must agree across ranks and runs."""
    return {key: value for key, value in identity.items() if key != "snapshot_path"}


def _coordinated_resolve_semantic_dependency_identity(
    args: argparse.Namespace,
    *,
    rank: int,
    is_distributed: bool,
) -> dict[str, object] | None:
    """Hash the pinned semantic dependency on every rank and require byte equality."""
    if not OFFLINE_SEMANTIC_TASKS.intersection(normalize_requested_tasks(args.tasks)):
        return None
    try:
        local_payload: dict[str, object] = {
            "rank": rank,
            "identity": resolve_semantic_siglip2_identity(),
        }
    except Exception as error:
        local_payload = {
            "rank": rank,
            "error_type": type(error).__name__,
            "error_message": str(error),
        }
    if is_distributed:
        gathered_payloads: list[object] = [None] * dist.get_world_size()
        dist.all_gather_object(gathered_payloads, local_payload)
    else:
        gathered_payloads = [local_payload]
    if any(not isinstance(payload, dict) for payload in gathered_payloads):
        raise RuntimeError("Evaluation ranks returned invalid semantic-dependency identity payloads.")
    rank_payloads = [payload for payload in gathered_payloads if isinstance(payload, dict)]
    failed_payloads = [payload for payload in rank_payloads if "error_type" in payload]
    if failed_payloads:
        failures = [
            f"rank {payload.get('rank')}: {payload.get('error_type')}: {payload.get('error_message', '')}"
            for payload in failed_payloads
        ]
        raise RuntimeError(f"Evaluation ranks could not resolve the pinned semantic dependency: {failures}.")
    first_identity = rank_payloads[0].get("identity")
    if not isinstance(first_identity, dict):
        raise RuntimeError("Evaluation rank 0 returned an invalid semantic-dependency identity.")
    expected_identity = _semantic_dependency_comparison_identity(first_identity)
    mismatched_ranks = [
        payload.get("rank")
        for payload in rank_payloads
        if not isinstance(payload.get("identity"), dict)
        or _semantic_dependency_comparison_identity(payload["identity"]) != expected_identity
    ]
    if mismatched_ranks:
        raise RuntimeError(
            "Evaluation ranks resolved different SigLIP2 model/tokenizer bytes; "
            f"mismatched ranks relative to rank 0: {mismatched_ranks}."
        )
    return first_identity


def _coordinated_validate_loaded_model_state(
    model: object,
    *,
    rank: int,
    is_distributed: bool,
) -> tuple[str, list[str]]:
    """Require every rank to evaluate the same loaded model tensor state."""
    try:
        local_payload: dict[str, object] = {
            "rank": rank,
            "sha256": compute_loaded_model_state_sha256(model),
        }
    except Exception as error:
        local_payload = {
            "rank": rank,
            "error_type": type(error).__name__,
            "error_message": str(error),
        }
    if is_distributed:
        gathered_payloads: list[object] = [None] * dist.get_world_size()
        dist.all_gather_object(gathered_payloads, local_payload)
    else:
        gathered_payloads = [local_payload]
    if any(not isinstance(payload, dict) for payload in gathered_payloads):
        raise RuntimeError("Evaluation ranks returned invalid loaded-model identity payloads.")
    rank_payloads = [payload for payload in gathered_payloads if isinstance(payload, dict)]
    failed_payloads = [payload for payload in rank_payloads if "error_type" in payload]
    if failed_payloads:
        failures = [
            f"rank {payload.get('rank')}: {payload.get('error_type')}: {payload.get('error_message', '')}"
            for payload in failed_payloads
        ]
        raise RuntimeError(f"Evaluation ranks could not identify their loaded model state: {failures}.")
    rank_digests = [payload.get("sha256") for payload in rank_payloads]
    if any(not isinstance(digest, str) or len(digest) != 64 for digest in rank_digests):
        raise RuntimeError("Evaluation ranks returned malformed loaded-model SHA256 digests.")
    typed_rank_digests = [digest for digest in rank_digests if isinstance(digest, str)]
    if any(digest != typed_rank_digests[0] for digest in typed_rank_digests):
        raise RuntimeError(f"Evaluation ranks loaded different model tensor states: {typed_rank_digests}.")
    return typed_rank_digests[0], typed_rank_digests


def _coordinated_prepare_semantic_text_encoder(
    model: object,
    device: torch.device,
    *,
    rank: int,
    is_distributed: bool,
) -> tuple[str, list[str]]:
    """Load the exact probe encoder and require identical tensor state on every rank."""
    try:
        _text_encoder, state_sha256 = prepare_offline_semantic_text_encoder(model, device, rank=rank)
        local_payload: dict[str, object] = {"rank": rank, "sha256": state_sha256}
    except Exception as error:
        local_payload = {
            "rank": rank,
            "error_type": type(error).__name__,
            "error_message": str(error),
        }
    if is_distributed:
        gathered_payloads: list[object] = [None] * dist.get_world_size()
        dist.all_gather_object(gathered_payloads, local_payload)
    else:
        gathered_payloads = [local_payload]
    if any(not isinstance(payload, dict) for payload in gathered_payloads):
        raise RuntimeError("Evaluation ranks returned invalid semantic-encoder state payloads.")
    rank_payloads = [payload for payload in gathered_payloads if isinstance(payload, dict)]
    failed_payloads = [payload for payload in rank_payloads if "error_type" in payload]
    if failed_payloads:
        failures = [
            f"rank {payload.get('rank')}: {payload.get('error_type')}: {payload.get('error_message', '')}"
            for payload in failed_payloads
        ]
        raise RuntimeError(f"Evaluation ranks could not load the canonical semantic encoder: {failures}.")
    rank_digests = [payload.get("sha256") for payload in rank_payloads]
    if any(digest != SEMANTIC_SIGLIP2_TEXT_ENCODER_STATE_SHA256 for digest in rank_digests):
        raise RuntimeError(f"Evaluation ranks did not load the canonical semantic text-encoder state: {rank_digests}.")
    return SEMANTIC_SIGLIP2_TEXT_ENCODER_STATE_SHA256, [str(digest) for digest in rank_digests]


def _coordinated_capture_evaluation_provenance(
    args: argparse.Namespace,
    *,
    rank: int,
    is_distributed: bool,
    device: torch.device,
) -> dict[str, object]:
    """Capture provenance on rank 0 and propagate either its value or its failure."""
    fid_weights_identity = _coordinated_resolve_evaluation_fid_weights_identity(
        args,
        rank=rank,
        is_distributed=is_distributed,
    )
    semantic_dependency_identity = _coordinated_resolve_semantic_dependency_identity(
        args,
        rank=rank,
        is_distributed=is_distributed,
    )
    payload: list[object] = [None]
    if rank == 0:
        try:
            provenance = _capture_evaluation_provenance(
                args,
                semantic_dependency_identity=semantic_dependency_identity,
            )
            if provenance["fid_weights"] != fid_weights_identity:
                raise RuntimeError("FID weights changed while capturing evaluation provenance.")
            payload[0] = {"provenance": provenance}
        except Exception as error:
            payload[0] = {
                "error_type": type(error).__name__,
                "error_message": str(error),
            }
    if is_distributed:
        dist.broadcast_object_list(payload, src=0, device=device)
    result = payload[0]
    if not isinstance(result, dict):
        raise RuntimeError("Rank 0 returned an invalid evaluation provenance payload.")
    if "error_type" in result:
        raise RuntimeError(
            "Rank 0 could not capture evaluation provenance before model loading: "
            f"{result['error_type']}: {result.get('error_message', '')}"
        )
    provenance = result.get("provenance")
    if not isinstance(provenance, dict):
        raise RuntimeError("Rank 0 returned no evaluation provenance before model loading.")
    return provenance


def _coordinated_verify_evaluation_provenance_unchanged(
    args: argparse.Namespace,
    expected_provenance: dict[str, object],
    *,
    include_checkpoint: bool,
    rank: int,
    is_distributed: bool,
    device: torch.device,
) -> None:
    """Verify mutable inputs on rank 0 and FID weight bytes on every rank."""
    fid_weights_identity = _coordinated_resolve_evaluation_fid_weights_identity(
        args,
        rank=rank,
        is_distributed=is_distributed,
    )
    if fid_weights_identity != expected_provenance["fid_weights"]:
        raise RuntimeError("FID weights changed after provenance capture; refusing to publish ambiguous results.")
    semantic_dependency_identity = _coordinated_resolve_semantic_dependency_identity(
        args,
        rank=rank,
        is_distributed=is_distributed,
    )
    expected_semantic_identities = expected_provenance.get("semantic_dependency_identities")
    current_semantic_identities = (
        {"siglip2": semantic_dependency_identity} if semantic_dependency_identity is not None else {}
    )
    if not isinstance(expected_semantic_identities, dict) or {
        key: _semantic_dependency_comparison_identity(value)
        for key, value in expected_semantic_identities.items()
        if isinstance(key, str) and isinstance(value, dict)
    } != {
        key: _semantic_dependency_comparison_identity(value)
        for key, value in current_semantic_identities.items()
        if isinstance(key, str) and isinstance(value, dict)
    }:
        raise RuntimeError("Semantic dependency bytes changed during evaluation; refusing to publish results.")

    payload: list[object] = [None]
    if rank == 0:
        try:
            _verify_evaluation_provenance_unchanged(
                args,
                expected_provenance,
                include_checkpoint=include_checkpoint,
                semantic_dependency_identity=semantic_dependency_identity,
            )
            payload[0] = {"verified": True}
        except Exception as error:
            payload[0] = {
                "error_type": type(error).__name__,
                "error_message": str(error),
            }
    if is_distributed:
        dist.broadcast_object_list(payload, src=0, device=device)
    result = payload[0]
    if not isinstance(result, dict) or result.get("verified") is not True:
        if isinstance(result, dict):
            error_type = result.get("error_type", "RuntimeError")
            error_message = result.get("error_message", "Rank 0 returned no verification result.")
        else:
            error_type = "RuntimeError"
            error_message = "Rank 0 returned an invalid verification result."
        raise RuntimeError(f"Rank 0 could not verify the captured evaluation inputs: {error_type}: {error_message}")


def _coordinated_build_evaluation_identity(
    args: argparse.Namespace,
    requested_tasks: list[str],
    *,
    provenance: dict[str, object],
    runtime: dict[str, object],
    rank: int,
    is_distributed: bool,
    device: torch.device,
) -> tuple[str, dict[str, object]]:
    """Verify load inputs and propagate a pre-evaluation identity to every rank."""
    _coordinated_verify_evaluation_provenance_unchanged(
        args,
        provenance,
        include_checkpoint=True,
        rank=rank,
        is_distributed=is_distributed,
        device=device,
    )
    payload: list[object] = [None]
    if rank == 0:
        try:
            evaluation_id, evaluation_request = _build_evaluation_request_identity(
                args,
                requested_tasks,
                provenance=provenance,
                runtime=runtime,
            )
            payload[0] = {
                "evaluation_id": evaluation_id,
                "evaluation_request": evaluation_request,
            }
        except Exception as error:
            payload[0] = {
                "error_type": type(error).__name__,
                "error_message": str(error),
            }
    if is_distributed:
        dist.broadcast_object_list(payload, src=0, device=device)
    result = payload[0]
    if not isinstance(result, dict):
        raise RuntimeError("Rank 0 returned an invalid evaluation identity payload.")
    if "error_type" in result:
        raise RuntimeError(
            "Rank 0 could not verify the captured evaluation inputs: "
            f"{result['error_type']}: {result.get('error_message', '')}"
        )
    evaluation_id = result.get("evaluation_id")
    evaluation_request = result.get("evaluation_request")
    if not isinstance(evaluation_id, str) or not isinstance(evaluation_request, dict):
        raise RuntimeError("Rank 0 returned an incomplete evaluation identity payload.")
    return evaluation_id, evaluation_request


def _coordinated_validate_evaluation_results(
    results: dict[str, object],
    requested_tasks: list[str],
    args: argparse.Namespace,
    protocol_expected_sample_counts: dict[str, int],
    *,
    rank: int,
    is_distributed: bool,
    device: torch.device,
) -> dict[str, object]:
    """Validate rank-0 aggregate results and propagate completion or failure to every rank."""
    payload: list[object] = [None]
    if rank == 0:
        try:
            completion = validate_offline_results(
                results,
                requested_tasks,
                max_batches=args.max_batches,
                tokenbench_speed_only=args.tokenbench_speed_only,
                movirec_verify_sha256=args.movirec_verify_sha256,
                protocol_expected_sample_counts=protocol_expected_sample_counts,
            )
            payload[0] = {"completion": completion}
        except Exception as error:
            payload[0] = {
                "error_type": type(error).__name__,
                "error_message": str(error),
            }
    if is_distributed:
        dist.broadcast_object_list(payload, src=0, device=device)
    validated_payload = payload[0]
    if not isinstance(validated_payload, dict):
        raise RuntimeError("Rank 0 returned an invalid offline evaluation validation payload.")
    if "error_type" in validated_payload:
        raise RuntimeError(
            "Offline evaluation result validation failed: "
            f"{validated_payload['error_type']}: {validated_payload.get('error_message', '')}"
        )
    completion = validated_payload.get("completion")
    if not isinstance(completion, dict):
        raise RuntimeError("Rank 0 returned no offline evaluation completion metadata.")
    return completion


def _task_result_sample_count(task: str, results: dict[str, object]) -> int | None:
    """Return the metric-reported sample count for a key-tracked offline task."""
    if task == "und_imagenet":
        count = results.get("imagenet_samples")
    elif task == "und_coco_retrieval":
        count = results.get("coco_images")
    elif task == "rec_imagenet_256" or task in DAVIS_RECON_TASK_TO_IMAGE_SIZE:
        count = results.get(f"{task.removeprefix('rec_')}_reconstruction_samples")
    elif is_tokenbench_eval_task(task):
        count = results.get(f"{task.removeprefix('rec_')}_reconstruction_samples")
    else:
        return None
    if isinstance(count, bool) or not isinstance(count, int):
        raise ValueError(f"Task {task!r} did not report an integral reconstruction sample count: {count!r}.")
    return count


def _map_style_protocol_sample_count(task: str, dataloader: object) -> int:
    """Return the immutable global dataset size for a map-style eval loader."""
    dataset = getattr(dataloader, "dataset", None)
    try:
        sample_count = len(dataset)
    except TypeError as error:
        raise ValueError(f"Task {task!r} requires a finite map-style protocol dataset.") from error
    if isinstance(sample_count, bool) or not isinstance(sample_count, int) or sample_count <= 0:
        raise ValueError(f"Task {task!r} resolved invalid protocol sample count {sample_count!r}.")
    return sample_count


def _static_protocol_sample_count(task: str, coco_split: str) -> int | None:
    """Return canonical full-set counts for static WebDataset protocols."""
    if task in {"und_imagenet", "rec_imagenet_256"}:
        return IMAGENET_VAL_SAMPLE_COUNT
    if task == "und_coco_retrieval":
        return COCO_KARPATHY_RETRIEVAL_SAMPLE_COUNTS[coco_split]
    return None


def _write_evaluation_results_atomic(results_path: Path, payload: dict[str, object]) -> None:
    """Durably replace one evaluation JSON without exposing a partially written file."""
    file_descriptor, temporary_path_text = tempfile.mkstemp(
        prefix=f".{results_path.name}.",
        suffix=".tmp",
        dir=results_path.parent,
    )
    temporary_path = Path(temporary_path_text)
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, allow_nan=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, results_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _run_with_model_compute_precision(
    compute_model: object,
    evaluation: Callable[..., _EvaluationResult],
    **kwargs: object,
) -> _EvaluationResult:
    """Run one evaluation under the tokenizer model's configured autocast."""
    with model_compute_autocast(compute_model):
        return evaluation(**kwargs)


def _resolve_task_inference_backend(
    *,
    model: object,
    requested_backend: str,
    task: str,
    resolved_backends: dict[str, str],
    rank: int,
) -> str:
    """Resolve and record one UniAE task backend after its runtime overrides."""
    resolved_backend = resolve_uniae_inference_backend(model, requested_backend)
    resolved_backends[task] = resolved_backend
    if rank == 0:
        logging.info(
            f"Resolved offline reconstruction inference backend for {task}: {requested_backend} -> {resolved_backend}"
        )
    return resolved_backend


def setup_environment(user: str | None = None) -> None:
    """Set up environment variables for evaluation."""
    configure_hf_cache_env(user)

    if "TOKENIZER_FID_WEIGHTS_PATH" not in os.environ:
        fid_weights_path = get_default_fid_weights_path()
        if fid_weights_path is not None:
            os.environ["TOKENIZER_FID_WEIGHTS_PATH"] = fid_weights_path


def _cli_option_was_provided(option_name: str) -> bool:
    """Return whether one argparse option appeared explicitly on the command line."""
    return any(arg == option_name or arg.startswith(f"{option_name}=") for arg in sys.argv[1:])


def _resolve_tokenbench_boundary_settings(args: argparse.Namespace, task: str) -> dict[str, int | bool]:
    """Return the boundary-padding settings for one TokenBench task."""
    if args.video_runtime == TOKENBENCH_RESOLUTION_RUNTIME_PRESET:
        defaults = get_tokenbench_boundary_padding_defaults_for_task(task, args.video_runtime)
        return {
            "pad_frames": int(defaults.get("pad_frames", DEFAULT_VIDEO_PAD_FRAMES)),
            "encode_chunk_size_before_padding": int(
                defaults.get(
                    "encode_chunk_size_before_padding",
                    DEFAULT_VIDEO_ENCODE_CHUNK_SIZE_BEFORE_PADDING,
                )
            ),
            "pixel_trim": bool(defaults.get("pixel_trim", DEFAULT_VIDEO_PIXEL_TRIM)),
        }
    return {
        "pad_frames": int(args.video_pad_frames),
        "encode_chunk_size_before_padding": int(args.video_encode_chunk_size_before_padding),
        "pixel_trim": bool(args.video_pixel_trim),
    }


def _resolve_activitynet_boundary_settings(args: argparse.Namespace) -> dict[str, int | bool]:
    """Return ActivityNet padding settings for the selected evaluation protocol."""
    if args.video_runtime == TOKENBENCH_RESOLUTION_RUNTIME_PRESET and (
        args.activitynet_protocol == ACTIVITYNET_PROTOCOL_ONLINE
    ):
        return {
            "pad_frames": ACTIVITYNET_ONLINE_PAD_FRAMES,
            "encode_chunk_size_before_padding": ACTIVITYNET_ONLINE_ENCODE_CHUNK_SIZE_BEFORE_PADDING,
            "pixel_trim": ACTIVITYNET_ONLINE_PIXEL_TRIM,
        }
    return {
        "pad_frames": int(args.video_pad_frames),
        "encode_chunk_size_before_padding": int(args.video_encode_chunk_size_before_padding),
        "pixel_trim": bool(args.video_pixel_trim),
    }


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate cosmos3 tokenizer on task-specific offline benchmarks",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Required arguments
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to experiment config file (required for --recon_model uniae)",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to checkpoint file (.pt or DCP directory)",
    )
    parser.add_argument(
        "--checkpoint_source",
        type=str,
        default=None,
        help="Original checkpoint URI to record when --checkpoint is a local shared-cache path.",
    )
    parser.add_argument(
        "--recon_model",
        type=str,
        default="uniae",
        choices=EVAL_RECON_MODEL_CHOICES,
        help="Offline reconstruction backend family (default: uniae).",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        required=True,
        choices=EVAL_TASK_CHOICES,
        help=("Tasks to evaluate in CLI order. Choices: " + ", ".join(EVAL_TASK_CHOICES)),
    )
    parser.add_argument(
        "--video_runtime",
        type=str,
        default=TOKENBENCH_RESOLUTION_RUNTIME_PRESET,
        choices=TOKENBENCH_RUNTIME_PRESET_CHOICES,
        help=(
            "Runtime preset for UniAE video reconstruction tasks. "
            "tokenbench_resolution=TokenBench per-resolution defaults "
            "(240p=e96/d96/s96, 480p=e16/d16/s16, 720p=e8/d8/s8), "
            "config=use model defaults, e8_d8=8/8/8/0, e16_d16=16/16/16/0, "
            "e96_d96=96/96/96/0, "
            "e160_d160=160/160/160/0, e160_d160_s160_c0=160/160/160/0, "
            "e160_d160_s160_c32=160/160/160/32, e160_d160_s128_c0=160/160/128/0, "
            "e192_d192=192/192/192/0 "
            f"(default: {TOKENBENCH_RESOLUTION_RUNTIME_PRESET})."
        ),
    )
    parser.add_argument(
        "--inference_backend",
        type=str,
        default="auto",
        choices=EVAL_INFERENCE_BACKEND_CHOICES,
        help=(
            "Offline reconstruction inference backend. "
            "auto=batched dense UniAE runtime with sparse fallback, "
            "sparse=mainline sparse encode/decode, "
            "dense_varlen=dense runtime varlen backend, "
            "dense_batched=dense runtime batched backend "
            "(default: auto for UniAE, native runtime for other models)."
        ),
    )
    parser.add_argument(
        "--compile_dense_runtime",
        action="store_true",
        help=(
            "Compile UniAE dense_batched runtime encode/decode hot paths with torch.compile. "
            "This improves warm eval throughput but compile time is included in task wall-clock timing."
        ),
    )
    parser.add_argument(
        "--dense_runtime_compile_fullgraph",
        action="store_true",
        help="Request fullgraph=True for --compile_dense_runtime.",
    )
    parser.add_argument(
        "--dense_runtime_compile_target",
        type=str,
        default="all",
        choices=("all", "encoder", "decoder"),
        help=(
            "Dense runtime hot path(s) to compile when --compile_dense_runtime is set. "
            "all=compile encoder and decoder, encoder=compile encode_moments only, "
            "decoder=compile decode hot paths only."
        ),
    )
    # Optional arguments
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Directory to save evaluation results (default: checkpoint directory)",
    )
    parser.add_argument(
        "--use_ema",
        dest="use_ema",
        action="store_true",
        default=True,
        help="Use EMA weights from the checkpoint when available (default).",
    )
    parser.add_argument(
        "--use_regular_weights",
        dest="use_ema",
        action="store_false",
        help="Use regular checkpoint weights instead of EMA weights.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Per-rank batch size for evaluation (default: 16)",
    )
    parser.add_argument(
        "--davis_batch_size",
        type=int,
        default=None,
        help="Optional per-rank DAVIS batch size override (default: --batch_size).",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Per-rank number of data loading workers (default: 4)",
    )
    parser.add_argument(
        "--user",
        type=str,
        default=None,
        help="Username for tokenizer cache paths (default: auto-detected from repo/env).",
    )
    parser.add_argument(
        "--precision",
        type=str,
        default=None,
        choices=["bfloat16", "float16", "float32"],
        help=(
            "Compute precision (default: float32 with TF32 acceleration for UniAE, "
            "bfloat16 uses FP32 parameters/decoder residuals/output with BF16 autocast; "
            "bfloat16 for other tokenizer families)."
        ),
    )
    parser.add_argument(
        "--dcae_model_name",
        "--dc_ae_model_name",
        dest="dcae_model_name",
        type=str,
        default=None,
        help="DC-AE architecture key. Defaults to inferring from the checkpoint filename.",
    )
    parser.add_argument(
        "--h3_revision",
        type=str,
        default=MINIMAX_H3_DEFAULT_REVISION,
        help="Pinned Hugging Face revision for the MiniMax H3 repository.",
    )
    parser.add_argument(
        "--h3_vae_subfolder",
        type=str,
        default=MINIMAX_H3_DEFAULT_VAE_SUBFOLDER,
        help="MiniMax H3 VisualVAE component subfolder within the model repository.",
    )
    parser.add_argument(
        "--kvae_revision",
        type=str,
        default=KVAE_DEFAULT_REVISION,
        help="Pinned Hugging Face revision for KVAE-3D-2.0-t4s16.",
    )
    parser.add_argument(
        "--kvae_source_revision",
        type=str,
        default=KVAE_DEFAULT_SOURCE_REVISION,
        help="Pinned kandinskylab/kvae source revision expected in the internal tokenizer cache.",
    )
    parser.add_argument(
        "--kvae_patch_sha256",
        type=str,
        default=KVAE_DEFAULT_PATCH_SHA256,
        help="SHA-256 identity of the compatibility patch applied to the cached KVAE source.",
    )
    parser.add_argument(
        "--kvae_seg_len",
        type=int,
        choices=(4, 8, 16),
        default=16,
        help="KVAE causal temporal segment length (default: 16).",
    )
    parser.add_argument(
        "--max_batches",
        type=int,
        default=None,
        help="Maximum measured batches per evaluation (default: full dataset). Speed-only runs add one warmup batch.",
    )
    parser.add_argument(
        "--tokenbench_speed_only",
        action="store_true",
        help="Run TokenBench model-only throughput measurement without quality metrics.",
    )
    parser.add_argument(
        "--movirec_batch_size",
        type=int,
        default=1,
        help="Per-rank MoViRec batch size (default: 1).",
    )
    parser.add_argument(
        "--movirec_s3_credential",
        "--movirec_credential",
        dest="movirec_s3_credential",
        type=str,
        default=None,
        help=(
            "Path to PBSS credential file for MoViRec data/JEDi assets (default: credentials/team_gcs_cosmos.secret)."
        ),
    )
    parser.add_argument(
        "--movirec_verify_sha256",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Verify cached MoViRec videos and JEDi assets against sha256_manifest.json before scoring "
            "(default: enabled)."
        ),
    )
    parser.add_argument(
        "--coco_split",
        type=str,
        default="val",
        choices=["val", "test"],
        help="COCO split for retrieval evaluation (default: val)",
    )
    parser.add_argument(
        "--s3_credential",
        type=str,
        default=None,
        help="Path to S3/GCS credential file (default: credentials/gcp_training.secret)",
    )
    parser.add_argument(
        "--num_activitynet_videos",
        type=int,
        default=9999,
        help=(
            "Number of ActivityNet benchmark videos to evaluate globally for activitynet_framewise_psnr "
            "(default: 9999 = all selected videos). The fixed sorted subset is chosen first, then sharded "
            "across ranks deterministically."
        ),
    )
    parser.add_argument(
        "--activitynet_protocol",
        choices=ACTIVITYNET_PROTOCOL_CHOICES,
        default=ACTIVITYNET_PROTOCOL_ONLINE,
        help=(
            "ActivityNet input protocol. online_400f evaluates the same deterministic preprocessed 400-frame "
            "manifest used by S3/S4 online validation; long_1000f retains the legacy source-video frames 100:1100 "
            f"path (default: {ACTIVITYNET_PROTOCOL_ONLINE})."
        ),
    )
    parser.add_argument(
        "--activitynet_s3_credential",
        type=str,
        default=None,
        help=(f"Path to credential file for ActivityNet S3 access (default: {ACTIVITYNET_CREDENTIALS})."),
    )
    parser.add_argument(
        "--activitynet_save_videos",
        action="store_true",
        help="Save original/reconstructed MP4 pairs for activitynet_framewise_psnr under <output_dir>/activitynet_videos.",
    )
    parser.add_argument(
        "--activitynet_artifact_video_limit",
        type=int,
        default=2,
        help="Maximum number of ActivityNet original/reconstructed MP4 pairs to save (default: 2).",
    )
    parser.add_argument(
        "--reconstruction_artifact_image_limit",
        type=int,
        default=2,
        help="Maximum number of original/reconstructed PNG pairs to save per ImageNet or DAVIS task (default: 2).",
    )
    parser.add_argument(
        "--video_pad_frames",
        type=int,
        default=None,
        help=(
            "Boundary pad frames per side for UniAE video tasks. "
            f"Default is runtime-dependent; e160 default is {DEFAULT_VIDEO_PAD_FRAMES}. "
            "Each chunk is prepended/appended with this many repeated boundary frames before encoding. "
            "Set to 0 for no padding."
        ),
    )
    parser.add_argument(
        "--video_encode_chunk_size_before_padding",
        type=int,
        default=None,
        help=(
            "Content frames per chunk for UniAE video tasks before boundary padding "
            "Default is runtime-dependent; e160 default is "
            f"{DEFAULT_VIDEO_ENCODE_CHUNK_SIZE_BEFORE_PADDING}. "
            "video_pad_frames are added on each side before encoding so the encoder sees "
            "video_encode_chunk_size_before_padding + 2*video_pad_frames total frames "
            "(e.g. 158 + 2 = 160). "
            "This total must match fixed --video_runtime encoder presets. "
            "Set to 0 to infer the content size from the runtime after subtracting both boundaries."
        ),
    )
    parser.add_argument(
        "--video_pixel_trim",
        dest="video_pixel_trim",
        action="store_true",
        default=None,
        help=(
            f"Trim video padding in pixel space after decoding (default: {DEFAULT_VIDEO_PIXEL_TRIM}). "
            "When True, all latents are decoded and boundary frames are trimmed in pixel space "
            "(decoded[pad_frames:pad_frames+t_chunk]). "
            "When False, boundary latents are trimmed before decoding. "
            "Only applies when video_pad_frames > 0."
        ),
    )
    parser.add_argument(
        "--no_video_pixel_trim",
        dest="video_pixel_trim",
        action="store_false",
        help="Trim boundary latent tokens before decoding instead of trimming decoded pixel frames.",
    )
    args = parser.parse_args()
    video_padding_flag_provided = any(
        _cli_option_was_provided(option_name)
        for option_name in (
            "--video_pad_frames",
            "--video_encode_chunk_size_before_padding",
            "--video_pixel_trim",
            "--no_video_pixel_trim",
        )
    )
    weight_source_flag_provided = any(
        _cli_option_was_provided(option_name) for option_name in ("--use_ema", "--use_regular_weights")
    )

    if args.precision is None:
        args.precision = "float32" if args.recon_model == "uniae" else "bfloat16"

    if args.recon_model != "uniae" and args.inference_backend == "auto":
        args.inference_backend = "sparse"

    if args.recon_model == "uniae" and not args.config:
        parser.error("--config is required when --recon_model=uniae.")

    if args.recon_model == "wan2pt2":
        unsupported_tasks = sorted(set(args.tasks) - WAN_SUPPORTED_RECON_TASKS)
        if unsupported_tasks:
            parser.error(
                "Wan 2.2 offline evaluation only supports reconstruction tasks: "
                f"{sorted(WAN_SUPPORTED_RECON_TASKS)}. Unsupported: {unsupported_tasks}"
            )
        if args.inference_backend != "sparse":
            parser.error("--inference_backend is not applicable to --recon_model=wan2pt2.")
        if weight_source_flag_provided:
            parser.error("--use_ema/--use_regular_weights are only supported for --recon_model=uniae.")
        if args.video_runtime not in {TOKENBENCH_RESOLUTION_RUNTIME_PRESET, "config", "e160_d160"}:
            parser.error(
                "--video_runtime presets other than config/default are not supported for --recon_model=wan2pt2."
            )
        if video_padding_flag_provided:
            parser.error("--video_* boundary padding flags are only supported for --recon_model=uniae.")
        if (
            args.compile_dense_runtime
            or args.dense_runtime_compile_fullgraph
            or args.dense_runtime_compile_target != "all"
        ):
            parser.error("--compile_dense_runtime is only supported for --recon_model=uniae.")

    if args.recon_model == "dc_ae":
        unsupported_tasks = sorted(set(args.tasks) - DCAE_SUPPORTED_RECON_TASKS)
        if unsupported_tasks:
            parser.error(
                "DC-AE offline evaluation only supports reconstruction tasks: "
                f"{sorted(DCAE_SUPPORTED_RECON_TASKS)}. Unsupported: {unsupported_tasks}"
            )
        if args.inference_backend != "sparse":
            parser.error("--inference_backend is not applicable to --recon_model=dc_ae.")
        if weight_source_flag_provided:
            parser.error("--use_ema/--use_regular_weights are only supported for --recon_model=uniae.")
        if args.video_runtime not in {TOKENBENCH_RESOLUTION_RUNTIME_PRESET, "config", "e160_d160"}:
            parser.error("--video_runtime presets other than config/default are not supported for --recon_model=dc_ae.")
        if args.precision != "bfloat16":
            parser.error("--precision is fixed to bfloat16 for --recon_model=dc_ae.")
        if video_padding_flag_provided:
            parser.error("--video_* boundary padding flags are only supported for --recon_model=uniae.")
        if args.compile_dense_runtime or args.dense_runtime_compile_fullgraph:
            parser.error("--compile_dense_runtime is only supported for --recon_model=uniae.")

    if args.recon_model == "minimax_h3":
        unsupported_tasks = sorted(set(args.tasks) - MINIMAX_H3_SUPPORTED_RECON_TASKS)
        if unsupported_tasks:
            parser.error(
                "MiniMax H3 evaluation only supports reconstruction tasks: "
                f"{sorted(MINIMAX_H3_SUPPORTED_RECON_TASKS)}. Unsupported: {unsupported_tasks}"
            )
        if args.inference_backend != "sparse":
            parser.error(
                "--inference_backend only selects the UniAE runtime; --recon_model=minimax_h3 always uses "
                "H3's native dense implementation. Leave --inference_backend at its default ('sparse')."
            )
        if weight_source_flag_provided:
            parser.error("--use_ema/--use_regular_weights are only supported for --recon_model=uniae.")
        if args.video_runtime not in {TOKENBENCH_RESOLUTION_RUNTIME_PRESET, "config", "e160_d160"}:
            parser.error(
                "--video_runtime presets other than config/default are not supported for --recon_model=minimax_h3."
            )
        if args.precision != "bfloat16":
            parser.error("--precision is fixed to bfloat16 for --recon_model=minimax_h3.")
        if video_padding_flag_provided:
            parser.error("--video_* boundary padding flags are only supported for --recon_model=uniae.")
        if args.compile_dense_runtime or args.dense_runtime_compile_fullgraph:
            parser.error("--compile_dense_runtime is only supported for --recon_model=uniae.")

    if args.recon_model == "kvae":
        unsupported_tasks = sorted(set(args.tasks) - KVAE_SUPPORTED_RECON_TASKS)
        if unsupported_tasks:
            parser.error(
                "KVAE evaluation only supports image, TokenBench, and ActivityNet reconstruction tasks: "
                f"{sorted(KVAE_SUPPORTED_RECON_TASKS)}. Unsupported: {unsupported_tasks}"
            )
        if args.inference_backend != "sparse":
            parser.error(
                "--inference_backend only selects the UniAE runtime; --recon_model=kvae always uses "
                "KVAE's native dense implementation. Leave --inference_backend at its default ('sparse')."
            )
        if weight_source_flag_provided:
            parser.error("--use_ema/--use_regular_weights are only supported for --recon_model=uniae.")
        if args.video_runtime not in {TOKENBENCH_RESOLUTION_RUNTIME_PRESET, "config", "e160_d160"}:
            parser.error("--video_runtime presets other than config/default are not supported for --recon_model=kvae.")
        if args.precision != "bfloat16":
            parser.error("--precision is fixed to bfloat16 for --recon_model=kvae.")
        if video_padding_flag_provided:
            parser.error("--video_* boundary padding flags are only supported for --recon_model=uniae.")
        if args.compile_dense_runtime or args.dense_runtime_compile_fullgraph:
            parser.error("--compile_dense_runtime is only supported for --recon_model=uniae.")

    if args.dense_runtime_compile_fullgraph and not args.compile_dense_runtime:
        parser.error("--dense_runtime_compile_fullgraph requires --compile_dense_runtime.")
    if args.dense_runtime_compile_target != "all" and not args.compile_dense_runtime:
        parser.error("--dense_runtime_compile_target requires --compile_dense_runtime.")

    if args.compile_dense_runtime and args.inference_backend != "dense_batched":
        parser.error("--compile_dense_runtime requires --inference_backend=dense_batched.")

    if args.video_runtime == TOKENBENCH_RESOLUTION_RUNTIME_PRESET and video_padding_flag_provided:
        parser.error(
            "--video_* boundary padding flags require a fixed --video_runtime; "
            f"{TOKENBENCH_RESOLUTION_RUNTIME_PRESET} uses per-resolution TokenBench defaults."
        )

    boundary_defaults = (
        {}
        if args.video_runtime == TOKENBENCH_RESOLUTION_RUNTIME_PRESET
        else get_tokenbench_boundary_padding_defaults(args.video_runtime)
    )
    if args.video_pad_frames is None:
        args.video_pad_frames = int(boundary_defaults.get("pad_frames", DEFAULT_VIDEO_PAD_FRAMES))
    if args.video_encode_chunk_size_before_padding is None:
        args.video_encode_chunk_size_before_padding = int(
            boundary_defaults.get(
                "encode_chunk_size_before_padding",
                DEFAULT_VIDEO_ENCODE_CHUNK_SIZE_BEFORE_PADDING,
            )
        )
    if args.video_pixel_trim is None:
        args.video_pixel_trim = bool(boundary_defaults.get("pixel_trim", DEFAULT_VIDEO_PIXEL_TRIM))

    if args.video_pad_frames < 0:
        parser.error("--video_pad_frames must be non-negative.")

    if args.video_encode_chunk_size_before_padding < 0:
        parser.error("--video_encode_chunk_size_before_padding must be non-negative.")

    if args.video_pad_frames > 0 and not args.video_pixel_trim and args.video_pad_frames % 4 != 0:
        parser.error("--video_pad_frames must be divisible by 4 when --no_video_pixel_trim is used.")

    if (
        args.video_pad_frames > 0
        and args.video_encode_chunk_size_before_padding > 0
        and (args.video_encode_chunk_size_before_padding + 2 * args.video_pad_frames) % 4 != 0
    ):
        parser.error("--video_encode_chunk_size_before_padding + 2 * --video_pad_frames must be divisible by 4.")

    runtime_settings = (
        None
        if args.video_runtime == TOKENBENCH_RESOLUTION_RUNTIME_PRESET
        else TOKENBENCH_RUNTIME_PRESETS[args.video_runtime]
    )
    if (
        args.recon_model == "uniae"
        and runtime_settings is not None
        and args.video_pad_frames > 0
        and args.video_encode_chunk_size_before_padding > 0
    ):
        padded_chunk_frames = args.video_encode_chunk_size_before_padding + 2 * args.video_pad_frames
        encoder_batch_frames = int(runtime_settings["encoder_batch_frames"])
        if padded_chunk_frames != encoder_batch_frames:
            parser.error(
                "--video_encode_chunk_size_before_padding + 2 * --video_pad_frames must match "
                f"--video_runtime={args.video_runtime} encoder_batch_frames={encoder_batch_frames}; "
                f"got {padded_chunk_frames}."
            )

    if args.movirec_batch_size <= 0:
        parser.error("--movirec_batch_size must be positive.")
    if args.batch_size <= 0:
        parser.error("--batch_size must be positive.")
    if args.davis_batch_size is not None and args.davis_batch_size <= 0:
        parser.error("--davis_batch_size must be positive when provided.")
    if args.num_workers < 0:
        parser.error("--num_workers must be non-negative.")
    if args.max_batches is not None and args.max_batches <= 0:
        parser.error("--max_batches must be positive when provided.")
    if args.num_activitynet_videos <= 0:
        parser.error("--num_activitynet_videos must be positive.")
    if args.activitynet_artifact_video_limit < 0:
        parser.error("--activitynet_artifact_video_limit must be non-negative.")
    if args.reconstruction_artifact_image_limit < 0:
        parser.error("--reconstruction_artifact_image_limit must be non-negative.")
    if args.tokenbench_speed_only and len(args.tasks) != 1:
        parser.error("--tokenbench_speed_only requires exactly one TokenBench task.")
    if args.tokenbench_speed_only and not is_tokenbench_eval_task(args.tasks[0]):
        parser.error("--tokenbench_speed_only requires a TokenBench task.")

    return args


def init_distributed(timeout_seconds: int | None = None) -> tuple[int, int, bool]:
    """Initialize distributed training.

    Args:
        timeout_seconds: Optional process-group collective timeout in seconds.

    Returns:
        Tuple of (rank, world_size, is_distributed)
    """
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))

        torch.cuda.set_device(local_rank)
        timeout = timedelta(seconds=timeout_seconds) if timeout_seconds is not None else None
        if timeout is None:
            dist.init_process_group(backend="nccl")
        else:
            dist.init_process_group(backend="nccl", timeout=timeout)

        return rank, world_size, True
    else:
        return 0, 1, False


def validate_tokenbench_speed_world_size(*, speed_only: bool, world_size: int) -> None:
    """Require one rank so the fixed warmup excludes exactly one global video."""
    if speed_only and world_size != 1:
        raise ValueError(f"--tokenbench_speed_only requires exactly one GPU; got world_size={world_size}.")


def main() -> None:
    """Main evaluation function."""
    args = parse_args()
    requested_tasks = normalize_requested_tasks(args.tasks)
    task_set = set(requested_tasks)
    tokenbench_requested_tasks = [task for task in requested_tasks if is_tokenbench_eval_task(task)]

    # Setup environment
    setup_environment(args.user)

    # Initialize distributed
    rank, world_size, is_distributed = init_distributed()
    validate_tokenbench_speed_world_size(speed_only=args.tokenbench_speed_only, world_size=world_size)
    device = torch.device("cuda")

    if rank == 0:
        logging.info(f"Running evaluation on {world_size} GPU(s)")

    if rank == 0:
        logging.info(f"Evaluation tasks: {requested_tasks}")
        if args.recon_model == "uniae":
            logging.info(f"Requested offline reconstruction inference backend: {args.inference_backend}")
            if args.compile_dense_runtime:
                logging.info(
                    "Compiling UniAE dense runtime hot paths "
                    f"(target={args.dense_runtime_compile_target}, "
                    f"fullgraph={args.dense_runtime_compile_fullgraph})"
                )
        elif args.recon_model == "wan2pt2":
            logging.info("Offline reconstruction inference backend: wan_native_dense")
        elif args.recon_model == "dc_ae":
            logging.info("Offline reconstruction inference backend: dc_ae_native_dense")
        elif args.recon_model == "minimax_h3":
            logging.info("Offline reconstruction inference backend: minimax_h3_native_dense")
        elif args.recon_model == "kvae":
            logging.info("Offline reconstruction inference backend: kvae_native_dense")
        else:
            raise ValueError(f"Unsupported reconstruction model: {args.recon_model}")
        logging.info(f"Offline reconstruction model: {args.recon_model}")
        if args.recon_model == "uniae" and tokenbench_requested_tasks:
            if args.video_runtime == TOKENBENCH_RESOLUTION_RUNTIME_PRESET:
                runtime_summary = {
                    task: get_tokenbench_runtime_preset_for_task(task, args.video_runtime)
                    for task in tokenbench_requested_tasks
                }
                boundary_summary = {
                    task: _resolve_tokenbench_boundary_settings(args, task) for task in tokenbench_requested_tasks
                }
                logging.info(f"UniAE TokenBench runtime presets: {runtime_summary}")
                logging.info(f"UniAE TokenBench boundary padding: {boundary_summary}")
            elif args.video_pad_frames > 0:
                logging.info(
                    "UniAE TokenBench boundary padding: "
                    f"chunk={args.video_encode_chunk_size_before_padding or 'runtime-default'} content frames, "
                    f"pad={args.video_pad_frames} repeated frames per side, "
                    f"pixel_trim={args.video_pixel_trim}"
                )
            else:
                logging.info("UniAE TokenBench boundary padding: disabled")
        if (
            args.recon_model == "uniae"
            and not tokenbench_requested_tasks
            and {
                "activitynet_framewise_psnr",
                "rec_movirec_fps15_256p",
            }
            & task_set
        ):
            if "activitynet_framewise_psnr" in task_set:
                activitynet_boundary_settings = _resolve_activitynet_boundary_settings(args)
                logging.info(
                    "UniAE ActivityNet boundary padding: "
                    f"chunk={activitynet_boundary_settings['encode_chunk_size_before_padding']} content frames, "
                    f"pad={activitynet_boundary_settings['pad_frames']} repeated frames per side, "
                    f"pixel_trim={activitynet_boundary_settings['pixel_trim']}"
                )
            if "rec_movirec_fps15_256p" in task_set:
                if args.video_pad_frames > 0:
                    logging.info(
                        "UniAE MoViRec boundary padding: "
                        f"chunk={args.video_encode_chunk_size_before_padding or 'runtime-default'} content frames, "
                        f"pad={args.video_pad_frames} repeated frames per side, "
                        f"pixel_trim={args.video_pixel_trim}"
                    )
                else:
                    logging.info("UniAE MoViRec boundary padding: disabled")
        if _FID_EVALUATION_TASKS & task_set:
            fid_weights_path = os.environ.get("TOKENIZER_FID_WEIGHTS_PATH")
            if fid_weights_path:
                logging.info(f"Using FID Inception weights: {fid_weights_path}")
            else:
                logging.info("Using default torch-fidelity FID weight resolution")

    evaluation_provenance = _coordinated_capture_evaluation_provenance(
        args,
        rank=rank,
        is_distributed=is_distributed,
        device=device,
    )

    if args.recon_model == "uniae":
        # Load model from a legacy checkpoint file or a local/remote DCP directory.
        model, _ = load_uniae_model(
            config_path=args.config,
            checkpoint_path=args.checkpoint,
            use_ema=args.use_ema,
            precision=args.precision,
            device=device,
            rank=rank,
            s3_credential=args.s3_credential,
        )
    elif args.recon_model == "wan2pt2":
        model = load_wan2pt2_runner(
            checkpoint_path=args.checkpoint,
            precision=args.precision,
            device=device,
            s3_credential=args.s3_credential,
            rank=rank,
        )
    elif args.recon_model == "dc_ae":
        model = load_dc_ae_runner(
            checkpoint_path=args.checkpoint,
            device=device,
            s3_credential=args.s3_credential,
            rank=rank,
            model_name=args.dcae_model_name,
        )
    elif args.recon_model == "minimax_h3":
        model = load_minimax_h3_runner(
            checkpoint_path=args.checkpoint,
            precision=args.precision,
            device=device,
            revision=args.h3_revision,
            vae_subfolder=args.h3_vae_subfolder,
        )
    elif args.recon_model == "kvae":
        model = load_kvae_runner(
            checkpoint_path=args.checkpoint,
            precision=args.precision,
            device=device,
            revision=args.kvae_revision,
            source_revision=args.kvae_source_revision,
            patch_sha256=args.kvae_patch_sha256,
            seg_len=args.kvae_seg_len,
        )
    else:
        raise ValueError(f"Unsupported reconstruction model: {args.recon_model}")

    semantic_text_encoder_sha256: str | None = None
    semantic_text_encoder_sha256_by_rank: list[str] = []
    if OFFLINE_SEMANTIC_TASKS.intersection(task_set):
        if args.recon_model != "uniae":
            raise ValueError("Offline semantic tasks require the UniAE model family.")
        semantic_text_encoder_sha256, semantic_text_encoder_sha256_by_rank = _coordinated_prepare_semantic_text_encoder(
            model,
            device,
            rank=rank,
            is_distributed=is_distributed,
        )
        evaluation_provenance["semantic_text_encoder_state"] = {
            "sha256": semantic_text_encoder_sha256,
            "sha256_by_rank": semantic_text_encoder_sha256_by_rank,
        }

    loaded_model_sha256, loaded_model_sha256_by_rank = _coordinated_validate_loaded_model_state(
        model,
        rank=rank,
        is_distributed=is_distributed,
    )
    runtime_identity = _resolve_evaluation_runtime_identity(args, device=device, world_size=world_size)
    evaluation_id, evaluation_request = _coordinated_build_evaluation_identity(
        args,
        requested_tasks,
        provenance=evaluation_provenance,
        runtime=runtime_identity,
        rank=rank,
        is_distributed=is_distributed,
        device=device,
    )

    requested_inference_backend = args.inference_backend
    resolved_inference_backends: dict[str, str] = {}

    # Create dataloaders
    dataloaders = create_eval_dataloaders(
        batch_size=args.batch_size,
        davis_batch_size=args.davis_batch_size,
        num_workers=args.num_workers,
        tasks=task_set,
        coco_split=args.coco_split,
        recon_model=args.recon_model,
    )
    sample_trackers: dict[str, ExecutedKeyTrackingDataloader] = {}
    protocol_expected_sample_counts: dict[str, int] = {}
    static_keyed_dataloaders = {
        "und_imagenet": "imagenet_zeroshot",
        "und_coco_retrieval": "coco_retrieval",
        "rec_imagenet_256": "imagenet_rec",
        **{task: task for task in DAVIS_RECON_TASK_TO_IMAGE_SIZE},
    }
    for task, dataloader_key in static_keyed_dataloaders.items():
        if task not in task_set:
            continue
        tracker = ExecutedKeyTrackingDataloader(dataloaders[dataloader_key])
        dataloaders[dataloader_key] = tracker
        sample_trackers[task] = tracker
        static_count = _static_protocol_sample_count(task, args.coco_split)
        protocol_expected_sample_counts[task] = (
            static_count if static_count is not None else _map_style_protocol_sample_count(task, tracker.dataloader)
        )

    # Run evaluations
    all_results: dict[str, object] = {}
    all_results["sample_manifests"] = {}
    all_results["dataset_identities"] = {}
    all_results["recon_model"] = args.recon_model
    if args.recon_model == "uniae":
        all_results["inference_backend"] = requested_inference_backend
        all_results["inference_backend_requested"] = requested_inference_backend
    elif args.recon_model == "wan2pt2":
        all_results["inference_backend"] = "wan_native_dense"
    elif args.recon_model == "dc_ae":
        all_results["inference_backend"] = "dc_ae_native_dense"
        all_results["dcae_model_name"] = getattr(model, "model_name", args.dcae_model_name)
    elif args.recon_model == "minimax_h3":
        all_results["inference_backend"] = "minimax_h3_native_dense"
        all_results["h3_revision"] = args.h3_revision
        all_results["h3_vae_subfolder"] = args.h3_vae_subfolder
    elif args.recon_model == "kvae":
        all_results["inference_backend"] = "kvae_native_dense"
        all_results["kvae_revision"] = args.kvae_revision
        all_results["kvae_source_revision"] = args.kvae_source_revision
        all_results["kvae_patch_sha256"] = args.kvae_patch_sha256
        all_results["kvae_seg_len"] = args.kvae_seg_len
    else:
        raise ValueError(f"Unsupported reconstruction model: {args.recon_model}")
    all_results["checkpoint_path"] = args.checkpoint_source or args.checkpoint
    all_results["checkpoint_identity"] = evaluation_provenance["checkpoint_identity"]
    all_results["checkpoint_loaded_state_sha256"] = loaded_model_sha256
    all_results["checkpoint_loaded_state_sha256_by_rank"] = loaded_model_sha256_by_rank
    all_results["semantic_dependency_identities"] = evaluation_provenance["semantic_dependency_identities"]
    if semantic_text_encoder_sha256 is not None:
        all_results["semantic_text_encoder_state_sha256"] = semantic_text_encoder_sha256
        all_results["semantic_text_encoder_state_sha256_by_rank"] = semantic_text_encoder_sha256_by_rank
    all_results["coco_split"] = args.coco_split
    all_results["precision"] = args.precision
    all_results["parameter_precision"] = "float32" if args.recon_model == "uniae" else args.precision
    if args.recon_model == "uniae":
        all_results["decoder_residual_precision"] = "float32" if args.precision == "bfloat16" else args.precision
        all_results["decoder_output_precision"] = "float32" if args.precision == "bfloat16" else args.precision
    all_results["tf32_enabled"] = runtime_identity["tf32_enabled"]
    all_results["gpu_type"] = runtime_identity["gpu_type"]
    all_results["gpu_count"] = runtime_identity["world_size"]
    if args.recon_model == "uniae":
        all_results["use_ema"] = args.use_ema
        all_results["checkpoint_weights_requested"] = "ema" if args.use_ema else "regular"
        all_results["checkpoint_weights_loaded"] = getattr(
            model,
            OFFLINE_EVAL_WEIGHTS_SOURCE_ATTRIBUTE,
            all_results["checkpoint_weights_requested"],
        )
        all_results["compile_dense_runtime"] = args.compile_dense_runtime
        all_results["dense_runtime_compile_fullgraph"] = args.dense_runtime_compile_fullgraph
        all_results["dense_runtime_compile_target"] = args.dense_runtime_compile_target
    if tokenbench_requested_tasks:
        tokenbench_runtime_presets: dict[str, str] = {}
        tokenbench_boundary_padding: dict[str, dict[str, int | bool | str]] = {}
        for task in tokenbench_requested_tasks:
            resolution_label = task.rsplit("_", 1)[-1]
            if args.recon_model == "uniae":
                runtime_preset = get_tokenbench_runtime_preset_for_task(task, args.video_runtime)
                boundary_settings = _resolve_tokenbench_boundary_settings(args, task)
            else:
                runtime_preset, boundary_settings = get_tokenbench_reportable_runtime_contract(
                    args.recon_model,
                    resolution_label,
                )
            tokenbench_runtime_presets[task] = runtime_preset
            tokenbench_boundary_padding[task] = boundary_settings
        all_results["tokenbench_runtime_presets"] = tokenbench_runtime_presets
        all_results["tokenbench_boundary_padding"] = tokenbench_boundary_padding
    if args.recon_model == "uniae" and any(
        is_tokenbench_eval_task(task) or task in {"activitynet_framewise_psnr", "rec_movirec_fps15_256p"}
        for task in requested_tasks
    ):
        all_results["video_runtime_preset"] = args.video_runtime
        if args.video_runtime == TOKENBENCH_RESOLUTION_RUNTIME_PRESET:
            non_tokenbench_runtime_presets: dict[str, str] = {}
            if "activitynet_framewise_psnr" in task_set:
                non_tokenbench_runtime_presets["activitynet_framewise_psnr"] = (
                    "e16_d16" if args.activitynet_protocol == ACTIVITYNET_PROTOCOL_ONLINE else "e160_d160"
                )
            if "rec_movirec_fps15_256p" in task_set:
                non_tokenbench_runtime_presets["rec_movirec_fps15_256p"] = "e160_d160"
            if non_tokenbench_runtime_presets:
                all_results["non_tokenbench_video_runtime_presets"] = non_tokenbench_runtime_presets
        if args.video_runtime != TOKENBENCH_RESOLUTION_RUNTIME_PRESET or "rec_movirec_fps15_256p" in task_set:
            all_results["video_pad_frames"] = args.video_pad_frames
            all_results["video_encode_chunk_size_before_padding"] = args.video_encode_chunk_size_before_padding
            all_results["video_pixel_trim"] = args.video_pixel_trim
        if "activitynet_framewise_psnr" in task_set:
            all_results["activitynet_boundary_padding"] = _resolve_activitynet_boundary_settings(args)
    if "activitynet_framewise_psnr" in task_set:
        activitynet_uses_online_protocol = args.activitynet_protocol == ACTIVITYNET_PROTOCOL_ONLINE
        all_results["activitynet_protocol"] = args.activitynet_protocol
        all_results["activitynet_num_videos_requested"] = args.num_activitynet_videos
        all_results["activitynet_input"] = {
            "manifest_key": ACTIVITYNET_ONLINE_MANIFEST_KEY if activitynet_uses_online_protocol else None,
            "preprocessed_input": activitynet_uses_online_protocol,
            "start_frame": 0 if activitynet_uses_online_protocol else ACTIVITYNET_START_FRAME,
            "process_frames": (
                ACTIVITYNET_ONLINE_PROCESS_FRAMES if activitynet_uses_online_protocol else ACTIVITYNET_PROCESS_FRAMES
            ),
        }
    for task in requested_tasks:
        if is_distributed and not (task == "activitynet_framewise_psnr" and args.output_dir):
            dist.barrier()
        if task == "und_imagenet":
            if rank == 0:
                logging.info("Running ImageNet zero-shot evaluation...")
            results = _run_with_model_compute_precision(
                model,
                evaluate_imagenet_zeroshot,
                model=model,
                dataloader=dataloaders["imagenet_zeroshot"],
                device=device,
                max_batches=args.max_batches,
                rank=rank,
                world_size=world_size,
                precision=args.precision,
            )
        elif task == "und_coco_retrieval":
            if rank == 0:
                logging.info("Running COCO retrieval evaluation...")
            results = _run_with_model_compute_precision(
                model,
                evaluate_coco_retrieval,
                model=model,
                dataloader=dataloaders["coco_retrieval"],
                device=device,
                max_batches=args.max_batches,
                rank=rank,
                world_size=world_size,
                precision=args.precision,
            )
        elif task == "rec_imagenet_256":
            if rank == 0:
                logging.info("Running ImageNet reconstruction evaluation (PSNR, SSIM, LPIPS, FID)...")
            if args.recon_model in {"wan2pt2", "minimax_h3", "kvae"}:
                reconstruction_results = _run_with_model_compute_precision(
                    model,
                    evaluate_reconstruction_wan2pt2,
                    model=model,
                    dataloader=dataloaders["imagenet_rec"],
                    device=device,
                    max_batches=args.max_batches,
                    rank=rank,
                    world_size=world_size,
                    precision=args.precision,
                    output_dir=args.output_dir,
                    artifact_task=task,
                    artifact_image_limit=args.reconstruction_artifact_image_limit,
                )
            elif args.recon_model == "dc_ae":
                reconstruction_results = _run_with_model_compute_precision(
                    model,
                    evaluate_reconstruction_dc_ae,
                    model=model,
                    dataloader=dataloaders["imagenet_rec"],
                    device=device,
                    max_batches=args.max_batches,
                    rank=rank,
                    world_size=world_size,
                    precision=args.precision,
                )
            else:
                task_inference_backend = _resolve_task_inference_backend(
                    model=model,
                    requested_backend=requested_inference_backend,
                    task=task,
                    resolved_backends=resolved_inference_backends,
                    rank=rank,
                )
                reconstruction_results = _run_with_model_compute_precision(
                    model,
                    evaluate_reconstruction,
                    model=model,
                    dataloader=dataloaders["imagenet_rec"],
                    device=device,
                    max_batches=args.max_batches,
                    rank=rank,
                    world_size=world_size,
                    inference_backend=task_inference_backend,
                    compile_dense_runtime=args.compile_dense_runtime,
                    dense_runtime_compile_fullgraph=args.dense_runtime_compile_fullgraph,
                    dense_runtime_compile_target=args.dense_runtime_compile_target,
                    precision=args.precision,
                    output_dir=args.output_dir,
                    artifact_task=task,
                    artifact_image_limit=args.reconstruction_artifact_image_limit,
                )
            results = namespace_reconstruction_results(task, reconstruction_results)
        elif task in DAVIS_RECON_TASK_TO_IMAGE_SIZE:
            metric_resize_target = get_image_reconstruction_metric_resize_target(task)
            if rank == 0:
                logging.info(
                    "Running DAVIS reconstruction evaluation (PSNR, SSIM, LPIPS, FID) at native loader resolution..."
                )
            if args.recon_model in {"wan2pt2", "minimax_h3", "kvae"}:
                reconstruction_results = _run_with_model_compute_precision(
                    model,
                    evaluate_reconstruction_wan2pt2,
                    model=model,
                    dataloader=dataloaders[task],
                    device=device,
                    max_batches=args.max_batches,
                    rank=rank,
                    world_size=world_size,
                    resize_target_length=metric_resize_target,
                    precision=args.precision,
                    output_dir=args.output_dir,
                    artifact_task=task,
                    artifact_image_limit=args.reconstruction_artifact_image_limit,
                )
            elif args.recon_model == "dc_ae":
                reconstruction_results = _run_with_model_compute_precision(
                    model,
                    evaluate_reconstruction_dc_ae,
                    model=model,
                    dataloader=dataloaders[task],
                    device=device,
                    max_batches=args.max_batches,
                    rank=rank,
                    world_size=world_size,
                    resize_target_length=metric_resize_target,
                    precision=args.precision,
                )
            else:
                task_inference_backend = _resolve_task_inference_backend(
                    model=model,
                    requested_backend=requested_inference_backend,
                    task=task,
                    resolved_backends=resolved_inference_backends,
                    rank=rank,
                )
                reconstruction_results = _run_with_model_compute_precision(
                    model,
                    evaluate_reconstruction,
                    model=model,
                    dataloader=dataloaders[task],
                    device=device,
                    max_batches=args.max_batches,
                    rank=rank,
                    world_size=world_size,
                    resize_target_length=metric_resize_target,
                    inference_backend=task_inference_backend,
                    compile_dense_runtime=args.compile_dense_runtime,
                    dense_runtime_compile_fullgraph=args.dense_runtime_compile_fullgraph,
                    dense_runtime_compile_target=args.dense_runtime_compile_target,
                    precision=args.precision,
                    output_dir=args.output_dir,
                    artifact_task=task,
                    artifact_image_limit=args.reconstruction_artifact_image_limit,
                )
            results = namespace_reconstruction_results(task, reconstruction_results)
        elif is_tokenbench_eval_task(task):
            dataset_name = get_tokenbench_dataset_for_task(task)
            tokenbench_runtime_preset = get_tokenbench_runtime_preset_for_task(task, args.video_runtime)
            tokenbench_boundary_settings = _resolve_tokenbench_boundary_settings(args, task)
            original_runtime_settings = (
                capture_tokenbench_runtime_settings(model) if args.recon_model == "uniae" else None
            )
            runtime_override_settings = (
                get_tokenbench_runtime_settings(tokenbench_runtime_preset) if args.recon_model == "uniae" else None
            )
            if rank == 0:
                logging.info(f"Running TokenBench evaluation ({dataset_name}) on full videos...")
                if args.recon_model == "wan2pt2":
                    logging.info("Using native Wan 2.2 runtime settings.")
                elif args.recon_model == "dc_ae":
                    logging.info("Using native DC-AE runtime settings.")
                elif args.recon_model == "minimax_h3":
                    logging.info("Using native MiniMax H3 VisualVAE runtime settings.")
                elif args.recon_model == "kvae":
                    logging.info("Using native KVAE causal segmented runtime settings.")
                elif runtime_override_settings is None:
                    logging.info("Using video runtime preset: config")
                else:
                    logging.info(f"Using video runtime preset {tokenbench_runtime_preset}: {runtime_override_settings}")
                    logging.info(f"Using TokenBench boundary settings: {tokenbench_boundary_settings}")
            from cosmos_framework.configs.base.experiment.tokenizer.visual.base.data import (
                VIDEO_PATCH_SIZE,
            )
            from cosmos_framework.data.tokenizer.visual.dataset_provider import SparseDatasetConfig
            from cosmos_framework.data.tokenizer.visual.tokenbench import get_tokenbench_dataloader

            tokenbench_config = SparseDatasetConfig(
                patch_size=tuple(VIDEO_PATCH_SIZE),
                size_factor=16,
            )
            tokenbench_total_batches = get_tokenbench_total_batches(args.max_batches, args.tokenbench_speed_only)
            try:
                maybe_apply_restorable_tokenbench_runtime_override(
                    model=model,
                    original_runtime_settings=original_runtime_settings,
                    runtime_override_settings=runtime_override_settings,
                )
                tokenbench_inference_backend = (
                    _resolve_task_inference_backend(
                        model=model,
                        requested_backend=requested_inference_backend,
                        task=task,
                        resolved_backends=resolved_inference_backends,
                        rank=rank,
                    )
                    if args.recon_model == "uniae"
                    else args.inference_backend
                )
                if args.recon_model in {"wan2pt2", "minimax_h3", "kvae"}:
                    from cosmos_framework.data.tokenizer.visual.tokenbench import (
                        get_tokenbench_dense_dataloader,
                    )

                    tokenbench_dataloader = get_tokenbench_dense_dataloader(
                        dataset_name=dataset_name,
                        batch_size=1,
                        num_workers=args.num_workers,
                        config=tokenbench_config,
                        temporal_window=None,
                        limit=tokenbench_total_batches,
                    )
                    tokenbench_tracker = ExecutedKeyTrackingDataloader(
                        tokenbench_dataloader,
                        skip_first_batches=1 if args.tokenbench_speed_only else 0,
                        track_temporal_frames=True,
                    )
                    sample_trackers[task] = tokenbench_tracker
                    protocol_expected_sample_counts[task] = _map_style_protocol_sample_count(
                        task,
                        tokenbench_dataloader,
                    )
                    tokenbench_results = _run_with_model_compute_precision(
                        model,
                        evaluate_tokenbench_wan2pt2,
                        model=model,
                        dataloader=tokenbench_tracker,
                        device=device,
                        max_batches=args.max_batches,
                        rank=rank,
                        world_size=world_size,
                        precision=args.precision,
                        speed_only=args.tokenbench_speed_only,
                    )
                elif args.recon_model == "dc_ae":
                    from cosmos_framework.data.tokenizer.visual.tokenbench import (
                        get_tokenbench_dense_dataloader,
                    )

                    tokenbench_dataloader = get_tokenbench_dense_dataloader(
                        dataset_name=dataset_name,
                        batch_size=1,
                        num_workers=args.num_workers,
                        config=tokenbench_config,
                        temporal_window=None,
                        limit=tokenbench_total_batches,
                    )
                    tokenbench_tracker = ExecutedKeyTrackingDataloader(
                        tokenbench_dataloader,
                        skip_first_batches=1 if args.tokenbench_speed_only else 0,
                        track_temporal_frames=True,
                    )
                    sample_trackers[task] = tokenbench_tracker
                    protocol_expected_sample_counts[task] = _map_style_protocol_sample_count(
                        task,
                        tokenbench_dataloader,
                    )
                    tokenbench_results = _run_with_model_compute_precision(
                        model,
                        evaluate_tokenbench_dc_ae,
                        model=model,
                        dataloader=tokenbench_tracker,
                        device=device,
                        max_batches=args.max_batches,
                        rank=rank,
                        world_size=world_size,
                        precision=args.precision,
                        speed_only=args.tokenbench_speed_only,
                    )
                else:
                    tokenbench_dataloader = get_tokenbench_dataloader(
                        dataset_name=dataset_name,
                        batch_size=1,
                        num_workers=args.num_workers,
                        config=tokenbench_config,
                        temporal_window=None,
                        limit=tokenbench_total_batches,
                    )
                    tokenbench_tracker = ExecutedKeyTrackingDataloader(
                        tokenbench_dataloader,
                        skip_first_batches=1 if args.tokenbench_speed_only else 0,
                        track_temporal_frames=True,
                    )
                    sample_trackers[task] = tokenbench_tracker
                    protocol_expected_sample_counts[task] = _map_style_protocol_sample_count(
                        task,
                        tokenbench_dataloader,
                    )
                    tokenbench_results = _run_with_model_compute_precision(
                        model,
                        evaluate_tokenbench,
                        model=model,
                        dataloader=tokenbench_tracker,
                        device=device,
                        max_batches=args.max_batches,
                        rank=rank,
                        world_size=world_size,
                        inference_backend=tokenbench_inference_backend,
                        pad_frames=int(tokenbench_boundary_settings["pad_frames"]),
                        encode_chunk_size_before_padding=int(
                            tokenbench_boundary_settings["encode_chunk_size_before_padding"]
                        ),
                        pixel_trim=bool(tokenbench_boundary_settings["pixel_trim"]),
                        compile_dense_runtime=args.compile_dense_runtime,
                        dense_runtime_compile_fullgraph=args.dense_runtime_compile_fullgraph,
                        dense_runtime_compile_target=args.dense_runtime_compile_target,
                        precision=args.precision,
                        speed_only=args.tokenbench_speed_only,
                    )
            finally:
                if original_runtime_settings is not None:
                    apply_tokenbench_runtime_settings(model, original_runtime_settings)
            results = namespace_tokenbench_results(task, tokenbench_results)
        elif task == "rec_movirec_fps15_256p":
            if rank == 0:
                logging.info("Running MoViRec reconstruction evaluation (JEDi V-JEPA Probe MSE)...")
            movirec_cache_dir = str(resolve_checkpoint_cache_root(args.user) / "movirec")
            movirec_jedi_cache_dir = str(resolve_checkpoint_cache_root(args.user) / "movirec" / "jedi_vjepa_h16")
            movirec_runtime_preset = (
                "e160_d160" if args.video_runtime == TOKENBENCH_RESOLUTION_RUNTIME_PRESET else args.video_runtime
            )
            movirec_original_runtime = (
                capture_tokenbench_runtime_settings(model) if args.recon_model == "uniae" else None
            )
            movirec_runtime_override = (
                get_tokenbench_runtime_settings(movirec_runtime_preset) if args.recon_model == "uniae" else None
            )
            if maybe_apply_restorable_tokenbench_runtime_override(
                model=model,
                original_runtime_settings=movirec_original_runtime,
                runtime_override_settings=movirec_runtime_override,
            ):
                if rank == 0:
                    logging.info(f"MoViRec video runtime preset {movirec_runtime_preset}: {movirec_runtime_override}")
            try:
                movirec_inference_backend = (
                    _resolve_task_inference_backend(
                        model=model,
                        requested_backend=requested_inference_backend,
                        task=task,
                        resolved_backends=resolved_inference_backends,
                        rank=rank,
                    )
                    if args.recon_model == "uniae"
                    else args.inference_backend
                )
                movirec_eval_kwargs = {
                    "model": model,
                    "device": device,
                    "cache_dir": movirec_cache_dir,
                    "jedi_cache_dir": movirec_jedi_cache_dir,
                    "batch_size": args.movirec_batch_size,
                    "num_workers": args.num_workers,
                    "max_batches": args.max_batches,
                    "rank": rank,
                    "world_size": world_size,
                    "precision": args.precision,
                    "s3_credential": args.movirec_s3_credential,
                    "verify_sha256": args.movirec_verify_sha256,
                }
                if args.recon_model in {"wan2pt2", "minimax_h3"}:
                    results = _run_with_model_compute_precision(
                        model,
                        evaluate_movirec_wan2pt2,
                        **movirec_eval_kwargs,
                    )
                else:
                    results = _run_with_model_compute_precision(
                        model,
                        evaluate_movirec_uniae,
                        inference_backend=movirec_inference_backend,
                        compile_dense_runtime=args.compile_dense_runtime,
                        dense_runtime_compile_fullgraph=args.dense_runtime_compile_fullgraph,
                        dense_runtime_compile_target=args.dense_runtime_compile_target,
                        pad_frames=args.video_pad_frames,
                        encode_chunk_size_before_padding=args.video_encode_chunk_size_before_padding,
                        pixel_trim=args.video_pixel_trim,
                        **movirec_eval_kwargs,
                    )
            finally:
                if movirec_original_runtime is not None:
                    apply_tokenbench_runtime_settings(model, movirec_original_runtime)
        elif task == "activitynet_framewise_psnr":
            activitynet_uses_online_protocol = args.activitynet_protocol == ACTIVITYNET_PROTOCOL_ONLINE
            if rank == 0:
                if activitynet_uses_online_protocol:
                    logging.info(
                        "Running ActivityNet frame-wise PSNR with the S3/S4 online 400-frame preprocessing protocol..."
                    )
                else:
                    activitynet_window_end = ACTIVITYNET_START_FRAME + ACTIVITYNET_PROCESS_FRAMES - 1
                    logging.info(
                        "Running ActivityNet frame-wise PSNR evaluation on long_activitynet benchmark "
                        f"(frames {ACTIVITYNET_START_FRAME}–{activitynet_window_end})..."
                    )
                if args.activitynet_save_videos:
                    logging.info(
                        "ActivityNet original/reconstruction videos will be saved under output_dir/activitynet_videos"
                    )
            activitynet_original_runtime = (
                capture_tokenbench_runtime_settings(model) if args.recon_model == "uniae" else None
            )
            activitynet_runtime_preset = (
                ("e16_d16" if activitynet_uses_online_protocol else "e160_d160")
                if args.video_runtime == TOKENBENCH_RESOLUTION_RUNTIME_PRESET
                else args.video_runtime
            )
            activitynet_runtime_override = (
                get_tokenbench_runtime_settings(activitynet_runtime_preset) if args.recon_model == "uniae" else None
            )
            activitynet_boundary_settings = _resolve_activitynet_boundary_settings(args)
            activitynet_cache_dir = (
                str(resolve_checkpoint_cache_root(args.user) / "activitynet_online_400f_v1")
                if activitynet_uses_online_protocol
                else None
            )
            if maybe_apply_restorable_tokenbench_runtime_override(
                model=model,
                original_runtime_settings=activitynet_original_runtime,
                runtime_override_settings=activitynet_runtime_override,
            ):
                if rank == 0:
                    logging.info(
                        f"ActivityNet video runtime preset {activitynet_runtime_preset}: {activitynet_runtime_override}"
                    )
            try:
                activitynet_inference_backend = (
                    _resolve_task_inference_backend(
                        model=model,
                        requested_backend=requested_inference_backend,
                        task=task,
                        resolved_backends=resolved_inference_backends,
                        rank=rank,
                    )
                    if args.recon_model == "uniae"
                    else args.inference_backend
                )
                results = _run_with_model_compute_precision(
                    model,
                    evaluate_activitynet_framewise_psnr,
                    model=model,
                    recon_model=args.recon_model,
                    device=device,
                    num_videos=args.num_activitynet_videos,
                    start_frame=0 if activitynet_uses_online_protocol else ACTIVITYNET_START_FRAME,
                    process_frames=(
                        ACTIVITYNET_ONLINE_PROCESS_FRAMES
                        if activitynet_uses_online_protocol
                        else ACTIVITYNET_PROCESS_FRAMES
                    ),
                    rank=rank,
                    world_size=world_size,
                    credential_path=args.activitynet_s3_credential,
                    output_dir=args.output_dir,
                    save_videos=args.activitynet_save_videos,
                    artifact_video_limit=args.activitynet_artifact_video_limit,
                    inference_backend=activitynet_inference_backend,
                    compile_dense_runtime=args.compile_dense_runtime,
                    dense_runtime_compile_fullgraph=args.dense_runtime_compile_fullgraph,
                    dense_runtime_compile_target=args.dense_runtime_compile_target,
                    precision=args.precision,
                    pad_frames=int(activitynet_boundary_settings["pad_frames"]),
                    encode_chunk_size_before_padding=int(
                        activitynet_boundary_settings["encode_chunk_size_before_padding"]
                    ),
                    pixel_trim=bool(activitynet_boundary_settings["pixel_trim"]),
                    compute_lpips_traces=True,
                    manifest_key=ACTIVITYNET_ONLINE_MANIFEST_KEY if activitynet_uses_online_protocol else None,
                    local_cache_dir=activitynet_cache_dir,
                    preprocessed_input=activitynet_uses_online_protocol,
                )
            finally:
                if activitynet_original_runtime is not None:
                    apply_tokenbench_runtime_settings(model, activitynet_original_runtime)
        else:
            raise ValueError(f"Unsupported evaluation task: {task}")

        if is_distributed and not (task == "activitynet_framewise_psnr" and args.output_dir):
            dist.barrier()
        all_results.update(results)
        sample_tracker = sample_trackers.get(task)
        if sample_tracker is not None:
            executed_keys = gather_executed_keys(sample_tracker, world_size)
            metric_sample_count = _task_result_sample_count(task, results)
            if metric_sample_count is None:
                raise RuntimeError(f"Task {task!r} has key tracking but no metric sample count.")
            protocol_expected_count = protocol_expected_sample_counts[task]
            task_is_partial = args.max_batches is not None or (
                is_tokenbench_eval_task(task) and args.tokenbench_speed_only
            )
            temporal_frame_counts_by_key = (
                gather_executed_temporal_frame_counts(sample_tracker, world_size)
                if is_tokenbench_eval_task(task)
                else None
            )
            sample_manifest = build_executed_sample_manifest(
                task,
                executed_keys,
                metric_sample_count if task_is_partial else protocol_expected_count,
                protocol_expected_sample_count=protocol_expected_count,
                temporal_frame_counts_by_key=temporal_frame_counts_by_key,
            )
            sample_manifests = all_results["sample_manifests"]
            if not isinstance(sample_manifests, dict):
                raise RuntimeError("Offline evaluation sample_manifests payload was overwritten.")
            sample_manifests[task] = sample_manifest
            dataset_identity = getattr(sample_tracker.dataloader, "evaluation_dataset_identity", None)
            if dataset_identity is not None:
                dataset_identities = all_results["dataset_identities"]
                if not isinstance(dataset_identities, dict):
                    raise RuntimeError("Offline evaluation dataset_identities payload was overwritten.")
                dataset_identities[task] = dataset_identity

    if args.recon_model == "uniae" and resolved_inference_backends:
        unique_resolved_backends = set(resolved_inference_backends.values())
        all_results["inference_backend"] = (
            next(iter(unique_resolved_backends)) if len(unique_resolved_backends) == 1 else "mixed"
        )
        all_results["inference_backend_by_task"] = resolved_inference_backends

    if semantic_text_encoder_sha256 is not None:
        final_semantic_sha256, final_semantic_sha256_by_rank = _coordinated_prepare_semantic_text_encoder(
            model,
            device,
            rank=rank,
            is_distributed=is_distributed,
        )
        if (
            final_semantic_sha256 != semantic_text_encoder_sha256
            or final_semantic_sha256_by_rank != semantic_text_encoder_sha256_by_rank
        ):
            raise RuntimeError("The semantic text-encoder tensor state changed during offline evaluation.")

    completion = _coordinated_validate_evaluation_results(
        all_results,
        requested_tasks,
        args,
        protocol_expected_sample_counts,
        rank=rank,
        is_distributed=is_distributed,
        device=device,
    )
    if rank == 0:
        all_results["completion"] = completion

    _coordinated_verify_evaluation_provenance_unchanged(
        args,
        evaluation_provenance,
        include_checkpoint=False,
        rank=rank,
        is_distributed=is_distributed,
        device=device,
    )

    # Print and save results
    if rank == 0:
        current_runtime_identity = _resolve_evaluation_runtime_identity(args, device=device, world_size=world_size)
        if current_runtime_identity != runtime_identity:
            raise RuntimeError("Evaluation runtime identity changed during execution; refusing to publish results.")
        all_results["evaluation_id"] = evaluation_id
        all_results["evaluation_request"] = evaluation_request
        all_results["tasks"] = requested_tasks
        print_results(all_results)

        # Save results
        if args.output_dir:
            output_dir = args.output_dir
        elif args.checkpoint.startswith("s3://"):
            # For S3 checkpoints, save results under local cache with experiment structure
            # e.g., s3://bucket/uniae/tok_experiments/exp_name/checkpoints/iter_X.pt
            import re

            cache_base = str(resolve_checkpoint_cache_root())
            s3_key = args.checkpoint.split("/", 3)[-1]  # everything after s3://bucket/
            match = re.search(
                r"(?:tok_experiments|video_experiments|textdec_experiments|image_experiments|omni_experiments)/(.*)",
                s3_key,
            )
            relative_path = match.group(1) if match else s3_key
            output_dir = os.path.join(cache_base, os.path.dirname(relative_path))
        else:
            output_dir = os.path.dirname(args.checkpoint)
        os.makedirs(output_dir, exist_ok=True)

        # Include checkpoint name in results filename (e.g., eval_results_iter_000035000.json)
        results_filename = get_eval_results_filename(
            checkpoint_path=args.checkpoint,
            recon_model=args.recon_model,
            evaluation_id=evaluation_id,
        )
        results_path = Path(output_dir) / results_filename
        _write_evaluation_results_atomic(results_path, all_results)
        logging.info(f"Results saved to {results_path}")

    # Cleanup
    if is_distributed:
        dist.destroy_process_group()


__all__ = [
    "ACTIVITYNET_PROTOCOL_CHOICES",
    "ACTIVITYNET_PROTOCOL_LONG",
    "ACTIVITYNET_PROTOCOL_ONLINE",
    "init_distributed",
    "main",
    "parse_args",
    "setup_environment",
]
