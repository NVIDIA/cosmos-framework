# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""CPU-only manifest helpers for Cosmos3 generation evaluation handoff."""

import json
import mimetypes
import re
import shlex
import shutil
import subprocess
import uuid
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

SCHEMA = "cosmos_generation_manifest_v1"
PUBLISHED_SCHEMA = "cosmos_generation_manifest_v2"
ARTIFACT_SCHEMA = "cosmos_generation_artifact_v1"
REDACTED = "<redacted>"
MEDIA_SUFFIXES = {".jpg", ".jpeg", ".mp4", ".png", ".webp"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
LEGACY_MEDIA_NAMES = ("vision_with_audio.mp4", "vision.mp4", "vision.jpg", "vision.jpeg", "vision.png", "vision.webp")
RUN_ID_FILENAME = ".cosmos_generation_run_id"
RUN_UID_FILENAME = ".cosmos_generation_run_uid"
_NAMESPACE = uuid.UUID("7f7e39e7-b2ff-49e5-8728-8e8a3fb0a8af")
_SECRET_KEY_RE = re.compile(
    r"(api[_-]?key|apikey|authorization|credential|password|passwd|secret|token"
    r"|signature|session|cookie|private[_-]?key|access[_-]?key)",
    re.IGNORECASE,
)
# Azure SAS query parameter; too short for substring matching without false positives.
_SECRET_QUERY_PARAMS = frozenset({"sig"})
_SAMPLER_FIELDS = (
    "num_steps",
    "guidance",
    "guidance_interval",
    "control_guidance",
    "control_guidance_interval",
    "shift",
    "sigma_max",
    "normalize_cfg",
    "autoregressive",
)
_VISION_CONFIG_FIELDS = (
    "model_mode",
    "resolution",
    "aspect_ratio",
    "fps",
    "num_frames",
    "transfer_resize_mode",
    "transfer_output_size",
)
_PROMPT_PROCESSING_FIELDS = (
    "prompt_upsampling",
    "prompt_upsampling_applied",
    "prompt_upsampler_variant",
    "prompt_upsampler_temperature",
    "prompt_upsampler_seed",
)
_BUILTIN_CHECKPOINT_RESOLVED_METADATA = {
    "Cosmos3-Nano": {
        "resolved_repo_id": "nvidia/Cosmos3-Nano",
        "resolved_revision": "",
        "resolved_subdirectory": "",
        "checkpoint_digest_type": "hf_revision",
        "resolver": "cosmos3_checkpoint_alias",
    },
    "Cosmos3-Super": {
        "resolved_repo_id": "nvidia/Cosmos3-Super",
        "resolved_revision": "",
        "resolved_subdirectory": "",
        "checkpoint_digest_type": "hf_revision",
        "resolver": "cosmos3_checkpoint_alias",
    },
}

Issue = dict[str, str]


def file_sha256(path: Path) -> str:
    """Return the SHA256 digest for a file."""
    digest = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_json(value: Any) -> str:
    """Return a deterministic JSON representation."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def stable_json_sha256(value: Any) -> str:
    """Return the SHA256 digest for a deterministic JSON representation."""
    return sha256(stable_json(value).encode("utf-8")).hexdigest()


def redact_secrets(value: Any) -> Any:
    """Redact likely secret values while preserving structure for traceability."""
    if isinstance(value, dict):
        redacted: dict[str, Any] = {}
        for key, item in value.items():
            key_str = str(key)
            if _SECRET_KEY_RE.search(key_str):
                redacted[key_str] = REDACTED
            else:
                redacted[key_str] = redact_secrets(item)
        return redacted
    if isinstance(value, list):
        return [redact_secrets(item) for item in value]
    if isinstance(value, str):
        return _redact_source_value(value)
    return value


def validate_jsonl(input_jsonl: Path) -> tuple[list[dict[str, Any]], list[Issue]]:
    """Load and validate the evaluation input JSONL contract."""
    samples: list[dict[str, Any]] = []
    issues: list[Issue] = []
    names: dict[str, int] = {}

    if not input_jsonl.is_file():
        return [], [_issue("error", "input_jsonl_missing", f"Input JSONL does not exist: {input_jsonl}")]

    for line_number, line in enumerate(input_jsonl.read_text().splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            row = json.loads(stripped)
        except json.JSONDecodeError as e:
            issues.append(_issue("error", "invalid_json", f"Line {line_number}: {e.msg}"))
            continue
        if not isinstance(row, dict):
            issues.append(_issue("error", "row_not_object", f"Line {line_number}: expected a JSON object"))
            continue

        name = row.get("name")
        if not isinstance(name, str) or not name:
            issues.append(_issue("error", "missing_name", f"Line {line_number}: required field 'name' is missing"))
        elif name in names:
            issues.append(
                _issue(
                    "error",
                    "duplicate_name",
                    f"Line {line_number}: duplicate name {name!r}; first seen on line {names[name]}",
                )
            )
        else:
            names[name] = line_number

        if _metadata_value(row, "case_id") is None:
            issues.append(_issue("warning", "missing_case_id", f"Line {line_number}: field 'case_id' is missing"))
        if _metadata_value(row, "sample_id") is None:
            issues.append(_issue("warning", "missing_sample_id", f"Line {line_number}: field 'sample_id' is missing"))
        if "model_mode" not in row:
            issues.append(_issue("warning", "missing_model_mode", f"Line {line_number}: field 'model_mode' is missing"))
        if "seed" not in row:
            issues.append(_issue("warning", "missing_seed", f"Line {line_number}: field 'seed' is missing"))

        samples.append(row)

    return samples, issues


def collect_generation_manifest(
    *,
    input_jsonl: Path,
    output_dir: Path,
    checkpoint_path: str,
    manifest_out: Path | None = None,
    manifest_id: str | None = None,
    generation_run_id: str | None = None,
    created_at: str | None = None,
    created_by: str | None = None,
    model_family: str = "Cosmos3",
    model_tier: str | None = None,
    model_variant: str | None = None,
    variant_tags: list[str] | None = None,
    checkpoint_hash: str | None = None,
    checkpoint_digest_type: str | None = None,
    checkpoint_source: str | None = None,
    checkpoint_provider: str | None = None,
    checkpoint_registry_name: str | None = None,
    checkpoint_revision: str | None = None,
    checkpoint_metadata: dict[str, Any] | None = None,
    base_checkpoint: str | None = None,
    base_checkpoint_digest: str | None = None,
    parent_checkpoint: str | None = None,
    parent_checkpoint_digest: str | None = None,
    training_method: str | None = None,
    training_config_uri: str | None = None,
    training_config_sha256: str | None = None,
    training_recipe_name: str | None = None,
    training_run_uri: str | None = None,
    training_dataset_manifest_uri: str | None = None,
    training_dataset_manifest_sha256: str | None = None,
    experiment_overrides: list[str] | None = None,
    code_repo: str | None = None,
    git_commit: str | None = None,
    container_image: str | None = None,
    scheduler: str | None = None,
    scheduler_job_id: str | None = None,
    command: str | None = None,
    generation_backend_type: str | None = None,
    generation_backend_metadata: dict[str, Any] | None = None,
    artifact_base_uri: str | None = None,
    output_root_uri: str | None = None,
    materialize_uuid_artifacts: bool = False,
    manifest_schema_version: int = 2,
) -> dict[str, Any]:
    """Collect a versioned generation manifest from existing Cosmos3 output folders."""
    if manifest_schema_version not in (1, 2):
        raise ValueError(f"Unsupported manifest_schema_version: {manifest_schema_version}")
    resolved_artifact_base_uri = _resolve_artifact_base_uri(
        artifact_base_uri=artifact_base_uri,
        output_root_uri=output_root_uri,
    )
    samples, issues = validate_jsonl(input_jsonl)
    _raise_if_errors(issues)

    input_hash = file_sha256(input_jsonl)
    resolved_checkpoint_metadata = _resolve_checkpoint_metadata(
        checkpoint_path=checkpoint_path,
        checkpoint_metadata=checkpoint_metadata,
    )
    local_checkpoint_hash = _maybe_hash_checkpoint(checkpoint_path)
    metadata_checkpoint_digest = _checkpoint_digest_from_metadata(resolved_checkpoint_metadata)
    resolved_checkpoint_hash = checkpoint_hash or local_checkpoint_hash or metadata_checkpoint_digest
    resolved_checkpoint_digest_type = checkpoint_digest_type or (
        "sha256"
        if local_checkpoint_hash
        else _checkpoint_digest_type_from_metadata(resolved_checkpoint_metadata) or "registry"
    )
    if resolved_checkpoint_hash is None:
        issues.append(
            _issue(
                "warning",
                "missing_checkpoint_hash",
                "checkpoint_hash was not provided and checkpoint_path does not resolve to a local file hash",
            )
        )
    if model_tier is None:
        issues.append(_issue("warning", "missing_model_tier", "model_tier was not provided"))
    if model_variant is None:
        issues.append(_issue("warning", "missing_model_variant", "model_variant was not provided"))

    # Reject ambiguous runs before writing run IDs or materializing UUID assets for earlier rows.
    sample_dirs = [
        _resolve_sample_dir(
            output_dir / row["name"], issues, sample_name=row["name"], num_outputs=row.get("num_outputs")
        )
        for row in samples
    ]
    run_id, run_id_source, run_uid, run_uid_source = _resolve_generation_run_identity(
        output_dir=output_dir,
        generation_run_id=generation_run_id,
        scheduler=scheduler,
        scheduler_job_id=scheduler_job_id,
        input_hash=input_hash,
    )
    manifest_uuid = manifest_id or _stable_uuid("manifest", SCHEMA, input_hash, run_uid, str(len(samples)))
    creation_time = created_at or datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    checkpoint_source_hint = checkpoint_source or _infer_checkpoint_source(checkpoint_path)
    resolved_checkpoint_revision = checkpoint_revision or _checkpoint_revision_from_metadata(
        resolved_checkpoint_metadata
    )
    checkpoint = _checkpoint_record(
        checkpoint_path=checkpoint_path,
        source_hint=checkpoint_source_hint,
        provider=checkpoint_provider,
        registry_name=checkpoint_registry_name,
        revision=resolved_checkpoint_revision,
        digest=resolved_checkpoint_hash,
        digest_type=resolved_checkpoint_digest_type if resolved_checkpoint_hash else None,
        metadata=resolved_checkpoint_metadata,
    )
    model_variant_key_payload = _model_variant_key_payload(
        model_family=model_family,
        model_tier=model_tier,
        checkpoint=checkpoint,
        base_checkpoint=base_checkpoint,
        base_checkpoint_digest=base_checkpoint_digest,
        parent_checkpoint=parent_checkpoint,
        parent_checkpoint_digest=parent_checkpoint_digest,
        training_method=training_method,
        training_config_uri=training_config_uri,
        training_config_sha256=training_config_sha256,
        training_recipe_name=training_recipe_name,
        training_run_uri=training_run_uri,
        training_dataset_manifest_uri=training_dataset_manifest_uri,
        training_dataset_manifest_sha256=training_dataset_manifest_sha256,
    )
    model_variant_key = _stable_key(model_variant_key_payload)
    generation_backend = _generation_backend_record(
        backend_type=generation_backend_type,
        metadata=generation_backend_metadata,
    )

    artifacts: list[dict[str, Any]] = []
    for index, row in enumerate(samples):
        artifact, artifact_issues = _collect_artifact(
            sample_dir=sample_dirs[index],
            row=row,
            index=index,
            output_dir=output_dir,
            artifact_base_uri=resolved_artifact_base_uri,
            generation_run_id=run_id,
            generation_run_uid=run_uid,
            manifest_id=manifest_uuid,
            materialize_uuid_artifacts=materialize_uuid_artifacts,
            experiment_overrides=experiment_overrides,
            generation_backend=generation_backend,
        )
        artifacts.append(artifact)
        issues.extend(artifact_issues)

    manifest = {
        "schema": SCHEMA,
        "schema_version": 1,
        "manifest_id": manifest_uuid,
        "created_at": creation_time,
        "created_by": created_by,
        "input": {
            "jsonl_path": str(input_jsonl),
            "jsonl_sha256": input_hash,
            "sample_count": len(samples),
        },
        "run": {
            "generation_run_id": run_id,
            "generation_run_id_source": run_id_source,
            "generation_run_uid": run_uid,
            "generation_run_uid_source": run_uid_source,
            "output_dir": str(output_dir),
            "artifact_base_uri": resolved_artifact_base_uri,
            "code_repo": code_repo,
            "git_commit": git_commit,
            "container_image": container_image,
            "scheduler": scheduler,
            "scheduler_job_id": scheduler_job_id,
            "command": _redact_command(command),
            "generation_backend": generation_backend or None,
        },
        "model": {
            "model_variant_key": model_variant_key,
            "model_variant_key_payload": model_variant_key_payload,
            "family": model_family,
            "tier": model_tier,
            "variant": model_variant,
            "variant_label": model_variant,
            "variant_tags": variant_tags or [],
            "checkpoint": checkpoint,
            "checkpoint_source": checkpoint_source_hint,
            "checkpoint_uri": _redact_source_value(checkpoint_path),
            "checkpoint_sha256": resolved_checkpoint_hash,
            "checkpoint_digest": resolved_checkpoint_hash,
            "checkpoint_digest_type": resolved_checkpoint_digest_type if resolved_checkpoint_hash else None,
            "checkpoint_metadata": redact_secrets(resolved_checkpoint_metadata or {}),
            "lineage": _compact_dict(
                {
                    "base_checkpoint": _redact_optional_uri(base_checkpoint),
                    "base_checkpoint_digest": base_checkpoint_digest,
                    "parent_checkpoint": _redact_optional_uri(parent_checkpoint),
                    "parent_checkpoint_digest": parent_checkpoint_digest,
                }
            ),
            "training_recipe": _compact_dict(
                {
                    "method": training_method,
                    "config_uri": _redact_optional_uri(training_config_uri),
                    "config_sha256": training_config_sha256,
                    "recipe_name": training_recipe_name,
                    "training_run_uri": _redact_optional_uri(training_run_uri),
                }
            ),
            "training_data": _compact_dict(
                {
                    "dataset_manifest_uri": _redact_optional_uri(training_dataset_manifest_uri),
                    "dataset_manifest_sha256": training_dataset_manifest_sha256,
                }
            ),
            "parent_checkpoint": _redact_optional_uri(parent_checkpoint),
            "training_run_uri": _redact_optional_uri(training_run_uri),
        },
        "generation_configs": _generation_config_records(artifacts),
        "artifacts": artifacts,
        "issues": issues,
    }

    if manifest_schema_version == 2:
        manifest = build_published_manifest_v2(manifest, storage_root_uri=resolved_artifact_base_uri)

    validation_issues = validate_manifest(manifest)
    manifest["issues"] = issues + [issue for issue in validation_issues if issue not in issues]

    if manifest_out is not None:
        manifest_out.parent.mkdir(parents=True, exist_ok=True)
        manifest_out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    return manifest


def build_published_manifest_v2(
    manifest: dict[str, Any],
    *,
    storage_root_uri: str | None = None,
) -> dict[str, Any]:
    """Return the strict published manifest shape used after artifacts are uploaded.

    The v1 collector keeps legacy compatibility fields. The published v2 shape
    keeps one load-bearing artifact locator: run.storage_root_uri + media.relpath.
    Original local paths stay under provenance so importers cannot accidentally
    prefer them over the uploaded object location.
    """
    if manifest.get("schema") == PUBLISHED_SCHEMA:
        return manifest
    if manifest.get("schema") != SCHEMA:
        raise ValueError(f"Expected schema {SCHEMA!r}, found {manifest.get('schema')!r}")

    run = _dict_or_empty(manifest.get("run"))
    model = _dict_or_empty(manifest.get("model"))
    resolved_storage_root = _normalize_storage_root(
        (
            storage_root_uri
            or _string_or_none(run.get("artifact_base_uri"))
            or _string_or_none(run.get("output_root_uri"))
            or ""
        ).strip()
    )
    artifacts = [
        _published_artifact_v2(artifact)
        for artifact in _list_or_empty(manifest.get("artifacts"))
        if isinstance(artifact, dict)
    ]
    return _compact_dict(
        {
            "schema": PUBLISHED_SCHEMA,
            "schema_version": 2,
            "manifest_id": manifest.get("manifest_id"),
            "created_at": manifest.get("created_at"),
            "created_by": manifest.get("created_by"),
            "input": manifest.get("input"),
            "run": _compact_dict(
                {
                    "generation_run_id": run.get("generation_run_id"),
                    "generation_run_id_source": run.get("generation_run_id_source"),
                    "generation_run_uid": run.get("generation_run_uid"),
                    "generation_run_uid_source": run.get("generation_run_uid_source"),
                    "storage_root_uri": resolved_storage_root,
                    "code_repo": run.get("code_repo"),
                    "git_commit": run.get("git_commit"),
                    "container_image": run.get("container_image"),
                    "scheduler": run.get("scheduler"),
                    "scheduler_job_id": run.get("scheduler_job_id"),
                    "command": run.get("command"),
                    "generation_backend": run.get("generation_backend"),
                }
            ),
            "model": _published_model_v2(model),
            "generation_configs": manifest.get("generation_configs") or [],
            "artifacts": artifacts,
            "provenance": _compact_dict(
                {
                    "source_schema": manifest.get("schema"),
                    "source_schema_version": manifest.get("schema_version"),
                    "produced_output_dir": run.get("output_dir"),
                    "legacy_artifact_base_uri": run.get("artifact_base_uri"),
                    "legacy_output_root_uri": run.get("output_root_uri"),
                }
            ),
            "issues": manifest.get("issues") or [],
        }
    )


def _published_model_v2(model: dict[str, Any]) -> dict[str, Any]:
    return _compact_dict(
        {
            "family": model.get("family"),
            "tier": model.get("tier"),
            "variant": model.get("variant"),
            "variant_label": model.get("variant_label"),
            "variant_tags": model.get("variant_tags") or [],
            "model_variant_key": model.get("model_variant_key"),
            "model_variant_key_payload": model.get("model_variant_key_payload"),
            "requested": model.get("checkpoint_uri") or _dict_or_empty(model.get("checkpoint")).get("locator"),
            "resolved": _resolved_model_identity(model),
            "lineage": model.get("lineage") or {},
            "training_recipe": model.get("training_recipe") or {},
            "training_data": model.get("training_data") or {},
        }
    )


def _resolved_model_identity(model: dict[str, Any]) -> dict[str, Any]:
    checkpoint = _dict_or_empty(model.get("checkpoint"))
    metadata = {
        **_dict_or_empty(checkpoint.get("metadata")),
        **_dict_or_empty(model.get("checkpoint_metadata")),
    }
    source = _first_string(
        metadata,
        "source",
        "checkpoint_source",
        "resolved_source",
        fallback=checkpoint.get("provider") or model.get("checkpoint_source") or checkpoint.get("source_hint"),
    )
    repo_id = _first_string(
        metadata,
        "resolved_repo_id",
        "resolved_repo",
        "repo_id",
        "hf_repo_id",
        "huggingface_repo_id",
    ) or _hf_repo_id_from_locator(model.get("checkpoint_uri") or checkpoint.get("locator"))
    revision = _first_string(
        metadata,
        "resolved_revision",
        "revision",
        "hf_revision",
        "commit_sha",
        fallback=checkpoint.get("revision"),
    )
    digest_type = model.get("checkpoint_digest_type") or checkpoint.get("digest_type")
    digest = model.get("checkpoint_digest") or model.get("checkpoint_sha256") or checkpoint.get("digest")
    if not revision and digest_type == "hf_revision":
        revision = _string_or_none(digest)
    return _compact_dict(
        {
            "source": source,
            "repo_id": repo_id,
            "revision": revision,
            "snapshot_id": _first_string(metadata, "snapshot_id", "resolved_snapshot_id"),
            "digest": digest,
            "digest_type": digest_type,
            "resolver": _first_string(metadata, "resolver", "resolved_by"),
            "metadata": redact_secrets(metadata),
        }
    )


def _published_artifact_v2(artifact: dict[str, Any]) -> dict[str, Any]:
    media = _dict_or_empty(artifact.get("media"))
    input_assets = [
        _published_input_asset_v2(input_asset)
        for input_asset in _list_or_empty(artifact.get("input_assets"))
        if isinstance(input_asset, dict)
    ]
    return _compact_dict(
        {
            "artifact_id": artifact.get("artifact_id"),
            "generation_run_id": artifact.get("generation_run_id"),
            "generation_run_uid": artifact.get("generation_run_uid"),
            "status": artifact.get("status"),
            "message": artifact.get("message"),
            "domain": artifact.get("domain"),
            "sample": _published_sample_v2(_dict_or_empty(artifact.get("sample"))),
            "generation_config_key": artifact.get("generation_config_key"),
            "generation_config": artifact.get("generation_config"),
            "served_generation": artifact.get("served_generation"),
            "sidecars": artifact.get("sidecars"),
            "input_assets": input_assets,
            "media": _compact_dict(
                {
                    "filename": media.get("filename"),
                    "relpath": _record_relpath(media),
                    "sha256": media.get("sha256"),
                    "size_bytes": media.get("size_bytes"),
                    "mime_type": media.get("mime_type") or _guess_mime_type(media.get("filename")),
                }
            ),
            "provenance": _compact_dict(
                {
                    "media": _compact_dict(
                        {
                            "source_filename": media.get("source_filename"),
                            "source_path": media.get("source_path"),
                            "source_uri": media.get("source_uri"),
                            "canonical_path": media.get("canonical_path"),
                            "canonical_uri": media.get("canonical_uri"),
                            "legacy_filename": media.get("legacy_filename"),
                        }
                    )
                }
            ),
        }
    )


def _published_sample_v2(sample: dict[str, Any]) -> dict[str, Any]:
    published = _compact_dict({**sample, "prompts": _sample_prompts_v2(sample)})
    input_row = published.get("input_row")
    if isinstance(input_row, dict):
        # Importers recompute the digest over the published row, so it must cover
        # the exact redacted and compacted payload rather than the raw JSONL row.
        published["input_row_sha256"] = stable_json_sha256(input_row)
    else:
        published.pop("input_row_sha256", None)
    return published


def _sample_prompts_v2(sample: dict[str, Any]) -> dict[str, Any]:
    row = _dict_or_empty(sample.get("input_row"))
    row_extra = _dict_or_empty(row.get("extra"))
    sample_extra = _dict_or_empty(sample.get("extra"))
    source = _prompt_text(row, row_extra, sample, sample_extra, keys=("source_prompt", "original_prompt"))
    generation = _prompt_text(
        row,
        row_extra,
        sample,
        sample_extra,
        keys=("generation_prompt", "augmented_prompt", "upsampled_prompt"),
    )
    direct_prompt = _string_or_none(row.get("prompt")) or _string_or_none(sample.get("prompt"))
    if generation is None:
        generation = direct_prompt
    if source is None and generation == direct_prompt:
        source = direct_prompt
    return _compact_dict(
        {
            "source": source,
            "source_sha256": _text_sha256(source),
            "generation": generation,
            "generation_sha256": _text_sha256(generation),
        }
    )


def _prompt_text(*scopes: dict[str, Any], keys: tuple[str, ...]) -> str | None:
    for scope in scopes:
        for key in keys:
            value = _string_or_none(scope.get(key))
            if value is not None:
                return value
    return None


def _published_input_asset_v2(input_asset: dict[str, Any]) -> dict[str, Any]:
    return _compact_dict(
        {
            "asset_id": input_asset.get("asset_id"),
            "role": input_asset.get("role"),
            "source_field": input_asset.get("source_field"),
            "filename": input_asset.get("filename"),
            "relpath": _record_relpath(input_asset),
            "sha256": input_asset.get("sha256"),
            "size_bytes": input_asset.get("size_bytes"),
            "mime_type": input_asset.get("mime_type"),
            "provenance": _compact_dict(
                {
                    "source_uri": input_asset.get("source_uri"),
                    "source_path": input_asset.get("source_path"),
                    "canonical_path": input_asset.get("canonical_path"),
                    "canonical_uri": input_asset.get("canonical_uri"),
                }
            ),
        }
    )


def validate_manifest(manifest: dict[str, Any]) -> list[Issue]:
    """Validate the generation manifest contract."""
    issues: list[Issue] = []
    if manifest.get("schema") == PUBLISHED_SCHEMA:
        return _validate_published_manifest_v2(manifest)
    if manifest.get("schema") != SCHEMA:
        issues.append(_issue("error", "invalid_schema", f"Expected schema {SCHEMA!r}"))
    if manifest.get("schema_version") != 1:
        issues.append(_issue("error", "invalid_schema_version", "Expected schema_version 1"))
    if not manifest.get("manifest_id"):
        issues.append(_issue("error", "missing_manifest_id", "manifest_id is required"))

    input_info = _dict_or_empty(manifest.get("input"))
    if not input_info.get("jsonl_sha256"):
        issues.append(_issue("error", "missing_input_hash", "input.jsonl_sha256 is required"))
    if not input_info.get("sample_count"):
        issues.append(_issue("warning", "empty_input", "input.sample_count is empty or missing"))

    run = _dict_or_empty(manifest.get("run"))
    if not run.get("generation_run_id"):
        issues.append(_issue("error", "missing_generation_run_id", "run.generation_run_id is required"))
    if not run.get("generation_run_uid"):
        issues.append(
            _issue(
                "warning",
                "missing_generation_run_uid",
                "run.generation_run_uid is missing; importers should derive a source-scoped compatibility key",
            )
        )
    if run.get("output_root_uri"):
        issues.append(
            _issue(
                "warning",
                "deprecated_output_root_uri",
                "run.output_root_uri is deprecated; use run.artifact_base_uri for portable artifact resolution",
            )
        )
    if (
        run.get("artifact_base_uri")
        and run.get("output_root_uri")
        and run["artifact_base_uri"] != run["output_root_uri"]
    ):
        issues.append(
            _issue(
                "error",
                "conflicting_artifact_base_uri",
                "run.artifact_base_uri and deprecated run.output_root_uri must not differ",
            )
        )
    if not run.get("git_commit"):
        issues.append(_issue("warning", "missing_git_commit", "run.git_commit is missing"))
    if not run.get("container_image"):
        issues.append(_issue("warning", "missing_container_image", "run.container_image is missing"))
    generation_backend = _dict_or_empty(run.get("generation_backend"))
    if generation_backend and not generation_backend.get("type"):
        issues.append(_issue("warning", "missing_generation_backend_type", "run.generation_backend.type is missing"))
    _validate_generation_backend_metadata(
        generation_backend=generation_backend,
        scheduler=_string_or_none(run.get("scheduler")),
        issues=issues,
    )

    model = _dict_or_empty(manifest.get("model"))
    if not model.get("model_variant_key"):
        issues.append(_issue("warning", "missing_model_variant_key", "model.model_variant_key is missing"))
    checkpoint = _dict_or_empty(model.get("checkpoint"))
    if not checkpoint.get("locator"):
        issues.append(_issue("warning", "missing_checkpoint_locator", "model.checkpoint.locator is missing"))
    if not checkpoint.get("digest"):
        issues.append(_issue("warning", "missing_checkpoint_digest", "model.checkpoint.digest is missing"))
    if not model.get("checkpoint_uri"):
        issues.append(_issue("error", "missing_checkpoint_uri", "model.checkpoint_uri is required"))
    if not model.get("checkpoint_sha256"):
        issues.append(_issue("warning", "missing_checkpoint_hash", "model.checkpoint_sha256 is missing"))
    if not model.get("tier"):
        issues.append(_issue("warning", "missing_model_tier", "model.tier is missing"))
    if not model.get("variant"):
        issues.append(_issue("warning", "missing_model_variant", "model.variant is missing"))

    artifact_ids: set[str] = set()
    for index, artifact in enumerate(_list_or_empty(manifest.get("artifacts"))):
        if not isinstance(artifact, dict):
            issues.append(_issue("error", "invalid_artifact", f"artifacts[{index}] is not an object"))
            continue
        artifact_id = artifact.get("artifact_id")
        if not isinstance(artifact_id, str) or not artifact_id:
            issues.append(_issue("error", "missing_artifact_id", f"artifacts[{index}].artifact_id is required"))
        elif artifact_id in artifact_ids:
            issues.append(_issue("error", "duplicate_artifact_id", f"Duplicate artifact_id {artifact_id!r}"))
        else:
            artifact_ids.add(artifact_id)
            try:
                uuid.UUID(artifact_id)
            except ValueError:
                issues.append(_issue("error", "invalid_artifact_id", f"artifact_id is not a UUID: {artifact_id}"))

        sample = _dict_or_empty(artifact.get("sample"))
        if not sample.get("name"):
            issues.append(_issue("error", "missing_artifact_name", f"artifacts[{index}].sample.name is required"))
        if not sample.get("case_id"):
            issues.append(
                _issue("warning", "missing_artifact_case_id", f"artifacts[{index}].sample.case_id is missing")
            )
        if not sample.get("sample_id"):
            issues.append(
                _issue("warning", "missing_artifact_sample_id", f"artifacts[{index}].sample.sample_id is missing")
            )
        generation_config = _dict_or_empty(artifact.get("generation_config"))
        if not generation_config.get("generation_config_key"):
            issues.append(
                _issue(
                    "warning",
                    "missing_generation_config_key",
                    f"artifacts[{index}].generation_config.generation_config_key is missing",
                )
            )

        media = _dict_or_empty(artifact.get("media"))
        status = artifact.get("status")
        if status == "success" and not media.get("sha256"):
            issues.append(_issue("error", "missing_media_hash", f"artifacts[{index}].media.sha256 is required"))
        if (
            media.get("filename")
            and media.get("canonical_filename")
            and media["filename"] != media["canonical_filename"]
        ):
            issues.append(
                _issue(
                    "warning",
                    "legacy_media_filename",
                    f"artifacts[{index}] uses {media['filename']!r}; canonical name is {media['canonical_filename']!r}",
                )
            )

        input_assets = _list_or_empty(artifact.get("input_assets"))
        if status == "success" and sample.get("model_mode") == "image2video":
            if not input_assets:
                issues.append(
                    _issue(
                        "warning",
                        "missing_i2v_input_asset",
                        f"artifacts[{index}] is image2video but has no portable conditioning image",
                    )
                )
            elif not any(
                isinstance(input_asset, dict) and input_asset.get("canonical_path") for input_asset in input_assets
            ):
                issues.append(
                    _issue(
                        "warning",
                        "i2v_input_asset_not_materialized",
                        f"artifacts[{index}] has no copied conditioning image in the output bundle",
                    )
                )
        for asset_index, input_asset in enumerate(input_assets):
            if not isinstance(input_asset, dict):
                issues.append(
                    _issue(
                        "error",
                        "invalid_input_asset",
                        f"artifacts[{index}].input_assets[{asset_index}] is not an object",
                    )
                )
                continue
            asset_id = input_asset.get("asset_id")
            if not isinstance(asset_id, str) or not asset_id:
                issues.append(
                    _issue(
                        "error",
                        "missing_input_asset_id",
                        f"artifacts[{index}].input_assets[{asset_index}].asset_id is required",
                    )
                )
            else:
                try:
                    uuid.UUID(asset_id)
                except ValueError:
                    issues.append(
                        _issue("error", "invalid_input_asset_id", f"input asset ID is not a UUID: {asset_id}")
                    )
            if not input_asset.get("role"):
                issues.append(
                    _issue(
                        "error",
                        "missing_input_asset_role",
                        f"artifacts[{index}].input_assets[{asset_index}].role is required",
                    )
                )
            if not input_asset.get("sha256"):
                issues.append(
                    _issue(
                        "warning",
                        "missing_input_asset_hash",
                        f"artifacts[{index}].input_assets[{asset_index}].sha256 is missing",
                    )
                )

    return issues


def _validate_published_manifest_v2(manifest: dict[str, Any]) -> list[Issue]:
    issues: list[Issue] = []
    if manifest.get("schema_version") != 2:
        issues.append(_issue("error", "invalid_schema_version", "Expected schema_version 2"))
    manifest_id = _string_or_none(manifest.get("manifest_id"))
    if manifest_id is None:
        issues.append(_issue("error", "missing_manifest_id", "manifest_id is required"))
    else:
        try:
            uuid.UUID(manifest_id)
        except ValueError:
            issues.append(_issue("error", "invalid_manifest_id", "manifest_id must be a UUID"))

    raw_input = manifest.get("input")
    if not isinstance(raw_input, dict):
        issues.append(_issue("error", "invalid_input", "input must be an object"))
    input_section = _dict_or_empty(raw_input)
    input_hash = _string_or_none(input_section.get("jsonl_sha256"))
    if input_hash is None:
        issues.append(_issue("error", "missing_input_jsonl_sha256", "input.jsonl_sha256 is required"))
    elif re.fullmatch(r"[0-9a-fA-F]{64}", input_hash) is None:
        issues.append(
            _issue("error", "invalid_input_jsonl_sha256", "input.jsonl_sha256 must be a 64-character hex digest")
        )

    sample_count = input_section.get("sample_count")
    if sample_count is None:
        issues.append(_issue("error", "missing_sample_count", "input.sample_count is required"))
    elif type(sample_count) is not int or sample_count < 0:
        issues.append(_issue("error", "invalid_sample_count", "input.sample_count must be a non-negative integer"))

    raw_artifacts = manifest.get("artifacts")
    if not isinstance(raw_artifacts, list):
        issues.append(_issue("error", "invalid_artifacts", "artifacts must be a list"))
    artifacts = _list_or_empty(raw_artifacts)
    if type(sample_count) is int and sample_count >= 0 and sample_count != len(artifacts):
        issues.append(
            _issue(
                "error",
                "sample_count_mismatch",
                f"input.sample_count is {sample_count} but the manifest has {len(artifacts)} artifacts",
            )
        )

    run = _dict_or_empty(manifest.get("run"))
    if not run.get("generation_run_id"):
        issues.append(_issue("error", "missing_generation_run_id", "run.generation_run_id is required"))
    generation_run_uid = _string_or_none(run.get("generation_run_uid"))
    if generation_run_uid is None:
        issues.append(_issue("warning", "missing_generation_run_uid", "run.generation_run_uid is missing"))
    else:
        try:
            uuid.UUID(generation_run_uid)
        except ValueError:
            issues.append(
                _issue(
                    "error",
                    "invalid_generation_run_uid",
                    "run.generation_run_uid must be a UUID when provided",
                )
            )
    storage_root_uri = _string_or_none(run.get("storage_root_uri"))
    if storage_root_uri is None:
        issues.append(_issue("warning", "missing_storage_root_uri", "run.storage_root_uri is missing"))
    elif _is_uri(storage_root_uri):
        storage_root_parts = urlsplit(storage_root_uri)
        if storage_root_parts.query or storage_root_parts.fragment:
            issues.append(
                _issue(
                    "error",
                    "invalid_storage_root_uri",
                    "run.storage_root_uri must not contain a query string or fragment",
                )
            )
    for legacy_key in ("artifact_base_uri", "output_root_uri", "output_dir"):
        if run.get(legacy_key):
            issues.append(
                _issue(
                    "error",
                    "ambiguous_published_run_locator",
                    f"run.{legacy_key} is not load-bearing in {PUBLISHED_SCHEMA}; use run.storage_root_uri",
                )
            )

    model = _dict_or_empty(manifest.get("model"))
    if not model.get("requested"):
        issues.append(_issue("warning", "missing_requested_checkpoint", "model.requested is missing"))
    resolved = _dict_or_empty(model.get("resolved"))
    if not (resolved.get("repo_id") and resolved.get("revision")):
        issues.append(
            _issue(
                "warning",
                "missing_resolved_checkpoint_identity",
                "model.resolved should include repo_id and revision for release checkpoint traceability",
            )
        )

    artifact_ids: set[str] = set()
    for index, artifact in enumerate(artifacts):
        if not isinstance(artifact, dict):
            issues.append(_issue("error", "invalid_artifact", f"artifacts[{index}] is not an object"))
            continue
        artifact_id = artifact.get("artifact_id")
        if not isinstance(artifact_id, str) or not artifact_id:
            issues.append(_issue("error", "missing_artifact_id", f"artifacts[{index}].artifact_id is required"))
        elif artifact_id in artifact_ids:
            issues.append(_issue("error", "duplicate_artifact_id", f"Duplicate artifact_id {artifact_id!r}"))
        else:
            artifact_ids.add(artifact_id)
            try:
                uuid.UUID(artifact_id)
            except ValueError:
                issues.append(_issue("error", "invalid_artifact_id", f"artifact_id is not a UUID: {artifact_id}"))
        for run_key in ("generation_run_id", "generation_run_uid"):
            artifact_run_value = artifact.get(run_key)
            if artifact_run_value and run.get(run_key) and artifact_run_value != run.get(run_key):
                issues.append(
                    _issue(
                        "error",
                        "artifact_run_mismatch",
                        f"artifacts[{index}].{run_key} does not match run.{run_key}",
                    )
                )
        status = artifact.get("status")
        media = _dict_or_empty(artifact.get("media"))
        _validate_published_locator(
            media,
            issues,
            context=f"artifacts[{index}].media",
            required=status == "success",
        )
        if status == "success" and not media.get("sha256"):
            issues.append(_issue("error", "missing_media_sha256", f"artifacts[{index}].media.sha256 is required"))
        sample = _dict_or_empty(artifact.get("sample"))
        if not sample.get("name"):
            issues.append(_issue("error", "missing_artifact_name", f"artifacts[{index}].sample.name is required"))
        prompts = _dict_or_empty(sample.get("prompts"))
        if not prompts.get("generation"):
            issues.append(
                _issue(
                    "warning",
                    "missing_generation_prompt",
                    f"artifacts[{index}].sample.prompts.generation is missing",
                )
            )
        for prompt_key in ("source", "generation"):
            prompt_text = prompts.get(prompt_key)
            digest = _string_or_none(prompts.get(f"{prompt_key}_sha256"))
            expected_digest = _text_sha256(prompt_text)
            if prompt_text not in (None, "") and digest is None:
                issues.append(
                    _issue(
                        "error",
                        f"missing_{prompt_key}_prompt_sha256",
                        f"artifacts[{index}].sample.prompts.{prompt_key}_sha256 is required with {prompt_key}",
                    )
                )
            elif digest is not None and prompt_text in (None, ""):
                issues.append(
                    _issue(
                        "error",
                        f"{prompt_key}_prompt_sha256_without_{prompt_key}",
                        f"artifacts[{index}].sample.prompts.{prompt_key}_sha256 requires {prompt_key}",
                    )
                )
            elif digest is not None and digest != expected_digest:
                issues.append(
                    _issue(
                        "error",
                        f"{prompt_key}_prompt_sha256_mismatch",
                        f"artifacts[{index}].sample.prompts.{prompt_key}_sha256 does not match {prompt_key}",
                    )
                )
        input_row = sample.get("input_row")
        input_row_sha = _string_or_none(sample.get("input_row_sha256"))
        if isinstance(input_row, dict) and not input_row_sha:
            issues.append(
                _issue(
                    "error",
                    "missing_input_row_sha256",
                    f"artifacts[{index}].sample.input_row_sha256 is required with input_row",
                )
            )
        if input_row_sha and not isinstance(input_row, dict):
            issues.append(
                _issue(
                    "error",
                    "input_row_sha256_without_input_row",
                    f"artifacts[{index}].sample.input_row_sha256 requires an input_row object",
                )
            )
        elif isinstance(input_row, dict) and input_row_sha and input_row_sha != stable_json_sha256(input_row):
            issues.append(
                _issue(
                    "error",
                    "input_row_sha256_mismatch",
                    f"artifacts[{index}].sample.input_row_sha256 does not match the published input_row",
                )
            )
        materialized_conditioning_images = 0
        for asset_index, input_asset in enumerate(_list_or_empty(artifact.get("input_assets"))):
            if not isinstance(input_asset, dict):
                issues.append(_issue("error", "invalid_input_asset", f"artifacts[{index}].input_assets[{asset_index}]"))
                continue
            _validate_published_locator(
                input_asset,
                issues,
                context=f"artifacts[{index}].input_assets[{asset_index}]",
                required=False,
            )
            if input_asset.get("role") == "conditioning_image" and _string_or_none(input_asset.get("relpath")):
                materialized_conditioning_images += 1
        if status == "success" and sample.get("model_mode") == "image2video" and not materialized_conditioning_images:
            issues.append(
                _issue(
                    "error",
                    "i2v_input_asset_not_materialized",
                    f"artifacts[{index}]: image2video requires a conditioning_image input asset with a "
                    "bundle relpath; collect with --materialize-uuid-artifacts",
                )
            )
    return issues


def _validate_published_locator(
    record: dict[str, Any],
    issues: list[Issue],
    *,
    context: str,
    required: bool,
) -> None:
    relpath = _string_or_none(record.get("relpath"))
    if required and not relpath:
        issues.append(_issue("error", "missing_relpath", f"{context}.relpath is required"))
    if relpath and not _is_portable_relpath(relpath):
        issues.append(_issue("error", "invalid_relpath", f"{context}.relpath must be a relative object path"))
    for key in ("uri", "canonical_uri", "source_uri", "path", "canonical_path", "source_path"):
        if record.get(key):
            issues.append(
                _issue(
                    "error",
                    "ambiguous_published_artifact_locator",
                    f"{context}.{key} is not load-bearing in {PUBLISHED_SCHEMA}; use relpath",
                )
            )


def detect_git_commit(repo_root: Path) -> str | None:
    """Return the git commit for a repository root, if available."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def _resolve_generation_run_identity(
    *,
    output_dir: Path,
    generation_run_id: str | None,
    scheduler: str | None,
    scheduler_job_id: str | None,
    input_hash: str,
) -> tuple[str, str, str, str]:
    uid, uid_source = _resolve_generation_run_uid(
        output_dir=output_dir,
        scheduler=scheduler,
        scheduler_job_id=scheduler_job_id,
        input_hash=input_hash,
    )
    if generation_run_id:
        return generation_run_id, "explicit", uid, uid_source
    if output_dir.exists():
        (output_dir / RUN_ID_FILENAME).write_text(uid + "\n")
    return uid, "auto", uid, uid_source


def _resolve_generation_run_uid(
    *,
    output_dir: Path,
    scheduler: str | None,
    scheduler_job_id: str | None,
    input_hash: str,
) -> tuple[str, str]:
    run_uid_path = output_dir / RUN_UID_FILENAME
    if run_uid_path.is_file():
        persisted_run_uid = run_uid_path.read_text().strip()
        if persisted_run_uid:
            return persisted_run_uid, "auto"

    run_id_path = output_dir / RUN_ID_FILENAME
    if run_id_path.is_file():
        persisted_run_id = run_id_path.read_text().strip()
        if persisted_run_id:
            if output_dir.exists():
                run_uid_path.write_text(persisted_run_id + "\n")
            return persisted_run_id, "legacy_run_id_file"

    if scheduler_job_id:
        run_uid = _stable_uuid(
            "generation-run-uid-execution",
            scheduler or "",
            scheduler_job_id,
            str(output_dir),
            input_hash,
        )
    else:
        run_uid = str(uuid.uuid4())

    if output_dir.exists():
        run_uid_path.write_text(run_uid + "\n")
    return run_uid, "auto"


def _resolve_artifact_base_uri(
    *,
    artifact_base_uri: str | None,
    output_root_uri: str | None,
) -> str | None:
    """Resolve the artifact URI base, accepting output_root_uri as a deprecated alias."""
    artifact_base = (artifact_base_uri or "").strip()
    legacy_output_root = (output_root_uri or "").strip()
    if artifact_base and legacy_output_root and artifact_base != legacy_output_root:
        raise ValueError("artifact_base_uri and deprecated output_root_uri cannot differ")
    # Storage roots are join bases for bundle-relative paths. A query or
    # fragment makes that join ambiguous, and a redacted signed URL grants no
    # access anyway, so drop both rather than retaining a malformed root.
    return _normalize_storage_root(artifact_base or legacy_output_root or None)


def _normalize_storage_root(value: str | None) -> str | None:
    if not value or not _is_uri(value):
        return value
    parts = urlsplit(value)
    stripped = urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))
    return _redact_source_value(stripped)


def _resolve_checkpoint_metadata(
    *,
    checkpoint_path: str,
    checkpoint_metadata: dict[str, Any] | None,
) -> dict[str, Any] | None:
    metadata = dict(checkpoint_metadata or {})
    if _checkpoint_metadata_has_resolved_identity(metadata):
        return metadata or None

    builtin_metadata = _BUILTIN_CHECKPOINT_RESOLVED_METADATA.get(checkpoint_path)
    if builtin_metadata is None:
        return metadata or None

    resolved_metadata = dict(metadata)
    for key, value in builtin_metadata.items():
        resolved_metadata.setdefault(key, value)
    return resolved_metadata


def _checkpoint_metadata_has_resolved_identity(metadata: dict[str, Any]) -> bool:
    return bool(
        _first_string(
            metadata,
            "resolved_repo_id",
            "resolved_repo",
            "repo_id",
            "hf_repo_id",
            "huggingface_repo_id",
        )
        and _checkpoint_revision_from_metadata(metadata)
    )


def _checkpoint_revision_from_metadata(metadata: dict[str, Any] | None) -> str | None:
    return _first_string(
        _dict_or_empty(metadata),
        "resolved_revision",
        "revision",
        "hf_revision",
        "commit_sha",
    )


def _checkpoint_digest_type_from_metadata(metadata: dict[str, Any] | None) -> str | None:
    return _first_string(
        _dict_or_empty(metadata),
        "checkpoint_digest_type",
        "digest_type",
        "resolved_digest_type",
    )


def _checkpoint_digest_from_metadata(metadata: dict[str, Any] | None) -> str | None:
    if _checkpoint_digest_type_from_metadata(metadata) == "hf_revision":
        return _checkpoint_revision_from_metadata(metadata)
    return None


def _checkpoint_record(
    *,
    checkpoint_path: str,
    source_hint: str,
    provider: str | None,
    registry_name: str | None,
    revision: str | None,
    digest: str | None,
    digest_type: str | None,
    metadata: dict[str, Any] | None,
) -> dict[str, Any]:
    return _compact_dict(
        {
            "locator": _redact_source_value(checkpoint_path),
            "source_hint": source_hint,
            "uri_scheme": _uri_scheme(checkpoint_path),
            "provider": provider,
            "registry_name": registry_name or _infer_registry_name(checkpoint_path, source_hint),
            "revision": revision,
            "digest_type": digest_type,
            "digest": digest,
            "metadata": redact_secrets(metadata or {}),
        }
    )


def _model_variant_key_payload(
    *,
    model_family: str,
    model_tier: str | None,
    checkpoint: dict[str, Any],
    base_checkpoint: str | None,
    base_checkpoint_digest: str | None,
    parent_checkpoint: str | None,
    parent_checkpoint_digest: str | None,
    training_method: str | None,
    training_config_uri: str | None,
    training_config_sha256: str | None,
    training_recipe_name: str | None,
    training_run_uri: str | None,
    training_dataset_manifest_uri: str | None,
    training_dataset_manifest_sha256: str | None,
) -> dict[str, Any]:
    checkpoint_identity = _compact_dict(
        {
            "registry_name": checkpoint.get("registry_name"),
            "revision": checkpoint.get("revision"),
            "digest_type": checkpoint.get("digest_type"),
            "digest": checkpoint.get("digest"),
        }
    )
    if not checkpoint_identity.get("digest") and not checkpoint_identity.get("revision"):
        checkpoint_identity.update(
            _compact_dict(
                {
                    "locator": checkpoint.get("locator"),
                    "source_hint": checkpoint.get("source_hint"),
                    "uri_scheme": checkpoint.get("uri_scheme"),
                    "provider": checkpoint.get("provider"),
                }
            )
        )

    return _compact_dict(
        {
            "schema": "cosmos3_model_variant_key_v1",
            "family": model_family,
            "tier": model_tier,
            "checkpoint": checkpoint_identity,
            "lineage": {
                "base_checkpoint": _redact_optional_uri(base_checkpoint),
                "base_checkpoint_digest": base_checkpoint_digest,
                "parent_checkpoint": _redact_optional_uri(parent_checkpoint),
                "parent_checkpoint_digest": parent_checkpoint_digest,
            },
            "training_recipe": {
                "method": training_method,
                "config_uri": _redact_optional_uri(training_config_uri),
                "config_sha256": training_config_sha256,
                "recipe_name": training_recipe_name,
                "training_run_uri": _redact_optional_uri(training_run_uri),
            },
            "training_data": {
                "dataset_manifest_uri": _redact_optional_uri(training_dataset_manifest_uri),
                "dataset_manifest_sha256": training_dataset_manifest_sha256,
            },
        }
    )


def _generation_config_records(artifacts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for artifact in artifacts:
        generation_config = _dict_or_empty(artifact.get("generation_config"))
        key = generation_config.get("generation_config_key")
        if isinstance(key, str) and key:
            records.setdefault(key, generation_config)
    return [records[key] for key in sorted(records)]


def _generation_config_record(
    *,
    row: dict[str, Any],
    sample_args: Any,
    experiment_overrides: list[str] | None,
    generation_backend: dict[str, Any],
) -> dict[str, Any]:
    payload = _generation_config_key_payload(
        row=row,
        sample_args=sample_args,
        experiment_overrides=experiment_overrides,
        generation_backend=generation_backend,
    )
    return {
        "generation_config_key": _stable_key(payload),
        "generation_config_key_payload": payload,
    }


def _generation_config_key_payload(
    *,
    row: dict[str, Any],
    sample_args: Any,
    experiment_overrides: list[str] | None,
    generation_backend: dict[str, Any],
) -> dict[str, Any]:
    normalized_overrides = _normalize_string_list(experiment_overrides or [])
    negative_prompt = _first_present(_value_from_dict(sample_args, "negative_prompt"), row.get("negative_prompt"))
    payload = {
        "schema": "cosmos3_generation_config_key_v1",
        "mode": {
            field: _first_present(row.get(field), _value_from_dict(sample_args, field)) for field in ("model_mode",)
        },
        "vision": {
            field: _first_present(row.get(field), _value_from_dict(sample_args, field))
            for field in _VISION_CONFIG_FIELDS
            if field != "model_mode"
        },
        "sampler": {
            field: _first_present(row.get(field), _value_from_dict(sample_args, field)) for field in _SAMPLER_FIELDS
        },
        "prompt_processing": {
            **{
                field: _first_present(row.get(field), _value_from_dict(sample_args, field))
                for field in _PROMPT_PROCESSING_FIELDS
            },
            "negative_prompt_sha256": _text_sha256(negative_prompt),
        },
        "overrides": {
            "experiment_overrides_normalized": normalized_overrides,
            "experiment_overrides_sha256": stable_json_sha256(normalized_overrides) if normalized_overrides else None,
        },
        "backend": _generation_backend_config_payload(generation_backend),
    }
    return _compact_dict(payload)


def _generation_backend_record(*, backend_type: str | None, metadata: dict[str, Any] | None) -> dict[str, Any]:
    metadata = redact_secrets(metadata or {})
    resolved_type = backend_type or _string_or_none(metadata.get("type")) or _string_or_none(metadata.get("backend"))
    return _compact_dict(
        {
            "type": resolved_type,
            "metadata": metadata,
        }
    )


def _validate_generation_backend_metadata(
    *,
    generation_backend: dict[str, Any],
    scheduler: str | None,
    issues: list[Issue],
) -> None:
    metadata = _dict_or_empty(generation_backend.get("metadata"))
    if not _is_cosmos3_super_vllm_omni_backend(generation_backend, metadata):
        return

    hf_home = _backend_metadata_path(
        metadata,
        "HF_HOME",
        "hf_home",
        "huggingface_home",
        "hf_cache",
        "hf_cache_dir",
    )
    if hf_home is None:
        issues.append(
            _issue(
                "warning",
                "missing_vllm_omni_super_hf_cache",
                "Cosmos3-Super vLLM-Omni metadata should record a reusable HF_HOME/cache path",
            )
        )
    elif _looks_like_non_reusable_cache_path(hf_home):
        issues.append(
            _issue(
                "warning",
                "non_reusable_vllm_omni_super_hf_cache",
                f"Cosmos3-Super vLLM-Omni HF cache path does not look reusable: {hf_home}",
            )
        )

    if not _has_cache_preflight_metadata(metadata):
        issues.append(
            _issue(
                "warning",
                "missing_vllm_omni_super_cache_preflight",
                "Cosmos3-Super vLLM-Omni metadata should record cache preflight or prefetch status",
            )
        )

    if (scheduler or "").lower() == "slurm" and not _has_idle_reaper_metadata(metadata):
        issues.append(
            _issue(
                "warning",
                "missing_vllm_omni_super_idle_reaper_status",
                "Slurm Cosmos3-Super vLLM-Omni metadata should record idle-reaper exemption/comment status",
            )
        )


def _is_cosmos3_super_vllm_omni_backend(generation_backend: dict[str, Any], metadata: dict[str, Any]) -> bool:
    labels = (
        generation_backend.get("type"),
        metadata.get("backend"),
        metadata.get("engine"),
    )
    if not any(isinstance(label, str) and label.startswith("vllm_omni") for label in labels):
        return False
    model = _string_or_none(metadata.get("model")) or _string_or_none(metadata.get("served_model"))
    return model is not None and model.endswith("Cosmos3-Super")


def _backend_metadata_path(metadata: dict[str, Any], *keys: str) -> str | None:
    containers = (
        metadata,
        _dict_or_empty(metadata.get("env_paths")),
        _dict_or_empty(metadata.get("environment")),
        _dict_or_empty(metadata.get("env")),
        _dict_or_empty(metadata.get("cache_paths")),
    )
    for container in containers:
        for key in keys:
            value = _string_or_none(container.get(key))
            if value is not None:
                return value
    return None


def _looks_like_non_reusable_cache_path(path: str) -> bool:
    normalized = path.rstrip("/")
    lower = normalized.lower()
    return (
        lower.startswith("/tmp/")
        or lower.startswith("/home/")
        or lower.startswith("~/")
        or "/runs/" in lower
        or lower in {"/root/.cache/huggingface", "~/.cache/huggingface"}
    )


def _has_cache_preflight_metadata(metadata: dict[str, Any]) -> bool:
    return any(
        value not in (None, "", {}, [])
        for value in (
            metadata.get("cache_preflight"),
            metadata.get("prefetch"),
            metadata.get("cache_preflight_status"),
        )
    )


def _has_idle_reaper_metadata(metadata: dict[str, Any]) -> bool:
    return any(
        value not in (None, "", {}, [])
        for value in (
            metadata.get("idle_reaper_exemption"),
            metadata.get("slurm_comment"),
            metadata.get("sbatch_comment"),
        )
    )


def _generation_backend_config_payload(generation_backend: dict[str, Any]) -> dict[str, Any]:
    metadata = _dict_or_empty(generation_backend.get("metadata"))
    if not generation_backend and not metadata:
        return {}
    return _compact_dict(
        {
            "type": generation_backend.get("type"),
            "engine": metadata.get("backend") or metadata.get("engine"),
            "version": metadata.get("vllm_version") or metadata.get("version"),
            "served_model": metadata.get("model") or metadata.get("served_model_name"),
            "tensor_parallel_size": metadata.get("tensor_parallel_size"),
            "route": metadata.get("route") or metadata.get("api_route"),
            "entry_point": metadata.get("entry_point"),
            "use_torch_compile": metadata.get("use_torch_compile"),
            "use_cuda_graphs": metadata.get("use_cuda_graphs"),
            "parallelism_preset": metadata.get("parallelism_preset"),
            "dp_shard_size": metadata.get("dp_shard_size"),
            "dp_replicate_size": metadata.get("dp_replicate_size"),
            "cp_size": metadata.get("cp_size"),
            "cfgp_size": metadata.get("cfgp_size"),
            "launcher": metadata.get("launcher"),
        }
    )


def _collect_artifact(
    *,
    sample_dir: Path,
    row: dict[str, Any],
    index: int,
    output_dir: Path,
    artifact_base_uri: str | None,
    generation_run_id: str,
    generation_run_uid: str,
    manifest_id: str,
    materialize_uuid_artifacts: bool,
    experiment_overrides: list[str] | None,
    generation_backend: dict[str, Any],
) -> tuple[dict[str, Any], list[Issue]]:
    issues: list[Issue] = []
    name = str(row.get("name") or f"row_{index:06d}")
    sample_args_path = sample_dir / "sample_args.json"
    sample_outputs_path = sample_dir / "sample_outputs.json"

    sample_args = _read_json_if_exists(sample_args_path, issues, sample_name=name)
    sample_outputs = _read_json_if_exists(sample_outputs_path, issues, sample_name=name)
    sample_args_hash = file_sha256(sample_args_path) if sample_args_path.is_file() else None
    sample_outputs_hash = file_sha256(sample_outputs_path) if sample_outputs_path.is_file() else None
    status = _sample_status(sample_outputs)
    media_path = _find_media_file(sample_dir, sample_outputs)
    media_hash = file_sha256(media_path) if media_path is not None else None
    if sample_outputs is None and media_path is None:
        # Record an error: a warning would let a manifest with unaccounted
        # rows (no generation status, no media) validate clean and reach
        # downstream importers.
        issues.append(
            _issue(
                "error",
                "unresolved_sample_row",
                f"Sample {name!r}: no sample_outputs.json or media found under {sample_dir}",
            )
        )
    generation_config = _generation_config_record(
        row=row,
        sample_args=sample_args,
        experiment_overrides=experiment_overrides,
        generation_backend=generation_backend,
    )
    served_generation = _served_generation_sidecars(sample_dir=sample_dir, issues=issues, sample_name=name)

    artifact_id = _stable_uuid(
        "artifact",
        generation_run_uid,
        name,
        media_hash or "",
        sample_args_hash or "",
        sample_outputs_hash or "",
        stable_json_sha256(row),
    )
    canonical_filename = f"{artifact_id}{media_path.suffix}" if media_path is not None else None
    canonical_path: Path | None = None
    input_assets, input_asset_issues = _collect_input_assets(
        row=row,
        sample_args=sample_args,
        sample_dir=sample_dir,
        output_dir=output_dir,
        artifact_base_uri=artifact_base_uri,
        artifact_id=artifact_id,
        materialize_uuid_artifacts=materialize_uuid_artifacts,
    )
    issues.extend(input_asset_issues)
    if media_path is not None and canonical_filename is not None:
        canonical_path = media_path.with_name(canonical_filename)
        if materialize_uuid_artifacts:
            _materialize_uuid_artifact(
                source_path=media_path,
                canonical_path=canonical_path,
                artifact_id=artifact_id,
                manifest_id=manifest_id,
                generation_run_id=generation_run_id,
                generation_run_uid=generation_run_uid,
                sample_name=name,
                media_hash=media_hash,
                sample_args_hash=sample_args_hash,
                sample_outputs_hash=sample_outputs_hash,
                input_assets=input_assets,
                generation_config_key=generation_config["generation_config_key"],
            )
    else:
        issues.append(_issue("warning", "missing_media", f"Sample {name!r}: no generated media file found"))

    if media_path is not None and media_path.name != canonical_filename and not materialize_uuid_artifacts:
        issues.append(
            _issue(
                "warning",
                "legacy_media_filename",
                f"Sample {name!r}: media file {media_path.name!r} is not UUID-named",
            )
        )
    if not sample_outputs_path.is_file():
        issues.append(_issue("warning", "missing_sample_outputs", f"Sample {name!r}: sample_outputs.json is missing"))
    if not sample_args_path.is_file():
        issues.append(_issue("warning", "missing_sample_args", f"Sample {name!r}: sample_args.json is missing"))

    published_row = redact_secrets(row)
    sample_record = {
        "index": index,
        "name": name,
        "case_id": _metadata_value(row, "case_id"),
        "sample_id": _metadata_value(row, "sample_id"),
        "model_mode": row.get("model_mode") or _value_from_dict(sample_args, "model_mode"),
        "seed": row.get("seed") if "seed" in row else _value_from_dict(sample_args, "seed"),
        "prompt_sha256": _text_sha256(row.get("prompt") or _value_from_dict(sample_args, "prompt")),
        "input_row_sha256": stable_json_sha256(published_row),
        "input_row": published_row,
    }
    artifact = {
        "artifact_id": artifact_id,
        "generation_run_id": generation_run_id,
        "generation_run_uid": generation_run_uid,
        "status": status,
        "message": _value_from_dict(sample_outputs, "message"),
        "sample": sample_record,
        "generation_config_key": generation_config["generation_config_key"],
        "generation_config": generation_config,
        "served_generation": served_generation,
        "sidecars": {
            "sample_args_path": _relative_or_str(sample_args_path, output_dir) if sample_args_path.exists() else None,
            "sample_args_sha256": sample_args_hash,
            "sample_args": redact_secrets(sample_args) if sample_args is not None else None,
            "sample_outputs_path": _relative_or_str(sample_outputs_path, output_dir)
            if sample_outputs_path.exists()
            else None,
            "sample_outputs_sha256": sample_outputs_hash,
            "sample_outputs": redact_secrets(sample_outputs) if sample_outputs is not None else None,
        },
        "input_assets": input_assets,
        "media": _media_record(
            media_path=media_path,
            canonical_path=canonical_path if materialize_uuid_artifacts else None,
            canonical_filename=canonical_filename,
            media_hash=media_hash,
            output_dir=output_dir,
            artifact_base_uri=artifact_base_uri,
        ),
    }
    return artifact, issues


def _served_generation_sidecars(*, sample_dir: Path, issues: list[Issue], sample_name: str) -> dict[str, Any] | None:
    request = _read_first_json(
        sample_dir,
        ("generation_request.json", "effective_request_payload.json", "request_payload.json"),
        issues,
        sample_name=sample_name,
    )
    response = _read_first_json(
        sample_dir,
        ("generation_response.json", "curl_writeout.json"),
        issues,
        sample_name=sample_name,
    )
    models = _read_first_json(
        sample_dir,
        ("generation_models.json", "models.json"),
        issues,
        sample_name=sample_name,
    )
    backend = _read_first_json(
        sample_dir,
        ("generation_backend.json", "launch_metadata.json"),
        issues,
        sample_name=sample_name,
    )
    ffprobe = _read_first_json(
        sample_dir,
        ("ffprobe.json",),
        issues,
        sample_name=sample_name,
    )
    response_headers = _read_response_headers(sample_dir=sample_dir, issues=issues, sample_name=sample_name)
    record = _compact_dict(
        {
            "request": redact_secrets(request) if request is not None else None,
            "response": redact_secrets(response) if response is not None else None,
            "response_headers": redact_secrets(response_headers) if response_headers is not None else None,
            "models": redact_secrets(models) if models is not None else None,
            "backend": redact_secrets(backend) if backend is not None else None,
            "ffprobe": ffprobe,
        }
    )
    return record or None


def _read_first_json(
    sample_dir: Path,
    filenames: tuple[str, ...],
    issues: list[Issue],
    *,
    sample_name: str,
) -> Any:
    for filename in filenames:
        path = sample_dir / filename
        if path.is_file():
            return _read_json_if_exists(path, issues, sample_name=sample_name)
    return None


def _read_response_headers(
    *,
    sample_dir: Path,
    issues: list[Issue],
    sample_name: str,
) -> dict[str, Any] | None:
    json_headers = _read_first_json(
        sample_dir,
        ("generation_response_headers.json", "response_headers.json"),
        issues,
        sample_name=sample_name,
    )
    if json_headers is not None:
        return {"headers": json_headers}

    for filename in ("generation_response_headers.txt", "sync_response_headers.txt", "response_headers.txt"):
        path = sample_dir / filename
        if path.is_file():
            return _parse_header_text(path.read_text(errors="replace"))
    return None


def _parse_header_text(text: str) -> dict[str, Any]:
    # Only parsed headers are kept: unparsed raw lines cannot be classified by
    # key-based redaction and could carry credentials verbatim.
    headers: dict[str, str] = {}
    status_line: str | None = None
    for line in (raw_line.rstrip("\r") for raw_line in text.splitlines()):
        if not line:
            continue
        if line.upper().startswith("HTTP/"):
            status_line = line
            continue
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        headers[key.strip().lower()] = value.strip()
    return _compact_dict({"status_line": status_line, "headers": headers})


def _materialize_uuid_artifact(
    *,
    source_path: Path,
    canonical_path: Path,
    artifact_id: str,
    manifest_id: str,
    generation_run_id: str,
    generation_run_uid: str,
    sample_name: str,
    media_hash: str | None,
    sample_args_hash: str | None,
    sample_outputs_hash: str | None,
    input_assets: list[dict[str, Any]],
    generation_config_key: str,
) -> None:
    if source_path != canonical_path:
        if canonical_path.exists() and file_sha256(canonical_path) != media_hash:
            raise ValueError(f"Canonical artifact exists with different content: {canonical_path}")
        if not canonical_path.exists():
            shutil.copy2(source_path, canonical_path)

    sidecar_path = canonical_path.with_suffix(".json")
    sidecar = {
        "schema": ARTIFACT_SCHEMA,
        "schema_version": 1,
        "artifact_id": artifact_id,
        "manifest_id": manifest_id,
        "generation_run_id": generation_run_id,
        "generation_run_uid": generation_run_uid,
        "generation_config_key": generation_config_key,
        "sample_name": sample_name,
        "media": {
            "filename": canonical_path.name,
            "source_filename": source_path.name,
            "sha256": media_hash,
            "size_bytes": source_path.stat().st_size,
        },
        "input_assets": input_assets,
        "sample_args_sha256": sample_args_hash,
        "sample_outputs_sha256": sample_outputs_hash,
    }
    sidecar_path.write_text(json.dumps(sidecar, indent=2, sort_keys=True) + "\n")


def _collect_input_assets(
    *,
    row: dict[str, Any],
    sample_args: Any,
    sample_dir: Path,
    output_dir: Path,
    artifact_base_uri: str | None,
    artifact_id: str,
    materialize_uuid_artifacts: bool,
) -> tuple[list[dict[str, Any]], list[Issue]]:
    model_mode = row.get("model_mode") or _value_from_dict(sample_args, "model_mode")
    if model_mode != "image2video":
        return [], []

    issues: list[Issue] = []
    source_value = _value_from_dict(sample_args, "vision_path") or row.get("vision_path")
    original_value = row.get("vision_path") or source_value
    if not isinstance(source_value, str) or not source_value:
        return [], [_issue("warning", "missing_i2v_input_asset", "image2video sample is missing vision_path")]

    source_path = _resolve_input_asset_path(source_value, sample_dir)
    if source_path is None and isinstance(original_value, str):
        source_path = _resolve_input_asset_path(original_value, sample_dir)
    if source_path is None:
        return [], [
            _issue(
                "warning",
                "missing_i2v_input_asset",
                f"image2video vision_path could not be resolved to a local file: {_redact_source_value(source_value)}",
            )
        ]

    source_hash = file_sha256(source_path)
    asset_id = _stable_uuid(
        "input-asset",
        artifact_id,
        "conditioning_image",
        _redact_source_value(str(original_value or source_value)),
        source_hash,
    )
    canonical_path: Path | None = None
    if materialize_uuid_artifacts:
        canonical_path = sample_dir / f"{artifact_id}_input{source_path.suffix.lower()}"
        _materialize_input_asset(source_path=source_path, canonical_path=canonical_path, source_hash=source_hash)

    primary_path = canonical_path if canonical_path is not None else source_path
    primary_rel = Path(_relative_or_str(primary_path, output_dir))
    canonical_rel = Path(_relative_or_str(canonical_path, output_dir)) if canonical_path is not None else None
    source_rel = _relative_or_str(source_path, output_dir)
    source_uri = (
        _redact_source_value(original_value) if isinstance(original_value, str) and _is_uri(original_value) else None
    )
    source_path_value = source_rel if not (isinstance(original_value, str) and _is_uri(original_value)) else None

    return [
        {
            "asset_id": asset_id,
            "role": "conditioning_image",
            "source_field": "vision_path",
            "source_uri": source_uri,
            "source_path": source_path_value,
            "filename": primary_path.name,
            "path": primary_rel.as_posix(),
            "uri": _join_uri(artifact_base_uri, primary_rel),
            "canonical_path": canonical_rel.as_posix() if canonical_rel is not None else None,
            "canonical_uri": _join_uri(artifact_base_uri, canonical_rel) if canonical_rel is not None else None,
            "sha256": source_hash,
            "size_bytes": source_path.stat().st_size,
            "mime_type": mimetypes.guess_type(source_path.name)[0] or "application/octet-stream",
        }
    ], issues


def _materialize_input_asset(*, source_path: Path, canonical_path: Path, source_hash: str) -> None:
    if source_path == canonical_path:
        return
    if canonical_path.exists() and file_sha256(canonical_path) != source_hash:
        raise ValueError(f"Canonical input asset exists with different content: {canonical_path}")
    if not canonical_path.exists():
        shutil.copy2(source_path, canonical_path)


def _resolve_input_asset_path(source_value: str, sample_dir: Path) -> Path | None:
    candidates: list[Path] = []
    if _is_uri(source_value):
        suffix = Path(urlsplit(source_value).path).suffix.lower()
        if suffix in IMAGE_SUFFIXES:
            candidates.append(sample_dir / f"vision{suffix}")
    else:
        path = Path(source_value)
        candidates.append(path)
        if not path.is_absolute():
            candidates.extend([sample_dir / path, sample_dir.parent / path])
    candidates.extend(sample_dir / f"vision{suffix}" for suffix in sorted(IMAGE_SUFFIXES))

    for candidate in candidates:
        if candidate.is_file() and candidate.suffix.lower() in IMAGE_SUFFIXES:
            return candidate
    return None


def _media_record(
    *,
    media_path: Path | None,
    canonical_path: Path | None,
    canonical_filename: str | None,
    media_hash: str | None,
    output_dir: Path,
    artifact_base_uri: str | None,
) -> dict[str, Any]:
    if media_path is None:
        return {
            "filename": None,
            "canonical_filename": canonical_filename,
            "source_filename": None,
            "source_path": None,
            "canonical_path": None,
            "source_uri": None,
            "canonical_uri": None,
            "sha256": None,
            "size_bytes": None,
            "legacy_filename": None,
        }

    source_rel = Path(_relative_or_str(media_path, output_dir))
    canonical_rel = Path(_relative_or_str(canonical_path, output_dir)) if canonical_path is not None else None
    primary_path = canonical_path if canonical_path is not None else media_path
    primary_rel = canonical_rel if canonical_rel is not None else source_rel
    return {
        "filename": primary_path.name,
        "canonical_filename": canonical_filename,
        "source_filename": media_path.name,
        "path": primary_rel.as_posix(),
        "uri": _join_uri(artifact_base_uri, primary_rel),
        "source_path": source_rel.as_posix(),
        "canonical_path": canonical_rel.as_posix() if canonical_rel is not None else None,
        "source_uri": _join_uri(artifact_base_uri, source_rel),
        "canonical_uri": _join_uri(artifact_base_uri, canonical_rel) if canonical_rel is not None else None,
        "sha256": media_hash,
        "size_bytes": media_path.stat().st_size,
        "legacy_filename": media_path.name if media_path.name in LEGACY_MEDIA_NAMES else None,
    }


def _resolve_sample_dir(sample_dir: Path, issues: list[Issue], *, sample_name: str, num_outputs: Any) -> Path:
    """Accept flat and legacy indexed output layouts, without picking files left by an older run."""
    if not sample_dir.is_dir():
        return sample_dir
    indexed = []
    for child in sample_dir.iterdir():
        if not child.name.isdigit() or not child.is_dir():
            continue
        receipt = child / "sample_outputs.json"
        if not receipt.is_file() and _find_media_file(child, None) is None:
            continue
        # A separate sample named e.g. "scene/0" is not an indexed output of "scene".
        outputs = _dict_or_empty(_read_json_if_exists(receipt, issues, sample_name=sample_name))
        args = _dict_or_empty(outputs.get("args"))
        if not args:
            args = _dict_or_empty(_read_json_if_exists(child / "sample_args.json", issues, sample_name=sample_name))
        if args.get("name") == f"{sample_name}/{child.name}":
            continue
        indexed.append(child)
    hint = "Use a fresh output directory when changing num_outputs for evaluation."
    if not indexed:
        # A multi-output rerun may stop before writing /0. Never reuse a previous flat result.
        # Invalid requests can still leave a sample-level skip receipt without generating media.
        if isinstance(num_outputs, int) and num_outputs > 1:
            flat = _read_json_if_exists(sample_dir / "sample_outputs.json", [], sample_name=sample_name)
            if _sample_status(flat) == "success" or _find_media_file(sample_dir, None) is not None:
                raise ValueError(f"Sample {sample_name!r} has a flat output for num_outputs={num_outputs}. {hint}")
        return sample_dir

    if (sample_dir / "sample_outputs.json").is_file() or _find_media_file(sample_dir, None) is not None:
        raise ValueError(f"Sample {sample_name!r} has both flat and indexed outputs. {hint}")
    indexed.sort(key=lambda child: int(child.name))
    if isinstance(num_outputs, int) and num_outputs > 0 and int(indexed[-1].name) >= num_outputs:
        raise ValueError(f"Sample {sample_name!r} has an output index outside num_outputs={num_outputs}. {hint}")
    # Higher indices use different seeds and cannot stand in for the first output.
    if int(indexed[0].name) != 0:
        raise ValueError(f"Sample {sample_name!r} is missing output index 0. {hint}")
    if len(indexed) > 1:
        issues.append(
            _issue(
                "warning",
                "multiple_indexed_generations",
                f"Sample {sample_name!r}: {len(indexed)} indexed generation directories found; "
                f"only {indexed[0].name!r} is collected into the manifest",
            )
        )
    return indexed[0]


def _find_media_file(sample_dir: Path, sample_outputs: Any) -> Path | None:
    candidates: list[Path] = []
    is_transfer_output = False
    has_declared_files = False
    if isinstance(sample_outputs, dict):
        args = sample_outputs.get("args")
        # Default center-crop/model RGB Transfer has no geometry or native debug metadata.
        # Multiview and sensor Transfer use different primary-output contracts.
        if isinstance(args, dict):
            is_transfer_output = args.get("transfer_resize_mode") in ("center_crop", "direct_resize") and all(
                args.get(key) is None for key in ("multiview", "lidar", "radar")
            )
        for output in _list_or_empty(sample_outputs.get("outputs")):
            if isinstance(output, dict):
                content = output.get("content")
                if isinstance(content, dict) and ("transfer_geometry" in content or "native_vision_file" in content):
                    is_transfer_output = True
                for raw_file in _list_or_empty(output.get("files")):
                    if isinstance(raw_file, str):
                        # Keep missing declarations authoritative: resolving first would drop
                        # them and allow a stale directory artifact to hide a failed output.
                        has_declared_files = True
                        candidate = _resolve_output_file(
                            sample_dir, raw_file, allow_parent_fallback=not is_transfer_output
                        )
                        if candidate is not None:
                            candidates.append(candidate)

    # Reused directories may contain an older media format or a stale muxed video.
    # Only legacy Transfer sidecars without file declarations may use directory discovery.
    if sample_dir.is_dir() and not (is_transfer_output and has_declared_files):
        for path in sample_dir.iterdir():
            if path.is_file() and path.suffix.lower() in MEDIA_SUFFIXES:
                candidates.append(path)

    # Transfer writes the requested model- or source-size RGB to vision.*.
    # Bind evaluation to that delivered artifact, never a native debug copy,
    # control, or preview when the primary output is missing.
    if is_transfer_output:
        primary = _select_media_candidate([path for path in candidates if path.name in LEGACY_MEDIA_NAMES])
        if primary is None or primary.stat().st_size == 0:
            raise ValueError(f"Transfer output has no nonempty primary vision media under {sample_dir}")
        return primary

    return _select_media_candidate(candidates)


def _select_media_candidate(candidates: list[Path]) -> Path | None:
    unique_candidates = sorted(set(candidates), key=lambda p: p.name)
    for legacy_name in LEGACY_MEDIA_NAMES:
        for candidate in unique_candidates:
            if candidate.name == legacy_name:
                return candidate
    non_preview = [p for p in unique_candidates if not p.stem.endswith(("_input", "_preview"))]
    return non_preview[0] if non_preview else (unique_candidates[0] if unique_candidates else None)


def _resolve_output_file(sample_dir: Path, raw_file: str, *, allow_parent_fallback: bool = True) -> Path | None:
    path = Path(raw_file)
    candidates = [path] if path.is_absolute() else [sample_dir / path]
    # A bare Transfer filename belongs to this sample, never an older flat-layout output.
    if not path.is_absolute() and (allow_parent_fallback or path.parent != Path(".")):
        candidates.append(sample_dir.parent / path)
    # The inference CLI records full CWD-relative output paths when --output-dir is relative.
    # Accept those for this sample without looking up an unrelated bare filename in the CWD.
    if not path.is_absolute() and path.parent.resolve() == sample_dir.resolve():
        candidates.insert(0, path)
    for candidate in candidates:
        if candidate.is_file() and candidate.suffix.lower() in MEDIA_SUFFIXES:
            return candidate
    return None


def _read_json_if_exists(path: Path, issues: list[Issue], *, sample_name: str) -> Any:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as e:
        issues.append(_issue("warning", "invalid_sidecar_json", f"Sample {sample_name!r}: {path.name}: {e.msg}"))
        return None


def _sample_status(sample_outputs: Any) -> str:
    if isinstance(sample_outputs, dict):
        status = sample_outputs.get("status")
        if isinstance(status, str):
            return status
    return "missing"


def _maybe_hash_checkpoint(checkpoint_path: str) -> str | None:
    path = Path(checkpoint_path)
    if path.is_file():
        return file_sha256(path)
    return None


def _infer_checkpoint_source(checkpoint_path: str) -> str:
    if checkpoint_path.startswith("s3://"):
        return "object_store"
    if checkpoint_path.startswith("hf://") or "huggingface.co/" in checkpoint_path:
        return "huggingface"
    path = Path(checkpoint_path)
    if path.exists():
        return "local"
    return "registry_alias"


def _infer_registry_name(checkpoint_path: str, source_hint: str) -> str | None:
    if source_hint != "registry_alias" or _is_uri(checkpoint_path):
        return None
    path = Path(checkpoint_path)
    if path.exists() or path.is_absolute():
        return None
    return checkpoint_path


def _uri_scheme(value: str) -> str | None:
    if _is_uri(value):
        return urlsplit(value).scheme or None
    path = Path(value)
    if path.exists() or path.is_absolute():
        return "file"
    return None


def _stable_key(payload: dict[str, Any]) -> str:
    return f"sha256:{stable_json_sha256(payload)}"


def _stable_uuid(*parts: str) -> str:
    return str(uuid.uuid5(_NAMESPACE, stable_json(list(parts))))


def _relative_or_str(path: Path | None, root: Path) -> str:
    if path is None:
        return ""
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return str(path)


def _join_uri(root_uri: str | None, relative_path: Path | None) -> str | None:
    if relative_path is None:
        return None
    rel = relative_path.as_posix()
    if not root_uri:
        return rel
    return f"{root_uri.rstrip('/')}/{rel}"


def _is_uri(value: str) -> bool:
    return "://" in value


def _record_relpath(record: dict[str, Any]) -> str | None:
    # "filename" is deliberately not a fallback: it is a display name, and a
    # bare basename always looks portable even when the file was never
    # materialized into the bundle.
    for key in ("relpath", "path", "canonical_path"):
        value = _string_or_none(record.get(key))
        if value and _is_portable_relpath(value):
            return value
    return None


def _is_portable_relpath(value: str) -> bool:
    text = value.strip()
    if not text or _is_uri(text) or text.startswith(("/", "~")):
        return False
    return not any(part in {"", ".", ".."} for part in Path(text).parts)


def _guess_mime_type(filename: Any) -> str | None:
    if not isinstance(filename, str) or not filename:
        return None
    return mimetypes.guess_type(filename)[0]


def _first_string(metadata: dict[str, Any], *keys: str, fallback: Any = None) -> str | None:
    for key in keys:
        value = _string_or_none(metadata.get(key))
        if value is not None:
            return value
    return _string_or_none(fallback)


def _hf_repo_id_from_locator(value: Any) -> str | None:
    locator = _string_or_none(value)
    if locator is None:
        return None
    if locator.startswith("hf://"):
        rest = locator[len("hf://") :].split("@", 1)[0].strip("/")
        return rest if _looks_like_hf_repo_id(rest) else None
    if "huggingface.co/" in locator:
        path = urlsplit(locator).path.strip("/")
        parts = path.split("/")
        if len(parts) >= 2:
            candidate = "/".join(parts[:2])
            return candidate if _looks_like_hf_repo_id(candidate) else None
    return locator if _looks_like_hf_repo_id(locator) else None


def _looks_like_hf_repo_id(value: str) -> bool:
    return bool(re.fullmatch(r"[\w.-]+/[\w.-]+", value))


def _text_sha256(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    return sha256(value.encode("utf-8")).hexdigest()


def _first_present(*values: Any) -> Any:
    for value in values:
        if value is not None:
            return value
    return None


def _normalize_string_list(values: list[str]) -> list[str]:
    return [value.strip() for value in values if value.strip()]


def _compact_dict(value: Any) -> Any:
    if isinstance(value, dict):
        compacted = {}
        for key, item in value.items():
            compacted_item = _compact_dict(item)
            if compacted_item is not None and compacted_item != {} and compacted_item != []:
                compacted[key] = compacted_item
        return compacted
    if isinstance(value, list):
        return [
            compacted_item
            for item in value
            if (compacted_item := _compact_dict(item)) is not None and compacted_item != {} and compacted_item != []
        ]
    return value


def _redact_source_value(value: str) -> str:
    if not _is_uri(value):
        return value
    parts = urlsplit(value)
    netloc = parts.netloc
    if parts.username or parts.password:
        host = parts.hostname or ""
        netloc = f"{REDACTED}@{host}" if parts.port is None else f"{REDACTED}@{host}:{parts.port}"
    query = urlencode(
        [
            (key, REDACTED if _is_secret_query_param(key) else query_value)
            for key, query_value in parse_qsl(parts.query, keep_blank_values=True)
        ]
    )
    fragment = REDACTED if _SECRET_KEY_RE.search(parts.fragment) else parts.fragment
    return urlunsplit((parts.scheme, netloc, parts.path, query, fragment))


def _is_secret_query_param(key: str) -> bool:
    return key.lower() in _SECRET_QUERY_PARAMS or bool(_SECRET_KEY_RE.search(key))


def _redact_optional_uri(value: str | None) -> str | None:
    return _redact_source_value(value) if value else value


def _redact_command(command: str | None) -> str | None:
    """Redact secret-bearing flag values and URI credentials in a recorded command line."""
    if not command:
        return command
    try:
        # Recorded commands shell-quote their argv tokens, so quoted values with
        # spaces must be parsed as single tokens or a secret could partially leak.
        tokens = shlex.split(command)
    except ValueError:
        # Unbalanced quoting in a hand-supplied command line: tokenization is
        # unreliable, so fail secure by greedily masking whole value runs.
        return _redact_command_tokens(command.split(), greedy_values=True, requote=False)
    return _redact_command_tokens(tokens, greedy_values=False, requote=True)


def _redact_command_tokens(tokens: list[str], *, greedy_values: bool, requote: bool) -> str:
    """Redact command tokens.

    With ``greedy_values`` every token after a secret flag is masked until the
    next flag-like token, because unreliable tokenization may have split a
    quoted secret value into several tokens.
    """
    redacted_tokens: list[str] = []
    masking = False
    for token in tokens:
        if masking:
            if token == "=":
                continue
            if greedy_values and token.startswith("-"):
                masking = False
            else:
                if not redacted_tokens or redacted_tokens[-1] != REDACTED:
                    redacted_tokens.append(REDACTED)
                if not greedy_values:
                    masking = False
                continue
        key, separator, value = token.partition("=")
        if separator and _SECRET_KEY_RE.search(key):
            # Covers both flag form (--api-key=...) and env prefix form (HF_TOKEN=...).
            redacted_tokens.append(f"{key}={REDACTED}")
            masking = greedy_values
            continue
        if key.startswith("-") and _SECRET_KEY_RE.search(key):
            redacted_tokens.append(token)
            masking = True
            continue
        if _is_uri(token):
            # Process a whole URI before generic key=value handling. Otherwise
            # the first '=' in a bare signed URL's query splits the URI and
            # leaves its secret value outside the URI-redaction path.
            redacted_tokens.append(_redact_source_value(token))
            continue
        if separator:
            redacted_tokens.append(f"{key}={_redact_source_value(value)}")
        else:
            redacted_tokens.append(_redact_source_value(token))
    if requote:
        return " ".join(shlex.quote(token) for token in redacted_tokens)
    return " ".join(redacted_tokens)


def _value_from_dict(value: Any, key: str) -> Any:
    return value.get(key) if isinstance(value, dict) else None


def _string_or_none(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def _metadata_value(row: dict[str, Any], key: str) -> Any:
    if key in row:
        return row[key]
    extra = row.get("extra")
    return extra.get(key) if isinstance(extra, dict) else None


def _dict_or_empty(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _list_or_empty(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _issue(severity: str, code: str, message: str) -> Issue:
    return {
        "severity": severity,
        "code": code,
        "message": message,
    }


def _raise_if_errors(issues: list[Issue]) -> None:
    errors = [issue for issue in issues if issue.get("severity") == "error"]
    if errors:
        raise ValueError("; ".join(issue["message"] for issue in errors))
