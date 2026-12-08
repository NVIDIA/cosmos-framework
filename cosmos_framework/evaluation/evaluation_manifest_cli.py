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

"""Build and validate Cosmos3 generation manifests for evaluation handoff."""

import argparse
import json
import sys
from pathlib import Path

from cosmos_framework.evaluation.evaluation_manifest import (
    collect_generation_manifest,
    detect_git_commit,
    validate_jsonl,
    validate_manifest,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate_jsonl_parser = subparsers.add_parser("validate-jsonl", help="Validate an evaluation input JSONL")
    validate_jsonl_parser.add_argument("-i", "--input-jsonl", type=Path, required=True)

    collect_parser = subparsers.add_parser("collect-run", help="Collect a manifest from a completed output directory")
    collect_parser.add_argument("-i", "--input-jsonl", type=Path, required=True)
    collect_parser.add_argument("-o", "--output-dir", type=Path, required=True)
    collect_parser.add_argument("--manifest-out", type=Path, required=True)
    collect_parser.add_argument(
        "--manifest-schema-version",
        type=int,
        choices=(1, 2),
        default=2,
        help="Manifest schema to write. v2 is the strict Quorum handoff schema; v1 is retained as a fallback.",
    )
    collect_parser.add_argument("--checkpoint-path", required=True)
    collect_parser.add_argument("--checkpoint-hash")
    collect_parser.add_argument("--model-family", default="Cosmos3")
    collect_parser.add_argument("--model-tier")
    collect_parser.add_argument("--model-variant")
    collect_parser.add_argument("--variant-tag", action="append", dest="variant_tags", default=[])
    collect_parser.add_argument("--base-checkpoint")
    collect_parser.add_argument("--base-checkpoint-digest")
    collect_parser.add_argument("--parent-checkpoint")
    collect_parser.add_argument("--parent-checkpoint-digest")
    collect_parser.add_argument("--training-method")
    collect_parser.add_argument("--training-config-uri")
    collect_parser.add_argument("--training-config-sha256")
    collect_parser.add_argument("--training-recipe-name")
    collect_parser.add_argument("--training-run-uri")
    collect_parser.add_argument("--training-dataset-manifest-uri")
    collect_parser.add_argument("--training-dataset-manifest-sha256")
    collect_parser.add_argument("--code-repo")
    collect_parser.add_argument("--git-commit")
    collect_parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    collect_parser.add_argument("--container-image")
    collect_parser.add_argument("--checkpoint-source", help="Open checkpoint source hint, not a closed enum")
    collect_parser.add_argument("--checkpoint-provider")
    collect_parser.add_argument("--checkpoint-registry-name")
    collect_parser.add_argument("--checkpoint-revision")
    collect_parser.add_argument("--checkpoint-digest-type")
    collect_parser.add_argument(
        "--checkpoint-metadata-json",
        help="JSON object with registry/HF/object-store checkpoint provenance fields",
    )
    collect_parser.add_argument("--experiment-override", action="append", dest="experiment_overrides", default=[])
    collect_parser.add_argument("--scheduler")
    collect_parser.add_argument("--scheduler-job-id")
    collect_parser.add_argument("--command-line")
    collect_parser.add_argument(
        "--generation-backend-type",
        help="Open generation backend label, such as cosmos3_inference or vllm_omni_http",
    )
    collect_parser.add_argument(
        "--generation-backend-metadata-json",
        help="JSON object with served/backend launch metadata, such as vLLM version, TP size, and route",
    )
    collect_parser.add_argument(
        "--artifact-base-uri",
        help="Optional URI base for resolving relative artifact media paths outside bundle-aware importers",
    )
    collect_parser.add_argument(
        "--output-root-uri",
        help="Deprecated alias for --artifact-base-uri",
    )
    collect_parser.add_argument("--created-at")
    collect_parser.add_argument("--created-by")
    collect_parser.add_argument(
        "--generation-run-id",
        help=(
            "Optional human/legacy run label. A separate generation_run_uid is always generated for machine identity."
        ),
    )
    collect_parser.add_argument("--manifest-id")
    collect_parser.add_argument(
        "--materialize-uuid-artifacts",
        action="store_true",
        help="Copy legacy vision.* outputs to UUID-named files and write per-artifact JSON sidecars",
    )

    validate_manifest_parser = subparsers.add_parser("validate-manifest", help="Validate a collected manifest")
    validate_manifest_parser.add_argument("-m", "--manifest", type=Path, required=True)

    args = parser.parse_args()
    if args.command == "validate-jsonl":
        _, issues = validate_jsonl(args.input_jsonl)
        _print_result(issues)
        sys.exit(_exit_code(issues))

    if args.command == "collect-run":
        git_commit = args.git_commit or detect_git_commit(args.repo_root)
        try:
            manifest = _collect_run_manifest(args, git_commit)
        except ValueError as exc:
            raise SystemExit(f"collect-run failed: {exc}") from exc
        _print_result(manifest["issues"], extra={"manifest": str(args.manifest_out)})
        sys.exit(_exit_code(manifest["issues"]))

    if args.command == "validate-manifest":
        try:
            manifest_text = args.manifest.read_text()
        except OSError as exc:
            raise SystemExit(f"--manifest could not be read: {exc}") from exc
        try:
            manifest = json.loads(manifest_text)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"--manifest is not valid JSON: {exc}") from exc
        issues = validate_manifest(manifest)
        _print_result(issues)
        sys.exit(_exit_code(issues))


def _collect_run_manifest(args: argparse.Namespace, git_commit: str | None) -> dict:
    return collect_generation_manifest(
        input_jsonl=args.input_jsonl,
        output_dir=args.output_dir,
        checkpoint_path=args.checkpoint_path,
        manifest_out=args.manifest_out,
        manifest_id=args.manifest_id,
        generation_run_id=args.generation_run_id,
        created_at=args.created_at,
        created_by=args.created_by,
        model_family=args.model_family,
        model_tier=args.model_tier,
        model_variant=args.model_variant,
        variant_tags=args.variant_tags,
        checkpoint_hash=args.checkpoint_hash,
        checkpoint_digest_type=args.checkpoint_digest_type,
        checkpoint_source=args.checkpoint_source,
        checkpoint_provider=args.checkpoint_provider,
        checkpoint_registry_name=args.checkpoint_registry_name,
        checkpoint_revision=args.checkpoint_revision,
        checkpoint_metadata=_parse_optional_json_object(args.checkpoint_metadata_json, "--checkpoint-metadata-json"),
        base_checkpoint=args.base_checkpoint,
        base_checkpoint_digest=args.base_checkpoint_digest,
        parent_checkpoint=args.parent_checkpoint,
        parent_checkpoint_digest=args.parent_checkpoint_digest,
        training_method=args.training_method,
        training_config_uri=args.training_config_uri,
        training_config_sha256=args.training_config_sha256,
        training_recipe_name=args.training_recipe_name,
        training_run_uri=args.training_run_uri,
        training_dataset_manifest_uri=args.training_dataset_manifest_uri,
        training_dataset_manifest_sha256=args.training_dataset_manifest_sha256,
        experiment_overrides=args.experiment_overrides,
        code_repo=args.code_repo,
        git_commit=git_commit,
        container_image=args.container_image,
        scheduler=args.scheduler,
        scheduler_job_id=args.scheduler_job_id,
        command=args.command_line,
        generation_backend_type=args.generation_backend_type,
        generation_backend_metadata=_parse_optional_json_object(
            args.generation_backend_metadata_json, "--generation-backend-metadata-json"
        ),
        artifact_base_uri=args.artifact_base_uri,
        output_root_uri=args.output_root_uri,
        materialize_uuid_artifacts=args.materialize_uuid_artifacts,
        manifest_schema_version=args.manifest_schema_version,
    )


def _print_result(issues: list[dict[str, str]], *, extra: dict[str, str] | None = None) -> None:
    result = {
        "status": "error" if _exit_code(issues) else "ok",
        "issues": issues,
    }
    if extra:
        result.update(extra)
    print(json.dumps(result, indent=2, sort_keys=True))


def _parse_optional_json_object(raw_json: str | None, flag_name: str) -> dict | None:
    if raw_json is None:
        return None
    try:
        value = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"{flag_name} must be valid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise SystemExit(f"{flag_name} must be a JSON object")
    return value


def _exit_code(issues: list[dict[str, str]]) -> int:
    return 1 if any(issue.get("severity") == "error" for issue in issues) else 0


if __name__ == "__main__":
    main()
