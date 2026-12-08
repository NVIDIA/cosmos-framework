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

"""CLI for the vision-task reconstruction quality benchmark.

Launch with ``torchrun`` (each rank evaluates a strided shard of every
benchmark) or as a plain single-GPU process. See README.md in this directory
for dataset locations, canonical commands, and the current reference table.

Example::

    torchrun --nproc_per_node=4 -m cosmos_framework.evaluation.tokenizer.visual.vision \\
        --recon_model wan2pt2 \\
        --checkpoint s3://bucket/pretrained/tokenizers/video/wan2pt2/Wan2.2_VAE.pth \\
        --checkpoint_iteration 0 \\
        --s3_credential credentials/gcp_training.secret \\
        --tasks depth,normal,seg \\
        --output_dir logs/vision_bench_wan2pt2
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cosmos_framework.evaluation.tokenizer.visual.offline.cli import (
    resolve_evaluation_checkpoint_identity,
    resolve_evaluation_config_identity,
    resolve_evaluation_source_identity,
)
from cosmos_framework.evaluation.tokenizer.visual.offline.validation import (
    validate_reportable_compute_contract,
    validate_reportable_source_identity,
)
from cosmos_framework.evaluation.tokenizer.visual.sample_coverage import (
    validate_executed_sample_manifest,
)
from cosmos_framework.evaluation.tokenizer.visual.vision import codecs, metrics, seg_decode
from cosmos_framework.evaluation.tokenizer.visual.vision.coverage import validate_vision_task_coverage
from cosmos_framework.evaluation.tokenizer.visual.vision.data import (
    BUNDLE_MANIFEST_SHA256,
    BUNDLE_SHA256_MANIFEST_SHA256,
    SPARSE_DEPTH_BENCHMARKS,
    TASKS,
    BundleItem,
    VisionBenchmarkBundle,
    resolve_bundle,
)
from cosmos_framework.evaluation.tokenizer.visual.vision.runner import (
    RECON_MODELS,
    TaskImageReconstructor,
    load_reconstructor,
)
from cosmos_framework.runtime.logging import log

# Benchmarks averaged into the headline summary numbers (matches the reference
# table): depth uses the densely-completed protocol for KITTI/ETH3D and EXCLUDES
# nuScenes (sparse LiDAR, no completion control available); normal averages all
# five benchmarks.
DEPTH_SUMMARY_BENCHMARKS = ("nyuv2", "kitti", "eth3d", "diode_indoor", "ibims", "diode_outdoor")


def _resolve_vision_checkpoint_identity(args: argparse.Namespace) -> dict[str, object]:
    """Resolve the observed checkpoint identity without replacing it with an expected digest."""
    return resolve_evaluation_checkpoint_identity(args.checkpoint, args.s3_credential)


def _resolve_vision_source_config_identity(args: argparse.Namespace) -> dict[str, object]:
    """Resolve source and entry-config identities using the offline evaluation contract."""
    return {
        "config_identity": resolve_evaluation_config_identity(args.config),
        "source_identity": resolve_evaluation_source_identity(),
    }


def _coordinated_resolve_vision_checkpoint_identity(
    args: argparse.Namespace,
    world_size: int,
) -> dict[str, object]:
    """Resolve one checkpoint identity on every rank and fail collectively on disagreement."""
    try:
        local_payload: dict[str, object] = {"identity": _resolve_vision_checkpoint_identity(args)}
    except Exception as error:
        local_payload = {"error": f"{type(error).__name__}: {error}"}
    if world_size == 1:
        gathered_payloads: list[dict[str, object] | None] = [local_payload]
    else:
        gathered_payloads = [None] * world_size
        torch.distributed.all_gather_object(gathered_payloads, local_payload)

    failures: list[str] = []
    identities: list[dict[str, object]] = []
    for rank, payload in enumerate(gathered_payloads):
        if not isinstance(payload, dict):
            failures.append(f"rank {rank}: missing checkpoint-identity payload")
            continue
        error = payload.get("error")
        identity = payload.get("identity")
        if isinstance(error, str):
            failures.append(f"rank {rank}: {error}")
        elif isinstance(identity, dict):
            identities.append(identity)
        else:
            failures.append(f"rank {rank}: invalid checkpoint-identity payload")
    if failures:
        raise RuntimeError("Checkpoint identity resolution failed: " + "; ".join(failures))
    if len(identities) != world_size or any(identity != identities[0] for identity in identities[1:]):
        raise RuntimeError("Checkpoint identity differs across distributed vision-evaluation ranks.")
    return identities[0]


def _coordinated_validate_loader_checkpoint_digest(
    local_digest: str | None,
    world_size: int,
) -> tuple[str, list[str]]:
    """Return the common digest and auditable per-rank vector for identical loaded snapshots."""
    if world_size == 1:
        gathered_digests: list[object | None] = [local_digest]
    else:
        gathered_digests = [None] * world_size
        torch.distributed.all_gather_object(gathered_digests, local_digest)

    failures = [f"rank {rank}: {digest!r}" for rank, digest in enumerate(gathered_digests) if not _is_sha256(digest)]
    if failures:
        raise RuntimeError("Vision checkpoint loader returned invalid private-snapshot digests: " + "; ".join(failures))
    digests = [str(digest) for digest in gathered_digests]
    if len(digests) != world_size or any(digest != digests[0] for digest in digests[1:]):
        rank_digests = ", ".join(f"rank {rank}={digest}" for rank, digest in enumerate(digests))
        raise RuntimeError(
            "Checkpoint loader snapshot digest differs across distributed vision-evaluation ranks: " + rank_digests
        )
    return digests[0], digests


def _coordinated_resolve_vision_source_config_identity(
    args: argparse.Namespace,
    world_size: int,
) -> dict[str, object]:
    """Resolve source/config identities on every rank and fail collectively on disagreement."""
    try:
        local_payload: dict[str, object] = {"identity": _resolve_vision_source_config_identity(args)}
    except Exception as error:
        local_payload = {"error": f"{type(error).__name__}: {error}"}
    if world_size == 1:
        gathered_payloads: list[dict[str, object] | None] = [local_payload]
    else:
        gathered_payloads = [None] * world_size
        torch.distributed.all_gather_object(gathered_payloads, local_payload)

    failures: list[str] = []
    identities: list[dict[str, object]] = []
    for rank, payload in enumerate(gathered_payloads):
        if not isinstance(payload, dict):
            failures.append(f"rank {rank}: missing source/config-identity payload")
            continue
        error = payload.get("error")
        identity = payload.get("identity")
        if isinstance(error, str):
            failures.append(f"rank {rank}: {error}")
        elif isinstance(identity, dict):
            identities.append(identity)
        else:
            failures.append(f"rank {rank}: invalid source/config-identity payload")
    if failures:
        raise RuntimeError("Source/config identity resolution failed: " + "; ".join(failures))
    if len(identities) != world_size or any(identity != identities[0] for identity in identities[1:]):
        raise RuntimeError("Source/config identity differs across distributed vision-evaluation ranks.")
    return identities[0]


def _verify_vision_checkpoint_identity_unchanged(
    expected_identity: dict[str, object],
    current_identity: dict[str, object],
    *,
    phase: str,
) -> None:
    """Fail when checkpoint provenance changes after the initial pre-load capture."""
    if current_identity != expected_identity:
        raise RuntimeError(
            f"Checkpoint identity changed {phase}; refusing to publish a standalone vision artifact. "
            f"before={expected_identity!r}, after={current_identity!r}."
        )


def _verify_vision_source_config_identity_unchanged(
    expected_identity: dict[str, object],
    current_identity: dict[str, object],
    *,
    phase: str,
) -> None:
    """Fail when source or config provenance changes after the initial capture."""
    if current_identity != expected_identity:
        changed_keys = sorted(
            key
            for key in set(expected_identity) | set(current_identity)
            if expected_identity.get(key) != current_identity.get(key)
        )
        raise RuntimeError(
            f"Evaluation source/config identity changed {phase}; refusing to publish a standalone vision artifact. "
            f"Changed identities: {changed_keys}."
        )


def _is_sha256(value: object) -> bool:
    """Return whether one value is a canonical lowercase SHA256 digest."""
    return isinstance(value, str) and len(value) == 64 and all(character in "0123456789abcdef" for character in value)


def _resolve_vision_checkpoint_iteration(
    checkpoint: str,
    explicit_iteration: int | None,
) -> tuple[int | None, str | None, str | None]:
    """Resolve checkpoint iteration, its source, and any identity ambiguity."""
    match = re.search(r"(?:^|/)iter_(\d{9})(?:/|\.pt|$)", checkpoint)
    inferred_iteration = int(match.group(1)) if match is not None else None
    if explicit_iteration is not None and explicit_iteration < 0:
        return None, None, f"checkpoint iteration must be non-negative, got {explicit_iteration}"
    if explicit_iteration is not None and inferred_iteration is not None and explicit_iteration != inferred_iteration:
        return (
            explicit_iteration,
            "cli",
            f"explicit checkpoint iteration {explicit_iteration} does not match URI iteration {inferred_iteration}",
        )
    if explicit_iteration is not None:
        return explicit_iteration, "cli", None
    if inferred_iteration is not None:
        return inferred_iteration, "checkpoint_uri", None
    return None, None, None


def _resolve_vision_job_id(explicit_job_id: str | None) -> tuple[str | None, str | None]:
    """Resolve the producing job ID from the CLI or Slurm environment."""
    if explicit_job_id is not None and explicit_job_id.strip():
        return explicit_job_id.strip(), "cli"
    slurm_job_id = os.environ.get("SLURM_JOB_ID")
    if slurm_job_id is not None and slurm_job_id.strip():
        return slurm_job_id.strip(), "SLURM_JOB_ID"
    return None, None


def _validate_vision_run_provenance(results: dict[str, Any]) -> None:
    """Require checkpoint iteration, producing job, and exact artifact output identity."""
    loader_verified_sha256 = results.get("checkpoint_loader_verified_sha256")
    if not _is_sha256(loader_verified_sha256):
        raise ValueError("Standalone vision artifact has no digest for the private checkpoint snapshot loaded.")
    world_size = results.get("world_size")
    if isinstance(world_size, bool) or not isinstance(world_size, int) or world_size <= 0:
        raise ValueError("Standalone vision artifact has no valid evaluation world size.")
    loader_digests_by_rank = results.get("checkpoint_loader_verified_sha256_by_rank")
    if (
        not isinstance(loader_digests_by_rank, list)
        or len(loader_digests_by_rank) != world_size
        or any(not _is_sha256(digest) or digest != loader_verified_sha256 for digest in loader_digests_by_rank)
    ):
        raise ValueError("Standalone vision artifact does not prove identical checkpoint bytes on every rank.")
    checkpoint_iteration = results.get("checkpoint_iteration")
    if isinstance(checkpoint_iteration, bool) or not isinstance(checkpoint_iteration, int) or checkpoint_iteration < 0:
        raise ValueError("Standalone vision artifact has no valid checkpoint iteration.")
    if results.get("checkpoint_iteration_source") not in {"cli", "checkpoint_uri"}:
        raise ValueError("Standalone vision artifact has no checkpoint-iteration provenance source.")
    checkpoint_iteration_issue = results.get("checkpoint_iteration_issue")
    if checkpoint_iteration_issue is not None:
        raise ValueError(f"Standalone vision checkpoint iteration is ambiguous: {checkpoint_iteration_issue}.")
    output_path = results.get("output_path")
    if not isinstance(output_path, str) or not output_path or not Path(output_path).is_absolute():
        raise ValueError("Standalone vision artifact has no absolute result output path.")
    job_id = results.get("job_id")
    if not isinstance(job_id, str) or not job_id:
        raise ValueError("Standalone vision artifact has no producing job ID.")
    if results.get("job_id_source") not in {"cli", "SLURM_JOB_ID"}:
        raise ValueError("Standalone vision artifact has no producing-job provenance source.")


def _validate_vision_config_identity(results: dict[str, Any]) -> None:
    """Require a content-bound config identity whenever the model uses an entry config."""
    config_path = results.get("config")
    config_identity = results.get("config_identity")
    config_required = results.get("recon_model") == "uniae" or config_path is not None
    if not config_required:
        if config_identity is not None:
            raise ValueError("Standalone vision artifact records a config identity without a configured path.")
        return
    if not isinstance(config_path, str) or not config_path:
        raise ValueError("Standalone UniAE vision artifact is missing its evaluation config path.")
    if not isinstance(config_identity, dict):
        raise ValueError("Standalone vision artifact is missing its evaluation config identity.")
    if config_identity.get("path") != config_path or not _is_sha256(config_identity.get("sha256")):
        raise ValueError("Standalone vision config identity does not bind the configured file contents.")
    config_size = config_identity.get("size")
    if isinstance(config_size, bool) or not isinstance(config_size, int) or config_size < 0:
        raise ValueError("Standalone vision config identity has an invalid file size.")
    if not isinstance(config_identity.get("resolved_path"), str) or not config_identity["resolved_path"]:
        raise ValueError("Standalone vision config identity has no resolved file path.")


def _validate_finite_json_payload(value: object, path: str = "results") -> None:
    """Require JSON-native values and reject every NaN or infinity before publication."""
    if value is None or isinstance(value, str | bool | int):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Standalone vision artifact contains a non-finite value at {path}: {value!r}.")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _validate_finite_json_payload(item, f"{path}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"Standalone vision artifact contains a non-string key at {path}: {key!r}.")
            _validate_finite_json_payload(item, f"{path}.{key}")
        return
    raise ValueError(f"Standalone vision artifact contains a non-JSON value at {path}: {type(value).__name__}.")


def _require_vision_aggregate(
    payload: dict[str, Any],
    key: str,
    path: str,
    *,
    minimum: float,
    maximum: float | None = None,
) -> float:
    """Return one required finite vision aggregate within its mathematical range."""
    value = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"Standalone vision artifact has an invalid aggregate at {path}.{key}: {value!r}.")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"Standalone vision artifact contains a non-finite value at {path}.{key}: {value!r}.")
    if number < minimum or (maximum is not None and number > maximum):
        raise ValueError(f"Standalone vision artifact has an out-of-range aggregate at {path}.{key}: {value!r}.")
    return number


def _require_vision_aggregate_count(payload: dict[str, Any], key: str, path: str) -> int:
    """Return one required positive aggregate sample count."""
    value = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"Standalone vision artifact has an invalid aggregate count at {path}.{key}: {value!r}.")
    return value


def _validate_vision_task_aggregates(task: str, task_payload: dict[str, Any]) -> None:
    """Require the complete depth, normal, or segmentation aggregate schema."""
    per_benchmark = task_payload.get("per_benchmark")
    if not isinstance(per_benchmark, dict) or not per_benchmark:
        raise ValueError(f"Standalone vision artifact has no per-benchmark {task!r} aggregates.")
    for benchmark, raw_aggregates in per_benchmark.items():
        path = f"results.{task}.per_benchmark.{benchmark}"
        if not isinstance(benchmark, str) or not benchmark or not isinstance(raw_aggregates, dict):
            raise ValueError(f"Standalone vision artifact has malformed aggregates at {path}.")
        aggregates = raw_aggregates
        if task == "depth":
            for key in ("codec_d1", "tok_d1"):
                _require_vision_aggregate(aggregates, key, path, minimum=0.0, maximum=1.0)
            for key in ("codec_absrel", "tok_absrel"):
                _require_vision_aggregate(aggregates, key, path, minimum=0.0)
            _require_vision_aggregate_count(aggregates, "n", path)
            if not isinstance(aggregates.get("completed"), bool):
                raise ValueError(f"Standalone vision artifact has invalid depth protocol metadata at {path}.completed.")
        elif task == "normal":
            for key in ("codec_mean_deg", "tok_mean_deg"):
                _require_vision_aggregate(aggregates, key, path, minimum=0.0, maximum=180.0)
            for key in ("tok_within_11.25", "tok_within_30.0"):
                _require_vision_aggregate(aggregates, key, path, minimum=0.0, maximum=1.0)
            _require_vision_aggregate_count(aggregates, "n", path)
        elif task == "seg":
            for key in ("codec_miou", "tok_miou", "codec_pixel_acc", "tok_pixel_acc"):
                _require_vision_aggregate(aggregates, key, path, minimum=0.0, maximum=100.0)
            _require_vision_aggregate(aggregates, "cost_miou", path, minimum=-100.0, maximum=100.0)
            _require_vision_aggregate_count(aggregates, "n_images", path)
        else:
            raise ValueError(f"Standalone vision artifact has unsupported aggregate task {task!r}.")

    if task == "depth":
        summary = task_payload.get("summary")
        if not isinstance(summary, dict):
            raise ValueError("Standalone vision artifact has an invalid depth summary payload.")
        if summary:
            summary_benchmarks = summary.get("benchmarks")
            if (
                not isinstance(summary_benchmarks, list)
                or not summary_benchmarks
                or any(benchmark not in per_benchmark for benchmark in summary_benchmarks)
            ):
                raise ValueError("Standalone vision artifact has invalid depth summary benchmark coverage.")
            _require_vision_aggregate(summary, "tok_d1_mean", "results.depth.summary", minimum=0.0, maximum=1.0)
            _require_vision_aggregate(summary, "tok_absrel_mean", "results.depth.summary", minimum=0.0)
            if not isinstance(summary.get("protocol"), str) or not summary["protocol"]:
                raise ValueError("Standalone vision artifact has no depth summary protocol.")
    elif task == "normal":
        summary = task_payload.get("summary")
        if not isinstance(summary, dict):
            raise ValueError("Standalone vision artifact has an invalid normal summary payload.")
        summary_benchmarks = summary.get("benchmarks")
        if (
            not isinstance(summary_benchmarks, list)
            or not summary_benchmarks
            or any(benchmark not in per_benchmark for benchmark in summary_benchmarks)
        ):
            raise ValueError("Standalone vision artifact has invalid normal summary benchmark coverage.")
        _require_vision_aggregate(
            summary,
            "tok_mean_deg_mean",
            "results.normal.summary",
            minimum=0.0,
            maximum=180.0,
        )


def _validate_vision_artifact_payload(results: dict[str, Any], tasks: list[str]) -> None:
    """Recompute task aggregates and bind them to exact records and sample manifests."""
    _validate_finite_json_payload(results)
    manifests = results.get("sample_manifests")
    if not isinstance(manifests, dict) or set(manifests) != set(tasks):
        actual_tasks = sorted(manifests) if isinstance(manifests, dict) else None
        raise ValueError(
            f"Standalone vision artifact manifest tasks do not match evaluated tasks: "
            f"expected={sorted(tasks)}, actual={actual_tasks}."
        )
    for task in tasks:
        manifest = validate_executed_sample_manifest(manifests[task], task, require_protocol_complete=True)
        task_payload = results.get(task)
        if not isinstance(task_payload, dict):
            raise ValueError(f"Standalone vision artifact is missing its {task!r} metric payload.")
        records = task_payload.get("records")
        if not isinstance(records, list) or not records or any(not isinstance(record, dict) for record in records):
            raise ValueError(f"Standalone vision artifact is missing exact {task!r} evaluation records.")
        items: list[BundleItem] = []
        sample_keys = manifest["sample_keys"]
        if not isinstance(sample_keys, list):
            raise TypeError(f"Validated standalone vision manifest for {task!r} has no sample-key list.")
        for sample_identity in sample_keys:
            if not isinstance(sample_identity, str):
                raise TypeError(f"Validated standalone vision manifest for {task!r} has a non-string sample key.")
            identity_parts = sample_identity.split("/", 2)
            if len(identity_parts) != 3 or identity_parts[0] != task:
                raise ValueError(f"Standalone vision manifest key {sample_identity!r} does not bind task {task!r}.")
            items.append(BundleItem(task, identity_parts[1], identity_parts[2]))
        recomputed_manifest = validate_vision_task_coverage(task, items, records)
        if recomputed_manifest != manifest:
            raise ValueError(f"Standalone vision {task!r} records do not reproduce the published sample manifest.")
        if task == "depth":
            depth_protocol = results.get("depth_sparse_protocol")
            if not isinstance(depth_protocol, str) or not depth_protocol:
                raise ValueError("Standalone vision depth records have no evaluation protocol.")
            recomputed_payload = summarize_depth(records, depth_protocol)
        elif task == "normal":
            recomputed_payload = summarize_normal(records)
        elif task == "seg":
            recomputed_payload = summarize_seg(records)
        else:
            raise ValueError(f"Standalone vision artifact has unsupported record task {task!r}.")
        published_payload = {key: value for key, value in task_payload.items() if key != "records"}
        if published_payload != recomputed_payload:
            raise ValueError(f"Standalone vision {task!r} aggregates do not exactly match their published records.")
        _validate_vision_task_aggregates(task, task_payload)


def _vision_completion_metadata(
    args: argparse.Namespace,
    tasks: list[str],
    benchmarks: list[str] | None,
    results: dict[str, Any],
) -> dict[str, object]:
    """Classify only the full canonical data and compute contract as complete."""
    partial_reasons: list[str] = []
    if len(tasks) != len(TASKS) or set(tasks) != set(TASKS):
        partial_reasons.append(f"task subset={tasks}")
    if benchmarks is not None:
        partial_reasons.append(f"benchmark subset={benchmarks}")
    if args.selection_manifest is not None:
        partial_reasons.append(f"selection manifest={args.selection_manifest}")
    if args.limit != 0:
        partial_reasons.append(f"per-benchmark sample limit={args.limit}")
    if args.depth_sparse_protocol != "completed":
        partial_reasons.append(f"noncanonical depth protocol={args.depth_sparse_protocol}")
    if args.seg_decode != "guarded":
        partial_reasons.append(f"noncanonical segmentation decode={args.seg_decode}")
    if results.get("source_bundle_manifest_sha256") != BUNDLE_MANIFEST_SHA256:
        partial_reasons.append("noncanonical source bundle manifest")
    if results.get("source_bundle_sha256_manifest_sha256") != BUNDLE_SHA256_MANIFEST_SHA256:
        partial_reasons.append("noncanonical source bundle content manifest")
    try:
        validate_reportable_source_identity(results.get("source_identity"))
    except ValueError as error:
        partial_reasons.append(f"non_reportable_source_identity: {error}")
    try:
        _validate_vision_config_identity(results)
    except ValueError as error:
        partial_reasons.append(f"non_reportable_config_identity: {error}")
    try:
        _validate_vision_run_provenance(results)
    except ValueError as error:
        partial_reasons.append(f"non_reportable_run_provenance: {error}")
    try:
        validate_reportable_compute_contract(results, require_loaded_model_state=False)
    except ValueError as error:
        partial_reasons.append(f"non_reportable_compute_contract: {error}")
    return {
        "status": "partial" if partial_reasons else "complete",
        "partial_reasons": partial_reasons,
        "validated_tasks": tasks,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recon_model", required=True, choices=RECON_MODELS)
    parser.add_argument("--config", default=None, help="Experiment config path (required for UniAE).")
    parser.add_argument("--checkpoint", required=True, help="Tokenizer checkpoint (local path or s3:// URI).")
    parser.add_argument(
        "--expected_checkpoint_sha256",
        default=None,
        help=(
            "Fail closed unless the checkpoint file or canonical checkpoint-tree manifest has this exact SHA256; "
            "the verified private snapshot is the path consumed by the loader."
        ),
    )
    parser.add_argument("--s3_credential", default=None, help="Credential for the checkpoint bucket.")
    parser.add_argument(
        "--use_ema",
        dest="use_ema",
        action="store_true",
        default=True,
        help="Use UniAE EMA weights when available (default).",
    )
    parser.add_argument(
        "--use_regular_weights",
        dest="use_ema",
        action="store_false",
        help="Use regular UniAE checkpoint weights instead of EMA weights.",
    )
    parser.add_argument(
        "--dcae_model_name",
        "--dc_ae_model_name",
        dest="dcae_model_name",
        default=None,
        help="DC-AE architecture key when the checkpoint filename does not match a registered key.",
    )
    parser.add_argument(
        "--precision",
        default=None,
        choices=("bfloat16", "float16", "float32"),
        help=(
            "Compute precision (default: float32 with TF32 acceleration for UniAE, "
            "bfloat16 uses FP32 parameters/decoder residuals/output with BF16 autocast; "
            "bfloat16 for other tokenizer families)."
        ),
    )
    parser.add_argument("--tasks", default="depth,normal,seg", help="Comma-separated subset of depth,normal,seg.")
    parser.add_argument("--benchmarks", default="", help="Comma-separated benchmark subset (applies across tasks).")
    parser.add_argument("--limit", type=int, default=0, help="Per-benchmark item cap for smoke runs (0 = all).")
    parser.add_argument(
        "--depth_sparse_protocol",
        default="completed",
        choices=("completed", "sparse"),
        help=(
            "How to evaluate sparse-LiDAR depth benchmarks: 'completed' (default) encodes the densely completed "
            "field shipped in the bundle for KITTI/ETH3D and scores it on the surviving sensor pixels; 'sparse' "
            "encodes the raw sparse maps (measures GT sparsity artifacts, kept for diagnosis only)."
        ),
    )
    parser.add_argument("--seg_decode", default="guarded", choices=("guarded", "nearest"))
    parser.add_argument("--data_root", default=None, help="Locally staged bundle dir (skips the S3 mirror).")
    parser.add_argument("--data_s3_credential", default=None, help="PBSS credential for the benchmark-data mirror.")
    parser.add_argument(
        "--selection_manifest",
        default=None,
        help="Tracked online-canary item manifest; downloads and evaluates only its exact selected payloads.",
    )
    parser.add_argument(
        "--checkpoint_iteration",
        "--checkpoint-iteration",
        type=int,
        default=None,
        help="Explicit checkpoint iteration; inferred from iter_NNNNNNNNN paths when omitted.",
    )
    parser.add_argument(
        "--job_id",
        "--job-id",
        default=None,
        help="Producing launcher/job identity; defaults to SLURM_JOB_ID when available.",
    )
    parser.add_argument("--output_dir", default="logs/vision_bench")
    args = parser.parse_args(argv)
    if args.limit < 0:
        parser.error("--limit must be non-negative.")
    if args.checkpoint_iteration is not None and args.checkpoint_iteration < 0:
        parser.error("--checkpoint_iteration must be non-negative.")
    if args.precision is None:
        args.precision = "float32" if args.recon_model == "uniae" else "bfloat16"
    return args


def _init_distributed() -> tuple[int, int, torch.device]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        torch.distributed.init_process_group(backend="nccl")
        rank = torch.distributed.get_rank()
        local_rank = int(os.environ.get("LOCAL_RANK", rank % max(torch.cuda.device_count(), 1)))
        torch.cuda.set_device(local_rank)
        return rank, world_size, torch.device("cuda", local_rank)
    if not torch.cuda.is_available():
        raise RuntimeError("Vision benchmark evaluation requires a GPU.")
    torch.cuda.set_device(0)
    return 0, 1, torch.device("cuda", 0)


def _barrier() -> None:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()


def _gather_records(records: list[Any], world_size: int) -> list[Any]:
    if world_size == 1:
        return records
    gathered: list[list[Any] | None] = [None] * world_size
    torch.distributed.all_gather_object(gathered, records)
    return [record for shard in gathered if shard for record in shard]


def evaluate_depth(
    bundle: VisionBenchmarkBundle,
    reconstructor: TaskImageReconstructor,
    items: list[BundleItem],
    protocol: str,
    rank: int,
) -> list[dict[str, Any]]:
    """GT -> depth colormap -> tokenizer -> decode -> absolute metric-depth scores."""
    params = bundle.depth_codec_params
    colormap = str(params["colormap"])
    lam, c, dmax = float(params["lam"]), float(params["c"]), float(params["dmax"])
    records: list[dict[str, Any]] = []
    for index, item in enumerate(items, 1):
        payload = bundle.load_depth(item)
        gt, native = payload["depth"], payload["mask"]
        min_depth, max_depth, crop = payload["min_depth"], payload["max_depth"], payload["crop"]

        # Sparse LiDAR GT is 1-2 px wide; a 16x/32x tokenizer averages it away, so
        # the raw score measures GT sparsity, not the tokenizer. The completed
        # protocol encodes the dense refined field and scores it against that
        # field restricted to the original sensor pixels.
        completed = False
        encode_field, encode_native = gt, native
        reference_gt, reference_native = gt, native
        if protocol == "completed" and item.benchmark in SPARSE_DEPTH_BENCHMARKS:
            if bundle.has_completed_depth(item.benchmark):
                dense = bundle.load_depth_completed(item)
                encode_field, encode_native = dense["refined"], None
                reference_gt, reference_native = dense["refined"], dense["sp_valid"]
                completed = True

        value = np.asarray(encode_field, dtype=np.float64).copy()
        invalid = ~np.isfinite(value) | (value <= 0.0)
        if encode_native is not None:
            invalid |= ~encode_native
        value[invalid] = np.inf  # encodes to the dmax color, decodes to ~dmax
        target = codecs.encode_depth(value, colormap=colormap, lam=lam, c=c, dmax=dmax)
        reconstruction = reconstructor.reconstruct(target)

        record: dict[str, Any] = {"benchmark": item.benchmark, "key": item.key, "completed": completed}
        for tag, image in (("codec", target), ("tok", reconstruction)):
            decoded = codecs.decode_depth(image, colormap=colormap, lam=lam, c=c)
            score = metrics.compute_depth(decoded, reference_gt, min_depth, max_depth, crop, reference_native)
            record[f"{tag}_d1"] = float(score["d1"]) if score else float("nan")
            record[f"{tag}_absrel"] = float(score["abs_rel"]) if score else float("nan")
            record[f"{tag}_n"] = int(score["n"]) if score else 0
        records.append(record)
        if rank == 0 and (index % 50 == 0 or index == len(items)):
            log.info(f"depth: {index}/{len(items)} (rank-0 shard)")
    return records


def evaluate_normal(
    bundle: VisionBenchmarkBundle,
    reconstructor: TaskImageReconstructor,
    items: list[BundleItem],
    rank: int,
) -> list[dict[str, Any]]:
    """GT -> (n+1)/2 RGB -> tokenizer -> decode -> angular error."""
    records: list[dict[str, Any]] = []
    for index, item in enumerate(items, 1):
        payload = bundle.load_normal(item)
        gt, mask = payload["normal"], payload["mask"]
        target = codecs.encode_normal(gt)
        target[~mask] = 0
        reconstruction = reconstructor.reconstruct(target)

        record: dict[str, Any] = {"benchmark": item.benchmark, "key": item.key}
        for tag, image in (("codec", target), ("tok", reconstruction)):
            predicted = codecs.decode_normal(image)
            angles = metrics.normal_angular_error(predicted, gt, mask)
            if angles.size == 0:
                record[f"{tag}_mean_deg"] = float("nan")
                record[f"{tag}_n"] = 0
                continue
            record[f"{tag}_mean_deg"] = float(angles.mean())
            record[f"{tag}_median_deg"] = float(np.median(angles))
            record[f"{tag}_n"] = int(angles.size)
            for threshold in metrics.NORMAL_THRESHOLDS:
                record[f"{tag}_within_{threshold}"] = float((angles < threshold).mean())
        records.append(record)
        if rank == 0 and (index % 50 == 0 or index == len(items)):
            log.info(f"normal: {index}/{len(items)} (rank-0 shard)")
    return records


def evaluate_seg(
    bundle: VisionBenchmarkBundle,
    reconstructor: TaskImageReconstructor,
    items: list[BundleItem],
    decode_mode: str,
    rank: int,
) -> list[dict[str, Any]]:
    """GT labels -> palette painting -> tokenizer -> guarded palette decode -> confusion sums.

    Returns one record per (benchmark, shard) holding summed confusion matrices, so
    the cross-rank reduction is exact rather than an average of per-image mIoUs.
    """
    accumulators: dict[str, dict[str, Any]] = {}
    for index, item in enumerate(items, 1):
        label = bundle.load_seg(item)
        palette = bundle.seg_palette(item.benchmark).astype(np.uint8)
        num_classes = len(palette) - 1
        present = [int(c) for c in np.unique(label) if 1 <= int(c) <= num_classes]
        ids = [0] + present  # decode vocabulary: GT-present classes + background

        target = palette[np.clip(label, 0, num_classes)]
        reconstruction = reconstructor.reconstruct(np.ascontiguousarray(target))

        acc = accumulators.setdefault(
            item.benchmark,
            {
                "benchmark": item.benchmark,
                "num_classes": num_classes,
                "n_images": 0,
                "sample_keys": [],
                "codec_cm": np.zeros((num_classes, num_classes), np.int64),
                "codec_fn": np.zeros(num_classes, np.int64),
                "tok_cm": np.zeros((num_classes, num_classes), np.int64),
                "tok_fn": np.zeros(num_classes, np.int64),
            },
        )
        for tag, image in (("codec", target), ("tok", reconstruction)):
            if decode_mode == "guarded":
                predicted = seg_decode.decode_semantic_palette(image, palette, ids)
            else:
                predicted = seg_decode.decode_palette_ids(image, palette, ids)
            predicted = seg_decode.resize_labels_nearest(predicted, label.shape)
            cm, fn_bg = metrics.seg_confusion(predicted, label, num_classes)
            acc[f"{tag}_cm"] += cm
            acc[f"{tag}_fn"] += fn_bg
        acc["n_images"] += 1
        acc["sample_keys"].append(item.key)
        if rank == 0 and (index % 50 == 0 or index == len(items)):
            log.info(f"seg: {index}/{len(items)} (rank-0 shard)")

    # ndarray -> list for all_gather_object
    out = []
    for acc in accumulators.values():
        out.append(
            {
                **{k: acc[k] for k in ("benchmark", "num_classes", "n_images", "sample_keys")},
                **{k: acc[k].tolist() for k in ("codec_cm", "codec_fn", "tok_cm", "tok_fn")},
            }
        )
    return out


def _mean_over(records: list[dict[str, Any]], benchmark: str, key: str) -> float:
    values = [r[key] for r in records if r["benchmark"] == benchmark and np.isfinite(r.get(key, float("nan")))]
    return float(np.mean(values)) if values else float("nan")


def summarize_depth(records: list[dict[str, Any]], protocol: str) -> dict[str, Any]:
    benchmarks = sorted({r["benchmark"] for r in records})
    per_benchmark = {}
    for bench in benchmarks:
        rows = [r for r in records if r["benchmark"] == bench]
        per_benchmark[bench] = {
            "codec_d1": _mean_over(records, bench, "codec_d1"),
            "codec_absrel": _mean_over(records, bench, "codec_absrel"),
            "tok_d1": _mean_over(records, bench, "tok_d1"),
            "tok_absrel": _mean_over(records, bench, "tok_absrel"),
            "completed": bool(rows and rows[0]["completed"]),
            "n": len(rows),
        }
    summary_benchmarks = [b for b in DEPTH_SUMMARY_BENCHMARKS if b in per_benchmark]
    summary = {}
    if summary_benchmarks:
        summary = {
            "benchmarks": summary_benchmarks,
            "tok_d1_mean": float(np.mean([per_benchmark[b]["tok_d1"] for b in summary_benchmarks])),
            "tok_absrel_mean": float(np.mean([per_benchmark[b]["tok_absrel"] for b in summary_benchmarks])),
            "protocol": protocol,
        }
    return {"per_benchmark": per_benchmark, "summary": summary}


def summarize_normal(records: list[dict[str, Any]]) -> dict[str, Any]:
    benchmarks = sorted({r["benchmark"] for r in records})
    per_benchmark = {}
    for bench in benchmarks:
        rows = [r for r in records if r["benchmark"] == bench]
        per_benchmark[bench] = {
            "codec_mean_deg": _mean_over(records, bench, "codec_mean_deg"),
            "tok_mean_deg": _mean_over(records, bench, "tok_mean_deg"),
            "tok_within_11.25": _mean_over(records, bench, "tok_within_11.25"),
            "tok_within_30.0": _mean_over(records, bench, "tok_within_30.0"),
            "n": len(rows),
        }
    summary = {
        "benchmarks": benchmarks,
        "tok_mean_deg_mean": float(np.mean([per_benchmark[b]["tok_mean_deg"] for b in benchmarks])),
    }
    return {"per_benchmark": per_benchmark, "summary": summary}


def summarize_seg(shards: list[dict[str, Any]]) -> dict[str, Any]:
    per_benchmark: dict[str, Any] = {}
    for bench in sorted({s["benchmark"] for s in shards}):
        rows = [s for s in shards if s["benchmark"] == bench]
        num_classes = int(rows[0]["num_classes"])
        result = {}
        for tag in ("codec", "tok"):
            pairs = [(np.asarray(r[f"{tag}_cm"], np.int64), np.asarray(r[f"{tag}_fn"], np.int64)) for r in rows]
            aggregated = metrics.seg_aggregate(pairs, num_classes)
            result[f"{tag}_miou"] = aggregated["mIoU"]
            result[f"{tag}_pixel_acc"] = aggregated["pixel_acc"]
        result["n_images"] = int(sum(r["n_images"] for r in rows))
        result["cost_miou"] = result["codec_miou"] - result["tok_miou"]
        per_benchmark[bench] = result
    return {"per_benchmark": per_benchmark}


def _print_report(results: dict[str, Any]) -> None:
    line = "=" * 96
    print(f"\n{line}\nVISION RECONSTRUCTION QUALITY · {results['recon_model']} · {results['checkpoint']}\n{line}")
    if "depth" in results:
        print(f"\n{'DEPTH':>14} | {'codec d1':>9} {'tok d1':>8} | {'codec AbsRel':>13} {'tok AbsRel':>11} | {'n':>5}")
        print("-" * 96)
        for bench, v in results["depth"]["per_benchmark"].items():
            flag = " (completed)" if v["completed"] else (" ⚠ sparse GT" if bench in SPARSE_DEPTH_BENCHMARKS else "")
            print(
                f"{bench:>14} | {v['codec_d1']:>9.4f} {v['tok_d1']:>8.4f} | "
                f"{v['codec_absrel']:>13.4f} {v['tok_absrel']:>11.4f} | {v['n']:>5}{flag}"
            )
        summary = results["depth"].get("summary")
        if summary:
            print(
                f"{'MEAN':>14} | tok d1 {summary['tok_d1_mean']:.4f} · tok AbsRel {summary['tok_absrel_mean']:.4f} "
                f"over {len(summary['benchmarks'])} benchmarks: {', '.join(summary['benchmarks'])}"
            )
            print(f"{'':>14}   ⚠ nuScenes is excluded from the mean (sparse LiDAR, no completion control).")
    if "normal" in results:
        print(
            f"\n{'NORMAL':>14} | {'codec mean°':>12} {'tok mean°':>10} | {'tok <11.25°':>12} {'tok <30°':>9} | {'n':>5}"
        )
        print("-" * 96)
        for bench, v in results["normal"]["per_benchmark"].items():
            print(
                f"{bench:>14} | {v['codec_mean_deg']:>12.3f} {v['tok_mean_deg']:>10.3f} | "
                f"{v['tok_within_11.25']:>12.4f} {v['tok_within_30.0']:>9.4f} | {v['n']:>5}"
            )
        summary = results["normal"]["summary"]
        print(
            f"{'MEAN':>14} | tok mean° {summary['tok_mean_deg_mean']:.3f} over {len(summary['benchmarks'])} benchmarks"
        )
    if "seg" in results:
        print(f"\n{'SEG':>14} | {'codec mIoU':>11} {'tok mIoU':>9} {'cost':>7} | {'pixel acc':>10} | {'n':>5}")
        print("-" * 96)
        for bench, v in results["seg"]["per_benchmark"].items():
            print(
                f"{bench:>14} | {v['codec_miou']:>11.3f} {v['tok_miou']:>9.3f} {v['cost_miou']:>7.3f} | "
                f"{v['tok_pixel_acc']:>10.3f} | {v['n_images']:>5}"
            )
    print()


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    unknown_tasks = [t for t in tasks if t not in TASKS]
    if unknown_tasks:
        raise SystemExit(f"Unknown tasks {unknown_tasks}; expected a subset of {TASKS}")
    benchmarks = [b.strip() for b in args.benchmarks.split(",") if b.strip()] or None

    rank, world_size, device = _init_distributed()
    output_path = (Path(args.output_dir) / "results.json").resolve()
    checkpoint_iteration, checkpoint_iteration_source, checkpoint_iteration_issue = (
        _resolve_vision_checkpoint_iteration(args.checkpoint, args.checkpoint_iteration)
    )
    job_id, job_id_source = _resolve_vision_job_id(args.job_id)
    source_config_identity = _coordinated_resolve_vision_source_config_identity(args, world_size)
    checkpoint_identity = _coordinated_resolve_vision_checkpoint_identity(args, world_size)

    selected_items: list[BundleItem] | None = None
    source_manifest_sha256 = BUNDLE_MANIFEST_SHA256
    source_sha256_manifest_sha256 = BUNDLE_SHA256_MANIFEST_SHA256
    if args.selection_manifest is not None:
        from cosmos_framework.evaluation.tokenizer.visual.vision.online import (
            _resolve_selected_bundle,
            load_online_canary_selection,
        )

        selected_items, source_manifest_sha256, source_sha256_manifest_sha256 = load_online_canary_selection(
            args.selection_manifest
        )
        selected_items = [item for item in selected_items if item.task in tasks]
        if benchmarks is not None:
            selected_items = [item for item in selected_items if item.benchmark in benchmarks]
        bundle = _resolve_selected_bundle(
            selected_items,
            source_manifest_sha256,
            source_sha256_manifest_sha256,
            args.data_root,
            args.data_s3_credential,
            rank,
            world_size,
        )
    else:
        if rank == 0:
            bundle = resolve_bundle(args.data_root, args.data_s3_credential, tasks, benchmarks)
        _barrier()
        if rank != 0:
            bundle = resolve_bundle(args.data_root, args.data_s3_credential, tasks, benchmarks, download=False)

    observed_checkpoint_sha256 = checkpoint_identity.get("sha256") or checkpoint_identity.get("tree_sha256")
    loader_expected_sha256 = args.expected_checkpoint_sha256
    if loader_expected_sha256 is None and isinstance(observed_checkpoint_sha256, str):
        loader_expected_sha256 = observed_checkpoint_sha256
    reconstructor = load_reconstructor(
        args.recon_model,
        args.checkpoint,
        device=device,
        s3_credential=args.s3_credential,
        config_path=args.config,
        use_ema=args.use_ema,
        precision=args.precision,
        dcae_model_name=args.dcae_model_name,
        expected_checkpoint_sha256=loader_expected_sha256,
    )
    loader_verified_sha256, loader_verified_sha256_by_rank = _coordinated_validate_loader_checkpoint_digest(
        reconstructor.checkpoint_loader_verified_sha256,
        world_size,
    )
    _verify_vision_checkpoint_identity_unchanged(
        checkpoint_identity,
        _coordinated_resolve_vision_checkpoint_identity(args, world_size),
        phase="while loading the model",
    )
    _verify_vision_source_config_identity_unchanged(
        source_config_identity,
        _coordinated_resolve_vision_source_config_identity(args, world_size),
        phase="while loading the model",
    )

    results: dict[str, Any] = {
        "schema": 1,
        "recon_model": args.recon_model,
        "checkpoint": args.checkpoint,
        "checkpoint_path": args.checkpoint,
        "checkpoint_identity": checkpoint_identity,
        "expected_checkpoint_sha256": args.expected_checkpoint_sha256,
        "checkpoint_loader_verified_sha256": loader_verified_sha256,
        "checkpoint_loader_verified_sha256_by_rank": loader_verified_sha256_by_rank,
        "checkpoint_iteration": checkpoint_iteration,
        "checkpoint_iteration_source": checkpoint_iteration_source,
        "checkpoint_iteration_issue": checkpoint_iteration_issue,
        "config": args.config,
        "config_identity": source_config_identity["config_identity"],
        "source_identity": source_config_identity["source_identity"],
        "precision": args.precision,
        "parameter_precision": "float32" if args.recon_model == "uniae" else args.precision,
        "tf32_enabled": bool(
            args.recon_model == "uniae" and torch.backends.cuda.matmul.allow_tf32 and torch.backends.cudnn.allow_tf32
        ),
        "use_ema": args.use_ema if args.recon_model == "uniae" else None,
        "depth_sparse_protocol": args.depth_sparse_protocol,
        "seg_decode": args.seg_decode,
        "bundle": str(bundle.root),
        "world_size": world_size,
        "limit": args.limit,
        "selection_manifest": args.selection_manifest,
        "output_path": str(output_path),
        "job_id": job_id,
        "job_id_source": job_id_source,
        "source_bundle_manifest_sha256": source_manifest_sha256,
        "source_bundle_sha256_manifest_sha256": source_sha256_manifest_sha256,
    }
    if args.recon_model == "uniae":
        results["checkpoint_weights_requested"] = "ema" if args.use_ema else "regular"
        results["checkpoint_weights_loaded"] = reconstructor.checkpoint_weights_loaded
        results["decoder_residual_precision"] = "float32" if args.precision == "bfloat16" else args.precision
        results["decoder_output_precision"] = "float32" if args.precision == "bfloat16" else args.precision
    elif args.recon_model == "wan2pt2":
        results["inference_backend"] = "wan_native_dense"
    elif args.recon_model == "dc_ae":
        results["inference_backend"] = "dc_ae_native_dense"
        results["dcae_model_name"] = reconstructor.resolved_model_name
    all_records: dict[str, list[dict[str, Any]]] = {}
    coverage_manifests: dict[str, dict[str, Any]] = {}
    for task in tasks:
        task_benchmarks = None
        if benchmarks is not None:
            task_benchmarks = [b for b in benchmarks if b in bundle.benchmarks(task)]
            if not task_benchmarks:
                raise ValueError(f"{task}: none of the requested benchmarks exist for this task.")
        if selected_items is None:
            items = bundle.items(task, benchmarks=task_benchmarks, limit=args.limit)
        else:
            items = [item for item in selected_items if item.task == task]
            if args.limit > 0:
                items = items[: args.limit]
        shard = items[rank::world_size]
        if rank == 0:
            log.info(f"{task}: {len(items)} items over {world_size} ranks ({len(shard)} on rank 0)")
        with reconstructor.compute_autocast():
            if task == "depth":
                records = evaluate_depth(bundle, reconstructor, shard, args.depth_sparse_protocol, rank)
            elif task == "normal":
                records = evaluate_normal(bundle, reconstructor, shard, rank)
            else:
                records = evaluate_seg(bundle, reconstructor, shard, args.seg_decode, rank)
        all_records[task] = _gather_records(records, world_size)
        coverage_manifests[task] = validate_vision_task_coverage(task, items, all_records[task])

    _verify_vision_checkpoint_identity_unchanged(
        checkpoint_identity,
        _coordinated_resolve_vision_checkpoint_identity(args, world_size),
        phase="during evaluation",
    )
    _verify_vision_source_config_identity_unchanged(
        source_config_identity,
        _coordinated_resolve_vision_source_config_identity(args, world_size),
        phase="during evaluation",
    )

    if rank == 0:
        results["sample_manifests"] = coverage_manifests
        if "depth" in all_records:
            results["depth"] = summarize_depth(all_records["depth"], args.depth_sparse_protocol)
            results["depth"]["records"] = all_records["depth"]
        if "normal" in all_records:
            results["normal"] = summarize_normal(all_records["normal"])
            results["normal"]["records"] = all_records["normal"]
        if "seg" in all_records:
            results["seg"] = summarize_seg(all_records["seg"])
            results["seg"]["records"] = all_records["seg"]
        _validate_vision_artifact_payload(results, tasks)
        results["completion"] = _vision_completion_metadata(args, tasks, benchmarks, results)
        _print_report(results)
        output_dir = output_path.parent
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        log.info(f"Wrote {output_path}")
    _barrier()


if __name__ == "__main__":
    main()
