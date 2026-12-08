#!/usr/bin/env python3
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

"""Render a side-by-side markdown table / plot from two tokenizer reconstruction eval JSON files.

Example:
    python -m cosmos_framework.tools.tokenizer.visual.compare_recon_eval_results \
        --left-eval-cmd 'torchrun --nproc_per_node=4 -m cosmos_framework.evaluation.tokenizer.visual.offline --recon_model wan2pt2 --checkpoint s3://bucket/pretrained/tokenizers/video/wan2pt2/Wan2.2_VAE.pth --tasks rec_davis_720x1280 rec_tokenbench_fps16_240p rec_tokenbench_fps16_480p rec_tokenbench_fps16_720p --output_dir /tmp/tokenizer_eval_compare' \
        --right-eval-cmd 'torchrun --nproc_per_node=4 -m cosmos_framework.evaluation.tokenizer.visual.offline --recon_model uniae --config projects/cosmos3/cosmos3/configs/base/experiment/tokenizer/visual/experiment/uniae_s3_siglip2_so400m_singledec_l48_textdec_qwen0p6b_32node_gcp.py --checkpoint s3://bucket/uniae/tok_experiments/uniae_s3_prod32_ditval_video_b1_50k_r1/checkpoints/iter_000050000.pt --tasks rec_davis_720x1280 rec_tokenbench_fps16_240p rec_tokenbench_fps16_480p rec_tokenbench_fps16_720p --video_runtime tokenbench_resolution --inference_backend dense_batched --compile_dense_runtime --output_dir /tmp/tokenizer_eval_compare' \
        --left-label Wan2.2 \
        --right-label UniAE

    python -m cosmos_framework.tools.tokenizer.visual.compare_recon_eval_results \
        --left-eval-cmd 'torchrun --nproc_per_node=1 -m cosmos_framework.evaluation.tokenizer.visual.offline --recon_model wan2pt2 --checkpoint s3://bucket/pretrained/tokenizers/video/wan2pt2/Wan2.2_VAE.pth --tasks activitynet_framewise_psnr --num_activitynet_videos 10 --output_dir /tmp/tokenizer_eval_compare' \
        --right-eval-cmd 'torchrun --nproc_per_node=1 -m cosmos_framework.evaluation.tokenizer.visual.offline --recon_model uniae --config projects/cosmos3/cosmos3/configs/base/experiment/tokenizer/visual/experiment/uniae_s3_siglip2_so400m_singledec_l48_textdec_qwen0p6b_32node_gcp.py --checkpoint s3://bucket/uniae/tok_experiments/uniae_s3_prod32_ditval_video_b1_50k_r1/checkpoints/iter_000050000.pt --tasks activitynet_framewise_psnr --num_activitynet_videos 10 --video_runtime e160_d160 --inference_backend dense_batched --compile_dense_runtime --output_dir /tmp/tokenizer_eval_compare' \
        --left-label Wan2.2 \
        --right-label UniAE \
        --activitynet-plot-output /tmp/activitynet_compare.png \
        --allow-incompatible-results
"""

from __future__ import annotations

import argparse
import json
import math
import shlex
import subprocess
from pathlib import Path

from cosmos_framework.evaluation.tokenizer.visual.offline import get_eval_results_filename
from cosmos_framework.evaluation.tokenizer.visual.offline.validation import (
    validate_activitynet_dataset_identity,
    validate_reportable_compute_contract,
    validate_semantic_dependency_identity,
)
from cosmos_framework.evaluation.tokenizer.visual.protocol import (
    OFFLINE_SEMANTIC_TASKS,
    TOKENBENCH_RFVD_MAX_FRAMES,
    get_tokenbench_reportable_runtime_contract,
)
from cosmos_framework.evaluation.tokenizer.visual.sample_coverage import (
    validate_dataset_identity,
    validate_executed_sample_manifest,
)
from cosmos_framework.tools.tokenizer.visual.activitynet_framewise_psnr import plot_framewise_psnr

DEFAULT_TASKS = (
    "rec_davis_720x1280",
    "rec_tokenbench_fps16_240p",
    "rec_tokenbench_fps16_480p",
    "rec_tokenbench_fps16_720p",
)

TASK_METRIC_KEYS: dict[str, tuple[tuple[str, str], ...]] = {
    "und_imagenet": (
        ("Top-1 accuracy", "imagenet_top1_acc"),
        ("Top-5 accuracy", "imagenet_top5_acc"),
    ),
    "und_coco_retrieval": (
        ("Text-to-image R@1", "coco_t2i_r1"),
        ("Text-to-image R@5", "coco_t2i_r5"),
        ("Text-to-image R@10", "coco_t2i_r10"),
        ("Image-to-text R@1", "coco_i2t_r1"),
        ("Image-to-text R@5", "coco_i2t_r5"),
        ("Image-to-text R@10", "coco_i2t_r10"),
    ),
    "rec_imagenet_256": (
        ("PSNR", "imagenet_256_psnr_vae"),
        ("CDS", "imagenet_256_cds_vae"),
        ("SSIM", "imagenet_256_ssim_vae"),
        ("LPIPS", "imagenet_256_lpips_vae"),
        ("FID", "imagenet_256_fid_vae"),
        ("Model sec", "imagenet_256_model_total_seconds"),
        ("Model images/s", "imagenet_256_model_total_images_per_second"),
    ),
    "rec_davis_720x1280": (
        ("PSNR", "davis_720x1280_psnr_vae"),
        ("CDS", "davis_720x1280_cds_vae"),
        ("SSIM", "davis_720x1280_ssim_vae"),
        ("LPIPS", "davis_720x1280_lpips_vae"),
        ("FID", "davis_720x1280_fid_vae"),
        ("Model sec", "davis_720x1280_model_total_seconds"),
        ("Model images/s", "davis_720x1280_model_total_images_per_second"),
    ),
    "rec_davis_480x864": (
        ("PSNR", "davis_480x864_psnr_vae"),
        ("CDS", "davis_480x864_cds_vae"),
        ("SSIM", "davis_480x864_ssim_vae"),
        ("LPIPS", "davis_480x864_lpips_vae"),
        ("FID", "davis_480x864_fid_vae"),
        ("Model sec", "davis_480x864_model_total_seconds"),
        ("Model images/s", "davis_480x864_model_total_images_per_second"),
    ),
    "rec_tokenbench_fps16_240p": (
        ("PSNR", "tokenbench_fps16_240p_psnr"),
        ("CDS", "tokenbench_fps16_240p_cds"),
        ("SSIM", "tokenbench_fps16_240p_ssim"),
        ("LPIPS", "tokenbench_fps16_240p_lpips"),
        ("rFVD", "tokenbench_fps16_240p_rfvd"),
        ("Model sec", "tokenbench_fps16_240p_model_total_seconds"),
        ("Model videos/s", "tokenbench_fps16_240p_model_total_videos_per_second"),
    ),
    "rec_tokenbench_fps16_480p": (
        ("PSNR", "tokenbench_fps16_480p_psnr"),
        ("CDS", "tokenbench_fps16_480p_cds"),
        ("SSIM", "tokenbench_fps16_480p_ssim"),
        ("LPIPS", "tokenbench_fps16_480p_lpips"),
        ("rFVD", "tokenbench_fps16_480p_rfvd"),
        ("Model sec", "tokenbench_fps16_480p_model_total_seconds"),
        ("Model videos/s", "tokenbench_fps16_480p_model_total_videos_per_second"),
    ),
    "rec_tokenbench_fps16_720p": (
        ("PSNR", "tokenbench_fps16_720p_psnr"),
        ("CDS", "tokenbench_fps16_720p_cds"),
        ("SSIM", "tokenbench_fps16_720p_ssim"),
        ("LPIPS", "tokenbench_fps16_720p_lpips"),
        ("rFVD", "tokenbench_fps16_720p_rfvd"),
        ("Model sec", "tokenbench_fps16_720p_model_total_seconds"),
        ("Model videos/s", "tokenbench_fps16_720p_model_total_videos_per_second"),
    ),
}


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for result comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", type=Path, default=None, help="First evaluation JSON file.")
    parser.add_argument(
        "--left-eval-cmd",
        type=str,
        default=None,
        help=(
            "Command string that runs cosmos_framework.evaluation.tokenizer.visual.offline for the left column. "
            "Must include --checkpoint and --output_dir."
        ),
    )
    parser.add_argument("--right", type=Path, default=None, help="Second evaluation JSON file.")
    parser.add_argument(
        "--right-eval-cmd",
        type=str,
        default=None,
        help=(
            "Command string that runs cosmos_framework.evaluation.tokenizer.visual.offline for the right column. "
            "Must include --checkpoint and --output_dir."
        ),
    )
    parser.add_argument(
        "--left-label",
        type=str,
        default=None,
        help="Display label for the first column. Defaults to recon_model or the file stem.",
    )
    parser.add_argument(
        "--right-label",
        type=str,
        default=None,
        help="Display label for the second column. Defaults to recon_model or the file stem.",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=sorted(TASK_METRIC_KEYS),
        default=list(DEFAULT_TASKS),
        help="Tasks to include in the comparison table.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional destination for the markdown table. Prints to stdout when omitted.",
    )
    parser.add_argument(
        "--activitynet-plot-output",
        type=Path,
        default=None,
        help=(
            "Optional destination for an ActivityNet frame-wise PSNR overlay plot. "
            "If omitted and --output is set, defaults to <output_stem>_activitynet_framewise_psnr.png."
        ),
    )
    parser.add_argument(
        "--allow-incompatible-results",
        action="store_true",
        help="Bypass completion and exact sample-manifest compatibility checks for legacy diagnostics.",
    )
    args = parser.parse_args()

    for side in ("left", "right"):
        result_path = getattr(args, side)
        eval_cmd = getattr(args, f"{side}_eval_cmd")
        if (result_path is None) == (eval_cmd is None):
            parser.error(f"Provide exactly one of --{side} or --{side}-eval-cmd.")

    return args


def load_results(path: Path) -> dict[str, object]:
    """Load one evaluation JSON payload."""
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}, got {type(payload).__name__}.")
    return payload


def infer_label(results: dict[str, object], path: Path, override: str | None) -> str:
    """Resolve the display label for one result payload."""
    if override:
        return override
    recon_model = results.get("recon_model")
    if isinstance(recon_model, str) and recon_model:
        return recon_model
    return path.stem


def get_eval_results_path(checkpoint_path: str, recon_model: str, output_dir: Path) -> Path:
    """Build the expected offline evaluation JSON path for one completed run."""
    return output_dir / get_eval_results_filename(
        checkpoint_path=checkpoint_path,
        recon_model=recon_model,
    )


def extract_cli_value(command_tokens: list[str], flag: str) -> str | None:
    """Extract one CLI flag value from tokenized subprocess arguments."""
    flag_with_equals = f"{flag}="
    last_value: str | None = None
    for idx, token in enumerate(command_tokens):
        if token == flag:
            if idx + 1 >= len(command_tokens):
                raise ValueError(f"Missing value after {flag}.")
            last_value = command_tokens[idx + 1]
        elif token.startswith(flag_with_equals):
            last_value = token[len(flag_with_equals) :]
    return last_value


def resolve_eval_command(command: str) -> tuple[list[str], Path]:
    """Parse one evaluate command string and infer the emitted JSON path."""
    command_tokens = shlex.split(command)
    if not command_tokens:
        raise ValueError("Empty evaluate command.")

    checkpoint_path = extract_cli_value(command_tokens, "--checkpoint")
    if checkpoint_path is None:
        raise ValueError("Evaluate command must include --checkpoint.")

    output_dir_value = extract_cli_value(command_tokens, "--output_dir")
    if output_dir_value is None:
        raise ValueError("Evaluate command must include --output_dir for comparison mode.")

    recon_model = extract_cli_value(command_tokens, "--recon_model") or "uniae"
    results_path = get_eval_results_path(
        checkpoint_path=checkpoint_path,
        recon_model=recon_model,
        output_dir=Path(output_dir_value),
    )
    return command_tokens, results_path


def resolve_results_path(path: Path | None, eval_cmd: str | None, side: str) -> Path:
    """Resolve one comparison input from either an existing JSON path or an evaluate command."""
    if path is not None:
        return path
    if eval_cmd is None:
        raise ValueError(f"Missing input for {side}.")

    command_tokens, results_path = resolve_eval_command(eval_cmd)
    candidate_pattern = f"{results_path.stem}_*.json"
    candidates_before = {
        candidate: (candidate.stat().st_mtime_ns, candidate.stat().st_size, candidate.stat().st_ino)
        for candidate in (results_path, *results_path.parent.glob(candidate_pattern))
        if candidate.is_file()
    }
    print(f"[{side}] running: {' '.join(command_tokens)}")
    subprocess.run(command_tokens, check=True)
    candidates_after = [
        candidate
        for candidate in (results_path, *results_path.parent.glob(candidate_pattern))
        if candidate.is_file()
        and candidates_before.get(candidate)
        != (candidate.stat().st_mtime_ns, candidate.stat().st_size, candidate.stat().st_ino)
    ]
    if len(candidates_after) != 1:
        raise FileNotFoundError(
            f"[{side}] evaluate completed but emitted {len(candidates_after)} identifiable result files "
            f"for {results_path.stem!r}; found {sorted(str(candidate) for candidate in candidates_after)}."
        )
    return candidates_after[0]


def format_metric_value(value: object | None) -> str:
    """Format one metric value for markdown display."""
    if value is None:
        return "-"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def build_rows(
    left_results: dict[str, object],
    right_results: dict[str, object],
    tasks: list[str],
) -> list[tuple[str, str, str, str]]:
    """Build markdown rows for the requested tasks."""
    rows: list[tuple[str, str, str, str]] = []
    for task in tasks:
        metric_specs = TASK_METRIC_KEYS[task]
        for metric_name, metric_key in metric_specs:
            left_value = format_metric_value(left_results.get(metric_key))
            right_value = format_metric_value(right_results.get(metric_key))
            rows.append((task, metric_name, left_value, right_value))
    return rows


def _require_complete_result(results: dict[str, object], side: str) -> None:
    """Require one artifact to declare complete validated task schemas."""
    completion = results.get("completion")
    if not isinstance(completion, dict) or completion.get("status") != "complete":
        raise ValueError(f"{side} evaluation artifact is not complete: completion={completion!r}.")


def _require_finite_comparison_metric(results: dict[str, object], key: str, side: str) -> None:
    """Require one finite scalar used by the comparison table."""
    value = results.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(float(value)):
        raise ValueError(f"{side} evaluation artifact is missing finite metric {key!r}: {value!r}.")


def _task_sample_manifest(results: dict[str, object], task: str, side: str) -> dict[str, object]:
    """Return one task's validated executed-sample manifest."""
    manifests = results.get("sample_manifests")
    manifest = manifests.get(task) if isinstance(manifests, dict) else None
    try:
        return validate_executed_sample_manifest(manifest, task, require_protocol_complete=True)
    except ValueError as error:
        raise ValueError(f"{side} evaluation artifact has an invalid sample manifest for {task!r}: {error}") from error


def _task_dataset_identity(results: dict[str, object], task: str, side: str) -> dict[str, object]:
    """Return one task's validated immutable input-byte identity."""
    identities = results.get("dataset_identities")
    identity = identities.get(task) if isinstance(identities, dict) else None
    try:
        return validate_dataset_identity(identity, task)
    except ValueError as error:
        raise ValueError(f"{side} evaluation artifact has an invalid dataset identity for {task!r}: {error}") from error


def _validate_tokenbench_artifact_contract(
    results: dict[str, object],
    task: str,
    manifest: dict[str, object],
    side: str,
) -> None:
    """Require canonical TokenBench runtime, boundary, and exact temporal coverage."""
    resolution_label = task.rsplit("_", 1)[-1]
    recon_model = results.get("recon_model")
    if not isinstance(recon_model, str):
        raise ValueError(f"{side} TokenBench artifact is missing its reconstruction model identity.")
    expected_runtime_preset, expected_boundary_settings = get_tokenbench_reportable_runtime_contract(
        recon_model,
        resolution_label,
    )
    runtime_presets = results.get("tokenbench_runtime_presets")
    boundary_settings = results.get("tokenbench_boundary_padding")
    actual_runtime_preset = runtime_presets.get(task) if isinstance(runtime_presets, dict) else None
    actual_boundary_settings = boundary_settings.get(task) if isinstance(boundary_settings, dict) else None
    prefix = task.removeprefix("rec_")
    reconstruction_frames = results.get(f"{prefix}_reconstruction_frames")
    rfvd_max_frames = results.get(f"{prefix}_rfvd_max_frames")
    mismatches: dict[str, tuple[object, object]] = {}
    if not isinstance(manifest.get("temporal_frame_counts_by_key"), list) or not isinstance(
        manifest.get("temporal_frame_counts_sha256"), str
    ):
        raise ValueError(f"{side} evaluation artifact is missing per-sample temporal coverage for {task!r}.")
    if actual_runtime_preset != expected_runtime_preset:
        mismatches["runtime_preset"] = (actual_runtime_preset, expected_runtime_preset)
    if actual_boundary_settings != expected_boundary_settings:
        mismatches["boundary_settings"] = (actual_boundary_settings, expected_boundary_settings)
    if reconstruction_frames != manifest.get("temporal_frame_count"):
        mismatches["reconstruction_frames"] = (reconstruction_frames, manifest.get("temporal_frame_count"))
    if rfvd_max_frames != TOKENBENCH_RFVD_MAX_FRAMES:
        mismatches["rfvd_max_frames"] = (rfvd_max_frames, TOKENBENCH_RFVD_MAX_FRAMES)
    if mismatches:
        raise ValueError(f"{side} evaluation artifact violates the TokenBench contract for {task!r}: {mismatches}.")


def validate_comparison_compatibility(
    left_results: dict[str, object],
    right_results: dict[str, object],
    tasks: list[str],
) -> None:
    """Require complete schemas and identical executed samples for every compared task."""
    _require_complete_result(left_results, "Left")
    _require_complete_result(right_results, "Right")
    for side, results in (("Left", left_results), ("Right", right_results)):
        try:
            validate_reportable_compute_contract(results, require_loaded_model_state=True)
        except ValueError as error:
            raise ValueError(f"{side} evaluation artifact violates its reportable compute contract: {error}") from error
        result_tasks = results.get("tasks")
        if not isinstance(result_tasks, list):
            raise ValueError(f"{side} evaluation artifact is missing its task list.")
        missing_tasks = [task for task in tasks if task not in result_tasks]
        if missing_tasks:
            raise ValueError(f"{side} evaluation artifact did not evaluate requested tasks: {missing_tasks}.")
        for task in tasks:
            for metric_label, metric_key in TASK_METRIC_KEYS[task]:
                if metric_label.startswith("Model "):
                    continue
                _require_finite_comparison_metric(results, metric_key, side)
        if OFFLINE_SEMANTIC_TASKS.intersection(tasks):
            try:
                validate_semantic_dependency_identity(results)
            except ValueError as error:
                raise ValueError(f"{side} semantic dependency identity is invalid: {error}") from error

    if OFFLINE_SEMANTIC_TASKS.intersection(tasks):
        left_dependencies = left_results.get("semantic_dependency_identities")
        right_dependencies = right_results.get("semantic_dependency_identities")
        if not isinstance(left_dependencies, dict) or not isinstance(right_dependencies, dict):
            raise ValueError("Semantic comparison is missing dependency identities.")
        left_siglip2 = left_dependencies.get("siglip2")
        right_siglip2 = right_dependencies.get("siglip2")
        if not isinstance(left_siglip2, dict) or not isinstance(right_siglip2, dict):
            raise ValueError("Semantic comparison is missing its SigLIP2 dependency identity.")
        identity_keys = ("model_id", "revision", "tree_sha256", "required_files")
        dependency_mismatches = {
            key: (left_siglip2.get(key), right_siglip2.get(key))
            for key in identity_keys
            if left_siglip2.get(key) != right_siglip2.get(key)
        }
        if dependency_mismatches:
            raise ValueError(f"Semantic comparison used different SigLIP2 dependencies: {dependency_mismatches}.")

    for task in tasks:
        left_manifest = _task_sample_manifest(left_results, task, "Left")
        right_manifest = _task_sample_manifest(right_results, task, "Right")
        left_dataset_identity = _task_dataset_identity(left_results, task, "Left")
        right_dataset_identity = _task_dataset_identity(right_results, task, "Right")
        identity_keys = (
            "sample_count",
            "expected_sample_count",
            "protocol_expected_sample_count",
            "ordered_keys_sha256_newline_v1",
            "temporal_frame_count",
            "temporal_frame_counts_sha256",
        )
        mismatches = {
            key: (left_manifest.get(key), right_manifest.get(key))
            for key in identity_keys
            if left_manifest.get(key) != right_manifest.get(key)
        }
        if mismatches:
            raise ValueError(f"Comparison sample coverage differs for {task!r}: {mismatches}.")
        if left_dataset_identity["identity_sha256"] != right_dataset_identity["identity_sha256"]:
            raise ValueError(
                f"Comparison dataset content differs for {task!r}: "
                f"left={left_dataset_identity['identity_sha256']!r}, "
                f"right={right_dataset_identity['identity_sha256']!r}."
            )
        if task.startswith("rec_tokenbench_"):
            _validate_tokenbench_artifact_contract(left_results, task, left_manifest, "Left")
            _validate_tokenbench_artifact_contract(right_results, task, right_manifest, "Right")


def validate_activitynet_comparison_compatibility(
    left_results: dict[str, object],
    right_results: dict[str, object],
) -> None:
    """Require identical ActivityNet sample and temporal coverage for curve plots."""
    _require_complete_result(left_results, "Left")
    _require_complete_result(right_results, "Right")
    for side, results in (("Left", left_results), ("Right", right_results)):
        try:
            validate_reportable_compute_contract(results, require_loaded_model_state=True)
        except ValueError as error:
            raise ValueError(f"{side} evaluation artifact violates its reportable compute contract: {error}") from error
    for key in (
        "activitynet_framewise_psnr_expected_frames_per_video",
        "activitynet_framewise_psnr_scored_frames_per_video",
    ):
        if left_results.get(key) != right_results.get(key):
            raise ValueError(
                f"ActivityNet comparison protocol differs for {key!r}: "
                f"left={left_results.get(key)!r}, right={right_results.get(key)!r}."
            )
    for side, results in (("Left", left_results), ("Right", right_results)):
        _validate_activitynet_curve_payload(results, side)
    left_manifest = validate_executed_sample_manifest(
        left_results.get("activitynet_sample_manifest"),
        "activitynet_framewise_psnr",
        require_protocol_complete=True,
    )
    right_manifest = validate_executed_sample_manifest(
        right_results.get("activitynet_sample_manifest"),
        "activitynet_framewise_psnr",
        require_protocol_complete=True,
    )
    if left_manifest != right_manifest:
        raise ValueError("ActivityNet comparison sample coverage differs between artifacts.")
    left_selected_keys = left_results.get("activitynet_framewise_selected_keys")
    right_selected_keys = right_results.get("activitynet_framewise_selected_keys")
    if not isinstance(left_selected_keys, list) or any(not isinstance(key, str) for key in left_selected_keys):
        raise ValueError("Left ActivityNet artifact has an invalid ordered selected-video list.")
    if not isinstance(right_selected_keys, list) or any(not isinstance(key, str) for key in right_selected_keys):
        raise ValueError("Right ActivityNet artifact has an invalid ordered selected-video list.")
    if sorted(left_selected_keys) != left_manifest.get("sample_keys"):
        raise ValueError("Left ActivityNet selected-video list does not match its sample manifest.")
    if sorted(right_selected_keys) != right_manifest.get("sample_keys"):
        raise ValueError("Right ActivityNet selected-video list does not match its sample manifest.")
    left_identity = validate_activitynet_dataset_identity(
        left_results.get("activitynet_dataset_identity"),
        left_selected_keys,
    )
    right_identity = validate_activitynet_dataset_identity(
        right_results.get("activitynet_dataset_identity"),
        right_selected_keys,
    )
    if left_identity["identity_sha256"] != right_identity["identity_sha256"]:
        raise ValueError("ActivityNet comparison dataset content differs between artifacts.")


def render_markdown_table(headers: tuple[str, ...], rows: list[tuple[str, ...]]) -> str:
    """Render one markdown table string."""
    header_line = "| " + " | ".join(headers) + " |"
    separator_line = "| " + " | ".join("---" for _ in headers) + " |"
    body_lines = ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join([header_line, separator_line, *body_lines]) + "\n"


def render_grouped_markdown_report(
    left_label: str,
    right_label: str,
    rows: list[tuple[str, str, str, str]],
) -> str:
    """Render one markdown report with a separate table for each task."""
    sections: list[str] = []
    current_task: str | None = None
    current_rows: list[tuple[str, str, str]] = []

    def flush_current_section() -> None:
        nonlocal current_task, current_rows
        if current_task is None:
            return
        table = render_markdown_table(
            ("Metric", left_label, right_label),
            current_rows,
        ).rstrip()
        sections.append(f"### `{current_task}`\n\n{table}")
        current_task = None
        current_rows = []

    for task, metric_name, left_value, right_value in rows:
        if current_task != task:
            flush_current_section()
            current_task = task
        current_rows.append((metric_name, left_value, right_value))

    flush_current_section()
    return "\n\n---\n\n".join(sections) + "\n"


def get_activitynet_framewise_psnr_curve(results: dict[str, object]) -> list[float] | None:
    """Extract one ActivityNet mean frame-wise PSNR curve from offline evaluation JSON results."""
    curve = results.get("activitynet_framewise_psnr_mean_curve")
    if not isinstance(curve, list):
        return None
    if not all(
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) >= 0.0
        for value in curve
    ):
        return None
    return [float(value) for value in curve]


def _validate_activitynet_curve_payload(results: dict[str, object], side: str) -> None:
    """Require one plotted ActivityNet curve to be finite, bounded, and protocol-length."""
    expected_frames = results.get("activitynet_framewise_psnr_expected_frames_per_video")
    if isinstance(expected_frames, bool) or not isinstance(expected_frames, int) or expected_frames <= 0:
        raise ValueError(f"{side} ActivityNet artifact has an invalid expected frame count {expected_frames!r}.")
    curve = results.get("activitynet_framewise_psnr_mean_curve")
    if not isinstance(curve, list) or len(curve) != expected_frames:
        raise ValueError(
            f"{side} ActivityNet mean PSNR curve has length "
            f"{len(curve) if isinstance(curve, list) else None}; expected {expected_frames}."
        )
    if not all(
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) >= 0.0
        for value in curve
    ):
        raise ValueError(f"{side} ActivityNet mean PSNR curve contains a non-finite or negative value.")
    reported_mean = results.get("activitynet_framewise_psnr_mean")
    if (
        isinstance(reported_mean, bool)
        or not isinstance(reported_mean, int | float)
        or not math.isfinite(float(reported_mean))
        or float(reported_mean) < 0.0
    ):
        raise ValueError(f"{side} ActivityNet artifact has an invalid mean PSNR {reported_mean!r}.")
    curve_mean = sum(float(value) for value in curve) / len(curve)
    if not math.isclose(float(reported_mean), curve_mean, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(f"{side} ActivityNet mean PSNR {reported_mean!r} does not match its curve mean {curve_mean}.")


def get_activitynet_boundary_interval_frames(results: dict[str, object]) -> int | None:
    """Extract the periodic ActivityNet runtime-boundary interval when present."""
    interval_value = results.get("activitynet_framewise_psnr_boundary_interval_frames")
    if not isinstance(interval_value, int) or interval_value <= 0:
        return None
    return interval_value


def resolve_activitynet_plot_output_path(markdown_output: Path | None, override: Path | None) -> Path | None:
    """Resolve where to save the optional ActivityNet frame-wise PSNR comparison plot."""
    if override is not None:
        return override
    if markdown_output is None:
        return None
    return markdown_output.with_name(f"{markdown_output.stem}_activitynet_framewise_psnr.png")


def maybe_write_activitynet_curve_plot(
    left_results: dict[str, object],
    right_results: dict[str, object],
    left_label: str,
    right_label: str,
    plot_output: Path | None,
) -> Path | None:
    """Write a two-curve ActivityNet frame-wise PSNR overlay when both payloads provide one."""
    if plot_output is None:
        return None

    left_curve = get_activitynet_framewise_psnr_curve(left_results)
    right_curve = get_activitynet_framewise_psnr_curve(right_results)
    if left_curve is None or right_curve is None:
        return None
    left_boundary_interval = get_activitynet_boundary_interval_frames(left_results)
    right_boundary_interval = get_activitynet_boundary_interval_frames(right_results)
    boundary_interval_frames = left_boundary_interval or right_boundary_interval
    if (
        left_boundary_interval is not None
        and right_boundary_interval is not None
        and left_boundary_interval != right_boundary_interval
    ):
        boundary_interval_frames = None

    plot_framewise_psnr(
        curves={
            left_label: left_curve,
            right_label: right_curve,
        },
        output_path=plot_output,
        boundary_interval_frames=boundary_interval_frames,
    )
    return plot_output


def main() -> int:
    """Load two JSON files and print a side-by-side markdown table."""
    args = parse_args()
    left_path = resolve_results_path(args.left, args.left_eval_cmd, side="left")
    right_path = resolve_results_path(args.right, args.right_eval_cmd, side="right")
    left_results = load_results(left_path)
    right_results = load_results(right_path)
    left_label = infer_label(left_results, left_path, args.left_label)
    right_label = infer_label(right_results, right_path, args.right_label)
    plot_output = resolve_activitynet_plot_output_path(args.output, args.activitynet_plot_output)
    allow_incompatible_results = bool(getattr(args, "allow_incompatible_results", False))
    activitynet_only = args.output is None and args.activitynet_plot_output is not None
    has_activitynet_curves = (
        "activitynet_framewise_psnr_mean_curve" in left_results
        and "activitynet_framewise_psnr_mean_curve" in right_results
    )
    if not allow_incompatible_results:
        if has_activitynet_curves:
            validate_activitynet_comparison_compatibility(left_results, right_results)
        if not activitynet_only:
            validate_comparison_compatibility(left_results, right_results, args.tasks)
    plot_path = maybe_write_activitynet_curve_plot(
        left_results=left_results,
        right_results=right_results,
        left_label=left_label,
        right_label=right_label,
        plot_output=plot_output,
    )
    if args.activitynet_plot_output is not None and plot_path is None:
        raise ValueError(
            "--activitynet-plot-output requires both inputs to contain activitynet_framewise_psnr_mean_curve."
        )
    if args.output is None and args.activitynet_plot_output is not None:
        if plot_path is None:
            raise ValueError("--activitynet-plot-output was requested but no plot was produced.")
        return 0

    rows = build_rows(left_results, right_results, args.tasks)
    table = render_grouped_markdown_report(left_label, right_label, rows)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(table, encoding="utf-8")
    print(table, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
