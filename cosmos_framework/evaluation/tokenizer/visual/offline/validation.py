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

"""Fail-closed result-schema and coverage validation for offline tokenizer evaluation."""

from __future__ import annotations

import hashlib
import json
import math

from cosmos_framework.evaluation.tokenizer.model_runners import (
    KVAE_DEFAULT_PATCH_SHA256,
    KVAE_DEFAULT_REVISION,
    KVAE_DEFAULT_SOURCE_REVISION,
    KVAE_MODEL_ID,
)
from cosmos_framework.evaluation.tokenizer.visual.offline.common import (
    ACTIVITYNET_PROCESS_FRAMES,
    DAVIS_RECON_TASK_TO_IMAGE_SIZE,
    MOVIREC_FRAMES_PER_VIDEO,
    MOVIREC_OFFICIAL_FPS,
)
from cosmos_framework.evaluation.tokenizer.visual.protocol import (
    ACTIVITYNET_ONLINE_PROCESS_FRAMES,
    COCO_KARPATHY_CAPTIONS_PER_IMAGE,
    COCO_KARPATHY_RETRIEVAL_SAMPLE_COUNTS,
    IMAGENET_VAL_SAMPLE_COUNT,
    OFFLINE_SEMANTIC_TASKS,
    SEMANTIC_SIGLIP2_MODEL_ID,
    SEMANTIC_SIGLIP2_REQUIRED_FILE_IDENTITIES,
    SEMANTIC_SIGLIP2_REQUIRED_FILES,
    SEMANTIC_SIGLIP2_REVISION,
    SEMANTIC_SIGLIP2_TEXT_ENCODER_STATE_SHA256,
    TOKENBENCH_RFVD_MAX_FRAMES,
    WAN2PT2_PINNED_CHECKPOINT,
    WAN2PT2_PINNED_CHECKPOINT_SHA256,
    WAN2PT2_REPORTABLE_PRECISION,
    get_tokenbench_reportable_runtime_contract,
)
from cosmos_framework.evaluation.tokenizer.visual.sample_coverage import (
    validate_dataset_identity,
    validate_executed_sample_manifest,
)


def _require_finite(results: dict[str, object], key: str) -> float:
    """Return one finite scalar metric or fail with its result key."""
    value = results.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"Offline evaluation result {key!r} must be a finite numeric scalar, got {value!r}.")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"Offline evaluation result {key!r} must be finite, got {value!r}.")
    return number


def _require_positive_count(results: dict[str, object], key: str) -> int:
    """Return one strictly positive integral result count."""
    value = results.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"Offline evaluation result {key!r} must be a positive integer, got {value!r}.")
    return value


def _require_bounded_metric(
    results: dict[str, object],
    key: str,
    *,
    minimum: float,
    maximum: float | None = None,
) -> float:
    """Return one finite metric constrained to its mathematical range."""
    value = _require_finite(results, key)
    if value < minimum or (maximum is not None and value > maximum):
        expected = f"[{minimum}, {maximum}]" if maximum is not None else f">= {minimum}"
        raise ValueError(f"Offline evaluation result {key!r} must be {expected}, got {value}.")
    return value


def _is_sha256(value: object) -> bool:
    """Return whether a value is a lowercase hexadecimal SHA256 digest."""
    return isinstance(value, str) and len(value) == 64 and all(character in "0123456789abcdef" for character in value)


def validate_reportable_source_identity(source_identity: object) -> None:
    """Require source provenance precise enough to reproduce reportable results."""
    if not isinstance(source_identity, dict):
        raise ValueError("Evaluation artifact is missing its source identity.")
    git_commit = source_identity.get("git_commit")
    if (
        not isinstance(git_commit, str)
        or len(git_commit) != 40
        or any(character not in "0123456789abcdef" for character in git_commit)
    ):
        raise ValueError("Evaluation source identity requires a full immutable Git commit.")

    worktree_state = source_identity.get("worktree_state")
    if worktree_state not in {"clean", "dirty"}:
        raise ValueError("Evaluation source identity has no resolved worktree state.")
    worktree_dirty = source_identity.get("worktree_dirty")
    if not isinstance(worktree_dirty, bool) or worktree_dirty != (worktree_state == "dirty"):
        raise ValueError("Evaluation source identity has inconsistent dirty-worktree metadata.")
    if worktree_state == "clean":
        return

    worktree_source = source_identity.get("worktree_source")
    if worktree_source == "repository":
        tracked_diff_size = source_identity.get("tracked_diff_size")
        untracked_source_file_count = source_identity.get("untracked_source_file_count")
        has_tracked_identity = (
            not isinstance(tracked_diff_size, bool)
            and isinstance(tracked_diff_size, int)
            and tracked_diff_size > 0
            and _is_sha256(source_identity.get("tracked_diff_sha256"))
        )
        has_untracked_identity = (
            not isinstance(untracked_source_file_count, bool)
            and isinstance(untracked_source_file_count, int)
            and untracked_source_file_count > 0
            and _is_sha256(source_identity.get("untracked_source_manifest_sha256"))
        )
        if has_tracked_identity or has_untracked_identity:
            return
    elif worktree_source == "launcher_snapshot" and _is_sha256(source_identity.get("snapshot_source_manifest_sha256")):
        return
    raise ValueError("Dirty evaluation source has no byte-level source identity.")


def _validate_sample_manifest(
    manifest: object,
    task: str,
    expected_count: int,
    *,
    protocol_expected_count: int,
    require_protocol_complete: bool,
) -> dict[str, object]:
    """Require a canonical manifest anchored to metric and protocol counts."""
    validated_manifest = validate_executed_sample_manifest(
        manifest,
        task,
        require_protocol_complete=require_protocol_complete,
    )
    sample_count = validated_manifest["sample_count"]
    if sample_count != expected_count:
        raise ValueError(
            f"Offline evaluation task {task!r} sample manifest count={sample_count!r}; expected {expected_count}."
        )
    if validated_manifest["protocol_expected_sample_count"] != protocol_expected_count:
        raise ValueError(
            f"Offline evaluation task {task!r} manifest protocol count="
            f"{validated_manifest['protocol_expected_sample_count']!r}; expected {protocol_expected_count}."
        )
    return validated_manifest


def _validate_tracked_sample_manifest(
    results: dict[str, object],
    task: str,
    expected_count: int,
    *,
    protocol_expected_count: int,
    require_protocol_complete: bool,
) -> dict[str, object]:
    """Validate one task manifest from the shared offline manifest dictionary."""
    manifests = results.get("sample_manifests")
    manifest = manifests.get(task) if isinstance(manifests, dict) else None
    return _validate_sample_manifest(
        manifest,
        task,
        expected_count,
        protocol_expected_count=protocol_expected_count,
        require_protocol_complete=require_protocol_complete,
    )


def _validate_task_dataset_identity(
    results: dict[str, object],
    task: str,
    *,
    required: bool,
) -> None:
    """Validate one task's immutable input-byte identity when reportability requires it."""
    identities = results.get("dataset_identities")
    identity = identities.get(task) if isinstance(identities, dict) else None
    if identity is None and not required:
        return
    validate_dataset_identity(identity, task)


def _validate_image_reconstruction(
    task: str,
    results: dict[str, object],
    *,
    require_expensive_metrics: bool,
    protocol_expected_count: int,
    require_protocol_complete: bool,
) -> None:
    """Validate one namespaced ImageNet or DAVIS reconstruction result."""
    prefix = f"{task.removeprefix('rec_')}_"
    _require_bounded_metric(results, f"{prefix}psnr_vae", minimum=0.0)
    _require_bounded_metric(results, f"{prefix}ssim_vae", minimum=-1.0, maximum=1.0)
    _require_bounded_metric(results, f"{prefix}lpips_vae", minimum=-1e-6)
    sample_count = _require_positive_count(results, f"{prefix}reconstruction_samples")
    _validate_tracked_sample_manifest(
        results,
        task,
        sample_count,
        protocol_expected_count=protocol_expected_count,
        require_protocol_complete=require_protocol_complete,
    )
    _validate_task_dataset_identity(results, task, required=require_protocol_complete)
    fid_key = f"{prefix}fid_vae"
    if require_expensive_metrics or fid_key in results:
        _require_bounded_metric(results, fid_key, minimum=0.0)

    cds_key = f"{prefix}cds_vae"
    if cds_key in results:
        _require_finite(results, cds_key)
        _require_positive_count(results, f"{prefix}cds_dmax")
        _require_positive_count(results, f"{prefix}cds_latent_frames")

    discrete_keys = tuple(f"{prefix}{stem}_discrete" for stem in ("psnr", "ssim", "lpips", "fid"))
    if any(key in results for key in discrete_keys):
        _require_bounded_metric(results, discrete_keys[0], minimum=0.0)
        _require_bounded_metric(results, discrete_keys[1], minimum=-1.0, maximum=1.0)
        _require_bounded_metric(results, discrete_keys[2], minimum=-1e-6)
        if require_expensive_metrics or discrete_keys[3] in results:
            _require_bounded_metric(results, discrete_keys[3], minimum=0.0)


def _validate_tokenbench(
    task: str,
    results: dict[str, object],
    *,
    speed_only: bool,
    protocol_expected_count: int,
    require_protocol_complete: bool,
) -> bool:
    """Validate one namespaced TokenBench result and its temporal protocol."""
    prefix = task.removeprefix("rec_")
    sample_count = _require_positive_count(results, f"{prefix}_reconstruction_samples")
    manifest = _validate_tracked_sample_manifest(
        results,
        task,
        sample_count,
        protocol_expected_count=protocol_expected_count,
        require_protocol_complete=require_protocol_complete,
    )
    _validate_task_dataset_identity(results, task, required=require_protocol_complete)
    frame_count = _require_positive_count(results, f"{prefix}_reconstruction_frames")
    manifest_frame_count = manifest.get("temporal_frame_count")
    if manifest_frame_count != frame_count:
        raise ValueError(
            f"Offline evaluation result {prefix!r} scored {frame_count} frames; "
            f"executed input coverage requires exactly {manifest_frame_count!r}."
        )
    if not isinstance(manifest.get("temporal_frame_counts_by_key"), list) or not isinstance(
        manifest.get("temporal_frame_counts_sha256"), str
    ):
        raise ValueError(f"Offline evaluation result {prefix!r} is missing per-sample temporal coverage.")
    resolution_label = task.rsplit("_", 1)[-1]
    recon_model = results.get("recon_model")
    if not isinstance(recon_model, str):
        raise ValueError("Offline TokenBench evaluation is missing its reconstruction model identity.")
    expected_runtime_preset, expected_boundary_settings = get_tokenbench_reportable_runtime_contract(
        recon_model,
        resolution_label,
    )
    runtime_presets = results.get("tokenbench_runtime_presets")
    boundary_settings = results.get("tokenbench_boundary_padding")
    actual_runtime_preset = runtime_presets.get(task) if isinstance(runtime_presets, dict) else None
    actual_boundary_settings = boundary_settings.get(task) if isinstance(boundary_settings, dict) else None
    runtime_is_canonical = (
        actual_runtime_preset == expected_runtime_preset and actual_boundary_settings == expected_boundary_settings
    )
    if speed_only:
        return runtime_is_canonical

    _require_bounded_metric(results, f"{prefix}_psnr", minimum=0.0)
    _require_bounded_metric(results, f"{prefix}_ssim", minimum=-1.0, maximum=1.0)
    _require_bounded_metric(results, f"{prefix}_lpips", minimum=-1e-6)
    cds_key = f"{prefix}_cds"
    if cds_key in results:
        _require_finite(results, cds_key)
        _require_positive_count(results, f"{prefix}_cds_dmax")
        _require_positive_count(results, f"{prefix}_cds_latent_frames")
    rfvd_max_frames = _require_positive_count(results, f"{prefix}_rfvd_max_frames")
    if rfvd_max_frames != TOKENBENCH_RFVD_MAX_FRAMES:
        raise ValueError(
            f"Offline evaluation result {prefix!r} used rFVD max_frames={rfvd_max_frames}; "
            f"expected {TOKENBENCH_RFVD_MAX_FRAMES}."
        )
    if sample_count >= 2:
        _require_bounded_metric(results, f"{prefix}_rfvd", minimum=0.0)
    return runtime_is_canonical


def _validate_movirec(results: dict[str, object], *, require_protocol_complete: bool) -> None:
    """Validate MoViRec sample, feature, and temporal coverage."""
    _require_bounded_metric(results, "movirec_jedi_vjepa_probe_mse", minimum=0.0)
    sample_count = _require_positive_count(results, "movirec_reconstruction_samples")
    protocol_sample_count = _require_positive_count(results, "movirec_protocol_samples")
    validate_dataset_identity(results.get("movirec_dataset_identity"), "rec_movirec_fps15_256p")
    _validate_sample_manifest(
        results.get("movirec_sample_manifest"),
        "rec_movirec_fps15_256p",
        sample_count,
        protocol_expected_count=protocol_sample_count,
        require_protocol_complete=require_protocol_complete,
    )
    _require_positive_count(results, "movirec_feature_elements")
    expected_frames = _require_positive_count(results, "movirec_video_frames")
    if expected_frames != MOVIREC_FRAMES_PER_VIDEO:
        raise ValueError(
            f"MoViRec reported a {expected_frames}-frame protocol; expected exactly {MOVIREC_FRAMES_PER_VIDEO}."
        )
    min_frames = _require_positive_count(results, "movirec_min_scored_frames")
    max_frames = _require_positive_count(results, "movirec_max_scored_frames")
    if min_frames != expected_frames or max_frames != expected_frames:
        raise ValueError(
            "MoViRec temporal coverage mismatch: "
            f"expected={expected_frames}, min_scored={min_frames}, max_scored={max_frames}."
        )
    effective_jedi_frames = _require_positive_count(results, "movirec_effective_jedi_frames")
    expected_jedi_frames = (MOVIREC_FRAMES_PER_VIDEO // 2) * 2
    if effective_jedi_frames != expected_jedi_frames:
        raise ValueError(
            f"MoViRec reported {effective_jedi_frames} effective JEDi frames; expected {expected_jedi_frames}."
        )
    source_fps = _require_positive_count(results, "movirec_source_fps")
    if source_fps != MOVIREC_OFFICIAL_FPS:
        raise ValueError(f"MoViRec reported source FPS {source_fps}; expected {MOVIREC_OFFICIAL_FPS}.")
    resolution = _require_positive_count(results, "movirec_resolution")
    if resolution != 256:
        raise ValueError(f"MoViRec reported resolution {resolution}; expected 256.")


def validate_activitynet_dataset_identity(identity: object, selected_keys: list[str]) -> dict[str, object]:
    """Require exact byte SHA256s for every ordered ActivityNet video."""
    activitynet_identity = validate_dataset_identity(identity, "activitynet_framewise_psnr")
    if activitynet_identity.get("kind") != "activitynet_evaluated_video_bytes_v1":
        raise ValueError("ActivityNet result does not identify the exact decoded video bytes.")
    selected_objects = activitynet_identity.get("selected_objects")
    if not isinstance(selected_objects, list) or len(selected_objects) != len(selected_keys):
        raise ValueError("ActivityNet byte identity does not cover every evaluated video.")
    identity_keys: list[str] = []
    for item in selected_objects:
        if not isinstance(item, dict) or set(item) != {"key", "size_bytes", "sha256"}:
            raise ValueError("ActivityNet byte identity contains a malformed selected-object entry.")
        key = item.get("key")
        size_bytes = item.get("size_bytes")
        sha256 = item.get("sha256")
        if (
            not isinstance(key, str)
            or not key
            or isinstance(size_bytes, bool)
            or not isinstance(size_bytes, int)
            or size_bytes <= 0
            or not isinstance(sha256, str)
            or len(sha256) != 64
            or any(character not in "0123456789abcdef" for character in sha256)
        ):
            raise ValueError("ActivityNet byte identity contains an invalid selected-object entry.")
        identity_keys.append(key)
    if identity_keys != selected_keys:
        raise ValueError("ActivityNet byte identity does not bind the ordered selected-video keys.")
    selected_objects_sha256 = hashlib.sha256(
        json.dumps(selected_objects, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if activitynet_identity.get("selected_objects_sha256") != selected_objects_sha256:
        raise ValueError("ActivityNet selected-object SHA256 does not match its exact byte identities.")
    return activitynet_identity


def _validate_activitynet(
    results: dict[str, object],
    *,
    require_lpips: bool,
    require_protocol_complete: bool,
) -> bool:
    """Validate ActivityNet exact selected-video and frame coverage."""
    video_count = _require_positive_count(results, "activitynet_framewise_psnr_num_videos")
    available_video_count = _require_positive_count(results, "activitynet_protocol_available_videos")
    if video_count > available_video_count:
        raise ValueError(
            f"ActivityNet evaluated {video_count} videos, exceeding its protocol population {available_video_count}."
        )
    expected_frames = _require_positive_count(results, "activitynet_framewise_psnr_expected_frames_per_video")
    protocol = results.get("activitynet_protocol")
    protocol_frame_counts = {
        "online_400f": ACTIVITYNET_ONLINE_PROCESS_FRAMES,
        "long_1000f": ACTIVITYNET_PROCESS_FRAMES,
    }
    if protocol not in protocol_frame_counts:
        raise ValueError(f"ActivityNet result has an unsupported protocol identity: {protocol!r}.")
    protocol_frames = protocol_frame_counts[protocol]
    if expected_frames != protocol_frames:
        raise ValueError(
            f"ActivityNet protocol {protocol!r} requires {protocol_frames} frames; result reports {expected_frames}."
        )
    scored_frames = _require_positive_count(results, "activitynet_framewise_psnr_scored_frames_per_video")
    if scored_frames != expected_frames:
        raise ValueError(f"ActivityNet scored {scored_frames} frames per video; expected exactly {expected_frames}.")
    _require_bounded_metric(results, "activitynet_framewise_psnr_mean", minimum=0.0)
    selected_keys = results.get("activitynet_framewise_selected_keys")
    if (
        not isinstance(selected_keys, list)
        or len(selected_keys) != video_count
        or any(not isinstance(key, str) or not key for key in selected_keys)
        or len(set(selected_keys)) != video_count
    ):
        raise ValueError("ActivityNet selected-key manifest does not match the evaluated video count.")
    validate_activitynet_dataset_identity(results.get("activitynet_dataset_identity"), selected_keys)
    sample_manifest = results.get("activitynet_sample_manifest")
    _validate_sample_manifest(
        sample_manifest,
        "activitynet_framewise_psnr",
        video_count,
        protocol_expected_count=available_video_count,
        require_protocol_complete=require_protocol_complete and video_count == available_video_count,
    )
    if not isinstance(sample_manifest, dict) or sample_manifest.get("sample_keys") != sorted(selected_keys):
        raise ValueError("ActivityNet sample manifest does not bind the selected video keys.")
    mean_curve = results.get("activitynet_framewise_psnr_mean_curve")
    if not isinstance(mean_curve, list) or len(mean_curve) != expected_frames:
        raise ValueError(
            "ActivityNet mean PSNR curve does not cover the exact protocol length: "
            f"expected={expected_frames}, actual={len(mean_curve) if isinstance(mean_curve, list) else None}."
        )
    if any(
        isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(float(value))
        for value in mean_curve
    ):
        raise ValueError("ActivityNet mean PSNR curve contains a non-finite value.")
    if any(float(value) < 0.0 for value in mean_curve):
        raise ValueError("ActivityNet mean PSNR curve contains a negative value.")
    reported_mean = _require_bounded_metric(results, "activitynet_framewise_psnr_mean", minimum=0.0)
    curve_mean = sum(float(value) for value in mean_curve) / len(mean_curve)
    if not math.isclose(reported_mean, curve_mean, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(
            f"ActivityNet reported PSNR mean {reported_mean}, but its framewise curve averages to {curve_mean}."
        )
    boundary_model = results.get("recon_model")
    if boundary_model in {"kvae", "wan2pt2"}:
        segment_length = _require_positive_count(
            results,
            "kvae_seg_len" if boundary_model == "kvae" else "wan_temporal_chunk_frames",
        )
        expected_boundary_fields = {
            "activitynet_framewise_psnr_boundary_interval_frames": segment_length,
            "activitynet_framewise_psnr_first_boundary_frame": segment_length + 1,
            "activitynet_framewise_psnr_boundary_num_videos": video_count,
        }
        if boundary_model == "wan2pt2":
            expected_boundary_fields.update(
                {
                    "activitynet_framewise_psnr_boundary_radius_frames": 0,
                    "activitynet_framewise_psnr_boundary_context_radius_frames": min(2, segment_length - 1),
                }
            )
        boundary_mismatches = {
            key: {"actual": results.get(key), "expected": expected}
            for key, expected in expected_boundary_fields.items()
            if results.get(key) != expected
        }
        if boundary_mismatches:
            raise ValueError(f"{boundary_model} ActivityNet boundary schedule is invalid: {boundary_mismatches}.")
        _require_positive_count(results, "activitynet_framewise_psnr_boundary_num_windows")
        _require_bounded_metric(results, "activitynet_framewise_psnr_boundary_mean", minimum=0.0)
        _require_bounded_metric(results, "activitynet_framewise_psnr_boundary_context_mean", minimum=0.0)
        _require_finite(results, "activitynet_framewise_psnr_boundary_delta")
    if require_lpips:
        lpips_video_count = _require_positive_count(results, "activitynet_framewise_lpips_num_videos")
        if lpips_video_count != video_count:
            raise ValueError(f"ActivityNet LPIPS covers {lpips_video_count} videos; expected exactly {video_count}.")
        lpips_curve = results.get("activitynet_framewise_lpips_mean_curve")
        if not isinstance(lpips_curve, list) or len(lpips_curve) != expected_frames:
            raise ValueError("ActivityNet mean LPIPS curve does not cover the exact protocol length.")
        if any(
            isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(float(value))
            for value in lpips_curve
        ):
            raise ValueError("ActivityNet mean LPIPS curve contains a non-finite value.")
        if any(float(value) < -1e-6 for value in lpips_curve):
            raise ValueError("ActivityNet mean LPIPS curve contains a negative distance.")
        reported_lpips_mean = _require_bounded_metric(results, "activitynet_framewise_lpips_mean", minimum=0.0)
        lpips_curve_mean = sum(float(value) for value in lpips_curve) / len(lpips_curve)
        if not math.isclose(reported_lpips_mean, lpips_curve_mean, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(
                f"ActivityNet reported LPIPS mean {reported_lpips_mean}, "
                f"but its framewise curve averages to {lpips_curve_mean}."
            )
        if boundary_model in {"kvae", "wan2pt2"}:
            lpips_boundary_video_count = _require_positive_count(
                results, "activitynet_framewise_lpips_boundary_num_videos"
            )
            if lpips_boundary_video_count != video_count:
                raise ValueError(
                    f"ActivityNet boundary LPIPS covers {lpips_boundary_video_count} videos; "
                    f"expected exactly {video_count}."
                )
            _require_bounded_metric(results, "activitynet_framewise_lpips_boundary_mean", minimum=0.0)
            _require_bounded_metric(results, "activitynet_framewise_lpips_boundary_context_mean", minimum=0.0)
            _require_finite(results, "activitynet_framewise_lpips_boundary_delta")
    return video_count == available_video_count


def _validate_imagenet_understanding(
    results: dict[str, object],
    *,
    protocol_expected_count: int,
    require_protocol_complete: bool,
) -> None:
    """Validate ImageNet zero-shot coverage and accuracy ranges."""
    sample_count = _require_positive_count(results, "imagenet_samples")
    _validate_tracked_sample_manifest(
        results,
        "und_imagenet",
        sample_count,
        protocol_expected_count=protocol_expected_count,
        require_protocol_complete=require_protocol_complete,
    )
    _validate_task_dataset_identity(results, "und_imagenet", required=require_protocol_complete)
    top1 = _require_bounded_metric(results, "imagenet_top1_acc", minimum=0.0, maximum=100.0)
    top5 = _require_bounded_metric(results, "imagenet_top5_acc", minimum=0.0, maximum=100.0)
    if top5 < top1:
        raise ValueError(f"ImageNet top-5 accuracy {top5} cannot be below top-1 accuracy {top1}.")


def _validate_coco_retrieval(
    results: dict[str, object],
    *,
    protocol_expected_count: int,
    require_protocol_complete: bool,
) -> None:
    """Validate COCO retrieval coverage and recall ranges."""
    image_count = _require_positive_count(results, "coco_images")
    sample_manifest = _validate_tracked_sample_manifest(
        results,
        "und_coco_retrieval",
        image_count,
        protocol_expected_count=protocol_expected_count,
        require_protocol_complete=require_protocol_complete,
    )
    _validate_task_dataset_identity(results, "und_coco_retrieval", required=require_protocol_complete)
    caption_count = _require_positive_count(results, "coco_captions")
    expected_caption_count = image_count * COCO_KARPATHY_CAPTIONS_PER_IMAGE
    if caption_count != expected_caption_count:
        raise ValueError(
            f"COCO retrieval has {caption_count} captions for {image_count} images; "
            f"the canonical protocol requires exactly {expected_caption_count}."
        )
    raw_caption_counts = results.get("coco_caption_counts_by_key")
    if not isinstance(raw_caption_counts, list) or len(raw_caption_counts) != image_count:
        raise ValueError("COCO retrieval is missing its exact per-image caption-count vector.")
    caption_counts_by_key: dict[str, int] = {}
    for item in raw_caption_counts:
        if not isinstance(item, dict) or set(item) != {"key", "caption_count"}:
            raise ValueError("COCO retrieval has a malformed per-image caption-count entry.")
        key = item.get("key")
        count = item.get("caption_count")
        if (
            not isinstance(key, str)
            or not key
            or isinstance(count, bool)
            or not isinstance(count, int)
            or count != COCO_KARPATHY_CAPTIONS_PER_IMAGE
            or key in caption_counts_by_key
        ):
            raise ValueError("COCO retrieval has a non-canonical per-image caption-count entry.")
        caption_counts_by_key[key] = count
    if list(caption_counts_by_key) != sample_manifest.get("sample_keys"):
        raise ValueError("COCO retrieval caption counts do not bind its ordered executed sample keys.")
    caption_counts_sha256 = hashlib.sha256(
        json.dumps(raw_caption_counts, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if results.get("coco_caption_counts_sha256") != caption_counts_sha256:
        raise ValueError("COCO retrieval caption-count SHA256 does not match its exact per-image vector.")
    for direction in ("t2i", "i2t"):
        recalls: list[float] = []
        for k in (1, 5, 10):
            recalls.append(_require_bounded_metric(results, f"coco_{direction}_r{k}", minimum=0.0, maximum=100.0))
        if recalls != sorted(recalls):
            raise ValueError(f"COCO retrieval {direction} recall must be monotonic across R@1/R@5/R@10: {recalls}.")


def validate_semantic_dependency_identity(results: dict[str, object]) -> None:
    """Require a byte-exact pinned text-model/tokenizer identity for semantic probes."""
    identities = results.get("semantic_dependency_identities")
    if not isinstance(identities, dict) or set(identities) != {"siglip2"}:
        raise ValueError("Offline semantic evaluation is missing its pinned SigLIP2 dependency identity.")
    identity = identities["siglip2"]
    if not isinstance(identity, dict):
        raise ValueError("Offline semantic evaluation has a malformed SigLIP2 dependency identity.")
    if identity.get("model_id") != SEMANTIC_SIGLIP2_MODEL_ID or identity.get("revision") != SEMANTIC_SIGLIP2_REVISION:
        raise ValueError("Offline semantic evaluation did not use the canonical pinned SigLIP2 revision.")
    required_files = identity.get("required_files")
    if not isinstance(required_files, list) or len(required_files) != len(SEMANTIC_SIGLIP2_REQUIRED_FILES):
        raise ValueError("Offline semantic evaluation has an incomplete SigLIP2 file manifest.")
    observed_paths: list[str] = []
    for entry in required_files:
        if not isinstance(entry, dict) or set(entry) != {"path", "sha256", "size"}:
            raise ValueError("Offline semantic evaluation has a malformed SigLIP2 file-manifest entry.")
        path = entry.get("path")
        size = entry.get("size")
        if (
            not isinstance(path, str)
            or not _is_sha256(entry.get("sha256"))
            or isinstance(size, bool)
            or not isinstance(size, int)
            or size <= 0
        ):
            raise ValueError("Offline semantic evaluation has an invalid SigLIP2 file-manifest entry.")
        observed_paths.append(path)
    if tuple(observed_paths) != SEMANTIC_SIGLIP2_REQUIRED_FILES:
        raise ValueError("Offline semantic evaluation has a non-canonical SigLIP2 file manifest.")
    canonical_required_files = [
        {"path": path, "sha256": sha256, "size": size}
        for path, size, sha256 in SEMANTIC_SIGLIP2_REQUIRED_FILE_IDENTITIES
    ]
    if required_files != canonical_required_files:
        raise ValueError("Offline semantic evaluation SigLIP2 files do not match the canonical byte identities.")
    expected_tree_sha256 = hashlib.sha256(
        json.dumps(required_files, allow_nan=False, ensure_ascii=True, separators=(",", ":"), sort_keys=True).encode(
            "utf-8"
        )
    ).hexdigest()
    if identity.get("tree_sha256") != expected_tree_sha256:
        raise ValueError("Offline semantic evaluation SigLIP2 tree SHA256 does not match its file manifest.")
    state_sha256 = results.get("semantic_text_encoder_state_sha256")
    state_sha256_by_rank = results.get("semantic_text_encoder_state_sha256_by_rank")
    gpu_count = results.get("gpu_count")
    if state_sha256 != SEMANTIC_SIGLIP2_TEXT_ENCODER_STATE_SHA256:
        raise ValueError("Offline semantic evaluation did not attest the canonical loaded SigLIP2 text-encoder state.")
    if (
        isinstance(gpu_count, bool)
        or not isinstance(gpu_count, int)
        or gpu_count <= 0
        or not isinstance(state_sha256_by_rank, list)
        or len(state_sha256_by_rank) != gpu_count
        or any(digest != state_sha256 for digest in state_sha256_by_rank)
    ):
        raise ValueError("Offline semantic evaluation does not prove identical SigLIP2 text-encoder state per rank.")


def validate_reportable_compute_contract(
    results: dict[str, object],
    *,
    require_loaded_model_state: bool = True,
) -> None:
    """Require the canonical model-family precision, weight, and checkpoint contract.

    Offline evaluation additionally hashes the instantiated model state on every
    rank. Standalone vision evaluation loads a content-addressed private
    checkpoint snapshot and proves that loader-verified digest across ranks, so
    it does not require the offline-only state fields.
    """
    recon_model = results.get("recon_model")
    checkpoint_identity = results.get("checkpoint_identity")
    if not isinstance(checkpoint_identity, dict) or not _is_sha256(checkpoint_identity.get("identity_sha256")):
        raise ValueError("Evaluation artifact is missing its immutable checkpoint identity.")
    if not isinstance(checkpoint_identity.get("kind"), str) or not checkpoint_identity["kind"]:
        raise ValueError("Evaluation artifact has an invalid checkpoint identity kind.")
    checkpoint_file_sha256 = checkpoint_identity.get("sha256")
    if checkpoint_file_sha256 is not None and not _is_sha256(checkpoint_file_sha256):
        raise ValueError("Evaluation artifact has an invalid checkpoint content SHA256.")
    checkpoint_tree_sha256 = checkpoint_identity.get("tree_sha256")
    if checkpoint_tree_sha256 is not None and not _is_sha256(checkpoint_tree_sha256):
        raise ValueError("Evaluation artifact has an invalid checkpoint tree SHA256.")
    if (
        checkpoint_file_sha256 is not None
        and checkpoint_tree_sha256 is not None
        and checkpoint_file_sha256 != checkpoint_tree_sha256
    ):
        raise ValueError("Evaluation artifact has conflicting file and tree checkpoint content identities.")
    checkpoint_content_sha256 = checkpoint_file_sha256 or checkpoint_tree_sha256
    expected_checkpoint_sha256 = results.get("expected_checkpoint_sha256")
    if expected_checkpoint_sha256 is not None and not _is_sha256(expected_checkpoint_sha256):
        raise ValueError("Evaluation artifact has an invalid expected checkpoint SHA256.")
    loader_verified_sha256 = results.get("checkpoint_loader_verified_sha256")
    if loader_verified_sha256 is not None and not _is_sha256(loader_verified_sha256):
        raise ValueError("Evaluation artifact has an invalid loader-verified checkpoint SHA256.")
    if (
        expected_checkpoint_sha256 is not None
        and (loader_verified_sha256 or checkpoint_content_sha256) != expected_checkpoint_sha256
    ):
        raise ValueError("Expected checkpoint SHA256 has neither matching observed bytes nor loader verification.")
    if (
        checkpoint_content_sha256 is not None
        and loader_verified_sha256 is not None
        and checkpoint_content_sha256 != loader_verified_sha256
    ):
        raise ValueError("Observed checkpoint content SHA256 does not match the loader-verified SHA256.")
    if require_loaded_model_state:
        loaded_state_sha256 = results.get("checkpoint_loaded_state_sha256")
        if not _is_sha256(loaded_state_sha256):
            raise ValueError("Evaluation artifact is missing the exact loaded-model state SHA256.")
        gpu_count = results.get("gpu_count")
        loaded_state_sha256_by_rank = results.get("checkpoint_loaded_state_sha256_by_rank")
        if (
            isinstance(gpu_count, bool)
            or not isinstance(gpu_count, int)
            or gpu_count <= 0
            or not isinstance(loaded_state_sha256_by_rank, list)
            or len(loaded_state_sha256_by_rank) != gpu_count
            or any(digest != loaded_state_sha256 for digest in loaded_state_sha256_by_rank)
        ):
            raise ValueError("Evaluation artifact does not prove identical loaded-model state on every rank.")

    if recon_model == "uniae":
        required_values = {
            "precision": "float32",
            "parameter_precision": "float32",
            "tf32_enabled": True,
            "use_ema": True,
            "checkpoint_weights_requested": "ema",
            "checkpoint_weights_loaded": "ema",
        }
    elif recon_model == "wan2pt2":
        required_values = {
            "precision": WAN2PT2_REPORTABLE_PRECISION,
            "parameter_precision": WAN2PT2_REPORTABLE_PRECISION,
            "inference_backend": "wan_native_dense",
            "checkpoint_path": WAN2PT2_PINNED_CHECKPOINT,
        }
        verified_checkpoint_sha256 = loader_verified_sha256 or checkpoint_content_sha256
        if verified_checkpoint_sha256 != WAN2PT2_PINNED_CHECKPOINT_SHA256:
            raise ValueError(
                "Wan 2.2 reportable evaluation requires the pinned checkpoint SHA256 "
                f"{WAN2PT2_PINNED_CHECKPOINT_SHA256}."
            )
    elif recon_model == "dc_ae":
        required_values = {
            "precision": "bfloat16",
            "parameter_precision": "bfloat16",
            "inference_backend": "dc_ae_native_dense",
        }
        if not isinstance(results.get("dcae_model_name"), str) or not results["dcae_model_name"]:
            raise ValueError("DC-AE reportable evaluation requires its resolved model name.")
    elif recon_model == "minimax_h3":
        required_values = {
            "precision": "bfloat16",
            "parameter_precision": "bfloat16",
            "inference_backend": "minimax_h3_native_dense",
        }
        if checkpoint_identity.get("kind") != "huggingface_repository":
            raise ValueError("MiniMax H3 reportable evaluation requires a pinned Hugging Face repository identity.")
    elif recon_model == "kvae":
        required_values = {
            "precision": "bfloat16",
            "parameter_precision": "bfloat16",
            "inference_backend": "kvae_native_dense",
            "checkpoint_path": KVAE_MODEL_ID,
            "kvae_revision": KVAE_DEFAULT_REVISION,
            "kvae_source_revision": KVAE_DEFAULT_SOURCE_REVISION,
            "kvae_patch_sha256": KVAE_DEFAULT_PATCH_SHA256,
            "kvae_seg_len": 16,
        }
        if checkpoint_identity.get("kind") != "huggingface_repository":
            raise ValueError("KVAE reportable evaluation requires a pinned Hugging Face repository identity.")
        if checkpoint_identity.get("revision") != KVAE_DEFAULT_REVISION:
            raise ValueError("KVAE reportable evaluation requires the pinned Hugging Face revision.")
    else:
        raise ValueError(f"Evaluation artifact has unsupported reconstruction model {recon_model!r}.")

    mismatches = {
        key: {"actual": results.get(key), "expected": expected}
        for key, expected in required_values.items()
        if results.get(key) != expected
    }
    if mismatches:
        raise ValueError(f"Evaluation artifact violates the {recon_model} reportable compute contract: {mismatches}.")


def _default_protocol_expected_sample_counts(results: dict[str, object], tasks: list[str]) -> dict[str, int]:
    """Return static canonical counts; selection-driven tasks must be supplied by the caller."""
    counts: dict[str, int] = {}
    coco_split = results.get("coco_split", "val")
    for task in tasks:
        if task in {"und_imagenet", "rec_imagenet_256"}:
            counts[task] = IMAGENET_VAL_SAMPLE_COUNT
        elif task == "und_coco_retrieval" and isinstance(coco_split, str):
            count = COCO_KARPATHY_RETRIEVAL_SAMPLE_COUNTS.get(coco_split)
            if count is not None:
                counts[task] = count
    return counts


def validate_offline_results(
    results: dict[str, object],
    tasks: list[str],
    *,
    max_batches: int | None,
    tokenbench_speed_only: bool,
    movirec_verify_sha256: bool = True,
    protocol_expected_sample_counts: dict[str, int] | None = None,
) -> dict[str, object]:
    """Require complete task schemas and return explicit full/partial completion metadata."""
    partial_reasons: list[str] = []
    if max_batches is not None:
        partial_reasons.append(f"max_batches={max_batches}")
    if tokenbench_speed_only:
        partial_reasons.append("tokenbench_speed_only")
    if "rec_movirec_fps15_256p" in tasks and not movirec_verify_sha256:
        partial_reasons.append("movirec_sha256_verification_disabled")
    try:
        validate_reportable_compute_contract(results, require_loaded_model_state=True)
    except ValueError as error:
        partial_reasons.append(f"non_reportable_compute_contract: {error}")

    resolved_protocol_counts = _default_protocol_expected_sample_counts(results, tasks)
    if protocol_expected_sample_counts is not None:
        resolved_protocol_counts.update(protocol_expected_sample_counts)
    require_protocol_complete = max_batches is None and not tokenbench_speed_only
    require_expensive_metrics = require_protocol_complete
    if OFFLINE_SEMANTIC_TASKS.intersection(tasks):
        validate_semantic_dependency_identity(results)

    for task in tasks:
        if task == "rec_imagenet_256" or task in DAVIS_RECON_TASK_TO_IMAGE_SIZE:
            protocol_expected_count = resolved_protocol_counts.get(task)
            if protocol_expected_count is None:
                raise ValueError(f"Offline evaluation task {task!r} has no canonical protocol sample count.")
            _validate_image_reconstruction(
                task,
                results,
                require_expensive_metrics=require_expensive_metrics,
                protocol_expected_count=protocol_expected_count,
                require_protocol_complete=require_protocol_complete,
            )
        elif task.startswith("rec_tokenbench_"):
            protocol_expected_count = resolved_protocol_counts.get(task)
            if protocol_expected_count is None:
                raise ValueError(f"Offline evaluation task {task!r} has no canonical protocol sample count.")
            runtime_is_canonical = _validate_tokenbench(
                task,
                results,
                speed_only=tokenbench_speed_only,
                protocol_expected_count=protocol_expected_count,
                require_protocol_complete=require_protocol_complete,
            )
            if not runtime_is_canonical:
                partial_reasons.append(f"noncanonical_tokenbench_runtime:{task}")
        elif task == "rec_movirec_fps15_256p":
            _validate_movirec(results, require_protocol_complete=require_protocol_complete)
        elif task == "activitynet_framewise_psnr":
            activitynet_complete = _validate_activitynet(
                results,
                require_lpips=True,
                require_protocol_complete=require_protocol_complete,
            )
            if not activitynet_complete:
                partial_reasons.append("activitynet_video_subset")
        elif task == "und_imagenet":
            protocol_expected_count = resolved_protocol_counts.get(task)
            if protocol_expected_count is None:
                raise ValueError(f"Offline evaluation task {task!r} has no canonical protocol sample count.")
            _validate_imagenet_understanding(
                results,
                protocol_expected_count=protocol_expected_count,
                require_protocol_complete=require_protocol_complete,
            )
        elif task == "und_coco_retrieval":
            protocol_expected_count = resolved_protocol_counts.get(task)
            if protocol_expected_count is None:
                raise ValueError(f"Offline evaluation task {task!r} has no canonical protocol sample count.")
            _validate_coco_retrieval(
                results,
                protocol_expected_count=protocol_expected_count,
                require_protocol_complete=require_protocol_complete,
            )
        else:
            raise ValueError(f"Unsupported offline evaluation task in result validation: {task!r}.")

    return {
        "status": "partial" if partial_reasons else "complete",
        "partial_reasons": partial_reasons,
        "validated_tasks": list(tasks),
    }


__all__ = [
    "validate_offline_results",
    "validate_reportable_compute_contract",
    "validate_semantic_dependency_identity",
    "validate_reportable_source_identity",
]
