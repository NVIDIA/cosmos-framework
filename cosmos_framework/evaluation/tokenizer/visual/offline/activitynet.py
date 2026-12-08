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
import math
from collections import Counter

from cosmos_framework.data.decoders.torchcodec_video import decode_frames_nhwc_uint8, probe_video
from cosmos_framework.data.tokenizer.visual.dataset_identity import build_dataset_identity
from cosmos_framework.evaluation.tokenizer.visual.offline.common import (
    _DTYPE_MAP,
    ACTIVITYNET_BOUNDARY_CONTEXT_RADIUS_FRAMES,
    ACTIVITYNET_BOUNDARY_RADIUS_FRAMES,
    ACTIVITYNET_BUCKET,
    ACTIVITYNET_CACHE_MANIFEST_FILENAME,
    ACTIVITYNET_CREDENTIALS,
    ACTIVITYNET_MIN_SHORT_SIDE,
    ACTIVITYNET_OUTPUT_SYNC_POLL_SECONDS,
    ACTIVITYNET_OUTPUT_SYNC_TIMEOUT_SECONDS,
    ACTIVITYNET_PREFIX,
    ACTIVITYNET_PROCESS_FRAMES,
    ACTIVITYNET_START_FRAME,
    DENSE_RECON_MODELS,
    Any,
    F,
    build_model_phase_speed_results,
    dist,
    get_deterministic_eval_latent,
    json,
    logging,
    os,
    time,
    torch,
)
from cosmos_framework.evaluation.tokenizer.visual.offline.reconstruction import (
    _build_dense_eval_runtime,
    _new_model_timing_stats,
    _reconstruct_video_with_boundary_padding,
    _reduce_model_timing_stats,
    _run_dense_eval_reconstruction,
    _timed_model_call,
)
from cosmos_framework.evaluation.tokenizer.visual.offline.runtime import (
    capture_tokenbench_runtime_settings,
)
from cosmos_framework.evaluation.tokenizer.visual.sample_coverage import build_executed_sample_manifest
from cosmos_framework.runtime.io.tokenizer.uniae_paths import resolve_repo_root


def _write_activitynet_video(video: torch.Tensor, output_path: str, frame_rate: float = 30.0) -> None:
    """Encode a normalized ``[T,C,H,W]`` video with TorchCodec."""
    from torchcodec.encoders import VideoEncoder

    frames = ((video.detach().cpu().clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8).contiguous()  # [T,C,H,W]
    VideoEncoder(frames, frame_rate=frame_rate).to_file(output_path)


def compute_activitynet_boundary_delta_from_trace(
    frame_psnr_trace: list[float],
    boundary_interval_frames: int,
    boundary_radius_frames: int,
    context_radius_frames: int,
    first_boundary_frame: int | None = None,
) -> dict[str, float] | None:
    """Summarize one frame-wise PSNR trace around periodic runtime boundaries.

    For each periodic boundary, compare the mean
    PSNR in the inclusive boundary window ``[boundary-radius, boundary+radius]``
    against nearby non-boundary context frames on both sides:

    - left context: ``[boundary-context_radius, boundary-radius-1]``
    - right context: ``[boundary+radius+1, boundary+context_radius]``

    Returns the per-video mean boundary PSNR, local-context PSNR, and the
    positive dip metric ``context - boundary``. Positive means lower PSNR at the
    runtime boundary than in nearby frames.
    """
    boundary_start_frame = boundary_interval_frames if first_boundary_frame is None else first_boundary_frame
    if (
        boundary_interval_frames <= 0
        or boundary_start_frame <= 0
        or boundary_radius_frames < 0
        or context_radius_frames <= boundary_radius_frames
        or len(frame_psnr_trace) <= boundary_start_frame
    ):
        return None

    boundary_means: list[float] = []
    context_means: list[float] = []
    boundary_deltas: list[float] = []
    num_frames = len(frame_psnr_trace)
    for boundary_center in range(boundary_start_frame, num_frames, boundary_interval_frames):
        boundary_start = max(boundary_center - boundary_radius_frames, 0)
        boundary_end = min(boundary_center + boundary_radius_frames + 1, num_frames)
        left_context_start = max(boundary_center - context_radius_frames, 0)
        left_context_end = max(boundary_center - boundary_radius_frames, 0)
        right_context_start = min(boundary_center + boundary_radius_frames + 1, num_frames)
        right_context_end = min(boundary_center + context_radius_frames + 1, num_frames)

        boundary_values = [float(value) for value in frame_psnr_trace[boundary_start:boundary_end]]
        context_values = [
            *[float(value) for value in frame_psnr_trace[left_context_start:left_context_end]],
            *[float(value) for value in frame_psnr_trace[right_context_start:right_context_end]],
        ]
        if not boundary_values or not context_values:
            continue

        boundary_mean = sum(boundary_values) / len(boundary_values)
        context_mean = sum(context_values) / len(context_values)
        boundary_means.append(boundary_mean)
        context_means.append(context_mean)
        boundary_deltas.append(context_mean - boundary_mean)

    if not boundary_deltas:
        return None

    return {
        "boundary_mean": sum(boundary_means) / len(boundary_means),
        "boundary_context_mean": sum(context_means) / len(context_means),
        "boundary_delta": sum(boundary_deltas) / len(boundary_deltas),
        "boundary_num_windows": float(len(boundary_deltas)),
    }


def _default_activitynet_credential_path() -> str:
    """Return the repo-root ActivityNet credential path."""
    return str(resolve_repo_root() / ACTIVITYNET_CREDENTIALS)


def compute_activitynet_boundary_lpips_delta_from_trace(
    frame_lpips_trace: list[float],
    boundary_interval_frames: int,
    boundary_radius_frames: int,
    context_radius_frames: int,
    first_boundary_frame: int | None = None,
) -> dict[str, float] | None:
    """Summarize one frame-wise LPIPS trace around periodic runtime boundaries.

    Positive ``boundary_delta`` means LPIPS is worse at the boundary than in the
    nearby non-boundary context window.
    """
    boundary_start_frame = boundary_interval_frames if first_boundary_frame is None else first_boundary_frame
    if (
        boundary_interval_frames <= 0
        or boundary_start_frame <= 0
        or boundary_radius_frames < 0
        or context_radius_frames <= boundary_radius_frames
        or len(frame_lpips_trace) <= boundary_start_frame
    ):
        return None

    boundary_means: list[float] = []
    context_means: list[float] = []
    boundary_deltas: list[float] = []
    num_frames = len(frame_lpips_trace)
    for boundary_center in range(boundary_start_frame, num_frames, boundary_interval_frames):
        boundary_start = max(boundary_center - boundary_radius_frames, 0)
        boundary_end = min(boundary_center + boundary_radius_frames + 1, num_frames)
        left_context_start = max(boundary_center - context_radius_frames, 0)
        left_context_end = max(boundary_center - boundary_radius_frames, 0)
        right_context_start = min(boundary_center + boundary_radius_frames + 1, num_frames)
        right_context_end = min(boundary_center + context_radius_frames + 1, num_frames)

        boundary_values = [float(value) for value in frame_lpips_trace[boundary_start:boundary_end]]
        context_values = [
            *[float(value) for value in frame_lpips_trace[left_context_start:left_context_end]],
            *[float(value) for value in frame_lpips_trace[right_context_start:right_context_end]],
        ]
        if not boundary_values or not context_values:
            continue

        boundary_mean = sum(boundary_values) / len(boundary_values)
        context_mean = sum(context_values) / len(context_values)
        boundary_means.append(boundary_mean)
        context_means.append(context_mean)
        boundary_deltas.append(boundary_mean - context_mean)

    if not boundary_deltas:
        return None

    return {
        "boundary_mean": sum(boundary_means) / len(boundary_means),
        "boundary_context_mean": sum(context_means) / len(context_means),
        "boundary_delta": sum(boundary_deltas) / len(boundary_deltas),
        "boundary_num_windows": float(len(boundary_deltas)),
    }


def select_activitynet_eval_keys(all_keys: list[str], num_videos: int) -> list[str]:
    """Return the fixed deterministic ActivityNet evaluation subset.

    Selection is always the sorted prefix of the fixed benchmark subset so the
    evaluated videos remain identical across different jobs and world sizes.
    """
    if num_videos <= 0:
        return []
    if num_videos >= len(all_keys):
        return list(all_keys)
    return list(all_keys[:num_videos])


def list_activitynet_video_keys(
    s3_client: Any,
    *,
    bucket: str = ACTIVITYNET_BUCKET,
    prefix: str = ACTIVITYNET_PREFIX,
) -> list[str]:
    """List ActivityNet MP4 keys under one object-store prefix."""
    paginator = s3_client.get_paginator("list_objects_v2")
    all_keys: list[str] = []
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj.get("Key")
            if isinstance(key, str) and key.endswith(".mp4"):
                all_keys.append(key)
    all_keys.sort()
    return all_keys


def load_activitynet_manifest_video_keys(
    s3_client: Any,
    *,
    manifest_key: str,
    bucket: str = ACTIVITYNET_BUCKET,
) -> list[str]:
    """Load a deterministic ActivityNet clip list from a JSON manifest."""
    response = s3_client.get_object(Bucket=bucket, Key=manifest_key)
    manifest_bytes = response["Body"].read()
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError(f"ActivityNet manifest {manifest_key!r} must contain a JSON object.")

    raw_records = manifest.get("records") or manifest.get("videos") or manifest.get("keys")
    if not isinstance(raw_records, list):
        raise ValueError(f"ActivityNet manifest {manifest_key!r} must contain records/videos/keys list.")

    video_keys: list[str] = []
    for record in raw_records:
        if isinstance(record, str):
            key = record
        elif isinstance(record, dict):
            raw_key = record.get("key") or record.get("path")
            if not isinstance(raw_key, str):
                raise ValueError(f"ActivityNet manifest record lacks string key/path: {record!r}")
            key = raw_key
        else:
            raise ValueError(f"Invalid ActivityNet manifest record: {record!r}")
        if key.startswith("s3://"):
            key = key.removeprefix("s3://")
            key_parts = key.split("/", 1)
            if len(key_parts) != 2 or key_parts[0] != bucket:
                raise ValueError(f"ActivityNet manifest key points outside bucket {bucket!r}: {record!r}")
            key = key_parts[1]
        if not key.endswith(".mp4"):
            raise ValueError(f"ActivityNet manifest key must be an MP4 path: {key!r}")
        video_keys.append(key)

    duplicate_keys = sorted(key for key, count in Counter(video_keys).items() if count > 1)
    if duplicate_keys:
        raise ValueError(f"ActivityNet manifest {manifest_key!r} contains duplicate video keys: {duplicate_keys[:10]}.")
    return video_keys


def _activitynet_cache_manifest_path(cache_dir: str) -> str:
    """Return the ActivityNet local-cache manifest path."""
    return os.path.join(cache_dir, ACTIVITYNET_CACHE_MANIFEST_FILENAME)


def _activitynet_local_video_path(cache_dir: str, video_key: str, cache_prefix: str = "") -> str:
    """Return the local cache path for one ActivityNet S3 key."""
    relative_key = (
        video_key.removeprefix(cache_prefix) if cache_prefix and video_key.startswith(cache_prefix) else video_key
    )
    relative_parts = [part for part in relative_key.split("/") if part not in {"", "."}]
    if not relative_parts or any(part == ".." for part in relative_parts):
        raise ValueError(f"Invalid ActivityNet key for local cache: {video_key!r}")
    return os.path.join(cache_dir, *relative_parts)


def _read_activitynet_cache_manifest(cache_dir: str) -> dict[str, Any] | None:
    """Read the ActivityNet local-cache manifest when present."""
    manifest_path = _activitynet_cache_manifest_path(cache_dir)
    if not os.path.isfile(manifest_path):
        return None
    try:
        with open(manifest_path, encoding="utf-8") as f:
            manifest = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        logging.warning(f"Failed to read ActivityNet cache manifest at {manifest_path}: {exc}")
        return None
    if not isinstance(manifest, dict):
        logging.warning(f"Invalid ActivityNet cache manifest at {manifest_path}: expected dict, got {type(manifest)}")
        return None
    return manifest


def _sha256_activitynet_file(path: str) -> str:
    """Hash one cached ActivityNet video without loading it into memory."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _build_activitynet_dataset_identity(
    selected_keys: list[str],
    content_entries_by_key: dict[str, dict[str, int | str]],
) -> dict[str, object]:
    """Bind selected ActivityNet keys to the exact bytes supplied to the decoder."""
    if set(content_entries_by_key) != set(selected_keys):
        missing = sorted(set(selected_keys) - set(content_entries_by_key))
        unexpected = sorted(set(content_entries_by_key) - set(selected_keys))
        raise ValueError(
            "ActivityNet content identity does not cover the exact selected videos: "
            f"missing={missing[:10]}, unexpected={unexpected[:10]}."
        )
    entries: list[dict[str, object]] = []
    for video_key in selected_keys:
        entry = content_entries_by_key[video_key]
        size_bytes = entry.get("size_bytes")
        sha256 = entry.get("sha256")
        if (
            isinstance(size_bytes, bool)
            or not isinstance(size_bytes, int)
            or size_bytes <= 0
            or not isinstance(sha256, str)
            or len(sha256) != 64
            or any(character not in "0123456789abcdef" for character in sha256)
        ):
            raise ValueError(f"ActivityNet sample {video_key!r} has an invalid exact-byte identity: {entry!r}.")
        entries.append({"key": video_key, "size_bytes": size_bytes, "sha256": sha256})
    selected_objects_sha256 = hashlib.sha256(
        json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return build_dataset_identity(
        "activitynet_evaluated_video_bytes_v1",
        bucket=ACTIVITYNET_BUCKET,
        selected_object_count=len(entries),
        selected_objects=entries,
        selected_objects_sha256=selected_objects_sha256,
    )


def _write_activitynet_cache_manifest(
    cache_dir: str,
    selected_keys: list[str],
    *,
    bucket: str = ACTIVITYNET_BUCKET,
    prefix: str = ACTIVITYNET_PREFIX,
) -> None:
    """Write the ActivityNet local-cache completion manifest."""
    os.makedirs(cache_dir, exist_ok=True)
    manifest_path = _activitynet_cache_manifest_path(cache_dir)
    tmp_manifest_path = f"{manifest_path}.tmp"
    files: dict[str, dict[str, int | str]] = {}
    for video_key in selected_keys:
        local_path = _activitynet_local_video_path(cache_dir, video_key, prefix)
        size_bytes = os.path.getsize(local_path)
        if size_bytes <= 0:
            raise ValueError(f"ActivityNet cache contains an empty video: {local_path!r}.")
        files[video_key] = {
            "size_bytes": size_bytes,
            "sha256": _sha256_activitynet_file(local_path),
        }
    manifest = {
        "schema_version": 2,
        "cache_type": "activitynet_mp4",
        "bucket": bucket,
        "prefix": prefix,
        "selected_keys": list(selected_keys),
        "video_count": len(selected_keys),
        "files": files,
    }
    with open(tmp_manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_manifest_path, manifest_path)


def _is_activitynet_local_cache_complete(
    cache_dir: str,
    selected_keys: list[str],
    *,
    bucket: str = ACTIVITYNET_BUCKET,
    prefix: str = ACTIVITYNET_PREFIX,
) -> bool:
    """Return whether the local ActivityNet cache exactly matches the selected subset."""
    manifest = _read_activitynet_cache_manifest(cache_dir)
    if manifest is None:
        return False
    if (
        manifest.get("cache_type") != "activitynet_mp4"
        or manifest.get("schema_version") != 2
        or manifest.get("bucket") != bucket
        or manifest.get("prefix") != prefix
        or manifest.get("selected_keys") != list(selected_keys)
    ):
        return False
    files = manifest.get("files")
    if not isinstance(files, dict) or set(files) != set(selected_keys):
        return False
    for video_key in selected_keys:
        local_path = _activitynet_local_video_path(cache_dir, video_key, str(manifest.get("prefix", "")))
        entry = files.get(video_key)
        if not isinstance(entry, dict):
            return False
        size_bytes = entry.get("size_bytes")
        sha256 = entry.get("sha256")
        if (
            not isinstance(size_bytes, int)
            or size_bytes <= 0
            or not isinstance(sha256, str)
            or len(sha256) != 64
            or not os.path.isfile(local_path)
            or os.path.getsize(local_path) != size_bytes
            or _sha256_activitynet_file(local_path) != sha256
        ):
            return False
    return True


def ensure_activitynet_local_cache(
    *,
    s3_client: Any,
    selected_keys: list[str],
    cache_dir: str,
    bucket: str = ACTIVITYNET_BUCKET,
    cache_prefix: str = "",
) -> dict[str, str]:
    """Ensure the selected deterministic ActivityNet subset is cached locally."""
    from cosmos_framework.data.tokenizer.visual.tokenizer_data_sources import _eval_cache_lock

    os.makedirs(cache_dir, exist_ok=True)
    if not _is_activitynet_local_cache_complete(cache_dir, selected_keys, bucket=bucket, prefix=cache_prefix):
        with _eval_cache_lock(cache_dir):
            if not _is_activitynet_local_cache_complete(cache_dir, selected_keys, bucket=bucket, prefix=cache_prefix):
                logging.info(f"Populating ActivityNet local cache at {cache_dir} with {len(selected_keys)} videos")
                for video_key in selected_keys:
                    local_path = _activitynet_local_video_path(cache_dir, video_key, cache_prefix)
                    os.makedirs(os.path.dirname(local_path), exist_ok=True)
                    tmp_local_path = f"{local_path}.tmp"
                    try:
                        s3_client.download_file(bucket, video_key, tmp_local_path)
                        if os.path.getsize(tmp_local_path) <= 0:
                            raise ValueError(f"Downloaded empty ActivityNet video for {video_key!r}.")
                        os.replace(tmp_local_path, local_path)
                    finally:
                        if os.path.exists(tmp_local_path):
                            os.remove(tmp_local_path)
                _write_activitynet_cache_manifest(cache_dir, selected_keys, bucket=bucket, prefix=cache_prefix)
    return {video_key: _activitynet_local_video_path(cache_dir, video_key, cache_prefix) for video_key in selected_keys}


def _activitynet_video_checkpoint_path(output_dir: str, video_key: str) -> str:
    """Return the per-video checkpoint path for one ActivityNet sample."""
    video_stem = os.path.splitext(os.path.basename(video_key))[0]
    key_digest = hashlib.sha256(video_key.encode()).hexdigest()[:16]
    return os.path.join(output_dir, f"{key_digest}_{video_stem}.json")


def _activitynet_rank_manifest_path(output_dir: str, rank: int) -> str:
    """Return the rank-completion manifest path for ActivityNet eval."""
    return os.path.join(output_dir, f"_activitynet_rank{rank}_done.json")


def _write_activitynet_rank_manifest(output_dir: str, rank: int, video_keys: list[str]) -> None:
    """Record which videos one rank finished processing."""
    manifest_path = _activitynet_rank_manifest_path(output_dir, rank)
    payload = {"rank": rank, "video_keys": list(video_keys)}
    with open(manifest_path, "w") as manifest_file:
        json.dump(payload, manifest_file)


def _clear_activitynet_rank_manifests(output_dir: str, world_size: int) -> None:
    """Remove stale rank-completion manifests before filesystem aggregation."""
    for rank in range(world_size):
        manifest_path = _activitynet_rank_manifest_path(output_dir, rank)
        if os.path.isfile(manifest_path):
            os.remove(manifest_path)


def _load_activitynet_results_from_output_dir(
    output_dir: str,
    selected_keys: list[str],
    world_size: int,
    timeout_seconds: float = ACTIVITYNET_OUTPUT_SYNC_TIMEOUT_SECONDS,
    poll_interval_seconds: float = ACTIVITYNET_OUTPUT_SYNC_POLL_SECONDS,
) -> tuple[list[str], list[list[float]], dict[str, list[float]], dict[str, dict[str, int | str]]]:
    """Load per-video ActivityNet traces from filesystem checkpoints.

    Each rank writes a small manifest once it has finished its shard. Rank 0
    waits for those manifests, then reconstructs the global result by reading
    the per-video JSON files already written during evaluation.
    """
    manifest_paths = [_activitynet_rank_manifest_path(output_dir, rank) for rank in range(world_size)]
    deadline = time.monotonic() + timeout_seconds
    while not all(os.path.isfile(path) for path in manifest_paths):
        if time.monotonic() >= deadline:
            missing_paths = [path for path in manifest_paths if not os.path.isfile(path)]
            raise TimeoutError(f"Timed out waiting for ActivityNet rank manifests: {missing_paths}")
        time.sleep(poll_interval_seconds)

    completed_keys: set[str] = set()
    for manifest_path in manifest_paths:
        with open(manifest_path) as manifest_file:
            manifest_payload = json.load(manifest_file)
        for video_key in manifest_payload.get("video_keys", []):
            completed_keys.add(str(video_key))

    ordered_video_keys = [video_key for video_key in selected_keys if video_key in completed_keys]
    frame_psnr_traces: list[list[float]] = []
    frame_lpips_traces_by_key: dict[str, list[float]] = {}
    content_entries_by_key: dict[str, dict[str, int | str]] = {}
    for video_key in ordered_video_keys:
        checkpoint_path = _activitynet_video_checkpoint_path(output_dir, video_key)
        with open(checkpoint_path) as checkpoint_file:
            checkpoint_payload = json.load(checkpoint_file)
        frame_psnr_traces.append([float(value) for value in checkpoint_payload["curve"]])
        lpips_curve = checkpoint_payload.get("lpips_curve")
        if isinstance(lpips_curve, list):
            frame_lpips_traces_by_key[video_key] = [float(value) for value in lpips_curve]
        content_entries_by_key[video_key] = {
            "size_bytes": checkpoint_payload.get("source_size_bytes"),
            "sha256": checkpoint_payload.get("source_sha256"),
        }

    return ordered_video_keys, frame_psnr_traces, frame_lpips_traces_by_key, content_entries_by_key


def _build_activitynet_framewise_results(
    *,
    frame_psnr_traces: list[list[float]],
    frame_lpips_traces_by_key: dict[str, list[float]],
    video_keys: list[str],
    boundary_interval_frames: int | None,
    first_boundary_frame: int | None = None,
    boundary_radius_frames: int = ACTIVITYNET_BOUNDARY_RADIUS_FRAMES,
    boundary_context_radius_frames: int = ACTIVITYNET_BOUNDARY_CONTEXT_RADIUS_FRAMES,
) -> dict[str, Any]:
    """Build the aggregate ActivityNet result payload from per-video traces."""
    from cosmos_framework.evaluation.tokenizer.visual.tokenbench_metrics import (
        aggregate_framewise_psnr_traces,
    )

    results: dict[str, Any] = {}
    if not frame_psnr_traces:
        return results

    mean_curve = aggregate_framewise_psnr_traces(frame_psnr_traces)
    results["activitynet_framewise_psnr_mean_curve"] = mean_curve
    if mean_curve:
        results["activitynet_framewise_psnr_mean"] = sum(mean_curve) / len(mean_curve)
    results["activitynet_framewise_psnr_num_videos"] = len(frame_psnr_traces)
    results["activitynet_framewise_selected_keys"] = list(video_keys)
    per_video_boundary_metrics = (
        [
            compute_activitynet_boundary_delta_from_trace(
                frame_psnr_trace=trace,
                boundary_interval_frames=boundary_interval_frames,
                boundary_radius_frames=boundary_radius_frames,
                context_radius_frames=boundary_context_radius_frames,
                first_boundary_frame=first_boundary_frame,
            )
            for trace in frame_psnr_traces
        ]
        if boundary_interval_frames is not None
        else [None] * len(frame_psnr_traces)
    )
    valid_boundary_metrics = [metric for metric in per_video_boundary_metrics if metric is not None]
    if valid_boundary_metrics:
        results["activitynet_framewise_psnr_boundary_interval_frames"] = int(boundary_interval_frames)
        results["activitynet_framewise_psnr_first_boundary_frame"] = int(
            boundary_interval_frames if first_boundary_frame is None else first_boundary_frame
        )
        results["activitynet_framewise_psnr_boundary_radius_frames"] = boundary_radius_frames
        results["activitynet_framewise_psnr_boundary_context_radius_frames"] = boundary_context_radius_frames
        results["activitynet_framewise_psnr_boundary_mean"] = sum(
            float(metric["boundary_mean"]) for metric in valid_boundary_metrics
        ) / len(valid_boundary_metrics)
        results["activitynet_framewise_psnr_boundary_context_mean"] = sum(
            float(metric["boundary_context_mean"]) for metric in valid_boundary_metrics
        ) / len(valid_boundary_metrics)
        results["activitynet_framewise_psnr_boundary_delta"] = sum(
            float(metric["boundary_delta"]) for metric in valid_boundary_metrics
        ) / len(valid_boundary_metrics)
        results["activitynet_framewise_psnr_boundary_num_videos"] = len(valid_boundary_metrics)
        results["activitynet_framewise_psnr_boundary_num_windows"] = int(
            sum(float(metric["boundary_num_windows"]) for metric in valid_boundary_metrics)
        )

    ordered_lpips_keys = [key for key in video_keys if key in frame_lpips_traces_by_key]
    ordered_lpips_traces = [frame_lpips_traces_by_key[key] for key in ordered_lpips_keys]
    per_video_lpips_boundary_metrics_by_key = (
        {
            key: compute_activitynet_boundary_lpips_delta_from_trace(
                frame_lpips_trace=frame_lpips_traces_by_key[key],
                boundary_interval_frames=boundary_interval_frames,
                boundary_radius_frames=boundary_radius_frames,
                context_radius_frames=boundary_context_radius_frames,
                first_boundary_frame=first_boundary_frame,
            )
            for key in ordered_lpips_keys
        }
        if boundary_interval_frames is not None and ordered_lpips_traces
        else {}
    )
    valid_lpips_boundary_metrics = [
        metric for metric in per_video_lpips_boundary_metrics_by_key.values() if metric is not None
    ]
    if ordered_lpips_traces:
        lpips_mean_curve = aggregate_framewise_psnr_traces(ordered_lpips_traces)
        results["activitynet_framewise_lpips_mean_curve"] = lpips_mean_curve
        if lpips_mean_curve:
            results["activitynet_framewise_lpips_mean"] = sum(lpips_mean_curve) / len(lpips_mean_curve)
        results["activitynet_framewise_lpips_num_videos"] = len(ordered_lpips_traces)
    if valid_lpips_boundary_metrics:
        results["activitynet_framewise_lpips_boundary_mean"] = sum(
            float(metric["boundary_mean"]) for metric in valid_lpips_boundary_metrics
        ) / len(valid_lpips_boundary_metrics)
        results["activitynet_framewise_lpips_boundary_context_mean"] = sum(
            float(metric["boundary_context_mean"]) for metric in valid_lpips_boundary_metrics
        ) / len(valid_lpips_boundary_metrics)
        results["activitynet_framewise_lpips_boundary_delta"] = sum(
            float(metric["boundary_delta"]) for metric in valid_lpips_boundary_metrics
        ) / len(valid_lpips_boundary_metrics)
        results["activitynet_framewise_lpips_boundary_num_videos"] = len(valid_lpips_boundary_metrics)

    results["activitynet_framewise_psnr_per_video"] = [
        {
            "key": key,
            "mean_psnr": sum(trace) / len(trace) if trace else 0.0,
            "curve": trace,
            **(
                {
                    "boundary_mean": float(boundary_metrics["boundary_mean"]),
                    "boundary_context_mean": float(boundary_metrics["boundary_context_mean"]),
                    "boundary_delta": float(boundary_metrics["boundary_delta"]),
                    "boundary_num_windows": int(boundary_metrics["boundary_num_windows"]),
                }
                if boundary_metrics is not None
                else {}
            ),
            **(
                {
                    "lpips_curve": frame_lpips_traces_by_key[key],
                }
                if key in frame_lpips_traces_by_key
                else {}
            ),
            **(
                {
                    "lpips_boundary_mean": float(lpips_boundary_metrics["boundary_mean"]),
                    "lpips_boundary_context_mean": float(lpips_boundary_metrics["boundary_context_mean"]),
                    "lpips_boundary_delta": float(lpips_boundary_metrics["boundary_delta"]),
                }
                if lpips_boundary_metrics is not None
                else {}
            ),
        }
        for key, trace, boundary_metrics, lpips_boundary_metrics in zip(
            video_keys,
            frame_psnr_traces,
            per_video_boundary_metrics,
            [per_video_lpips_boundary_metrics_by_key.get(key) for key in video_keys],
        )
    ]
    return results


def _validate_and_order_activitynet_traces(
    *,
    selected_keys: list[str],
    video_keys: list[str],
    frame_psnr_traces: list[list[float]],
    frame_lpips_traces_by_key: dict[str, list[float]],
    expected_frames: int,
    require_lpips: bool,
) -> tuple[list[str], list[list[float]], dict[str, list[float]]]:
    """Require exact selected-video and temporal coverage, then restore manifest order."""
    if len(video_keys) != len(frame_psnr_traces):
        raise ValueError(
            "ActivityNet result identity mismatch: "
            f"received {len(video_keys)} keys for {len(frame_psnr_traces)} PSNR traces."
        )
    expected_counts = Counter(selected_keys)
    actual_counts = Counter(video_keys)
    if any(count != 1 for count in expected_counts.values()):
        raise ValueError("ActivityNet selected sample list contains duplicate video keys.")
    if actual_counts != expected_counts:
        missing = sorted((expected_counts - actual_counts).elements())
        duplicates = sorted(key for key, count in actual_counts.items() if count > expected_counts.get(key, 0))
        unexpected = sorted(key for key in actual_counts if key not in expected_counts)
        raise ValueError(
            "ActivityNet evaluated-video coverage mismatch: "
            f"missing={missing[:10]}, duplicates={duplicates[:10]}, unexpected={unexpected[:10]}."
        )

    psnr_by_key = dict(zip(video_keys, frame_psnr_traces, strict=True))
    for key, trace in psnr_by_key.items():
        if len(trace) != expected_frames or not all(
            isinstance(value, int | float)
            and not isinstance(value, bool)
            and math.isfinite(float(value))
            and float(value) >= 0.0
            for value in trace
        ):
            raise ValueError(
                f"ActivityNet sample {key!r} produced an invalid PSNR trace: "
                f"frames={len(trace)}, expected={expected_frames}."
            )
    if require_lpips and set(frame_lpips_traces_by_key) != set(selected_keys):
        missing_lpips = sorted(set(selected_keys) - set(frame_lpips_traces_by_key))
        unexpected_lpips = sorted(set(frame_lpips_traces_by_key) - set(selected_keys))
        raise ValueError(
            f"ActivityNet LPIPS coverage mismatch: missing={missing_lpips[:10]}, unexpected={unexpected_lpips[:10]}."
        )
    for key, trace in frame_lpips_traces_by_key.items():
        if len(trace) != expected_frames or not all(
            isinstance(value, int | float)
            and not isinstance(value, bool)
            and math.isfinite(float(value))
            and float(value) >= -1e-6
            for value in trace
        ):
            raise ValueError(
                f"ActivityNet sample {key!r} produced an invalid LPIPS trace: "
                f"frames={len(trace)}, expected={expected_frames}."
            )

    ordered_psnr = [psnr_by_key[key] for key in selected_keys]
    ordered_lpips = {key: frame_lpips_traces_by_key[key] for key in selected_keys if key in frame_lpips_traces_by_key}
    return list(selected_keys), ordered_psnr, ordered_lpips


@torch.inference_mode()
def evaluate_activitynet_framewise_psnr(
    model: Any,
    recon_model: str,
    device: torch.device,
    num_videos: int = 10,
    start_frame: int = ACTIVITYNET_START_FRAME,
    process_frames: int = ACTIVITYNET_PROCESS_FRAMES,
    rank: int = 0,
    world_size: int = 1,
    credential_path: str | None = None,
    output_dir: str | None = None,
    save_videos: bool = False,
    artifact_video_limit: int = 2,
    inference_backend: str = "sparse",
    compile_dense_runtime: bool = False,
    dense_runtime_compile_fullgraph: bool = False,
    dense_runtime_compile_target: str = "all",
    precision: str = "bfloat16",
    pad_frames: int = 0,
    encode_chunk_size_before_padding: int = 0,
    pixel_trim: bool = True,
    compute_lpips_traces: bool = False,
    manifest_key: str | None = None,
    local_cache_dir: str | None = None,
    preprocessed_input: bool = False,
) -> dict[str, Any]:
    """Evaluate frame-wise PSNR and optional LPIPS on one ActivityNet protocol view.

    When ``manifest_key`` is set, keys are read in manifest order. Set
    ``preprocessed_input=True`` for clips that are already trimmed/resized and
    should be read from frame zero without another resize. This is the production
    online/offline 400-frame protocol. Without a manifest, the function retains
    the legacy ``long_activitynet`` 50-video path: it reads
    ``[start_frame, start_frame + process_frames)`` and resizes the short side to
    ``ACTIVITYNET_MIN_SHORT_SIDE`` with patch alignment. Set ``local_cache_dir``
    to cache selected clips locally. UniAE supports sparse, dense_varlen, and
    dense_batched backends through ``inference_backend``.
    """
    import io  # noqa: I001

    import boto3

    from cosmos_framework.configs.base.experiment.tokenizer.visual.base.data import VIDEO_PATCH_SIZE
    from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import process_image
    from cosmos_framework.data.tokenizer.visual.tokenbench import (
        _align_tokenbench_video_for_evaluation,
        _prepare_tokenbench_video_for_sparse_patches,
    )
    from cosmos_framework.evaluation.tokenizer.visual.tokenbench_metrics import (
        compute_tokenbench_frame_lpips_trace,
        compute_tokenbench_frame_psnr_trace,
        restore_tokenbench_batch_shapes,
    )

    patch_size = tuple(VIDEO_PATCH_SIZE)
    size_factor = 16
    start_frame = max(0, int(start_frame))
    process_frames = max(1, int(process_frames))
    artifact_video_limit = max(0, int(artifact_video_limit))
    frame_psnr_traces: list[list[float]] = []
    frame_lpips_traces_by_key: dict[str, list[float]] = {}
    content_entries_by_key: dict[str, dict[str, int | str]] = {}
    video_keys: list[str] = []
    dense_runtime = (
        _build_dense_eval_runtime(
            model,
            inference_backend,
            compile_runtime=compile_dense_runtime,
            compile_fullgraph=dense_runtime_compile_fullgraph,
            compile_target=dense_runtime_compile_target,
        )
        if recon_model == "uniae"
        else None
    )
    model_timing = _new_model_timing_stats()

    def _resize_frames(frames: torch.Tensor, target_short: int, align: int) -> torch.Tensor:
        """Resize [T,H,W,C] uint8 tensor so shortest side = target_short, aligned to `align`."""
        t, h, w, c = frames.shape
        if h <= w:
            new_h = target_short
            new_w = max(align, round(w * target_short / h / align) * align)
        else:
            new_w = target_short
            new_h = max(align, round(h * target_short / w / align) * align)
        video_f = frames.permute(0, 3, 1, 2).float()  # [T,C,H,W]
        video_f = F.interpolate(video_f, size=(new_h, new_w), mode="bilinear", align_corners=False)
        return video_f.permute(0, 2, 3, 1).clamp(0, 255).byte()  # [T,H,W,C]

    # Setup S3 credentials
    if credential_path is None:
        credential_path = _default_activitynet_credential_path()
    if rank == 0:
        logging.info(f"Using ActivityNet credential file: {credential_path}")
    with open(credential_path) as f:
        creds = json.load(f)

    # All ranks resolve keys independently; manifest order or sorted prefix order is deterministic.
    s3_list = boto3.client("s3", **creds)
    if rank == 0:
        if manifest_key is None:
            logging.info("Listing ActivityNet keys...")
        else:
            logging.info(f"Loading ActivityNet manifest: s3://{ACTIVITYNET_BUCKET}/{manifest_key}")
    all_keys = (
        list_activitynet_video_keys(s3_list, bucket=ACTIVITYNET_BUCKET, prefix=ACTIVITYNET_PREFIX)
        if manifest_key is None
        else load_activitynet_manifest_video_keys(s3_list, manifest_key=manifest_key, bucket=ACTIVITYNET_BUCKET)
    )
    if rank == 0:
        logging.info(f"Found {len(all_keys)} ActivityNet videos")

    selected_keys = select_activitynet_eval_keys(all_keys, num_videos=num_videos)
    if num_videos > 0 and not selected_keys:
        raise ValueError(
            "ActivityNet frame-wise PSNR selected 0 videos. "
            f"Found {len(all_keys)} candidate videos, num_videos={num_videos}."
        )
    s3 = s3_list  # reuse same client for cache population and streaming downloads
    cache_prefix = ACTIVITYNET_PREFIX
    if manifest_key is not None:
        manifest_dir = os.path.dirname(manifest_key)
        cache_prefix = f"{manifest_dir}/" if manifest_dir else ""
    local_video_paths = (
        ensure_activitynet_local_cache(
            s3_client=s3,
            selected_keys=selected_keys,
            cache_dir=local_cache_dir,
            bucket=ACTIVITYNET_BUCKET,
            cache_prefix=cache_prefix,
        )
        if local_cache_dir is not None
        else {}
    )
    selected_sources = [(key, local_video_paths.get(key)) for key in selected_keys]
    # Each rank processes a deterministic shard of the same fixed selected subset.
    shard_sources = selected_sources[rank::world_size]

    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)
        if world_size > 1 and rank == 0:
            _clear_activitynet_rank_manifests(output_dir, world_size)
        elif world_size > 1 and not dist.is_initialized():
            stale_manifest_path = _activitynet_rank_manifest_path(output_dir, rank)
            if os.path.isfile(stale_manifest_path):
                os.remove(stale_manifest_path)
        elif world_size <= 1:
            _clear_activitynet_rank_manifests(output_dir, 1)
        if world_size > 1 and dist.is_initialized():
            dist.barrier()

    # Setup video output directory (per rank)
    video_dir: str | None = None
    if output_dir is not None and save_videos:
        video_dir = os.path.join(output_dir, "activitynet_videos")
        os.makedirs(video_dir, exist_ok=True)

    dtype = _DTYPE_MAP[precision]

    n_processed = 0
    for key, local_video_path in shard_sources:
        if local_video_path is None:
            buf = io.BytesIO()
            s3.download_fileobj(ACTIVITYNET_BUCKET, key, buf)
            video_source = buf.getvalue()
        else:
            with open(local_video_path, "rb") as video_file:
                video_source = video_file.read()
        source_size_bytes = len(video_source)
        source_sha256 = hashlib.sha256(video_source).hexdigest()
        if source_size_bytes <= 0:
            raise ValueError(f"ActivityNet sample {key!r} contains zero bytes.")

        # Probe: frame count + resolution
        metadata = probe_video(video_source, include_dimensions=True)
        total_frames = metadata.num_frames
        h, w = metadata.height, metadata.width
        if h is None or w is None:
            raise ValueError("Video metadata missing dimensions.")

        min_required_frames = process_frames if preprocessed_input else start_frame + process_frames
        if total_frames < min_required_frames:
            logging.info(f"[rank{rank}]  Skip {key}: {total_frames} frames < {min_required_frames}")
            continue
        short_side = min(h, w)
        if not preprocessed_input and short_side < ACTIVITYNET_MIN_SHORT_SIDE:
            logging.info(f"[rank{rank}]  Skip {key}: {w}x{h} (short side {short_side} < {ACTIVITYNET_MIN_SHORT_SIDE})")
            continue

        logging.info(f"[rank{rank}][{n_processed}] {key} ({total_frames} frames, {w}x{h})")

        # Decode a fixed window starting from `start_frame`.
        start = 0 if preprocessed_input else start_frame
        num_frames = min(process_frames, total_frames - start)
        frames_np, _ = decode_frames_nhwc_uint8(video_source, list(range(start, start + num_frames)))  # [T,H,W,C]

        frames = torch.from_numpy(frames_np)  # [T,H,W,C] uint8
        if not preprocessed_input:
            # Resize to shortest side = ACTIVITYNET_MIN_SHORT_SIDE, aligned to 16.
            frames = _resize_frames(frames, ACTIVITYNET_MIN_SHORT_SIDE, size_factor)

        if recon_model in DENSE_RECON_MODELS:
            padded, original_shape = _align_tokenbench_video_for_evaluation(
                video=frames,
                patch_size=patch_size,
                size_factor=size_factor,
                temporal_alignment="4n_plus_1",
            )
            media = padded.float().div(127.5).sub(1.0)  # [T,H,W,C]
            media = media.permute(3, 0, 1, 2).unsqueeze(0).to(device, dtype=dtype)
            latent = _timed_model_call(model_timing, "encode", device, lambda: model.encode(media))  # [1,Z,Tz,Hz,Wz]
            rec = _timed_model_call(model_timing, "decode", device, lambda: model.decode(latent))  # [1,C,T,H,W]
            orig_t = int(original_shape[0].item())
            orig_video = media[0].permute(1, 0, 2, 3)[:orig_t].cpu()  # [T,C,H,W]
            rec_video = rec[0].permute(1, 0, 2, 3)[:orig_t].cpu()
        else:
            from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import (
                SparseTensor,
            )
            from cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion import (
                sparse_to_img_list,
            )

            if pad_frames > 0:
                padded, original_shape = _prepare_tokenbench_video_for_sparse_patches(
                    video=frames,
                    patch_size=patch_size,
                    size_factor=size_factor,
                )
                dense_input = padded.float().div(127.5).sub(1.0).unsqueeze(0).to(device, dtype=dtype)  # [1,T,H,W,C]
                dense_reconstruction = _reconstruct_video_with_boundary_padding(
                    model=model,
                    dense_runtime=dense_runtime,
                    dense_input=dense_input,
                    pad_frames=pad_frames,
                    encode_chunk_size_before_padding=encode_chunk_size_before_padding,
                    pixel_trim=pixel_trim,
                    model_timing=model_timing,
                )  # [1,T,H,W,C]
                orig_t = int(original_shape[0].item())
                orig_video = dense_input[0, :orig_t].permute(0, 3, 1, 2).contiguous().cpu()  # [T,C,H,W]
                rec_video = dense_reconstruction[0, :orig_t].permute(0, 3, 1, 2).contiguous().cpu()  # [T,C,H,W]

            else:
                padded, original_shape = _prepare_tokenbench_video_for_sparse_patches(
                    video=frames,
                    patch_size=patch_size,
                    size_factor=size_factor,
                )
                padded_res = (int(padded.shape[1]), int(padded.shape[2]))
                feats, coords = process_image(
                    padded,
                    patch_size,
                    padded_res,
                    padded_res,
                    square_image_length=None,
                    size_factor=size_factor,
                    random_crop=False,
                    random_time=0,
                    patch_sample_ratio=1.0,
                    padding_type="zero",
                    temporal_padding_to=patch_size[0],
                    random_resolution=False,
                )  # feats [N,C], coords [N,D]

                feats = feats.to(device, dtype=dtype)
                coords = coords.int()
                # process_image returns [N,4] coords (T,H,W,Z); SparseTensor needs [N,5] (batch,T,H,W,Z)
                batch_col = torch.zeros(coords.shape[0], 1, dtype=coords.dtype)
                coords = torch.cat([batch_col, coords], dim=1).to(device)
                video_shape = original_shape.unsqueeze(0)  # [1,3]

                if dense_runtime is not None:
                    orig_list, rec_list, _ = _run_dense_eval_reconstruction(
                        model=model,
                        dense_runtime=dense_runtime,
                        feats=feats,
                        coords=coords,
                        task_type="video_rec",
                        model_timing=model_timing,
                    )
                else:
                    x = SparseTensor(feats=feats, coords=coords)
                    x_input = SparseTensor(feats=feats.clone(), coords=coords.clone())
                    z, _, _ = _timed_model_call(
                        model_timing,
                        "encode",
                        device,
                        lambda: model.network.encode(x, normalize=True),
                    )
                    if x.has_cls_token():
                        _, x = x.extract_first_token()
                    latent = get_deterministic_eval_latent(z)
                    if getattr(model.network, "use_quantizer", False):
                        quantizer = model.network.quantizer
                        quantizer_dim = int(getattr(model.network, "quantizer_feature_dim", 32))
                        quantizer_input = z.feats[:, :quantizer_dim]  # [N,Cq]
                        quantized, _, _ = _timed_model_call(
                            model_timing,
                            "encode",
                            quantizer_input.device,
                            lambda: quantizer(quantizer_input),
                        )
                        latent = latent.replace(quantized)
                    rec_sparse = _timed_model_call(
                        model_timing,
                        "decode",
                        device,
                        lambda: model.network.decode(latent, training=False),
                    ).sample
                    rec_list = sparse_to_img_list(rec_sparse, patch_size, task_type="video_rec")
                    orig_list = sparse_to_img_list(x_input, patch_size, task_type="video_rec")

                orig_list = restore_tokenbench_batch_shapes(orig_list, video_shape)
                rec_list = restore_tokenbench_batch_shapes(rec_list, video_shape)
                orig_video = orig_list[0]  # [T,C,H,W]
                rec_video = rec_list[0]

        original_frames = int(orig_video.shape[0])
        reconstruction_frames = int(rec_video.shape[0])
        if original_frames != num_frames or reconstruction_frames != num_frames:
            raise ValueError(
                f"ActivityNet sample {key!r} must preserve exactly {num_frames} decoded frames; "
                f"original={original_frames}, reconstruction={reconstruction_frames}."
            )
        trace = compute_tokenbench_frame_psnr_trace(orig_video.cpu(), rec_video.cpu())
        frame_psnr_traces.append(trace)
        lpips_trace: list[float] | None = None
        if compute_lpips_traces:
            lpips_trace = compute_tokenbench_frame_lpips_trace(
                orig_video.cpu(),
                rec_video.cpu(),
                device=device,
            )
            frame_lpips_traces_by_key[key] = lpips_trace
        video_keys.append(key)
        content_entries_by_key[key] = {"size_bytes": source_size_bytes, "sha256": source_sha256}
        n_processed += 1
        mean_psnr = sum(trace) / len(trace) if trace else 0.0
        logging.info(f"[rank{rank}]  Mean PSNR: {mean_psnr:.2f} dB  ({len(trace)} frames)")

        # Incremental per-video checkpoint
        if output_dir is not None:
            ckpt_path = _activitynet_video_checkpoint_path(output_dir, key)
            with open(ckpt_path, "w") as ckpt_f:
                payload = {
                    "key": key,
                    "mean_psnr": mean_psnr,
                    "curve": trace,
                    "source_size_bytes": source_size_bytes,
                    "source_sha256": source_sha256,
                }
                if lpips_trace is not None:
                    payload["lpips_curve"] = lpips_trace
                json.dump(payload, ckpt_f)

        if video_dir is not None and key in selected_keys[:artifact_video_limit]:
            video_stem = os.path.splitext(os.path.basename(key))[0]
            orig_path = os.path.join(video_dir, f"rank{rank}_{video_stem}_orig.mp4")
            rec_path = os.path.join(video_dir, f"rank{rank}_{video_stem}_rec.mp4")
            _write_activitynet_video(orig_video, orig_path)
            _write_activitynet_video(rec_video, rec_path)
            logging.info(f"[rank{rank}]  Saved videos: {orig_path}")

    model_timing = _reduce_model_timing_stats(model_timing, device, world_size)

    # Gather results from all ranks. Long-video workloads are highly imbalanced,
    # so prefer filesystem aggregation when output_dir is available.
    if world_size > 1:
        if output_dir is not None:
            _write_activitynet_rank_manifest(output_dir, rank, video_keys)
            if rank == 0:
                (
                    video_keys,
                    frame_psnr_traces,
                    frame_lpips_traces_by_key,
                    content_entries_by_key,
                ) = _load_activitynet_results_from_output_dir(
                    output_dir=output_dir,
                    selected_keys=selected_keys,
                    world_size=world_size,
                )
            else:
                # In filesystem aggregation mode, rank 0 owns global result validation
                # after reading all per-rank manifests.
                return {}
        else:
            dist.barrier()
            all_traces_list: list = [None] * world_size
            all_lpips_traces_list: list = [None] * world_size
            all_keys_list: list = [None] * world_size
            all_content_entries_list: list = [None] * world_size
            dist.all_gather_object(all_traces_list, frame_psnr_traces)
            dist.all_gather_object(all_lpips_traces_list, frame_lpips_traces_by_key)
            dist.all_gather_object(all_keys_list, video_keys)
            dist.all_gather_object(all_content_entries_list, content_entries_by_key)
            frame_psnr_traces = [trace for rank_traces in all_traces_list for trace in rank_traces]
            frame_lpips_traces_by_key = {
                video_key: trace for rank_traces in all_lpips_traces_list for video_key, trace in rank_traces.items()
            }
            video_keys = [video_key for rank_keys in all_keys_list for video_key in rank_keys]
            content_entries_by_key = {
                video_key: entry
                for rank_entries in all_content_entries_list
                for video_key, entry in rank_entries.items()
            }

    video_keys, frame_psnr_traces, frame_lpips_traces_by_key = _validate_and_order_activitynet_traces(
        selected_keys=selected_keys,
        video_keys=video_keys,
        frame_psnr_traces=frame_psnr_traces,
        frame_lpips_traces_by_key=frame_lpips_traces_by_key,
        expected_frames=process_frames,
        require_lpips=compute_lpips_traces,
    )
    activitynet_dataset_identity = _build_activitynet_dataset_identity(video_keys, content_entries_by_key)

    runtime_settings = capture_tokenbench_runtime_settings(model) if recon_model == "uniae" else None
    boundary_interval_frames = int(runtime_settings["decoder_stride_frames"]) if runtime_settings is not None else None
    first_boundary_frame: int | None = None
    boundary_radius_frames = ACTIVITYNET_BOUNDARY_RADIUS_FRAMES
    boundary_context_radius_frames = ACTIVITYNET_BOUNDARY_CONTEXT_RADIUS_FRAMES
    if recon_model == "uniae" and pad_frames > 0 and encode_chunk_size_before_padding > 0:
        boundary_interval_frames = int(encode_chunk_size_before_padding)
    elif recon_model == "kvae":
        boundary_interval_frames = int(model.seg_len)
        # Upstream KVAE processes an initial seg_len+1 causal segment, followed
        # by seg_len-frame segments. The first transition is therefore offset
        # by one frame, while later transitions retain the regular interval.
        first_boundary_frame = boundary_interval_frames + 1
    elif recon_model == "wan2pt2":
        boundary_interval_frames = int(model.temporal_chunk_frames)
        # Wan primes its causal caches with frame zero, then encodes fixed-size
        # chunks. The first cache handoff is after the prime plus one full chunk.
        first_boundary_frame = boundary_interval_frames + 1
        boundary_radius_frames = 0
        boundary_context_radius_frames = min(2, boundary_interval_frames - 1)
    results = _build_activitynet_framewise_results(
        frame_psnr_traces=frame_psnr_traces,
        frame_lpips_traces_by_key=frame_lpips_traces_by_key,
        video_keys=video_keys,
        boundary_interval_frames=boundary_interval_frames,
        first_boundary_frame=first_boundary_frame,
        boundary_radius_frames=boundary_radius_frames,
        boundary_context_radius_frames=boundary_context_radius_frames,
    )
    results["activitynet_framewise_psnr_expected_frames_per_video"] = process_frames
    results["activitynet_framewise_psnr_scored_frames_per_video"] = process_frames
    results["activitynet_protocol_available_videos"] = len(all_keys)
    results["activitynet_dataset_identity"] = activitynet_dataset_identity
    results["activitynet_sample_manifest"] = build_executed_sample_manifest(
        "activitynet_framewise_psnr",
        video_keys,
        len(video_keys),
        protocol_expected_sample_count=len(all_keys),
    )
    if recon_model == "uniae":
        results["video_pad_frames"] = pad_frames
        results["video_encode_chunk_size_before_padding"] = encode_chunk_size_before_padding
        results["video_pixel_trim"] = pixel_trim
    elif recon_model == "wan2pt2":
        results["wan_temporal_chunk_frames"] = boundary_interval_frames
    if "activitynet_framewise_psnr_num_videos" in results:
        results.update(
            build_model_phase_speed_results(
                result_prefix="activitynet_framewise_psnr_",
                sample_count=results["activitynet_framewise_psnr_num_videos"],
                sample_unit="videos",
                model_timing=model_timing,
            )
        )
    return results


__all__ = [
    "compute_activitynet_boundary_delta_from_trace",
    "compute_activitynet_boundary_lpips_delta_from_trace",
    "ensure_activitynet_local_cache",
    "evaluate_activitynet_framewise_psnr",
    "list_activitynet_video_keys",
    "load_activitynet_manifest_video_keys",
    "select_activitynet_eval_keys",
]
