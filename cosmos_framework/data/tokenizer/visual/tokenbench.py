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

import glob as glob_module
import hashlib
import json
import logging
import math
import os
from collections import defaultdict
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Literal

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

from cosmos_framework.data.decoders.torchcodec_video import decode_frames_nhwc_uint8, probe_video
from cosmos_framework.data.tokenizer.visual.cache import resolve_tokenizer_cache_dir
from cosmos_framework.data.tokenizer.visual.collate import get_sparse_stack_collate_fn
from cosmos_framework.data.tokenizer.visual.dataset_identity import build_dataset_identity
from cosmos_framework.data.tokenizer.visual.dataset_provider import (
    SparseDatasetConfig,
    _resolve_dataloader_multiprocessing_context,
)
from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import process_image
from cosmos_framework.data.tokenizer.visual.tokenizer_data_sources import (
    _eval_cache_lock,
    _get_eval_cache_manifest_path,
    _read_eval_cache_manifest,
)

logger = logging.getLogger(__name__)

RES_OPTIONS = [240, 360, 480, 720, 1080]
FPS_OPTIONS = [1, 4, 10, 16, 30]

# Legacy square labels retained for backward-compatible TokenBench dataset naming.
# The current TokenBench loader preserves saved video pixels and does not resize
# to these values during preprocessing.
RESOLUTION_MAP = {
    240: (240, 240),
    360: (360, 360),
    480: (480, 480),
    720: (720, 720),
    1080: (1080, 1080),
}

TOKENBENCH_DATASETS = {}
for res in RES_OPTIONS:
    for fps in FPS_OPTIONS:
        name = f"tokenbench-v1-fps-{fps}-{res}p"
        path = f"datasets/tokenbench_v1p1/tokenbench_v1_fps_{fps}_{res}p/info.json"
        TOKENBENCH_DATASETS[name] = path


def _build_tokenbench_dataset_identity(dataset_name: str, video_paths: list[str]) -> dict[str, object]:
    """Return a content identity for the exact selected local TokenBench videos."""
    entries: list[dict[str, int | str]] = []
    for video_path in sorted(video_paths, key=os.path.basename):
        size_bytes = os.path.getsize(video_path)
        if size_bytes <= 0:
            raise ValueError(f"Selected TokenBench video is empty: {video_path!r}.")
        digest = hashlib.sha256()
        with open(video_path, "rb") as handle:
            while chunk := handle.read(1024 * 1024):
                digest.update(chunk)
        entries.append(
            {
                "key": os.path.basename(video_path),
                "size_bytes": size_bytes,
                "sha256": digest.hexdigest(),
            }
        )
    selected_files_sha256 = hashlib.sha256(
        json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return build_dataset_identity(
        "tokenbench_selected_videos_v1",
        dataset_name=dataset_name,
        selected_file_count=len(entries),
        selected_files_sha256=selected_files_sha256,
    )


def parse_resolution_from_dataset_name(dataset_name: str) -> tuple[int, int]:
    """Parse resolution (H, W) from dataset name like 'tokenbench-v1-fps-30-720p'.

    Returns:
        Tuple of (height, width) for the dataset resolution.
    """
    for res in RES_OPTIONS:
        if f"-{res}p" in dataset_name:
            return RESOLUTION_MAP[res]
    # Default to 720p if not found
    return RESOLUTION_MAP[720]


DEFAULT_BUCKET = os.environ.get("COSMOS_TOKENIZER_BENCHMARK_BUCKET", "")
DEFAULT_CACHE_DIR = "/tmp/tokenbench_cache"
TOKENBENCH_FRAME_COUNTS_MANIFEST_FILENAME = ".tokenbench_frame_counts.json"
TOKENBENCH_FAMILY_ORDER = ("bdd", "bridgev2", "egoexo4D", "panda70m")


def _get_s3_client(credentials: str | None = None) -> Any:
    import boto3

    if credentials is not None:
        with open(credentials, "r") as f:
            credentials_dict = json.load(f)
        return boto3.client(
            "s3",
            endpoint_url=credentials_dict.get("endpoint_url"),
            aws_access_key_id=credentials_dict.get("aws_access_key_id"),
            aws_secret_access_key=credentials_dict.get("aws_secret_access_key"),
        )
    return boto3.client("s3")


def _download_bytes(client: Any, bucket: str, key: str) -> bytes:
    response = client.get_object(Bucket=bucket, Key=key)
    return response["Body"].read()


def _align_up(value: int, multiple: int) -> int:
    """Round ``value`` up to the nearest positive multiple."""
    if multiple <= 0:
        raise ValueError(f"multiple must be > 0, got {multiple}")
    return int(math.ceil(value / multiple) * multiple)


def _align_tokenbench_video_for_evaluation(
    video: torch.Tensor,
    patch_size: tuple[int, int, int],
    size_factor: int,
    temporal_alignment: Literal["multiple_of_patch", "4n_plus_1"] = "multiple_of_patch",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad TokenBench videos for evaluation without resizing or cropping.

    The official TokenBench contract scores the saved video pixels as-is. To stay
    close to that contract while still satisfying tokenizer patch constraints, we
    only pad the decoded video to patch-compatible dimensions and later unpad the
    reconstruction back to the original ``(T, H, W)`` shape before metrics.

    Args:
        video: Decoded uint8 video tensor in ``[T,H,W,C]`` layout.
        patch_size: Tokenizer patch size ``(Pt, Ph, Pw)``.
        size_factor: Additional spatial alignment requirement from the sparse pipeline.
        temporal_alignment: Temporal alignment rule for the backend.

    Returns:
        Tuple of padded video ``[T_pad,H_pad,W_pad,C]`` and original shape ``[3]``.
    """
    if video.ndim != 4:
        raise ValueError(f"Expected TokenBench video tensor with shape [T,H,W,C], got {tuple(video.shape)}")

    original_shape = torch.tensor(video.shape[:3], dtype=torch.int32)  # [3]
    patch_time, patch_height, patch_width = patch_size
    height_multiple = math.lcm(int(size_factor), int(patch_height))
    width_multiple = math.lcm(int(size_factor), int(patch_width))

    if temporal_alignment == "multiple_of_patch":
        target_time = _align_up(int(video.shape[0]), int(patch_time))
    elif temporal_alignment == "4n_plus_1":
        remaining_frames = max(int(video.shape[0]) - 1, 0)
        target_time = 1 + _align_up(remaining_frames, int(patch_time))
    else:
        raise ValueError(f"Unsupported temporal_alignment={temporal_alignment!r}.")
    target_height = _align_up(int(video.shape[1]), height_multiple)
    target_width = _align_up(int(video.shape[2]), width_multiple)

    padded_video = video  # [T,H,W,C]
    temporal_padding = target_time - int(padded_video.shape[0])
    if temporal_padding > 0:
        last_frame = padded_video[-1:].repeat(temporal_padding, 1, 1, 1)  # [T_pad,H,W,C]
        padded_video = torch.cat([padded_video, last_frame], dim=0)  # [T_pad,H,W,C]

    pad_height = target_height - int(padded_video.shape[1])
    pad_width = target_width - int(padded_video.shape[2])
    if pad_height > 0 or pad_width > 0:
        padded_video_nchw = padded_video.permute(0, 3, 1, 2).contiguous()  # [T_pad,C,H,W]
        padded_video_nchw = F.pad(
            padded_video_nchw,
            (0, pad_width, 0, pad_height),
            mode="replicate",
        )  # [T_pad,C,H_pad,W_pad]
        padded_video = padded_video_nchw.permute(0, 2, 3, 1).contiguous()  # [T_pad,H_pad,W_pad,C]

    return padded_video, original_shape


def _prepare_tokenbench_video_for_sparse_patches(
    video: torch.Tensor,
    patch_size: tuple[int, int, int],
    size_factor: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad TokenBench videos for sparse patchification without resizing or cropping."""
    return _align_tokenbench_video_for_evaluation(
        video=video,
        patch_size=patch_size,
        size_factor=size_factor,
        temporal_alignment="multiple_of_patch",
    )


def _list_cached_videos(local_dir: str) -> list[str]:
    """Return sorted cached MP4 paths for a local TokenBench cache."""
    return sorted(glob_module.glob(os.path.join(local_dir, "*.mp4")))


def _get_tokenbench_frame_counts_manifest_path(local_dir: str) -> str:
    """Return the frame-count metadata manifest path for one local TokenBench cache."""
    return os.path.join(local_dir, TOKENBENCH_FRAME_COUNTS_MANIFEST_FILENAME)


def _read_tokenbench_frame_counts(local_dir: str, dataset_name: str) -> dict[str, int] | None:
    """Read cached per-video frame counts when they match the current TokenBench cache."""
    manifest_path = _get_tokenbench_frame_counts_manifest_path(local_dir)
    if not os.path.exists(manifest_path):
        return None

    with open(manifest_path, "r") as f:
        payload = json.load(f)

    if payload.get("dataset_name") != dataset_name:
        return None

    frame_counts = payload.get("frame_counts")
    if not isinstance(frame_counts, dict):
        return None

    return {
        str(sample_key): int(num_frames)
        for sample_key, num_frames in frame_counts.items()
        if isinstance(sample_key, str)
    }


def _write_tokenbench_frame_counts(local_dir: str, dataset_name: str, frame_counts: dict[str, int]) -> None:
    """Persist per-video frame counts for one local TokenBench cache."""
    manifest_path = _get_tokenbench_frame_counts_manifest_path(local_dir)
    tmp_manifest_path = f"{manifest_path}.tmp"
    payload = {
        "dataset_name": dataset_name,
        "frame_counts": dict(sorted(frame_counts.items())),
    }
    with open(tmp_manifest_path, "w") as f:
        json.dump(payload, f, sort_keys=True)
    os.replace(tmp_manifest_path, manifest_path)


def _count_tokenbench_video_frames(video_path: str) -> int:
    """Return the number of frames in one cached TokenBench MP4."""
    return probe_video(video_path).num_frames


def _build_tokenbench_frame_counts(local_dir: str) -> dict[str, int]:
    """Scan one local TokenBench cache and return basename -> frame count."""
    frame_counts: dict[str, int] = {}
    for video_path in _list_cached_videos(local_dir):
        sample_key = os.path.basename(video_path)
        frame_counts[sample_key] = _count_tokenbench_video_frames(video_path)
    return frame_counts


def _load_or_build_tokenbench_frame_counts(local_dir: str, dataset_name: str) -> dict[str, int]:
    """Load cached frame counts or build them once from the local TokenBench cache."""
    frame_counts = _read_tokenbench_frame_counts(local_dir, dataset_name)
    cached_video_count = len(_list_cached_videos(local_dir))
    if frame_counts is not None and len(frame_counts) == cached_video_count:
        return frame_counts

    with _eval_cache_lock(local_dir):
        frame_counts = _read_tokenbench_frame_counts(local_dir, dataset_name)
        cached_video_count = len(_list_cached_videos(local_dir))
        if frame_counts is not None and len(frame_counts) == cached_video_count:
            return frame_counts

        frame_counts = _build_tokenbench_frame_counts(local_dir)
        _write_tokenbench_frame_counts(local_dir, dataset_name, frame_counts)
        return frame_counts


def _infer_tokenbench_family(sample_key: str) -> str:
    """Infer the TokenBench source family from one cached MP4 basename."""
    if sample_key.startswith("egoexo4D_"):
        return "egoexo4D"
    return sample_key.split("_", 1)[0]


def _stable_tokenbench_sample_hash(sample_key: str) -> str:
    """Return a deterministic hash string for stable TokenBench subset ranking."""
    return hashlib.sha256(sample_key.encode("utf-8")).hexdigest()


def _select_family_balanced_tokenbench_sample_keys(
    frame_counts_by_dataset: dict[str, dict[str, int]],
    videos_per_family: int,
    min_preferred_frames: int,
    family_names: list[str] | tuple[str, ...] | None = None,
) -> list[str]:
    """Select a deterministic family-balanced TokenBench subset.

    Diversity is the primary objective: selection always happens independently
    inside each TokenBench family. Within one family, clips that meet the
    preferred frame budget rank ahead of shorter clips, and remaining ties are
    broken deterministically by sample hash.
    """
    if videos_per_family <= 0:
        raise ValueError("videos_per_family must be > 0 for family-balanced TokenBench selection.")
    if not frame_counts_by_dataset:
        raise ValueError("frame_counts_by_dataset must not be empty.")
    selection_families = list(dict.fromkeys(family_names or TOKENBENCH_FAMILY_ORDER))
    if not selection_families:
        raise ValueError("family_names must not be empty for family-balanced TokenBench selection.")

    dataset_keys = [set(frame_counts.keys()) for frame_counts in frame_counts_by_dataset.values()]
    common_sample_keys = set.intersection(*dataset_keys)
    if not common_sample_keys:
        raise ValueError("Family-balanced TokenBench selection requires a non-empty shared sample set.")

    grouped_candidates: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for sample_key in sorted(common_sample_keys):
        family = _infer_tokenbench_family(sample_key)
        if family not in selection_families:
            continue
        effective_frame_count = min(frame_counts[sample_key] for frame_counts in frame_counts_by_dataset.values())
        grouped_candidates[family].append((sample_key, effective_frame_count))

    selected_sample_keys: list[str] = []
    for family in selection_families:
        family_candidates = grouped_candidates.get(family, [])
        if len(family_candidates) < videos_per_family:
            raise ValueError(
                "Family-balanced TokenBench selection requires "
                f"{videos_per_family} clips for family '{family}', but only "
                f"{len(family_candidates)} shared candidates are available."
            )
        ranked_candidates = sorted(
            family_candidates,
            key=lambda item: (
                -int(item[1] >= min_preferred_frames),
                -item[1],
                _stable_tokenbench_sample_hash(item[0]),
                item[0],
            ),
        )
        selected_sample_keys.extend(sample_key for sample_key, _ in ranked_candidates[:videos_per_family])

    return selected_sample_keys


def _select_tokenbench_trace_sample_keys_by_family(selected_sample_keys: list[str]) -> dict[str, str]:
    """Return the highest-ranked selected sample key for each TokenBench family."""
    trace_sample_keys_by_family: dict[str, str] = {}
    for sample_key in selected_sample_keys:
        family = _infer_tokenbench_family(sample_key)
        trace_sample_keys_by_family.setdefault(family, sample_key)
    return trace_sample_keys_by_family


def _select_tokenbench_native_resolution_sample_keys(
    video_paths: list[str],
    *,
    native_resolution: tuple[int, int] | list[int],
    max_samples: int,
    required_sample_keys: tuple[str, ...] | list[str] | None = None,
) -> list[str]:
    """Select a fixed number of videos with one exact native ``(H, W)`` geometry."""
    if max_samples <= 0:
        raise ValueError("max_samples must be positive for native-resolution TokenBench selection.")
    target_height, target_width = native_resolution
    if target_height <= 0 or target_width <= 0:
        raise ValueError(f"native_resolution must be positive, got {native_resolution}.")
    target_resolution = (int(target_height), int(target_width))

    if required_sample_keys is not None:
        selected_sample_keys = [str(sample_key) for sample_key in required_sample_keys]
        if len(selected_sample_keys) != len(set(selected_sample_keys)):
            raise ValueError("TokenBench native-resolution canary sample keys must be unique.")
        if len(selected_sample_keys) != max_samples:
            raise ValueError(
                f"TokenBench native-resolution canary requires exactly {max_samples} pinned sample keys, "
                f"got {len(selected_sample_keys)}."
            )
        paths_by_sample_key = {os.path.basename(video_path): video_path for video_path in video_paths}
        missing_sample_keys = sorted(set(selected_sample_keys) - set(paths_by_sample_key))
        if missing_sample_keys:
            raise ValueError(
                "Pinned TokenBench native-resolution canary samples are absent from the production selection: "
                f"{missing_sample_keys}."
            )
        for sample_key in selected_sample_keys:
            video_path = paths_by_sample_key[sample_key]
            metadata = probe_video(video_path, include_dimensions=True)
            if (metadata.height, metadata.width) != target_resolution:
                raise ValueError(
                    f"Pinned TokenBench canary sample {sample_key!r} has geometry "
                    f"{(metadata.height, metadata.width)}, expected {target_resolution}."
                )
        return selected_sample_keys

    selected_sample_keys: list[str] = []
    for video_path in video_paths:
        metadata = probe_video(video_path, include_dimensions=True)
        if (metadata.height, metadata.width) != target_resolution:
            continue
        selected_sample_keys.append(os.path.basename(video_path))
        if len(selected_sample_keys) == max_samples:
            break

    if len(selected_sample_keys) != max_samples:
        raise ValueError(
            "TokenBench native-resolution canary requires exactly "
            f"{max_samples} videos at {target_resolution}, found {len(selected_sample_keys)} "
            f"among {len(video_paths)} selected videos."
        )
    return selected_sample_keys


def _prioritize_tokenbench_visualization_sample(
    video_paths: list[str],
    visualization_sample_key: str,
) -> None:
    """Move one existing video to index zero so rank zero owns its visualization."""
    matching_indices = [
        index
        for index, video_path in enumerate(video_paths)
        if os.path.basename(video_path) == visualization_sample_key
    ]
    if len(matching_indices) != 1:
        raise ValueError(
            f"Expected one TokenBench visualization sample {visualization_sample_key!r}, found {len(matching_indices)}."
        )
    visualization_index = matching_indices[0]
    video_paths[0], video_paths[visualization_index] = (
        video_paths[visualization_index],
        video_paths[0],
    )


def _ensure_tokenbench_local_cache(
    dataset_name: str,
    local_dir: str,
    credentials: str,
) -> list[str]:
    """Ensure one local TokenBench cache is complete and return its sorted MP4 paths."""
    existing_videos = _list_cached_videos(local_dir)

    if not _is_local_tokenbench_cache_complete(local_dir, dataset_name):
        with _eval_cache_lock(local_dir):
            existing_videos = _list_cached_videos(local_dir)
            if not _is_local_tokenbench_cache_complete(local_dir, dataset_name):
                print(f"[TokenBench] Local cache incomplete, downloading to {local_dir}...")
                download_tokenbench_dataset(
                    dataset_name=dataset_name,
                    local_dir=local_dir,
                    credentials=credentials,
                    num_workers=16,
                )
                existing_videos = _list_cached_videos(local_dir)
            if not _is_local_tokenbench_cache_complete(local_dir, dataset_name):
                raise RuntimeError(
                    f"TokenBench cache at {local_dir} is incomplete for dataset {dataset_name}; "
                    "refusing to use a partial local cache."
                )

    return existing_videos


def _is_local_tokenbench_cache_complete(local_dir: str, dataset_name: str) -> bool:
    """Return whether a local TokenBench cache has a matching completion manifest."""
    manifest = _read_eval_cache_manifest(local_dir)
    if manifest is None:
        return False

    if manifest.get("cache_type") != "tokenbench_mp4" or manifest.get("dataset_name") != dataset_name:
        return False

    video_count = manifest.get("video_count")
    if not isinstance(video_count, int) or video_count <= 0:
        return False

    return len(_list_cached_videos(local_dir)) == video_count


def _write_tokenbench_cache_manifest(local_dir: str, dataset_name: str, video_count: int) -> None:
    """Write the completion manifest for a fully populated local TokenBench cache."""
    manifest_path = _get_eval_cache_manifest_path(local_dir)
    tmp_manifest_path = f"{manifest_path}.tmp"
    manifest = {
        "cache_type": "tokenbench_mp4",
        "dataset_name": dataset_name,
        "video_count": video_count,
    }
    with open(tmp_manifest_path, "w") as f:
        json.dump(manifest, f, sort_keys=True)
    os.replace(tmp_manifest_path, manifest_path)


def download_tokenbench_dataset(
    dataset_name: str,
    local_dir: str,
    credentials: str | None = None,
    num_workers: int = 8,
    overwrite: bool = False,
) -> list[str]:
    if dataset_name not in TOKENBENCH_DATASETS:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    if credentials is None:
        project_root = os.path.dirname(
            os.path.dirname(
                os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))))
            )
        )
        credentials = os.path.join(project_root, "credentials", "gcp_training.secret")

    client = _get_s3_client(credentials)
    json_path = TOKENBENCH_DATASETS[dataset_name]

    logger.info(f"Downloading TokenBench dataset: {dataset_name}")
    logger.info(f"Reading info.json from s3://{DEFAULT_BUCKET}/{json_path}")

    info_json_bytes = _download_bytes(client, DEFAULT_BUCKET, json_path)
    info_json = json.loads(info_json_bytes.decode("utf-8"))

    video_keys = []
    for v in info_json:
        path = v["config"]["path"]
        if path.startswith("s3://"):
            path = path[5:]  # Remove "s3://" prefix
        video_keys.append(path)
    logger.info(f"Found {len(video_keys)} videos to download")

    os.makedirs(local_dir, exist_ok=True)

    def download_video(key: str) -> str:
        filename = os.path.basename(key)
        local_path = os.path.join(local_dir, filename)

        if os.path.exists(local_path) and not overwrite:
            return local_path

        video_bytes = _download_bytes(client, DEFAULT_BUCKET, key)
        tmp_local_path = f"{local_path}.tmp"
        with open(tmp_local_path, "wb") as f:
            f.write(video_bytes)
        os.replace(tmp_local_path, local_path)
        return local_path

    local_paths = []
    downloaded = 0
    skipped = 0

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = {executor.submit(download_video, key): key for key in video_keys}
        for future in as_completed(futures):
            local_path = future.result()
            local_paths.append(local_path)
            if os.path.exists(local_path):
                if len(local_paths) > downloaded + skipped:
                    downloaded += 1
                else:
                    skipped += 1
            if (downloaded + skipped) % 10 == 0:
                logger.info(f"Progress: {downloaded + skipped}/{len(video_keys)}")

    logger.info(f"Download complete: {len(local_paths)} videos in {local_dir}")
    _write_tokenbench_cache_manifest(local_dir, dataset_name, len(video_keys))
    return local_paths


class TokenBenchDataset(Dataset):
    def __init__(
        self,
        video_paths: list[str],
        process_fn: Callable[[dict[str, bytes]], dict[str, torch.Tensor]],
        s3_client: Any = None,
        bucket: str | None = None,
        is_local: bool = False,
    ) -> None:
        if not is_local and bucket is None:
            raise ValueError("TokenBenchDataset requires a bucket when is_local=False.")
        if not is_local and s3_client is None:
            raise ValueError("TokenBenchDataset requires an s3_client when is_local=False.")
        self.video_paths = video_paths
        self.process_fn = process_fn
        self.s3_client = s3_client
        self.bucket = bucket
        self.is_local = is_local

    def __len__(self) -> int:
        return len(self.video_paths)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        video_path = self.video_paths[idx]
        if self.is_local:
            with open(video_path, "rb") as f:
                video_bytes = f.read()
        else:
            video_bytes = _download_bytes(self.s3_client, self.bucket, video_path)
        output = self.process_fn({"mp4": video_bytes})
        output["__key__"] = os.path.basename(video_path)
        return output


class TokenBenchDistributedSampler(Sampler[int]):
    """Shard TokenBench samples across ranks without padding or duplication."""

    def __init__(self, dataset_size: int, rank: int, world_size: int) -> None:
        self._indices = list(range(rank, dataset_size, world_size))

    def __iter__(self) -> Iterator[int]:
        return iter(self._indices)

    def __len__(self) -> int:
        return len(self._indices)

    def set_epoch(self, epoch: int) -> None:
        """Match DistributedSampler's interface for validation harnesses."""
        del epoch


def tokenbench_video_process_fn(
    patch_size: tuple[int, int, int] = (4, 16, 16),
    min_resolution: tuple[int, int] = (64, 64),
    max_resolution: tuple[int, int] = (512, 512),
    size_factor: int = 16,
    temporal_window: int | None = 49,
) -> Callable[[dict[str, bytes]], dict[str, torch.Tensor]]:
    """Create a video processing function for TokenBench evaluation.

    Args:
        patch_size: Tuple of (Pt, Ph, Pw) for temporal and spatial patch sizes.
        min_resolution: Retained for API compatibility; TokenBench preserves saved
            video pixels and does not resize based on this bound.
        max_resolution: Retained for API compatibility; TokenBench preserves saved
            video pixels and does not resize based on this bound.
        size_factor: Factor to make dimensions divisible by.
        temporal_window: Maximum number of frames to process. ``None`` keeps the
            full video. Longer videos are center-cropped when an integer is provided.

    Returns:
        Processing function that converts video bytes to sparse tensor format and
        records the original unpadded ``(T, H, W)`` video shape.
    """
    del min_resolution, max_resolution

    def process(data: dict[str, bytes]) -> dict[str, torch.Tensor]:
        video_data = data["mp4"]
        metadata = probe_video(video_data)
        total_frames = metadata.num_frames

        if temporal_window is None:
            frame_indices = list(range(total_frames))
        else:
            num_frames = min(temporal_window, total_frames)
            if num_frames < total_frames:
                start_idx = (total_frames - num_frames) // 2
                frame_indices = list(range(start_idx, start_idx + num_frames))
            else:
                frame_indices = list(range(total_frames))

        frames, _ = decode_frames_nhwc_uint8(video_data, frame_indices)  # [T,H,W,C]
        video = torch.from_numpy(frames)  # [T,H,W,C]
        padded_video, original_shape = _prepare_tokenbench_video_for_sparse_patches(
            video=video,
            patch_size=patch_size,
            size_factor=size_factor,
        )
        padded_resolution = (int(padded_video.shape[1]), int(padded_video.shape[2]))

        feats, coords = process_image(
            padded_video,
            patch_size,
            padded_resolution,
            padded_resolution,
            square_image_length=None,
            size_factor=size_factor,
            random_crop=False,
            random_time=0,
            patch_sample_ratio=1.0,
            padding_type="zero",
            temporal_padding_to=patch_size[0],
            random_resolution=False,
        )  # [N,C], [N,4]

        return {
            "feats": feats,
            "coords": coords,
            "video_shape": original_shape,
        }

    return process


def tokenbench_dense_video_process_fn(
    patch_size: tuple[int, int, int] = (4, 16, 16),
    min_resolution: tuple[int, int] = (64, 64),
    max_resolution: tuple[int, int] = (512, 512),
    size_factor: int = 16,
    temporal_window: int | None = None,
) -> Callable[[dict[str, bytes]], dict[str, torch.Tensor]]:
    """Create a dense video processing function for TokenBench evaluation."""
    del min_resolution, max_resolution

    def process(data: dict[str, bytes]) -> dict[str, torch.Tensor]:
        video_data = data["mp4"]
        metadata = probe_video(video_data)
        total_frames = metadata.num_frames

        if temporal_window is None:
            frame_indices = list(range(total_frames))
        else:
            num_frames = min(temporal_window, total_frames)
            if num_frames < total_frames:
                start_idx = (total_frames - num_frames) // 2
                frame_indices = list(range(start_idx, start_idx + num_frames))
            else:
                frame_indices = list(range(total_frames))

        frames, _ = decode_frames_nhwc_uint8(video_data, frame_indices)  # [T,H,W,C]
        video = torch.from_numpy(frames)  # [T,H,W,C]
        padded_video, original_shape = _align_tokenbench_video_for_evaluation(
            video=video,
            patch_size=patch_size,
            size_factor=size_factor,
            temporal_alignment="4n_plus_1",
        )
        media = padded_video.to(torch.float32).div(127.5).sub(1.0)  # [T,H,W,C]
        media = media.permute(3, 0, 1, 2).contiguous()  # [C,T,H,W]

        return {
            "media": media,  # [C,T,H,W]
            "video_shape": original_shape,  # [3]
        }

    return process


def get_tokenbench_dataloader(
    dataset_name: str = "tokenbench-v1-fps-30-720p",
    batch_size: int = 1,
    num_workers: int = 4,
    config: SparseDatasetConfig | None = None,
    temporal_window: int | None = 49,
    credentials: str | None = None,
    limit: int | None = None,
    local_cache: bool = True,
    cache_dir: str | None = None,
    split_by_node: bool = True,
    selection_strategy: str = "prefix",
    selection_partner_dataset_names: list[str] | None = None,
    videos_per_family: int | None = None,
    min_preferred_frames: int = 0,
    selection_family_names: list[str] | None = None,
    robustness_native_resolution: tuple[int, int] | list[int] | None = None,
    robustness_max_samples: int = 0,
    robustness_sample_keys: tuple[str, ...] | list[str] | None = None,
) -> DataLoader:
    if dataset_name not in TOKENBENCH_DATASETS:
        raise ValueError(f"Unknown dataset: {dataset_name}. Available: {list(TOKENBENCH_DATASETS.keys())}")
    if robustness_sample_keys is not None and robustness_native_resolution is None:
        raise ValueError("Pinned TokenBench robustness sample keys require robustness_native_resolution.")

    config = config or SparseDatasetConfig()

    if credentials is None:
        project_root = os.path.dirname(
            os.path.dirname(
                os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))))
            )
        )
        credentials = os.path.join(project_root, "credentials", "gcp_training.secret")

    if local_cache:
        cache_root = resolve_tokenizer_cache_dir("tokenbench", DEFAULT_CACHE_DIR)
        local_dir = cache_dir or os.path.join(cache_root, dataset_name)
        existing_videos = _ensure_tokenbench_local_cache(
            dataset_name=dataset_name, local_dir=local_dir, credentials=credentials
        )
        trace_sample_keys_by_family: dict[str, str] | None = None

        if selection_strategy == "prefix":
            video_paths = existing_videos
            if limit is not None:
                video_paths = video_paths[:limit]
        elif selection_strategy == "family_balanced":
            if videos_per_family is None:
                raise ValueError("videos_per_family must be set when selection_strategy='family_balanced'.")

            selection_dataset_names = [dataset_name]
            if selection_partner_dataset_names is not None:
                selection_dataset_names.extend(selection_partner_dataset_names)
            selection_dataset_names = list(dict.fromkeys(selection_dataset_names))

            cache_root = os.path.dirname(local_dir)
            frame_counts_by_dataset: dict[str, dict[str, int]] = {}
            for selection_dataset_name in selection_dataset_names:
                selection_local_dir = local_dir
                if selection_dataset_name != dataset_name:
                    selection_local_dir = os.path.join(cache_root, selection_dataset_name)
                _ensure_tokenbench_local_cache(
                    dataset_name=selection_dataset_name,
                    local_dir=selection_local_dir,
                    credentials=credentials,
                )
                frame_counts_by_dataset[selection_dataset_name] = _load_or_build_tokenbench_frame_counts(
                    selection_local_dir,
                    selection_dataset_name,
                )

            selected_sample_keys = _select_family_balanced_tokenbench_sample_keys(
                frame_counts_by_dataset=frame_counts_by_dataset,
                videos_per_family=videos_per_family,
                min_preferred_frames=min_preferred_frames,
                family_names=selection_family_names,
            )
            if limit is not None:
                selected_sample_keys = selected_sample_keys[:limit]
            trace_sample_keys_by_family = _select_tokenbench_trace_sample_keys_by_family(selected_sample_keys)
            video_paths = [os.path.join(local_dir, sample_key) for sample_key in selected_sample_keys]
        else:
            raise ValueError(f"Unknown TokenBench selection strategy: {selection_strategy}")

        resolved_robustness_sample_keys: list[str] = []
        if robustness_native_resolution is not None:
            resolved_robustness_sample_keys = _select_tokenbench_native_resolution_sample_keys(
                video_paths,
                native_resolution=robustness_native_resolution,
                max_samples=robustness_max_samples,
                required_sample_keys=robustness_sample_keys,
            )
            # TokenBenchDistributedSampler assigns dataset index zero to rank zero.
            # Keep the selected video set unchanged while ensuring the single
            # robustness visualization reaches the only rank that logs W&B media.
            visualization_sample_key = resolved_robustness_sample_keys[0]
            _prioritize_tokenbench_visualization_sample(
                video_paths,
                visualization_sample_key,
            )

        print(f"[TokenBench] Using {len(video_paths)} videos from local cache: {local_dir}")

        process_fn = tokenbench_video_process_fn(
            patch_size=config.patch_size,
            size_factor=config.size_factor,
            temporal_window=temporal_window,
        )

        dataset = TokenBenchDataset(video_paths, process_fn, is_local=True)
    else:
        if selection_strategy != "prefix":
            raise ValueError("Non-prefix TokenBench selection requires local_cache=True.")
        client = _get_s3_client(credentials)
        json_path = TOKENBENCH_DATASETS[dataset_name]

        info_json_bytes = _download_bytes(client, DEFAULT_BUCKET, json_path)
        info_json = json.loads(info_json_bytes.decode("utf-8"))

        video_paths = []
        for v in info_json:
            path = v["config"]["path"]
            if path.startswith("s3://"):
                path = path[5:]  # Remove "s3://" prefix
            video_paths.append(path)

        if limit is not None:
            video_paths = video_paths[:limit]

        process_fn = tokenbench_video_process_fn(
            patch_size=config.patch_size,
            size_factor=config.size_factor,
            temporal_window=temporal_window,
        )

        dataset = TokenBenchDataset(video_paths, process_fn, s3_client=client, bucket=DEFAULT_BUCKET, is_local=False)

    collate_fn = get_sparse_stack_collate_fn(
        collate_keys=["__key__", "video_shape"],
        concat_keys=["feats", "coords"],
    )

    sampler = _get_tokenbench_sampler(dataset, split_by_node=split_by_node)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        multiprocessing_context=_resolve_dataloader_multiprocessing_context(num_workers),
        collate_fn=collate_fn,
        sampler=sampler,
        shuffle=False,
    )
    if local_cache:
        dataloader.evaluation_dataset_identity = _build_tokenbench_dataset_identity(dataset_name, video_paths)
    if local_cache and trace_sample_keys_by_family is not None:
        dataloader.tokenbench_family_trace_sample_keys = trace_sample_keys_by_family
    if local_cache and robustness_native_resolution is not None:
        dataloader.tokenbench_robustness_native_resolution = robustness_native_resolution
        dataloader.tokenbench_robustness_sample_keys = tuple(resolved_robustness_sample_keys)
        dataloader.tokenbench_robustness_visualization_sample_key = visualization_sample_key
    return dataloader


def get_tokenbench_dense_dataloader(
    dataset_name: str = "tokenbench-v1-fps-30-720p",
    batch_size: int = 1,
    num_workers: int = 4,
    config: SparseDatasetConfig | None = None,
    temporal_window: int | None = None,
    credentials: str | None = None,
    limit: int | None = None,
    local_cache: bool = True,
    cache_dir: str | None = None,
    split_by_node: bool = True,
    selection_strategy: str = "prefix",
    selection_partner_dataset_names: list[str] | None = None,
    videos_per_family: int | None = None,
    min_preferred_frames: int = 0,
    selection_family_names: list[str] | None = None,
) -> DataLoader:
    """Return a TokenBench dataloader that emits dense ``[C,T,H,W]`` media."""
    if dataset_name not in TOKENBENCH_DATASETS:
        raise ValueError(f"Unknown dataset: {dataset_name}. Available: {list(TOKENBENCH_DATASETS.keys())}")

    config = config or SparseDatasetConfig()

    if credentials is None:
        project_root = os.path.dirname(
            os.path.dirname(
                os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))))
            )
        )
        credentials = os.path.join(project_root, "credentials", "gcp_training.secret")

    if local_cache:
        cache_root = resolve_tokenizer_cache_dir("tokenbench", DEFAULT_CACHE_DIR)
        local_dir = cache_dir or os.path.join(cache_root, dataset_name)
        existing_videos = _ensure_tokenbench_local_cache(
            dataset_name=dataset_name, local_dir=local_dir, credentials=credentials
        )
        trace_sample_keys_by_family: dict[str, str] | None = None

        if selection_strategy == "prefix":
            video_paths = existing_videos
            if limit is not None:
                video_paths = video_paths[:limit]
        elif selection_strategy == "family_balanced":
            if videos_per_family is None:
                raise ValueError("videos_per_family must be set when selection_strategy='family_balanced'.")

            selection_dataset_names = [dataset_name]
            if selection_partner_dataset_names is not None:
                selection_dataset_names.extend(selection_partner_dataset_names)
            selection_dataset_names = list(dict.fromkeys(selection_dataset_names))

            cache_root = os.path.dirname(local_dir)
            frame_counts_by_dataset: dict[str, dict[str, int]] = {}
            for selection_dataset_name in selection_dataset_names:
                selection_local_dir = local_dir
                if selection_dataset_name != dataset_name:
                    selection_local_dir = os.path.join(cache_root, selection_dataset_name)
                _ensure_tokenbench_local_cache(
                    dataset_name=selection_dataset_name,
                    local_dir=selection_local_dir,
                    credentials=credentials,
                )
                frame_counts_by_dataset[selection_dataset_name] = _load_or_build_tokenbench_frame_counts(
                    selection_local_dir,
                    selection_dataset_name,
                )

            selected_sample_keys = _select_family_balanced_tokenbench_sample_keys(
                frame_counts_by_dataset=frame_counts_by_dataset,
                videos_per_family=videos_per_family,
                min_preferred_frames=min_preferred_frames,
                family_names=selection_family_names,
            )
            if limit is not None:
                selected_sample_keys = selected_sample_keys[:limit]
            trace_sample_keys_by_family = _select_tokenbench_trace_sample_keys_by_family(selected_sample_keys)
            video_paths = [os.path.join(local_dir, sample_key) for sample_key in selected_sample_keys]
        else:
            raise ValueError(f"Unknown TokenBench selection strategy: {selection_strategy}")

        print(f"[TokenBench] Using {len(video_paths)} videos from local cache: {local_dir}")

        process_fn = tokenbench_dense_video_process_fn(
            patch_size=config.patch_size,
            size_factor=config.size_factor,
            temporal_window=temporal_window,
        )

        dataset = TokenBenchDataset(video_paths, process_fn, is_local=True)
    else:
        if selection_strategy != "prefix":
            raise ValueError("Non-prefix TokenBench selection requires local_cache=True.")
        client = _get_s3_client(credentials)
        json_path = TOKENBENCH_DATASETS[dataset_name]

        info_json_bytes = _download_bytes(client, DEFAULT_BUCKET, json_path)
        info_json = json.loads(info_json_bytes.decode("utf-8"))

        video_paths = []
        for video_info in info_json:
            path = video_info["config"]["path"]
            if path.startswith("s3://"):
                path = path[5:]
            video_paths.append(path)

        if limit is not None:
            video_paths = video_paths[:limit]

        process_fn = tokenbench_dense_video_process_fn(
            patch_size=config.patch_size,
            size_factor=config.size_factor,
            temporal_window=temporal_window,
        )

        dataset = TokenBenchDataset(video_paths, process_fn, s3_client=client, bucket=DEFAULT_BUCKET, is_local=False)

    collate_fn = get_sparse_stack_collate_fn(
        collate_keys=["media", "__key__", "video_shape"],
        concat_keys=[],
    )

    sampler = _get_tokenbench_sampler(dataset, split_by_node=split_by_node)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        multiprocessing_context=_resolve_dataloader_multiprocessing_context(num_workers),
        collate_fn=collate_fn,
        sampler=sampler,
        shuffle=False,
    )
    if local_cache:
        dataloader.evaluation_dataset_identity = _build_tokenbench_dataset_identity(dataset_name, video_paths)
    if local_cache and trace_sample_keys_by_family is not None:
        dataloader.tokenbench_family_trace_sample_keys = trace_sample_keys_by_family
    return dataloader


def _get_tokenbench_sampler(
    dataset: Dataset,
    *,
    split_by_node: bool,
) -> Sampler[int] | None:
    """Return a distributed sampler for online validation when ranks are initialized."""
    if not split_by_node:
        return None

    if not dist.is_available() or not dist.is_initialized():
        return None

    if dist.get_world_size() <= 1:
        return None

    return TokenBenchDistributedSampler(
        dataset_size=len(dataset),
        rank=dist.get_rank(),
        world_size=dist.get_world_size(),
    )
