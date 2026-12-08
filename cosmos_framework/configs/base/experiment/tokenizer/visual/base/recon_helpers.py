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

"""Shared reconstruction dataloader config helpers."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

S3_T64_IMAGE_REC_BUCKET_WEIGHTS = {
    "256": 5,
    "480": 5,
    "720": 1,
}
S3_T64_VIDEO_REC_BUCKET_WEIGHTS = {
    "256": 6,
    "480": 5,
    "720": 2,
}
S3_T64_VIDEO_TRAIN_WINDOW_FRAMES = [4, 8, 12, 16, 20, 24, 32]
S3_T64_VIDEO_256_TRAIN_WINDOW_FRAMES = [64, 96]
S3_T64_VIDEO_REC_RANDOM_STRIDE = [1, 1, 1, 2, 2, 3, 4, 5, 6, 8, 10, 12]
S3_T64_VIDEO_REC_OVERLAP_SAMPLING_PROBABILITY = 0.5
S3_T64_VIDEO_REC_OVERLAP_WINDOW_FRAMES = [16, 16, 32]
S3_T64_VIDEO_REC_OVERLAP_STEP_FRAMES = [14, 14, 28]
S3_T64_RECON_256_PIXEL_BUDGET = 320 * 320
S3_T64_VIDEO_256_MAX_SEQ_LEN = 16_384
S3_T64_VIDEO_480_MAX_SEQ_LEN = 16_384
S3_T64_VIDEO_720_MAX_SEQ_LEN = 32_768
S3_T64_VIDEO_256_RANDOM_STRIDE = [1, 1, 1, 2, 2, 3, 4]
S3_T64_VIDEO_256_OVERLAP_WINDOW_FRAMES = [64, 96]
S3_T64_VIDEO_256_OVERLAP_STEP_FRAMES = [62, 94]


def resolve_bucket_weights(
    default_weights: dict[str, int],
    bucket_weights: Mapping[str, int] | None,
    *,
    context: str,
) -> dict[str, int]:
    """Return validated bucket weights, preserving default recipe weights when unset."""
    if bucket_weights is None:
        return default_weights
    expected_buckets = set(default_weights)
    provided_buckets = set(bucket_weights)
    if provided_buckets != expected_buckets:
        raise ValueError(
            f"{context} bucket weights must cover exactly {sorted(expected_buckets)}; got {sorted(provided_buckets)}."
        )
    resolved_weights = dict(bucket_weights)
    invalid_weights = {bucket: weight for bucket, weight in resolved_weights.items() if weight <= 0}
    if invalid_weights:
        raise ValueError(f"{context} bucket weights must be positive; got {invalid_weights}.")
    return resolved_weights


def get_bucket_task_types(bucket_specs: Mapping[str, Any]) -> dict[str, str]:
    """Return bucket names to concrete task types for bucket spec mappings."""
    return {bucket: spec.task_name for bucket, spec in bucket_specs.items()}


def get_bucket_weights(bucket_specs: Mapping[str, Any]) -> dict[str, int]:
    """Return bucket names to integer cycle weights for bucket spec mappings."""
    return {bucket: spec.weight for bucket, spec in bucket_specs.items()}


def build_common_video_sparse_config_kwargs(
    *,
    spec: Any,
    patch_size: tuple[int, int, int],
    temporal_padding_to: int,
    num_frames: int,
    random_frame: list[int],
    random_stride: list[int],
    pixel_resolver: Callable[[str], int],
) -> dict[str, object]:
    """Build shared sparse video config kwargs for GA and S4 reconstruction buckets."""
    task_name = spec.task_name
    return {
        "patch_size": patch_size,
        "min_pixels": pixel_resolver(spec.pixel_bucket),
        "max_pixels": pixel_resolver(spec.pixel_bucket),
        "size_factor": 16,
        "temporal_padding_to": temporal_padding_to,
        "random_resolution": False,
        "horizontal_flip": False,
        "max_seq_len": spec.max_seq_len,
        "patch_sample_ratio": [1.0, 1.0],
        "distributor_type": "multi_aspect_ratio",
        "shuffle_seed_key": task_name,
        "video_decoder_name": "video_naive_bytes",
        "source_chunk_num_frames": spec.source_chunk_num_frames,
        "num_frames": num_frames,
        "random_frame": random_frame,
        "random_stride": random_stride,
        "min_stride": 0,
        "downsample_strategy": "multi_stage",
    }


def apply_s3_t64_reconstruction_bucket_overrides(
    *,
    image_rec_dataloader: Any,
    video_rec_dataloader: Any,
    video_256_train_window_frames: list[int],
    image_256_batch_size: int | None = None,
) -> None:
    """Apply S3 T64 reconstruction bucket overrides to image/video rec dataloaders."""
    if image_256_batch_size is not None and image_256_batch_size <= 0:
        raise ValueError(f"image_256_batch_size must be positive when set, got {image_256_batch_size}.")

    image_rec_256_dataloader = image_rec_dataloader["dataloaders"]["256"]
    image_rec_256_children = image_rec_256_dataloader.get("dataloaders")
    image_rec_256_leaf_dataloaders = (
        image_rec_256_children.values() if image_rec_256_children is not None else [image_rec_256_dataloader]
    )
    for image_rec_256_leaf_dataloader in image_rec_256_leaf_dataloaders:
        image_rec_256_config = image_rec_256_leaf_dataloader["dataset"]["config"]
        image_rec_256_config["min_pixels"] = S3_T64_RECON_256_PIXEL_BUDGET
        image_rec_256_config["max_pixels"] = S3_T64_RECON_256_PIXEL_BUDGET
        if image_256_batch_size is not None:
            image_rec_256_leaf_dataloader["batch_size"] = image_256_batch_size

    video_rec_480_dataloader = video_rec_dataloader["dataloaders"]["480"]
    video_rec_480_config = video_rec_480_dataloader["dataset"]["config"]
    video_rec_480_config["max_seq_len"] = S3_T64_VIDEO_480_MAX_SEQ_LEN
    video_rec_480_dataloader["collate_fn"]["max_seq_len"] = S3_T64_VIDEO_480_MAX_SEQ_LEN

    video_rec_256_dataloader = video_rec_dataloader["dataloaders"]["256"]
    video_rec_256_config = video_rec_256_dataloader["dataset"]["config"]
    video_rec_256_config["min_pixels"] = S3_T64_RECON_256_PIXEL_BUDGET
    video_rec_256_config["max_pixels"] = S3_T64_RECON_256_PIXEL_BUDGET
    video_rec_256_config["num_frames"] = max(video_256_train_window_frames)
    video_rec_256_config["random_frame"] = list(video_256_train_window_frames)
    video_rec_256_config["random_stride"] = list(S3_T64_VIDEO_256_RANDOM_STRIDE)
    video_rec_256_config["max_seq_len"] = S3_T64_VIDEO_256_MAX_SEQ_LEN
    video_rec_256_config["overlap_window_frames"] = list(S3_T64_VIDEO_256_OVERLAP_WINDOW_FRAMES)
    video_rec_256_config["overlap_step_frames"] = list(S3_T64_VIDEO_256_OVERLAP_STEP_FRAMES)
    video_rec_256_dataloader["collate_fn"]["max_seq_len"] = S3_T64_VIDEO_256_MAX_SEQ_LEN

    video_rec_720_dataloader = video_rec_dataloader["dataloaders"]["720"]
    video_rec_720_config = video_rec_720_dataloader["dataset"]["config"]
    video_rec_720_config["max_seq_len"] = S3_T64_VIDEO_720_MAX_SEQ_LEN
    video_rec_720_dataloader["collate_fn"]["max_seq_len"] = S3_T64_VIDEO_720_MAX_SEQ_LEN


__all__ = [
    "S3_T64_IMAGE_REC_BUCKET_WEIGHTS",
    "S3_T64_RECON_256_PIXEL_BUDGET",
    "S3_T64_VIDEO_256_MAX_SEQ_LEN",
    "S3_T64_VIDEO_256_OVERLAP_STEP_FRAMES",
    "S3_T64_VIDEO_256_OVERLAP_WINDOW_FRAMES",
    "S3_T64_VIDEO_256_RANDOM_STRIDE",
    "S3_T64_VIDEO_256_TRAIN_WINDOW_FRAMES",
    "S3_T64_VIDEO_480_MAX_SEQ_LEN",
    "S3_T64_VIDEO_720_MAX_SEQ_LEN",
    "S3_T64_VIDEO_REC_BUCKET_WEIGHTS",
    "S3_T64_VIDEO_REC_OVERLAP_SAMPLING_PROBABILITY",
    "S3_T64_VIDEO_REC_OVERLAP_STEP_FRAMES",
    "S3_T64_VIDEO_REC_OVERLAP_WINDOW_FRAMES",
    "S3_T64_VIDEO_REC_RANDOM_STRIDE",
    "S3_T64_VIDEO_TRAIN_WINDOW_FRAMES",
    "apply_s3_t64_reconstruction_bucket_overrides",
    "build_common_video_sparse_config_kwargs",
    "get_bucket_task_types",
    "get_bucket_weights",
    "resolve_bucket_weights",
]
