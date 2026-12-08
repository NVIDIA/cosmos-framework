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

"""Data configuration definitions."""

from typing import Any

from cosmos_framework.configs.core import LazyCall as L
from cosmos_framework.data.tokenizer.visual.collate import get_sparse_stack_collate_fn

DEFAULT_PATCH_SIZE = (1, 16, 16)
DEFAULT_MIN_RESOLUTION = (64, 64)
DEFAULT_MAX_RESOLUTION = (512, 512)
DEFAULT_SIZE_FACTOR = 16
DEFAULT_TEXT_CONTEXT_LENGTH = 64

VIDEO_PATCH_SIZE = (4, 16, 16)
VIDEO_TEMPORAL_PADDING = 4


def get_image_process_fn_kwargs(
    patch_size: tuple = DEFAULT_PATCH_SIZE,
    min_resolution: tuple = DEFAULT_MIN_RESOLUTION,
    max_resolution: tuple = DEFAULT_MAX_RESOLUTION,
    size_factor: int = DEFAULT_SIZE_FACTOR,
    temporal_padding_to: int = 1,
    padding_type: str = "zero",
) -> dict[str, Any]:
    """Get kwargs for keep_aspect_ratio_image_process_fn."""
    return {
        "patch_size": list(patch_size),
        "min_resolution": list(min_resolution),
        "max_resolution": list(max_resolution),
        "size_factor": size_factor,
        "temporal_padding_to": temporal_padding_to,
        "padding_type": padding_type,
    }


def get_image_text_process_fn_kwargs(
    patch_size: tuple = DEFAULT_PATCH_SIZE,
    min_resolution: tuple = DEFAULT_MIN_RESOLUTION,
    max_resolution: tuple = DEFAULT_MAX_RESOLUTION,
    size_factor: int = DEFAULT_SIZE_FACTOR,
    temporal_padding_to: int = 1,
    padding_type: str = "zero",
    text_field: list[str] | None = None,
    text_field_rate: list[float] | None = None,
    text_context_length: int = DEFAULT_TEXT_CONTEXT_LENGTH,
    patch_sample_ratio: list[float] | None = None,
    max_seq_len: int = 32768,
) -> dict[str, Any]:
    """Get kwargs for keep_aspect_ratio_image_text_process_fn."""
    if text_field is None:
        text_field = ["caption"]
    if text_field_rate is None:
        text_field_rate = [1.0]
    if patch_sample_ratio is None:
        patch_sample_ratio = [1.0, 1.0]

    return {
        "patch_size": list(patch_size),
        "min_resolution": list(min_resolution),
        "max_resolution": list(max_resolution),
        "size_factor": size_factor,
        "temporal_padding_to": temporal_padding_to,
        "padding_type": padding_type,
        "text_field": text_field,
        "text_field_rate": text_field_rate,
        "text_context_length": text_context_length,
        "patch_sample_ratio": patch_sample_ratio,
        "max_seq_len": max_seq_len,
    }


def get_video_image_process_fn_kwargs(
    patch_size: tuple = VIDEO_PATCH_SIZE,
    min_resolution: tuple = DEFAULT_MIN_RESOLUTION,
    max_resolution: tuple = DEFAULT_MAX_RESOLUTION,
    size_factor: int = DEFAULT_SIZE_FACTOR,
    temporal_padding_to: int = VIDEO_TEMPORAL_PADDING,
    padding_type: str = "zero",
    image_key: str = "image",
) -> dict[str, Any]:
    """Get kwargs for video tokenizer image preprocessing."""
    return {
        "patch_size": list(patch_size),
        "min_resolution": list(min_resolution),
        "max_resolution": list(max_resolution),
        "size_factor": size_factor,
        "temporal_padding_to": temporal_padding_to,
        "padding_type": padding_type,
        "image_key": image_key,
    }


def get_video_image_text_process_fn_kwargs(
    patch_size: tuple = VIDEO_PATCH_SIZE,
    min_resolution: tuple = DEFAULT_MIN_RESOLUTION,
    max_resolution: tuple = DEFAULT_MAX_RESOLUTION,
    size_factor: int = DEFAULT_SIZE_FACTOR,
    temporal_padding_to: int = VIDEO_TEMPORAL_PADDING,
    padding_type: str = "zero",
    text_field: list[str] | None = None,
    text_field_rate: list[float] | None = None,
    text_context_length: int = DEFAULT_TEXT_CONTEXT_LENGTH,
    patch_sample_ratio: list[float] | None = None,
    max_seq_len: int = 32768,
) -> dict[str, Any]:
    """Get kwargs for video tokenizer image+text preprocessing."""
    if text_field is None:
        text_field = ["caption"]
    if text_field_rate is None:
        text_field_rate = [1.0]
    if patch_sample_ratio is None:
        patch_sample_ratio = [1.0, 1.0]

    return {
        "patch_size": list(patch_size),
        "min_resolution": list(min_resolution),
        "max_resolution": list(max_resolution),
        "size_factor": size_factor,
        "temporal_padding_to": temporal_padding_to,
        "padding_type": padding_type,
        "text_field": text_field,
        "text_field_rate": text_field_rate,
        "text_context_length": text_context_length,
        "patch_sample_ratio": patch_sample_ratio,
        "max_seq_len": max_seq_len,
    }


ImageRecCollate = L(get_sparse_stack_collate_fn)(
    collate_keys=[],
    concat_keys=["feats", "coords"],
    max_seq_len=-1,
)

ImageTextCollate = L(get_sparse_stack_collate_fn)(
    collate_keys=["text_inputs", "text_targets"],
    concat_keys=["feats", "coords"],
    max_seq_len=32768,
)

ImageNetZeroshotCollate = L(get_sparse_stack_collate_fn)(
    collate_keys=["label"],
    concat_keys=["feats", "coords"],
    max_seq_len=-1,
)
