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

"""COCO image-text retrieval dataset for evaluation using WebDataset format.

This module provides a dataset and dataloader for COCO image-text retrieval
evaluation. It uses WebDataset format (TAR files with paired image+JSON)
following the same pattern as the embedder project.

The TAR files contain paired files:
- key.jpeg: Image file
- key.json: JSON with "captions" field containing list of captions

Usage:
    from projects.cosmos3.tokenizer.uniae.datasets.coco_retrieval import (
        get_coco_retrieval_dataloader,
    )

    dataloader = get_coco_retrieval_dataloader(
        data_dir="s3://bucket/coco2014/val/*.tar",
        batch_size=32,
        credentials="credentials/gcp_training.secret",
    )
"""

from __future__ import annotations

import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import logging
from typing import Any, Callable

import numpy as np
import torch
import webdataset as wds
from PIL import Image

from cosmos_framework.data.tokenizer.visual.dataloader_context import (
    resolve_dataloader_multiprocessing_context,
)
from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import TextTokenizer, process_image
from cosmos_framework.data.tokenizer.visual.tokenizer_data_sources import (
    get_local_eval_dataset_identity,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def coco_retrieval_process_fn(
    patch_size: tuple[int, int, int] = (4, 16, 16),
    min_resolution: tuple[int, int] = (256, 256),
    max_resolution: tuple[int, int] = (256, 256),
    size_factor: int = 16,
    temporal_padding_to: int = 4,
    text_context_length: int = 64,
    tokenizer_name: str = "siglip2",
    tokenizer_revision: str | None = None,
    tokenizer_snapshot_path: str | None = None,
    json_text_key: str = "captions",
) -> Callable:
    """Create a process function for COCO retrieval WebDataset samples.

    Args:
        patch_size: Tuple of (Pt, Ph, Pw) for patch sizes.
        min_resolution: Minimum (H, W) resolution.
        max_resolution: Maximum (H, W) resolution.
        size_factor: Factor to make dimensions divisible by.
        temporal_padding_to: Minimum temporal dimension for video compatibility.
        text_context_length: Maximum text token length.
        tokenizer_name: Name of tokenizer for text processing.
        tokenizer_revision: Exact HuggingFace tokenizer snapshot revision.
        tokenizer_snapshot_path: Private local tokenizer snapshot whose bytes were verified before use.
        json_text_key: Key in JSON for captions (default: "captions").

    Returns:
        Processing function for WebDataset samples.
    """
    # Initialize text tokenizer
    text_tokenizer = TextTokenizer(
        tokenizer_name=tokenizer_name,
        context_length=text_context_length,
        revision=tokenizer_revision,
        tokenizer_snapshot_path=tokenizer_snapshot_path,
    )

    def process_fn(sample: dict[str, Any]) -> dict[str, Any]:
        """Process a single WebDataset sample.

        Expected sample structure:
            - "jpg" or "jpeg" or "png": PIL Image
            - "json": dict with "captions" key containing list of captions

        Returns:
            Dictionary with:
                - feats: Sparse tensor features [num_patches, feat_dim]
                - coords: Sparse tensor coordinates [num_patches, 4]
                - text: Tokenized captions [num_captions, context_length]
                - caption_counts: Number of captions
                - __key__: Exact WebDataset sample identity
        """
        # Get image from sample
        image = None
        for key in ["jpg", "jpeg", "png", "webp"]:
            if key in sample:
                image = sample[key]
                break

        if image is None:
            raise ValueError(f"No image found in sample. Keys: {list(sample.keys())}")

        # Ensure RGB format
        if isinstance(image, Image.Image):
            image = image.convert("RGB")

        # Convert to tensor in [H, W, C] format with [0-255] range
        image_tensor = torch.from_numpy(np.array(image))

        # Process image to sparse tensor format
        feats, coords = process_image(
            image_tensor,
            patch_size=patch_size,
            min_resolution=min_resolution,
            max_resolution=max_resolution,
            square_image_length=None,
            size_factor=size_factor,
            random_crop=False,
            patch_sample_ratio=1.0,
            padding_type="zero",
            temporal_padding_to=temporal_padding_to,
            random_resolution=False,
        )

        # Get captions from JSON
        json_data = sample.get("json", {})
        captions = json_data.get(json_text_key, [])

        # Handle single caption as string
        if isinstance(captions, str):
            captions = [captions]

        if not captions:
            raise ValueError(f"No captions found in sample. JSON keys: {list(json_data.keys())}")

        # Tokenize captions
        text_tokens = text_tokenizer(captions)  # [num_captions, context_length]

        sample_key = sample.get("__key__")
        if not isinstance(sample_key, str) or not sample_key:
            raise ValueError("COCO retrieval evaluation requires a non-empty WebDataset __key__.")
        return {
            "feats": feats,
            "coords": coords,
            "text": text_tokens,
            "caption_counts": len(captions),
            "__key__": sample_key,
        }

    return process_fn


def coco_retrieval_collate_fn(
    batch: list[dict[str, Any]],
) -> dict[str, Any]:
    """Collate function for COCO retrieval batches.

    Handles variable-size sparse tensors and multiple captions per image.

    Args:
        batch: List of sample dictionaries from dataset.

    Returns:
        Collated batch with:
            - feats: Concatenated features with batch indexing [total_patches, feat_dim]
            - coords: Concatenated coords with batch index [total_patches, 5]
            - text: Stacked text tokens [total_captions, context_length]
            - caption_counts: List of caption counts per image
            - __key__: Exact sample identities in batch order
    """
    # Concatenate sparse tensors with batch indexing
    all_feats = []
    all_coords = []
    all_texts = []
    caption_counts = []
    sample_keys: list[str] = []

    for batch_idx, sample in enumerate(batch):
        feats = sample["feats"]
        coords = sample["coords"]

        # Add batch index to coordinates
        batch_index = torch.full((coords.shape[0], 1), batch_idx, dtype=coords.dtype)
        coords_with_batch = torch.cat([batch_index, coords], dim=1)

        all_feats.append(feats)
        all_coords.append(coords_with_batch)
        all_texts.append(sample["text"])
        caption_counts.append(sample["caption_counts"])
        sample_key = sample.get("__key__")
        if not isinstance(sample_key, str) or not sample_key:
            raise ValueError("COCO retrieval collation requires a non-empty __key__ on every sample.")
        sample_keys.append(sample_key)

    return {
        "feats": torch.cat(all_feats, dim=0),
        "coords": torch.cat(all_coords, dim=0),
        "text": torch.cat(all_texts, dim=0),
        "caption_counts": caption_counts,
        "__key__": sample_keys,
    }


def get_coco_retrieval_collate_fn() -> Callable:
    """Factory function to get COCO retrieval collate function.

    Returns:
        Collate function for COCO retrieval batches.
    """
    return coco_retrieval_collate_fn


def get_coco_retrieval_dataloader(
    data_dir: str | list[str],
    batch_size: int = 32,
    num_workers: int = 4,
    prefetch_factor: int | None = 4,
    patch_size: tuple[int, int, int] = (4, 16, 16),
    min_resolution: tuple[int, int] = (256, 256),
    max_resolution: tuple[int, int] = (256, 256),
    size_factor: int = 16,
    temporal_padding_to: int = 4,
    text_context_length: int = 64,
    tokenizer_name: str = "siglip2",
    tokenizer_revision: str | None = None,
    tokenizer_snapshot_path: str | None = None,
    json_text_key: str = "captions",
    credentials: str | None = None,
    local_cache: bool = True,
    cache_dir: str | None = None,
) -> torch.utils.data.DataLoader:
    """Create a DataLoader for COCO image-text retrieval evaluation.

    Uses WebDataset format (TAR files with paired image+JSON).
    By default, automatically downloads and caches data locally for fast evaluation.

    Args:
        data_dir: Path to TAR files. Can be:
            - S3 glob pattern: "s3://bucket/coco2014/val/*.tar"
            - Local glob pattern: "/path/to/coco/*.tar"
            - List of paths: ["path1.tar", "path2.tar"]
        batch_size: Number of images per batch.
        num_workers: Number of data loading workers.
        prefetch_factor: Number of batches to prefetch per worker.
        patch_size: Tuple of (Pt, Ph, Pw) for sparse patches.
        min_resolution: Minimum (H, W) resolution.
        max_resolution: Maximum (H, W) resolution.
        size_factor: Factor to make dimensions divisible by.
        temporal_padding_to: Temporal padding for video compatibility.
        text_context_length: Maximum text token length.
        tokenizer_name: Name of tokenizer ("siglip2", etc.).
        tokenizer_revision: Exact HuggingFace tokenizer snapshot revision.
        tokenizer_snapshot_path: Private local tokenizer snapshot whose bytes were verified before use.
        json_text_key: Key in JSON for captions (default: "captions").
        credentials: Path to S3 credentials JSON file.
        local_cache: If True, download and cache locally (default).
            If False, stream directly from cloud.
        cache_dir: Directory for WebDataset cache (default: /tmp).

    Returns:
        DataLoader for COCO retrieval evaluation.
    """
    from cosmos_framework.data.tokenizer.visual.webdataset import (
        _require_nonempty_shards,
        parse_data_dir,
    )

    if cache_dir is None:
        cache_dir = os.environ.get("TMPDIR", "/tmp")

    # Parse data directory to get shard list
    shards = _require_nonempty_shards(
        parse_data_dir(data_dir, shuffle=False, credentials=credentials),
        data_dir=data_dir,
    )
    logger.info(f"Found {len(shards)} shards for COCO retrieval evaluation")

    # Create process function
    process_fn = coco_retrieval_process_fn(
        patch_size=patch_size,
        min_resolution=min_resolution,
        max_resolution=max_resolution,
        size_factor=size_factor,
        temporal_padding_to=temporal_padding_to,
        text_context_length=text_context_length,
        tokenizer_name=tokenizer_name,
        tokenizer_revision=tokenizer_revision,
        tokenizer_snapshot_path=tokenizer_snapshot_path,
        json_text_key=json_text_key,
    )

    # Create a finite, fail-closed WebDataset pipeline so corrupt samples cannot
    # silently produce partial retrieval metrics.
    handler = wds.reraise_exception
    dataset = wds.WebDataset(
        shards,
        handler=handler,
        nodesplitter=wds.split_by_node,
        cache_dir=cache_dir if local_cache else None,
        shardshuffle=False,  # No shuffling for reproducible evaluation
        resampled=False,  # Don't resample for evaluation
        # Rank/worker partitions may be empty when evaluation has fewer shards
        # than consumers. The global manifest was validated above.
        empty_check=False,
    )

    # Decode and process
    dataset = dataset.decode("pil", handler=handler).map(process_fn, handler=handler)

    # Create dataloader
    dataloader_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": True,
        "collate_fn": coco_retrieval_collate_fn,
    }
    if prefetch_factor is not None and num_workers > 0:
        dataloader_kwargs["prefetch_factor"] = prefetch_factor
    if num_workers > 0:
        dataloader_kwargs["persistent_workers"] = True
    multiprocessing_context = resolve_dataloader_multiprocessing_context(num_workers)
    if multiprocessing_context is not None:
        dataloader_kwargs["multiprocessing_context"] = multiprocessing_context

    dataloader = torch.utils.data.DataLoader(dataset, **dataloader_kwargs)
    if isinstance(data_dir, str):
        dataset_identity = get_local_eval_dataset_identity(data_dir)
        if dataset_identity is not None:
            dataloader.evaluation_dataset_identity = dataset_identity
    return dataloader


__all__ = [
    "coco_retrieval_process_fn",
    "coco_retrieval_collate_fn",
    "get_coco_retrieval_collate_fn",
    "get_coco_retrieval_dataloader",
]
