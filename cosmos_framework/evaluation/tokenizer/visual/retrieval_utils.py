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

"""Retrieval metric computation utilities for image-text retrieval evaluation.

This module provides functions for computing recall@K metrics for retrieval tasks:
    - calculate_recall_at_k: Memory-efficient R@K computation with chunking
    - build_ground_truth_mapping: Build text-to-image and image-to-text mappings
"""

from __future__ import annotations

from collections import defaultdict

import torch


def calculate_recall_at_k(
    query: torch.Tensor,
    target: torch.Tensor,
    top_k: list[int],
    ground_truth: dict[int, set[int]] | None = None,
    chunk_size: int = 128,
) -> dict[int, float]:
    """Memory-efficient function to calculate recall@K for retrieval tasks.

    Args:
        query: Query embeddings of shape (num_queries, embed_dim).
            Should be L2-normalized.
        target: Target embeddings of shape (num_targets, embed_dim).
            Should be L2-normalized.
        top_k: List of k values for recall computation (e.g., [1, 5, 10]).
        ground_truth: Optional mapping from query index to set of valid target indices.
            If None, assumes diagonal mapping (query i matches target i).
        chunk_size: Size of chunks for similarity computation. Reduce if OOM.

    Returns:
        Dictionary mapping k values to recall@k scores (0.0 to 1.0).

    Example:
        >>> query = torch.randn(100, 512)
        >>> target = torch.randn(100, 512)
        >>> query = F.normalize(query, dim=-1)
        >>> target = F.normalize(target, dim=-1)
        >>> recalls = calculate_recall_at_k(query, target, [1, 5, 10])
        >>> print(recalls)  # {1: 0.85, 5: 0.95, 10: 0.98}
    """
    if query.shape[-1] != target.shape[-1]:
        raise ValueError(f"Embedding dimensions must match. Got query={query.shape[-1]}, target={target.shape[-1]}")
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")
    query_is_finite = torch.isfinite(query).all()  # []
    target_is_finite = torch.isfinite(target).all()  # []
    if not bool(query_is_finite.item()) or not bool(target_is_finite.item()):
        raise ValueError("Retrieval embeddings must contain only finite values.")

    # Default ground truth: diagonal mapping
    if ground_truth is None:
        ground_truth = {i: {i} for i in range(len(query))}

    recall_counts = defaultdict(int)
    num_queries = len(query)

    # Process queries in chunks to avoid OOM
    for start_idx in range(0, num_queries, chunk_size):
        end_idx = min(start_idx + chunk_size, num_queries)
        query_chunk = query[start_idx:end_idx]

        # Compute similarity matrix for this chunk: [chunk_size, num_targets]
        similarity = query_chunk @ target.T  # [Bq,N_target]
        similarity_is_finite = torch.isfinite(similarity).all()  # []
        if not bool(similarity_is_finite.item()):
            raise ValueError("Retrieval similarity matrix contains non-finite values.")

        # For each k, check if correct target is in top-k
        for k in top_k:
            actual_k = min(k, target.shape[0])
            _, top_indices = torch.topk(similarity, k=actual_k, dim=1)

            # Check each query in chunk
            for local_idx, global_idx in enumerate(range(start_idx, end_idx)):
                if global_idx not in ground_truth:
                    continue
                valid_targets = ground_truth[global_idx]
                retrieved = set(top_indices[local_idx].tolist())

                # Hit if any retrieved target is valid
                if retrieved & valid_targets:
                    recall_counts[k] += 1

    # Convert counts to recall scores
    total_queries = len(ground_truth)
    if total_queries == 0:
        return {k: 0.0 for k in top_k}

    return {k: recall_counts[k] / total_queries for k in top_k}


def build_ground_truth_mapping(
    caption_counts: list[int],
    start_image_idx: int = 0,
    start_text_idx: int = 0,
) -> tuple[dict[int, set[int]], dict[int, set[int]]]:
    """Build ground truth mappings for text-to-image and image-to-text retrieval.

    For datasets like COCO where each image has multiple captions, this function
    builds bidirectional mappings between text indices and image indices.

    Args:
        caption_counts: List of caption counts per image.
            E.g., [5, 5, 5] means 3 images with 5 captions each.
        start_image_idx: Starting index for images (for distributed accumulation).
        start_text_idx: Starting index for texts (for distributed accumulation).

    Returns:
        Tuple of (text_to_image, image_to_text) mappings.
        - text_to_image: Maps text index to set of valid image indices.
        - image_to_text: Maps image index to set of valid text indices.

    Example:
        >>> caption_counts = [5, 5]  # 2 images, 5 captions each
        >>> t2i, i2t = build_ground_truth_mapping(caption_counts)
        >>> print(t2i)  # {0: {0}, 1: {0}, ..., 5: {1}, ...}
        >>> print(i2t)  # {0: {0,1,2,3,4}, 1: {5,6,7,8,9}}
    """
    text_to_image: dict[int, set[int]] = {}
    image_to_text: dict[int, set[int]] = defaultdict(set)

    text_idx = start_text_idx
    for image_idx_offset, num_captions in enumerate(caption_counts):
        image_idx = start_image_idx + image_idx_offset

        for _ in range(num_captions):
            text_to_image[text_idx] = {image_idx}
            image_to_text[image_idx].add(text_idx)
            text_idx += 1

    return text_to_image, dict(image_to_text)


__all__ = [
    "calculate_recall_at_k",
    "build_ground_truth_mapping",
]
