# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Evaluation metrics and visualization tools.

This module contains:
    - metric: Standalone evaluation helpers (PSNR, FID, etc.)
    - tokenbench_metrics: Shared TokenBench metric helpers
    - imagenet_utils: ImageNet class names and templates for zero-shot evaluation
    - retrieval_utils: Image-text retrieval metrics (R@K)
    - offline: Offline evaluation CLI/runtime for tokenizer checkpoints
"""

from cosmos_framework.evaluation.tokenizer.visual.imagenet_utils import (
    imagenet_classes,
    imagenet_templates,
)
from cosmos_framework.evaluation.tokenizer.visual.metric import (
    FIDComputer,
    compute_codebook_usage,
    compute_imagenet_accuracy,
    compute_psnr,
)
from cosmos_framework.evaluation.tokenizer.visual.retrieval_utils import (
    build_ground_truth_mapping,
    calculate_recall_at_k,
)

__all__ = [
    # Metrics
    "compute_psnr",
    "compute_imagenet_accuracy",
    "compute_codebook_usage",
    "FIDComputer",
    # ImageNet utilities
    "imagenet_classes",
    "imagenet_templates",
    # Retrieval utilities
    "calculate_recall_at_k",
    "build_ground_truth_mapping",
]
