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
