# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Metric configuration definitions.

This module provides configurations for tokenizer evaluation metrics.
"""

from cosmos_framework.configs.core import LazyCall as L
from cosmos_framework.evaluation.tokenizer.visual.reconstruction_metrics import TokenizerMetric

# Default metric configuration
DefaultMetricConfig = L(TokenizerMetric)(
    compute_psnr=True,
    compute_ssim=True,
    compute_code_usage=False,
)
