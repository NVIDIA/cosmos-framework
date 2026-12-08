# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Perceptual loss implementations.

This module provides:
    - LPIPS: Learned Perceptual Image Patch Similarity
    - GramMatrixLoss: Style loss using Gram matrices
    - I3DVideoFeatureLoss: Video Gram and feature loss using I3D activations
"""

from cosmos_framework.trainer.pipelines.tokenizer.visual.losses.perceptuals.clip import (
    load_clip_vision_model_with_activations,
)
from cosmos_framework.trainer.pipelines.tokenizer.visual.losses.perceptuals.gram import GramMatrixLoss
from cosmos_framework.trainer.pipelines.tokenizer.visual.losses.perceptuals.lpips import LPIPS
from cosmos_framework.trainer.pipelines.tokenizer.visual.losses.perceptuals.video_i3d import (
    I3DVideoFeatureLoss,
)

__all__ = [
    "LPIPS",
    "load_clip_vision_model_with_activations",
    "GramMatrixLoss",
    "I3DVideoFeatureLoss",
]
