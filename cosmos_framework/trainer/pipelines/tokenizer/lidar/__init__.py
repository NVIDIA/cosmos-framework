# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# -----------------------------------------------------------------------------

"""LiDAR TransformerVAE training stack (finetune / from-scratch)."""

from __future__ import annotations

from typing import Any

__all__ = ["LidarTokenizerModel", "LidarVAELoss", "LidarRangeMapDataset"]


def __getattr__(name: str) -> Any:
    if name == "LidarTokenizerModel":
        from cosmos_framework.trainer.pipelines.tokenizer.lidar.pipeline import (
            LidarTokenizerPipeline as LidarTokenizerModel,
        )

        return LidarTokenizerModel
    if name == "LidarVAELoss":
        from cosmos_framework.trainer.pipelines.tokenizer.lidar.loss import LidarVAELoss

        return LidarVAELoss
    if name == "LidarRangeMapDataset":
        from cosmos_framework.data.tokenizer.lidar.dataset import LidarRangeMapDataset

        return LidarRangeMapDataset
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
