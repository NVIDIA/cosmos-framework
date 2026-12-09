# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# -----------------------------------------------------------------------------

"""Radar TransformerVAE training stack."""

from __future__ import annotations

from typing import Any

__all__ = ["RadarTokenizerModel", "RadarVAELoss", "RadarBevDataset"]


def __getattr__(name: str) -> Any:
    if name == "RadarTokenizerModel":
        from cosmos_framework.trainer.pipelines.tokenizer.radar.pipeline import (
            RadarTokenizerPipeline as RadarTokenizerModel,
        )

        return RadarTokenizerModel
    if name == "RadarVAELoss":
        from cosmos_framework.trainer.pipelines.tokenizer.radar.loss import RadarVAELoss

        return RadarVAELoss
    if name == "RadarBevDataset":
        from cosmos_framework.data.tokenizer.radar.dataset import RadarBevDataset

        return RadarBevDataset
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
