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
