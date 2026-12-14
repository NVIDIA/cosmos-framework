# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""LiDAR range-map tokenizer."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from cosmos_framework.runtime.manifests.lidar_tokenizer_v1 import LidarTokenizerV1Interface
__all__ = [
    "LidarTokenizerV1Interface",  # noqa: F822 - lazily exported by __getattr__ below
]


def __getattr__(name: str) -> Any:
    if name == "LidarTokenizerV1Interface":
        from cosmos_framework.runtime.manifests.lidar_tokenizer_v1 import (
            LidarTokenizerV1Interface,
        )

        return LidarTokenizerV1Interface
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
