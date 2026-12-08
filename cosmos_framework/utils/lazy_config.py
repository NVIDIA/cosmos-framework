# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Compatibility import for repository-maintained public callers."""

from cosmos_framework.configs.core import PLACEHOLDER, LazyCall, LazyDict, instantiate, lazy_call
from cosmos_framework.configs.core.flags import TRAINING

__all__ = ["PLACEHOLDER", "LazyCall", "LazyDict", "instantiate", "lazy_call"]
if TRAINING:
    from cosmos_framework.configs.core.lazy import LazyConfig as LazyConfig

    __all__.append("LazyConfig")
