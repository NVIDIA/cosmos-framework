# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Shared cache path handling for tokenizer datasets."""

from __future__ import annotations

import os


def resolve_tokenizer_cache_dir(subdirectory: str, default: str) -> str:
    """Resolve a dataset cache beneath TOKENIZER_CACHE_DIR when configured."""
    cache_root = os.environ.get("TOKENIZER_CACHE_DIR")
    if cache_root:
        return os.path.join(cache_root, subdirectory)
    return default


__all__ = ["resolve_tokenizer_cache_dir"]
