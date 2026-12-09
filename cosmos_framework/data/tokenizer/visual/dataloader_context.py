# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Shared multiprocessing-context selection for tokenizer dataloaders."""

from __future__ import annotations

import multiprocessing as mp
import os


def resolve_dataloader_multiprocessing_context(num_workers: int) -> str | None:
    """Return the configured multiprocessing context for tokenizer dataloaders."""
    if num_workers <= 0:
        return None

    requested_context = os.environ.get("TOKENIZER_DATALOADER_MULTIPROCESSING_CONTEXT", "fork").strip()
    if requested_context in {"", "default", "none"}:
        return None

    if requested_context not in mp.get_all_start_methods():
        raise ValueError(
            f"Unsupported TOKENIZER_DATALOADER_MULTIPROCESSING_CONTEXT={requested_context!r}; "
            f"available methods are {mp.get_all_start_methods()}."
        )
    return requested_context
