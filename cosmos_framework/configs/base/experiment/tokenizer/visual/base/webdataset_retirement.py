# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Fail-closed entry-point guard for retired tokenizer WebDataset recipes."""

from __future__ import annotations

from typing import NoReturn

LANCE_UNIFIED_REPLACEMENT = "<internal Lance recipe>"


def raise_retired_webdataset_training_config(config_name: str) -> NoReturn:
    """Reject direct training through a historical unified WebDataset recipe."""
    raise RuntimeError(
        f"Tokenizer training config {config_name!r} is retired because it uses WebDataset terminals; "
        f"use {LANCE_UNIFIED_REPLACEMENT!r} instead."
    )


__all__ = ["LANCE_UNIFIED_REPLACEMENT", "raise_retired_webdataset_training_config"]
