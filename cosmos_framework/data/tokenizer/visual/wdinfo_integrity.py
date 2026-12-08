# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Content-integrity helpers for frozen tokenizer wdinfo manifests."""

from __future__ import annotations

import hashlib
import json
from typing import Any

WDINFO_CONTENT_SHA256_BY_PATH_OPT = "wdinfo_content_sha256_by_path"
WDINFO_LEGACY_AVERAGE_TAR_COUNTS_SHA256_BY_PATH_OPT = "wdinfo_legacy_average_tar_counts_sha256_by_path"


def canonical_wdinfo_sha256(payload: Any) -> str:
    """Hash the semantic JSON payload independently of whitespace or key order."""
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


__all__ = [
    "WDINFO_CONTENT_SHA256_BY_PATH_OPT",
    "WDINFO_LEGACY_AVERAGE_TAR_COUNTS_SHA256_BY_PATH_OPT",
    "canonical_wdinfo_sha256",
]
