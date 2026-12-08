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
