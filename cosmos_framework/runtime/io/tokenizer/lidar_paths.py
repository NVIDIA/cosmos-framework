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

"""Object-store URI and credential helpers for the LiDAR tokenizer."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from cosmos_framework.configs.base.defaults.tokenizer_assets import DEFAULT_S3_ROOT

# Training and evaluation asset locations (RF-024T P2); their sibling constants live in
# configs/base/defaults/tokenizer_assets.py beside DEFAULT_S3_ROOT.
# V1.2: V1.1's 5--100 m span and 1800 azimuth bins, circular padded to a 1808
# canvas so 16 divides it, at symmetric 16x16 compression and trained on the
# LiDARGen objective. Like V1.1's, the checkpoint embeds its latent statistics.
#
# This is the trained iterate at 30k of ``lidar_v1p2_r105_b1800``'s learning
# rate 1e-5 continuation, which warm started from the same recipe's 60k iterate
# and beats it on every metric on all 94 clips of the MADS-94 benchmark
# (``evaluation/run_benchmark.py``): 0.172 m mean and 0.026 m median range
# error against 0.190 m and 0.042 m. The trained iterate is published rather
# than the power-EMA average, which wins the range metrics by under a
# millimetre and loses validity IoU on 85 of 94 clips. The predecessor stays at
# ``iter_000060000.pt`` beside this file.
R105_B1800_V1P2_CHECKPOINT = f"{DEFAULT_S3_ROOT}/tokenizer/v1p2/checkpoints/iter_000030000.pt"

DEFAULT_DATA_ROOT = f"{DEFAULT_S3_ROOT}/data"

DEFAULT_CREDENTIAL_PATH = "credentials/gcp_checkpoint.secret"

# the internal repository repo root: .../tokenizers/lidar/paths.py -> parents[5]
# Moved under the shadow runtime: parents[8] names the same directory source parents[5] did.
_REPO_ROOT = Path(__file__).resolve().parents[7]


# =============================================================================
# Path / credential helpers
# =============================================================================


def is_remote_uri(path: str | Path) -> bool:
    """Return True when ``path`` is an object-store URI (e.g. ``s3://...``)."""
    return "://" in str(path)


def resolve_credential_path(credential_path: str | None = None) -> str | None:
    """Resolve the object-store credential file, honoring env overrides.

    Lookup order:
      1. ``LIDAR_TOKENIZER_CREDENTIAL_PATH``
      2. explicit ``credential_path`` argument
      3. ``DEFAULT_CREDENTIAL_PATH`` (repo-relative or cwd-relative)
    """
    path = os.environ.get("LIDAR_TOKENIZER_CREDENTIAL_PATH") or credential_path or DEFAULT_CREDENTIAL_PATH
    resolved = Path(path).expanduser()
    if resolved.is_file():
        return str(resolved)

    repo_relative = _REPO_ROOT / resolved
    return str(repo_relative) if repo_relative.is_file() else None


def s3_backend_args(credential_path: str | None = None) -> dict[str, Any] | None:
    """Build ``easy_io`` backend args for GCS/S3 LiDAR assets."""
    resolved = resolve_credential_path(credential_path)
    if resolved is None:
        return None

    return {
        "backend": "s3",
        "path_mapping": None,
        "s3_credential_path": resolved,
    }
