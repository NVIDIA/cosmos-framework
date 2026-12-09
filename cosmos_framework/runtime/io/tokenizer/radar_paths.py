# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# -----------------------------------------------------------------------------

"""Canonical S3 / local asset paths for the radar tokenizer."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from cosmos_framework.runtime.io.tokenizer.lidar_paths import is_remote_uri

DEFAULT_DATA_ROOT = (
    os.environ.get("RADAR_TOKENIZER_DATA_ROOT") or "s3://path/to/radar_processed"
)
# PBSS ``datasets`` bucket (pdx.s8k.io / team-cosmos-benchmark). GCS
# ``gcp_training.secret`` is a different store and returns 403 here.
DEFAULT_CREDENTIAL_PATH = "credentials/path/to/credentials.secret"

# =============================================================================
# Published asset locations
# =============================================================================

# Published checkpoints sit beside the LiDAR tokenizer's, on the GCS checkpoint
# store -- which is neither of the stores ``DEFAULT_CREDENTIAL_PATH`` reaches.
# Reading a checkpoint therefore needs ``DEFAULT_CHECKPOINT_CREDENTIAL_PATH``,
# not the data credential; on a cluster job the recipe supplies the equivalent
# through ``${job.cluster.object_store_credential_pretrained}``.
DEFAULT_S3_ROOT = os.environ.get("RADAR_TOKENIZER_S3_ROOT") or "s3://path/to/checkpoints/radar"
DEFAULT_CHECKPOINT_CREDENTIAL_PATH = "credentials/path/to/credentials.secret"

# V0: the first published radar tokenizer. 16x16 spatial compression with no
# temporal compression over the native 1024x1024 ARS 620 grid, 128 latent
# channels, trained on the 80/20 radar/HD-map mixture in bfloat16 with the
# focal+Dice validity loss and gradient weight 0.1.
#
# This is the trained iterate at 10k of
# ``radar_transformer_vae_0916_p0_16n_b1_vis100_emafix_bf16_fdice_g01_r80_full``,
# published rather than the power-EMA average to match the LiDAR V1.2 choice.
# The EMA weights stay in the training checkpoint, so the two can be compared
# later without re-training. Like the LiDAR checkpoints this file embeds its
# per-channel latent statistics, so no separate stats file is needed.
V0_CHECKPOINT = f"{DEFAULT_S3_ROOT}/tokenizer/v0/checkpoints/iter_000010000.pt"

# V1: the same recipe as V0 with one extra encoder/decoder stage, so spatial
# compression is 32x32 (a 32x32 latent on the 1024x1024 grid, a quarter of
# V0's tokens). Head counts double on the added stage to keep head_dim at 128.
#
# This is the trained iterate at 10k of
# ``radar_transformer_vae_0917_c32_16n_b1_vis100_ema_bf16_fdice_g01_r80_hd128``,
# published rather than the power-EMA average, matching V0 and LiDAR V1.2.
V1_CHECKPOINT = f"{DEFAULT_S3_ROOT}/tokenizer/v1/checkpoints/iter_000010000.pt"

# v8: the V1 5-stage 32x trunk with the Doppler-ambiguity A channel (phase_plus_a, 7 network channels), trained
# without the duplicated first scan, with latent noise 0.2, balanced focal + hard-example losses, sensor-time data
# and held-out drives excluded (``configs/experiment/release_recipes.py``, recipe "v8"). This is the RAW trained
# network (the weights as trained, not their power-EMA average) at tokenizer 40k of the same production run
# (``smurray_r12prod_prodv8_16n_30k_20261026``, resumed as ``_r13``); it embeds its pooled float32 latent statistics,
# which the DiT uses. From tokenizer 32k that run trained with compiled norm / FFN / attention kernels on 8 nodes
# (same recipe, numerics not bit-identical), so tokenizer 40k is partly trained on the compiled code.
# Chosen on held-out DiT evidence: DiTs trained for 10k steps on each candidate generated the same 383 held-out clips
# with the same seeds, compared clip by clip; tokenizer 40k RAW scored highest, ahead of the previous pointer
# (tokenizer 30k RAW) and of tokenizer 50k RAW. Beside it: ``iter_000040000_raw_latent_stats.json`` (per-role
# statistics, opt-in in the DiT), ``iter_000040000_raw_training-config.yaml``,
# ``iter_000040000_raw_extraction-report.json`` and ``iter_000040000_raw_SHA256SUMS``. The previous pointers
# (tokenizer 30k RAW ``iter_000030000_raw.pt``, tokenizer 10k power-EMA ``iter_000010000_ema.pt``, each with its
# side files) stay published in the same folder.
V8_CHECKPOINT = f"{DEFAULT_S3_ROOT}/tokenizer/v8/checkpoints/iter_000040000_raw.pt"

# projects/cosmos3/tokenizer/radar_tokenizer/paths.py -> five components up is
# the repository root, which is where ``credentials/`` lives.
# Moved under the shadow runtime: parents[7] names the same directory source parents[4] did.
_REPO_ROOT = Path(__file__).resolve().parents[4]


def resolve_credential_path(credential_path: str | None = None) -> str | None:
    """Resolve the object-store credential file, honoring env overrides.

    Lookup order:
      1. ``RADAR_TOKENIZER_CREDENTIAL_PATH``
      2. explicit ``credential_path`` argument
      3. ``DEFAULT_CREDENTIAL_PATH`` (repo-relative or cwd-relative)
    """
    path = os.environ.get("RADAR_TOKENIZER_CREDENTIAL_PATH") or credential_path or DEFAULT_CREDENTIAL_PATH
    resolved = Path(path).expanduser()
    if resolved.is_file():
        return str(resolved)
    repo_relative = _REPO_ROOT / resolved
    return str(repo_relative) if repo_relative.is_file() else None


def s3_backend_args(credential_path: str | None = None) -> dict[str, Any] | None:
    """Build ``easy_io`` backend args for radar_bev object-store assets."""
    resolved = resolve_credential_path(credential_path)
    if resolved is None:
        return None
    return {
        "backend": "s3",
        "path_mapping": None,
        "s3_credential_path": resolved,
    }


__all__ = [
    "DEFAULT_CHECKPOINT_CREDENTIAL_PATH",
    "DEFAULT_CREDENTIAL_PATH",
    "DEFAULT_DATA_ROOT",
    "DEFAULT_S3_ROOT",
    "V0_CHECKPOINT",
    "V1_CHECKPOINT",
    "V8_CHECKPOINT",
    "is_remote_uri",
    "resolve_credential_path",
    "s3_backend_args",
]
