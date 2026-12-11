# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Writes small latent caches in the ``data.FORMAT`` layout (used by the tests and the local dry run)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from cosmos_framework.evaluation.tokenizer.radar.dit_proxy.data import FORMAT


def write_cache(
    root: Path, splits: list[str], scans: int, shape: tuple[int, int, int], seed: int = 0, rho: float = 0.9
) -> Path:
    """One clip per entry of ``splits``: an AR(1) latent sequence ``z_{t+1} = rho z_t + sqrt(1-rho^2) e``."""
    rng = np.random.default_rng(seed)
    (root / "latents").mkdir(parents=True)
    records = []
    for i, split in enumerate(splits):
        z = np.empty((scans, *shape), np.float32)
        z[0] = rng.standard_normal(shape)
        for t in range(1, scans):
            z[t] = rho * z[t - 1] + np.sqrt(1 - rho**2) * rng.standard_normal(shape)
        name = f"clip-{i:03d}"
        np.save(root / "latents" / f"{name}.npy", z.astype(np.float16))
        records.append(
            {
                "clip": name,
                "drive": f"drive-{i}",
                "split": split,
                "file": f"latents/{name}.npy",
                "start_index": 0,
                "scan_ids": list(range(scans)),
                "doppler_ambiguity": [21.5, 19.0, 24.5] * (scans // 3) + [21.5] * (scans % 3),
                "ego_speed_mps": [10.0] * scans,
            }
        )
    manifest = {"format": FORMAT, "latent_shape": list(shape), "clips": records, "candidate": {"name": "synthetic"}}
    (root / "manifest.json").write_text(json.dumps(manifest))
    return root
