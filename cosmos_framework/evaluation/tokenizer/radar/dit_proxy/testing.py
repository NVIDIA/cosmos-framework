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
