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

"""Per-channel PSNR/SSIM on native grids, whole-grid and at reference-occupied cells.

Inputs are single-channel ``[H, W]`` images already mapped to ``[0, 1]``. The
whole-grid scores are dominated by empty background, so they are reported next
to an empty-prediction baseline and never replace occupancy or native KPIs.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from skimage.metrics import structural_similarity

SSIM_OPTIONS = {
    "data_range": 1.0,
    "gaussian_weights": True,
    "sigma": 1.5,
    "use_sample_covariance": False,
    "K1": 0.01,
    "K2": 0.03,
    "full": True,
}
# SSIM-map values within this many pixels of the image edge are excluded.
SSIM_BORDER = 5


def image_frame_stats(reference: ArrayLike, prediction: ArrayLike, occupied: ArrayLike) -> dict[str, float | int]:
    """Additive sums for one channel of one scan; pool with ``summarize_image``."""
    reference = np.asarray(reference, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    occupied = np.asarray(occupied, dtype=bool)
    if reference.shape != prediction.shape or reference.shape != occupied.shape or reference.ndim != 2:
        raise ValueError("Expected aligned 2-D reference, prediction and occupancy arrays")
    error = np.square(reference - prediction)
    score, score_map = structural_similarity(reference, prediction, **SSIM_OPTIONS)
    centres = occupied.copy()
    centres[:SSIM_BORDER] = False
    centres[-SSIM_BORDER:] = False
    centres[:, :SSIM_BORDER] = False
    centres[:, -SSIM_BORDER:] = False
    return {
        "squared_error_sum": float(error.sum()),
        "cell_count": int(error.size),
        "occupied_squared_error_sum": float(error[occupied].sum()),
        "occupied_count": int(occupied.sum()),
        "ssim_full_grid": float(score),
        "ssim_at_reference_occupied_centres_sum": float(score_map[centres].sum()),
        "ssim_at_reference_occupied_centres_count": int(centres.sum()),
    }


def psnr_db(mse: float) -> float | None:
    """PSNR for unit data range; ``None`` for a perfect reconstruction."""
    return -10 * math.log10(mse) if mse else None


def summarize_image(rows: list[dict[str, Any]]) -> dict[str, float | None]:
    """Pool per-scan sums: MSE/PSNR over all cells, SSIM averaged over scans."""
    cells = sum(row["cell_count"] for row in rows)
    occupied = sum(row["occupied_count"] for row in rows)
    centres = sum(row["ssim_at_reference_occupied_centres_count"] for row in rows)
    mse = sum(row["squared_error_sum"] for row in rows) / cells if cells else None
    occupied_mse = sum(row["occupied_squared_error_sum"] for row in rows) / occupied if occupied else None
    return {
        "mse_full_grid": mse,
        "psnr_full_grid_db": None if mse is None else psnr_db(mse),
        "mse_reference_occupied_cells": occupied_mse,
        "psnr_reference_occupied_cells_db": None if occupied_mse is None else psnr_db(occupied_mse),
        "ssim_full_grid_mean_over_scans": float(np.mean([row["ssim_full_grid"] for row in rows])) if rows else None,
        "ssim_at_reference_occupied_centres": (
            sum(row["ssim_at_reference_occupied_centres_sum"] for row in rows) / centres if centres else None
        ),
    }


def unit_range(channel: NDArray[np.floating], signed: bool) -> NDArray[np.float64]:
    """Map a ``[-1, 1]`` data channel (``signed``) or a ``[0, 1]`` mask to ``[0, 1]``."""
    channel = np.asarray(channel, dtype=np.float64)
    return (channel + 1) / 2 if signed else channel
