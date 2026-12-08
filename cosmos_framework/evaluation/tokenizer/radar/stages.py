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

"""Loss attribution between raw detections, the input grid, and the reconstruction.

Rasterization drops detections outside the grid (cropping) and keeps one
detection per cell (collisions, strongest RCS wins). ``raster_accounting``
reproduces that bookkeeping from per-detection cell indices so the losses are
counted, and ``traced_errors`` follows each surviving detection to its own cell
so quantization and reconstruction errors are measured without re-matching.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from cosmos_framework.evaluation.tokenizer.radar.stats import ratio, wrap_signed

TRACED_ATTRIBUTES = ("position_m", "range_m", "azimuth_deg", "elevation_deg", "doppler_mps", "snr_db", "rcs_dbsm")


def polar_to_xyz(range_m: ArrayLike, azimuth_rad: ArrayLike, elevation_rad: ArrayLike) -> NDArray[np.float64]:
    """Sensor-frame ``[N, 3]`` x-forward, y-left, z-up coordinates."""
    distance, azimuth, elevation = (np.asarray(value) for value in (range_m, azimuth_rad, elevation_rad))
    horizontal = distance * np.cos(elevation)
    return np.stack([horizontal * np.cos(azimuth), horizontal * np.sin(azimuth), distance * np.sin(elevation)], axis=1)


def collision_winners(cell_index: ArrayLike, rcs: ArrayLike) -> NDArray[np.int64]:
    """Index of the detection kept in each occupied cell: strongest RCS, last on ties.

    Matches a rasterizer that writes detections in stable ascending-RCS order,
    so the last write of the strongest detection survives.
    """
    cell_index = np.asarray(cell_index)
    order = np.argsort(np.asarray(rcs), kind="stable")
    _, reverse_first = np.unique(cell_index[order][::-1], return_index=True)
    return order[len(order) - 1 - reverse_first].astype(np.int64)


def raster_accounting(
    cell_index: ArrayLike,
    in_grid: ArrayLike,
    rcs: ArrayLike,
    velocity_mps: ArrayLike,
    ambiguity_mps: float,
    crop_reasons: dict[str, ArrayLike] | None = None,
    collision_doppler_tolerance_mps: float = 0.3,
) -> tuple[dict[str, int], NDArray[np.int64]]:
    """Count crop and collision losses for one scan; return counts and winner indices.

    ``cell_index`` is a flat cell id per detection (ignored where ``in_grid`` is
    false). A collision cell whose detections disagree in wrapped Doppler by more
    than ``collision_doppler_tolerance_mps`` is counted separately, since the
    single surviving value cannot represent both motions.
    """
    in_grid = np.asarray(in_grid, dtype=bool)
    eligible = np.flatnonzero(in_grid)
    packed = np.asarray(cell_index)[eligible]
    winners = eligible[collision_winners(packed, np.asarray(rcs)[eligible])]
    cells, multiplicity = np.unique(packed, return_counts=True)
    velocity = np.asarray(velocity_mps, dtype=np.float64)[eligible]
    conflicting = 0
    for cell in cells[multiplicity > 1]:
        values = velocity[packed == cell]
        if (
            np.abs(wrap_signed(values[:, None] - values[None, :], ambiguity_mps)).max()
            > collision_doppler_tolerance_mps
        ):
            conflicting += 1
    counts = {
        "raw": len(in_grid),
        "in_bounds": len(eligible),
        "cropped": len(in_grid) - len(eligible),
        **{name: int(np.asarray(mask, dtype=bool).sum()) for name, mask in (crop_reasons or {}).items()},
        "collision_lost": len(eligible) - len(winners),
        "collision_cells": int((multiplicity > 1).sum()),
        "doppler_conflict_collision_cells": conflicting,
        "grid": len(winners),
    }
    return counts, winners


def accounting_rates(counts: dict[str, int]) -> dict[str, float | None]:
    """Fractions of raw-to-grid loss from pooled ``raster_accounting`` counts."""
    return {
        "crop_fraction_of_raw": ratio(counts["cropped"], counts["raw"]),
        "collision_fraction_of_in_bounds": ratio(counts["collision_lost"], counts["in_bounds"]),
        "raw_to_grid_count_retention": ratio(counts["grid"], counts["raw"]),
    }


def traced_errors(
    reference: dict[str, ArrayLike], prediction: dict[str, ArrayLike], ambiguity_mps: ArrayLike
) -> dict[str, NDArray[np.float64]]:
    """Signed per-detection errors between two aligned attribute sets.

    Each dict has ``xyz_m`` ``[N,3]``, ``range_m``, ``azimuth_deg``,
    ``elevation_deg``, ``velocity_mps``, ``snr_db`` and ``rcs_dbsm``. Position
    error is the Euclidean xyz distance; azimuth and Doppler wrap.
    """
    errors = {
        "position_m": np.linalg.norm(
            np.asarray(prediction["xyz_m"], dtype=np.float64) - np.asarray(reference["xyz_m"], dtype=np.float64),
            axis=1,
        ).reshape(-1)
    }
    for name in ("range_m", "elevation_deg", "snr_db", "rcs_dbsm"):
        errors[name] = np.asarray(prediction[name], dtype=np.float64) - np.asarray(reference[name], dtype=np.float64)
    errors["azimuth_deg"] = wrap_signed(
        np.asarray(prediction["azimuth_deg"], dtype=np.float64) - np.asarray(reference["azimuth_deg"], np.float64),
        360.0,
    )
    errors["doppler_mps"] = wrap_signed(
        np.asarray(prediction["velocity_mps"], dtype=np.float64) - np.asarray(reference["velocity_mps"], np.float64),
        ambiguity_mps,
    )
    return {name: errors[name] for name in TRACED_ATTRIBUTES}


def stage_summary(counts: dict[str, Any]) -> dict[str, Any]:
    """Exact-cell lineage fractions from pooled accounting plus occupancy counts."""
    return {
        **accounting_rates(counts),
        "grid_to_reconstruction_cell_recall": ratio(counts["exact_tp"], counts["grid"]),
        "raw_to_reconstruction_retained_fraction": ratio(counts["exact_tp"], counts["raw"]),
        "in_bounds_raw_to_reconstruction_retained_fraction": ratio(counts["exact_tp"], counts["in_bounds"]),
    }
