# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# -----------------------------------------------------------------------------

"""Polar radar/map canvas: 6 channels on the single ARS 620 grid."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Manifest key for the one radar stream this tokenizer reads. Kept as a named
# sensor rather than flattened to the tar root so the corner and side radars on
# the same rig can be added later without a format break.
SENSOR_KEY = "front_radar_ars620"

# Channel layout matches ``projects/cosmos3/cosmos3/docs/radar_preprocessing.md``.
ELEVATION, RADIOMETRIC_A, RADIOMETRIC_B, SIN_PHASE, COS_PHASE, MASK = range(6)
NUM_CHANNELS = 6
CHANNEL_NAMES = (
    "geometric_elevation",
    "radiometric_snr | semantic_class_1",
    "radiometric_rcs | semantic_class_2",
    "kinematic_radial_velocity_sin_phase",
    "kinematic_radial_velocity_cos_phase",
    "occupancy_mask",
)
DATA_CHANNELS = (ELEVATION, RADIOMETRIC_A, RADIOMETRIC_B, SIN_PHASE, COS_PHASE)

GRID_ALIGN = 16
# Grid extent for the ARS 620's single combined look. The sensor sweeps the
# chirp start frequency (Continental's Chirped Chirp Configuration) so near and
# far returns separate out of one burst, giving one detection list per 50 ms
# cycle and therefore one raster per cycle. The near/wide + far/narrow split
# this file used to carry belonged to the older Hyperion 8 radar, which
# time-interleaved two scans ~41 ms apart.
#
# The raw rasterizer imports these bounds directly, making this module the
# single source of truth for both preprocessing and tokenizer input.
RANGE_MAX_M = 256.0
AZIMUTH_MAX_DEG = 60.0


@dataclass(frozen=True, slots=True)
class Grid:
    """The raster shape of one ARS 620 cycle."""

    range_bins: int
    azimuth_cols: int
    range_span_m: float
    azimuth_span_deg: float


# 1024 x 1024 puts a cell at 0.25 m x 0.1171875 deg, matching the rasterizer's
# ``GRID``. This is the native input resolution: the tokenizer never resamples.
GRID = Grid(
    range_bins=1024,
    azimuth_cols=1024,
    range_span_m=RANGE_MAX_M,
    azimuth_span_deg=AZIMUTH_MAX_DEG,
)
assert GRID.range_bins % GRID_ALIGN == 0 and GRID.azimuth_cols % GRID_ALIGN == 0

DEFAULT_INPUT_RESOLUTION = (GRID.range_bins, GRID.azimuth_cols)


def azimuth_column(azimuth_deg: np.ndarray) -> np.ndarray:
    """Fractional column index for an azimuth, in degrees.

    The sensor frame is y-left, so positive azimuth points left. Columns run
    left to right across the image, which means the mapping has to *decrease*
    with azimuth: column 0 is the left edge of the field of view and the last
    column is the right edge. Increasing the column with azimuth instead would
    put the vehicle's right-hand side on the left of every raster, mirroring
    the scene against the camera and the top-down views.
    """
    return (GRID.azimuth_span_deg - azimuth_deg) / (2.0 * GRID.azimuth_span_deg) * GRID.azimuth_cols


def cell_of(distance: np.ndarray, azimuth_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Grid row, column, and an in-bounds mask for polar coordinates."""
    row = np.floor(distance / GRID.range_span_m * GRID.range_bins).astype(np.int64)
    col = np.floor(azimuth_column(azimuth_deg)).astype(np.int64)
    angular_inside = np.isfinite(azimuth_deg) & (np.abs(azimuth_deg) <= GRID.azimuth_span_deg)
    col = np.clip(col, 0, GRID.azimuth_cols - 1)
    inside = np.isfinite(distance) & (row >= 0) & (row < GRID.range_bins) & angular_inside
    return row, col, inside


_CELL_CENTRES_CACHE: dict[str, tuple[np.ndarray, np.ndarray]] = {}


def cell_centres() -> tuple[np.ndarray, np.ndarray]:
    """Range (metres) and azimuth (radians) at the centre of every cell.

    Column 0 is the left edge of the field of view (+azimuth, +y). Row 0 is the
    nearest range bin. Inverse of :func:`azimuth_column`.
    """
    cached = _CELL_CENTRES_CACHE.get(SENSOR_KEY)
    if cached is not None:
        return cached
    ranges = (np.arange(GRID.range_bins) + 0.5) / GRID.range_bins * GRID.range_span_m
    azimuths = np.radians(
        GRID.azimuth_span_deg - (np.arange(GRID.azimuth_cols) + 0.5) / GRID.azimuth_cols * 2.0 * GRID.azimuth_span_deg
    )
    packed = (ranges, azimuths)
    _CELL_CENTRES_CACHE[SENSOR_KEY] = packed
    return packed


def empty_grid() -> np.ndarray:
    """An all-empty grid: every channel 0, including the occupancy mask.

    The single definition of the vacant cell, for writers and readers alike. It
    matters that vacant occupancy is 0 rather than -1: the rasterizer selects
    cells to store with ``mask > 0``, so only the value a reader sees for a cell
    that was never painted depends on this, and a second convention would hand
    anyone unpacking a tar a different tensor than the trainer gets.
    """
    return np.zeros((NUM_CHANNELS, GRID.range_bins, GRID.azimuth_cols), dtype=np.float32)


def unpack_occupied(
    row: np.ndarray,
    col: np.ndarray,
    values: np.ndarray,
    *,
    range_bins: int,
    azimuth_cols: int,
) -> np.ndarray:
    """Rebuild a dense ``[6,H,W]`` grid from packed occupied cells.

    The shape comes from the npz rather than ``GRID`` so a tar written before a
    grid change still unpacks to whatever it actually holds.
    """
    grid = np.zeros((NUM_CHANNELS, int(range_bins), int(azimuth_cols)), dtype=np.float32)
    row = np.asarray(row, dtype=np.int64)
    col = np.asarray(col, dtype=np.int64)
    if row.ndim != 1 or col.ndim != 1:
        raise ValueError(f"packed row/col must be one-dimensional, got {row.shape} and {col.shape}")
    if row.shape != col.shape:
        raise ValueError(f"packed row/col lengths differ: {row.shape[0]} and {col.shape[0]}")
    packed = np.asarray(values, dtype=np.float32)
    if packed.ndim != 2 or packed.shape != (row.shape[0], NUM_CHANNELS):
        raise ValueError(f"packed values must be [N,{NUM_CHANNELS}], got {tuple(packed.shape)}")
    if row.size == 0:
        return grid
    if np.any(row < 0) or np.any(row >= range_bins) or np.any(col < 0) or np.any(col >= azimuth_cols):
        raise ValueError(f"packed row/col lies outside grid {(range_bins, azimuth_cols)}")
    if not np.all(np.isfinite(packed)):
        raise ValueError("packed values must be finite")
    grid[:, row, col] = packed.T
    return grid
