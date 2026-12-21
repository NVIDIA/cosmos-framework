# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Pandar128 beam calibration and lossless 0.2-degree azimuth packing."""

import numpy as np

# The finest nominal P128 firing interval is 0.1° (Pandar128E3X manual §4.4).
# Allow twice the nominal two firings per 0.2° cell for encoder jitter at bin boundaries.
_MAX_FIRINGS_PER_CELL = 4


def validate_sweep_encoder(encoder: np.ndarray) -> None:
    """Check the wire angles of one revolution in acquisition order."""
    if encoder.ndim != 1 or not encoder.size or not np.issubdtype(encoder.dtype, np.integer):
        raise ValueError("Expected one integer P128 encoder angle per packet")
    if np.any(encoder < 0) or np.any(encoder >= 36000) or np.any(encoder[1:] <= encoder[:-1]):
        raise ValueError("P128 encoder angles must increase strictly within one revolution (0–35999 centidegrees)")


def beam_angles_mdeg(calibration: bytes) -> np.ndarray:
    encoded = np.frombuffer(calibration, "<f4").reshape(2, 128)
    angles = encoded.astype(np.float64) * 1000
    integer = np.rint(angles)
    # Recover millidegrees only when they round-trip to the actual recorded calibration word.
    return np.where((integer / 1000).astype("<f4") == encoded, integer, angles)


def firing_cells(
    encoder: np.ndarray, offsets: np.ndarray, fired: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Locate fired packets and check native-cell occupancy before publishing or allocating slots."""
    validate_sweep_encoder(encoder)
    if fired.shape != (128, len(encoder)):
        raise ValueError("Expected 128 P128 rings and one encoder angle per packet")
    ring, packet = np.nonzero(fired)
    bearing = (encoder[packet].astype(np.int32) * 10 + offsets[ring]) % 360_000
    cell = ring * 1800 + (bearing // 200).astype(np.intp)
    counts = np.bincount(cell, minlength=128 * 1800)
    max_slots = int(counts.max())
    if max_slots > _MAX_FIRINGS_PER_CELL:
        raise ValueError(f"P128 cell contains {max_slots} firings, exceeding the limit of {_MAX_FIRINGS_PER_CELL}")
    return packet, bearing, cell, counts


def packet_slots(encoder: np.ndarray, offsets: np.ndarray, fired: np.ndarray) -> np.ndarray:
    """Return the source packet for each (ring, azimuth bin, firing slot), or -1 for padding."""
    packet, bearing, cell, counts = firing_cells(encoder, offsets, fired)
    order = np.lexsort((packet, bearing, cell))
    starts = np.cumsum(counts) - counts
    slot = np.arange(len(cell)) - starts[cell[order]]
    # Multiple packets in one calibrated cell retain independent timestamps and echoes.
    result = np.full((128 * 1800, int(counts.max())), -1, dtype=np.int32)
    result[cell[order], slot] = packet[order]
    return result.reshape(128, 1800, result.shape[1])
