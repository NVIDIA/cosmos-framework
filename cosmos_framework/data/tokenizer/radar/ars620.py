# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# -----------------------------------------------------------------------------

"""Reference loader for the MADS ARS 620 front radar, aligned to video frames.

Validates the proposed loading contract end to end:
  clip tar -> scans/detections parquet -> cartesian points
  -> nearest-video-frame assignment, at each scan's sensor measurement time
  (or its host arrival time, to reproduce pre-fix data; see `TimeSource`).
"""

import io  # noqa: I001
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from cosmos_framework.data.tokenizer.radar import alignment

FRONT_SENSOR = "radar_front_center"
FRONT_SENSOR_RIG_NAME = "radar:front:center"
ARS620_PLATFORM_TOKEN = "hy8.1"
# The ARS 620 emits ONE combined detection list per 50 ms cycle: Continental's
# Chirped Chirp Configuration sweeps the chirp start frequency so near-range and
# far-range reflections separate out of a single burst. So there is exactly one
# scan row per `scan_index`, and no near/far look to classify.
#
# The older Hyperion 8 radar also publishes a `radar_front_center` stream, but
# time-interleaves two scans ~41 ms apart and ships two rows per cycle. Its
# geometry and Doppler ambiguity differ enough that parsing it as an ARS 620
# would silently mangle the output, so `_build_ars620_clip` rejects it outright.
SCAN_ROWS_PER_CYCLE = 1

# Which per-scan clock places a scan in time.
#
# * ``sensor``: the scan table's ``sensor_timestamp``, the ARS 620's own
#   measurement time, PTP-synced to the Tegra system clock. This is when the
#   returns were measured, so ego pose, ego velocity, the HD-map control and
#   object boxes must be evaluated here.
# * ``host``: the scan table's ``timestamp``, when the scan arrived over
#   Ethernet. It lags the measurement by a varying 63-132 ms (mean 88 ms on the
#   never-seen cohort). It reproduces data processed before the sensor-time
#   fix (radar_processed v1 and every tokenizer up to v5).
#
# Each scan keeps its own sensor time: no averaging and no fixed offset.
# The default stays ``host`` so a caller that does not choose keeps its earlier
# output; new data (v8 onwards) is processed with ``time_source="sensor"``.
TimeSource = Literal["sensor", "host"]
TIME_SOURCES: tuple[str, ...] = ("sensor", "host")
DEFAULT_TIME_SOURCE: TimeSource = "host"
# Sanity band for host arrival minus sensor measurement time, per scan. Real
# ARS 620 data spans 63-132 ms. A value outside this band means the sensor clock
# is not on the system clock (lost PTP sync, another epoch or unit), and placing
# the scan at that time would silently misalign everything, so the clip is
# rejected instead. The band is a validity check, never a correction.
MIN_ARRIVAL_LATENCY_US = 0
MAX_ARRIVAL_LATENCY_US = 500_000


def unwrap_doppler(radial_velocity: np.ndarray, doppler_ambiguity: np.ndarray, expected: np.ndarray) -> np.ndarray:
    """Fold a wrapped radial velocity into the interval centred on `expected`.

    `radial_velocity` is only unambiguous within +/- doppler_ambiguity/2, so the
    stored value is the true range rate aliased into that window. Passing the
    ego-induced range rate of a static target as `expected` recovers absolute
    velocity for anything slower than half an ambiguity interval relative to the
    world, and drives the static scene to zero.
    """
    half = doppler_ambiguity / 2.0
    return np.mod(radial_velocity - expected + half, doppler_ambiguity) - half + expected


@dataclass(frozen=True, slots=True)
class Ars620Scans:
    """One row per ARS 620 cycle, including zero-return cycles."""

    scan_index: np.ndarray  # (S,) int64 radar cycle id
    timestamp_us: np.ndarray  # (S,) int64 scan time on the system clock, from `time_source`
    doppler_ambiguity: np.ndarray  # (S,) float32 m/s
    num_returns: np.ndarray  # (S,) int64
    host_timestamp_us: np.ndarray | None = None  # (S,) int64 Ethernet arrival time
    sensor_timestamp_us: np.ndarray | None = None  # (S,) int64 PTP measurement time; None if absent (host mode)
    time_source: str = "host"  # which of the two `timestamp_us` is


@dataclass(frozen=True, slots=True)
class Ars620Clip:
    """One clip's ARS 620 detections, flattened and frame-aligned."""

    scans: Ars620Scans
    scan_index: np.ndarray  # (N,) int64 radar cycle id
    timestamp_us: np.ndarray  # (N,) int64 scan time of the owning cycle (`scans.time_source`)
    frame_index: np.ndarray  # (N,) int64 nearest video frame, -1 outside the clip
    xyz: np.ndarray  # (N, 3) float32 sensor-frame metres, x forward
    azimuth: np.ndarray  # (N,) float32 radians
    elevation: np.ndarray  # (N,) float32 radians, 0 where invalid
    elevation_valid: np.ndarray  # (N,) bool
    distance: np.ndarray  # (N,) float32 metres
    # Negative = closing, but WRAPPED into +/- doppler_ambiguity/2. Verified on
    # real clips: for a static target the stored value satisfies
    # radial_velocity == -(ego range rate) modulo doppler_ambiguity, with a
    # residual MAD of 0.09 m/s. Use unwrap_doppler() before treating it as a
    # velocity; the sensor's own ambiguity-resolution columns are all zeros.
    #
    # That 0.09 m/s figure was measured on the Hyperion 8 radar, whose interval
    # is 29-58 m/s wide. The ARS 620 wraps far harder -- 18.59 to 25.98 m/s, so
    # a typical half-interval is only +/-11 m/s, about +/-40 km/h -- which means
    # highway closing speeds alias several times over and the unwrap carries
    # much more weight here than it did before.
    radial_velocity: np.ndarray  # (N,) float32 m/s, wrapped
    doppler_ambiguity: np.ndarray  # (N,) float32 m/s, width of the unambiguous interval
    rcs: np.ndarray  # (N,) float32 dBsm
    snr: np.ndarray  # (N,) float32 dB

    def __len__(self) -> int:
        return int(self.scan_index.shape[0])

    def select(self, mask: np.ndarray) -> "Ars620Clip":
        """Return the subset of detections picked out by a boolean mask."""
        return Ars620Clip(
            **{field: self.scans if field == "scans" else getattr(self, field)[mask] for field in self.__slots__}
        )


def _read_parquet_from_tar(tar: tarfile.TarFile, suffix: str) -> pa.Table:
    member = next((m for m in tar.getmembers() if m.name.endswith(suffix)), None)
    if member is None:
        raise FileNotFoundError(f"radar tar has no member ending with {suffix!r}")
    payload = tar.extractfile(member)
    assert payload is not None
    return pq.read_table(io.BytesIO(payload.read()))


def _column(table: pa.Table, name: str) -> np.ndarray:
    """Read one parquet column straight to NumPy, skipping pandas."""
    column = table.column(name)
    if hasattr(column, "combine_chunks"):
        column = column.combine_chunks()
    return column.to_numpy(zero_copy_only=False)


def validate_ars620_rig(rig_json: dict, *, clip_key: str) -> None:
    """Require a known ARS 620 platform and its front-center radar entry."""
    rig = rig_json.get("rig")
    if not isinstance(rig, dict):
        raise ValueError(f"{clip_key}: rig.json has no rig object")
    properties = rig.get("properties")
    platform_name = properties.get("platform_name") if isinstance(properties, dict) else None
    if not isinstance(platform_name, str) or ARS620_PLATFORM_TOKEN not in platform_name.lower():
        raise ValueError(
            f"{clip_key}: platform {platform_name!r} is not an ARS 620 platform; "
            f"platform_name must contain {ARS620_PLATFORM_TOKEN!r}"
        )

    sensors = rig.get("sensors")
    if not isinstance(sensors, list):
        raise ValueError(f"{clip_key}: rig.json has no sensor list")
    sensor = next(
        (
            candidate
            for candidate in sensors
            if isinstance(candidate, dict) and candidate.get("name") == FRONT_SENSOR_RIG_NAME
        ),
        None,
    )
    if sensor is None:
        raise ValueError(f"{clip_key}: ARS 620 platform has no {FRONT_SENSOR_RIG_NAME!r} sensor")
    parameter = str(sensor.get("parameter", ""))
    codec = next((item.split("=", 1)[1] for item in parameter.split(",") if item.startswith("codec=")), None)
    if codec is not None and "ars620" not in codec.lower():
        raise ValueError(f"{clip_key}: {FRONT_SENSOR_RIG_NAME} declares non-ARS-620 codec {codec!r}")


def parse_clip_key(clip_key: str) -> tuple[str, int, int]:
    """Split `<session_uuid>_<start_us>_<end_us>` into its parts."""
    session, start, end = clip_key.rsplit("_", 2)
    return session, int(start), int(end)


def load_ars620_from_bytes(
    tar_bytes: bytes,
    *,
    framerate: float,
    num_frames: int,
    clip_key: str,
    time_source: TimeSource = DEFAULT_TIME_SOURCE,
) -> Ars620Clip:
    """Load the front ARS 620 stream from one in-memory radar_raw clip tar."""
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:*") as tar:
        scans = _read_parquet_from_tar(tar, f"{FRONT_SENSOR}_scans.parquet")
        dets = _read_parquet_from_tar(tar, f"{FRONT_SENSOR}_detections.parquet")
    return _build_ars620_clip(
        scans=scans,
        dets=dets,
        clip_key=clip_key,
        framerate=framerate,
        num_frames=num_frames,
        time_source=time_source,
    )


def load_ars620(
    clip_tar: Path,
    *,
    framerate: float,
    num_frames: int,
    clip_key: str | None = None,
    time_source: TimeSource = DEFAULT_TIME_SOURCE,
) -> Ars620Clip:
    """Load the front ARS 620 stream from one MADS radar_raw clip tar."""
    clip_key = clip_key or clip_tar.name.removesuffix(".tar")
    with tarfile.open(clip_tar) as tar:
        scans = _read_parquet_from_tar(tar, f"{FRONT_SENSOR}_scans.parquet")
        dets = _read_parquet_from_tar(tar, f"{FRONT_SENSOR}_detections.parquet")
    return _build_ars620_clip(
        scans=scans,
        dets=dets,
        clip_key=clip_key,
        framerate=framerate,
        num_frames=num_frames,
        time_source=time_source,
    )


def _validate_sensor_timestamps(
    sensor_us: np.ndarray | None,
    host_us: np.ndarray,
    order: np.ndarray,
    *,
    clip_key: str,
) -> None:
    """Reject a scan table whose ``sensor_timestamp`` cannot place scans in time.

    ``order`` sorts the scan rows by ``scan_index``; measurement times must rise
    strictly in cycle order, and every scan must arrive at the host a plausible
    time after it was measured.
    """
    if sensor_us is None:
        raise ValueError(
            f"{clip_key}: ARS 620 scan table has no sensor_timestamp column; "
            "process with time_source='host' only to reproduce pre-fix data"
        )
    if np.any(sensor_us <= 0):
        raise ValueError(f"{clip_key}: sensor_timestamp must be positive")
    if np.any(np.diff(sensor_us[order]) <= 0):
        raise ValueError(f"{clip_key}: sensor_timestamp does not increase strictly with scan_index")
    latency = host_us - sensor_us
    outside = (latency < MIN_ARRIVAL_LATENCY_US) | (latency > MAX_ARRIVAL_LATENCY_US)
    if np.any(outside):
        raise ValueError(
            f"{clip_key}: host arrival minus sensor_timestamp spans [{latency.min()}, {latency.max()}] us, "
            f"outside [{MIN_ARRIVAL_LATENCY_US}, {MAX_ARRIVAL_LATENCY_US}] in {int(outside.sum())} scans; "
            "the sensor clock is not on the system clock"
        )


def _build_ars620_clip(
    *,
    scans: pa.Table,
    dets: pa.Table,
    clip_key: str,
    framerate: float,
    num_frames: int,
    time_source: TimeSource = DEFAULT_TIME_SOURCE,
) -> Ars620Clip:
    """Shared parquet -> Ars620Clip conversion for path and bytes loaders.

    ``time_source`` picks the clock every downstream time lookup keys on (see
    `TimeSource`). Both clocks are kept on `Ars620Scans` for the manifest.
    """
    if time_source not in TIME_SOURCES:
        raise ValueError(f"time_source must be one of {TIME_SOURCES}, got {time_source!r}")

    # Join scan-level metadata to detections by scan_index. The source usually
    # stores both tables in cycle order, but relying on positional row order
    # would silently attach the wrong timestamp and ambiguity after any table
    # permutation.
    scan_ids = _column(scans, "scan_index").astype(np.int64)
    host_timestamps = _column(scans, "timestamp").astype(np.int64)
    sensor_timestamps = (
        _column(scans, "sensor_timestamp").astype(np.int64) if "sensor_timestamp" in scans.column_names else None
    )
    scan_ambiguity = _column(scans, "doppler_ambiguity").astype(np.float32)
    lengths = _column(scans, "num_returns").astype(np.int64)
    n_dets = dets.num_rows
    if int(lengths.sum()) != n_dets:
        raise ValueError(f"{clip_key}: sum(num_returns)={lengths.sum()} != detections={n_dets}")
    if np.any(lengths < 0):
        raise ValueError(f"{clip_key}: num_returns must be non-negative")
    if not np.all(np.isfinite(scan_ambiguity)) or np.any(scan_ambiguity <= 0.0):
        raise ValueError(f"{clip_key}: doppler_ambiguity must be finite and positive")

    # Reject a Hyperion 8 stream rather than mis-parsing it: it ships two
    # time-interleaved rows per cycle, so its geometry and Doppler ambiguity do
    # not match anything downstream assumes about the ARS 620.
    if scan_ids.size == 0:
        raise ValueError(f"{clip_key}: ARS 620 scan table is empty")
    _, rows_per_cycle = np.unique(scan_ids, return_counts=True)
    if rows_per_cycle.max() > SCAN_ROWS_PER_CYCLE:
        raise ValueError(
            f"{clip_key}: up to {rows_per_cycle.max()} scan rows per cycle on {FRONT_SENSOR}, expected "
            f"{SCAN_ROWS_PER_CYCLE}. This looks like the two-look Hyperion 8 radar, not an ARS 620."
        )

    order = np.argsort(scan_ids, kind="stable")
    sorted_ids = scan_ids[order]
    if np.any(sorted_ids[1:] == sorted_ids[:-1]):
        raise ValueError(f"{clip_key}: duplicate scan_index rows in ARS 620 scan table")
    if time_source == "sensor":
        _validate_sensor_timestamps(sensor_timestamps, host_timestamps, order, clip_key=clip_key)
        assert sensor_timestamps is not None
        scan_timestamps = sensor_timestamps
    else:
        scan_timestamps = host_timestamps
    det_scan_ids = _column(dets, "scan_index").astype(np.int64)
    positions = np.searchsorted(sorted_ids, det_scan_ids)
    known = positions < sorted_ids.size
    known[known] &= sorted_ids[positions[known]] == det_scan_ids[known]
    if not np.all(known):
        unknown = np.unique(det_scan_ids[~known])
        raise ValueError(f"{clip_key}: detections reference unknown scan_index values {unknown.tolist()}")
    scan_row = order[positions]
    timestamp_us = scan_timestamps[scan_row]
    doppler_ambiguity = scan_ambiguity[scan_row]
    actual_counts = np.bincount(positions, minlength=len(scan_ids))
    expected_counts = lengths[order]
    if not np.array_equal(actual_counts, expected_counts):
        bad = sorted_ids[actual_counts != expected_counts]
        raise ValueError(f"{clip_key}: per-cycle detection counts disagree for scan_index values {bad.tolist()}")

    # Nearest-frame index uses the symmetric heuristic; bulk rasterization uses
    # `align.build_fractional_frame()` for the authoritative float frame axis.
    video_start_us = alignment.video_start_us_symmetric(clip_key, framerate=framerate, num_frames=num_frames)
    frame_index = np.rint((timestamp_us - video_start_us) / 1e6 * framerate).astype(np.int64)
    frame_index[(frame_index < 0) | (frame_index >= num_frames)] = -1

    azimuth = _column(dets, "azimuth").astype(np.float32)
    elevation = _column(dets, "elevation").astype(np.float32)
    elevation_valid = _column(dets, "elevation_validity").astype(bool)
    elevation = np.where(elevation_valid & np.isfinite(elevation), elevation, 0.0).astype(np.float32)
    distance = _column(dets, "distance").astype(np.float32)
    radial_velocity = _column(dets, "radial_velocity").astype(np.float32)
    rcs = _column(dets, "rcs").astype(np.float32)
    snr = _column(dets, "snr").astype(np.float32)
    finite_fields = {
        "azimuth": azimuth,
        "distance": distance,
        "radial_velocity": radial_velocity,
        "rcs": rcs,
        "snr": snr,
    }
    invalid_fields = [name for name, values in finite_fields.items() if not np.all(np.isfinite(values))]
    if invalid_fields:
        raise ValueError(f"{clip_key}: non-finite detection fields: {', '.join(invalid_fields)}")
    if np.any(distance < 0.0):
        raise ValueError(f"{clip_key}: distance must be non-negative")
    horizontal = distance * np.cos(elevation)
    xyz = np.stack(
        [horizontal * np.cos(azimuth), horizontal * np.sin(azimuth), distance * np.sin(elevation)],
        axis=-1,
    ).astype(np.float32)

    return Ars620Clip(
        scans=Ars620Scans(
            scan_index=scan_ids,
            timestamp_us=scan_timestamps,
            doppler_ambiguity=scan_ambiguity,
            num_returns=lengths,
            host_timestamp_us=host_timestamps,
            sensor_timestamp_us=sensor_timestamps,
            time_source=time_source,
        ),
        scan_index=det_scan_ids,
        timestamp_us=timestamp_us.astype(np.int64),
        frame_index=frame_index,
        xyz=xyz,
        azimuth=azimuth,
        elevation=elevation,
        elevation_valid=elevation_valid,
        distance=distance,
        radial_velocity=radial_velocity,
        doppler_ambiguity=doppler_ambiguity,
        rcs=rcs,
        snr=snr,
    )
