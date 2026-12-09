# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# -----------------------------------------------------------------------------

"""Any radar of the rig rasterized on the fly from the raw radar tar (ported from the research tokenizer branch r12mr-sensormap
2ff69e8 for the surround radar DiT; v8 grid only in the framework).

The processed ``radar_bev`` tars hold only the front ARS 620 on the native grid (1024 x 1024, 0.25 m x 0.117 deg,
+/-60 deg). The raw radar tar of every MADS ARS 620-platform row (Lance ``assets`` stream ``radar``) holds all of the
rig's radars with one parquet schema:

* ARS 620 family: ``radar_front_center``, ``radar_rear_left``, ``radar_rear_right`` (per-scan azimuth ambiguity
  window +/-0.34 rad, max 1,056 returns, Doppler ambiguity ~18-26 m/s);
* Hella Gen6 family (NDAS rig codec ``radar/hella/2329``; main lobe +/-70 deg, 150 m): the four
  ``radar_corner_*`` radars and the two ``radar_side_*`` radars (window +/-1.396 rad, max 1,000 returns,
  Doppler ambiguity ~2x the ARS 620's).

This module turns one sensor's window of scans into the tokenizer's ``[6, T, H, W]`` clip on any registered grid
(``grid.RANGE_GRIDS``), with:

* **family check**: each scan's ``azimuth_ambiguity_high`` / ``max_returns`` must match the sensor's family
  signature, so a clip from another rig (e.g. the two-look Hyperion 8 radar) is refused, never mis-parsed;
* **mount**: a radar mounted upside down (rig roll +/-180 deg) reports azimuth and elevation mirrored; both are
  negated, so every sensor's raster has +azimuth to the sensor's left and +elevation up, as the front's;
* **Doppler ambiguity** ``A``: the phase channels use the scan's true ``A``. The per-scan ``A`` the model reads
  (``doppler_ambiguity``, the ``phase_plus_a`` channel and its A checks) is family-normalised into the ARS 620's
  census band: ``A' = 22.0 + 4.1 * (A - centre_f) / half_span_f`` (identity for the ARS 620), so the A channel
  means "position in this family's band" and the sensor id says which band. The true ``A`` rides along as
  ``doppler_ambiguity_mps``.
"""

from __future__ import annotations

import io
import json
import tarfile
from dataclasses import dataclass
from typing import Any

import numpy as np

from cosmos_framework.data.tokenizer.radar.ars620 import (
    Ars620Clip,
    _build_ars620_clip,
    _column,
    _read_parquet_from_tar,
)
from cosmos_framework.data.tokenizer.radar.doppler_phase_plus_a import A_CENTER_MPS, A_HALF_SPAN_MPS

FAMILY_ARS620 = "ars620"
FAMILY_HELLA_GEN6 = "hella_gen6"


@dataclass(frozen=True)
class RadarFamily:
    """Scan-parameter signature and Doppler-ambiguity band of one radar model."""

    name: str
    azimuth_ambiguity_high_rad: float  # per-scan ``azimuth_ambiguity_high`` of every valid scan
    max_returns: frozenset[int]  # the per-scan ``max_returns`` values the model reports
    a_centre_mps: float  # centre of the family's Doppler-ambiguity band
    a_half_span_mps: float  # half width of that band (maps to the ARS 620's +/-4.1 m/s)
    a_accept_min_mps: float  # scans outside [min, max] are corrupt metadata: the window is refused
    a_accept_max_mps: float


# ARS 620: the tokenizer's own census (doppler_magnitude: 271,593 training scans, A in 17.98 .. 25.99 m/s; centre 22.0,
# half span 4.1; accepted 13.8 .. 30.2). Hella Gen6: the round-12mr census (``multi_radar_constants``).
ARS620 = RadarFamily(
    name=FAMILY_ARS620,
    azimuth_ambiguity_high_rad=0.34,
    max_returns=frozenset({1024, 1056}),
    a_centre_mps=A_CENTER_MPS,
    a_half_span_mps=A_HALF_SPAN_MPS,
    a_accept_min_mps=13.8,
    a_accept_max_mps=30.2,
)


def _hella_gen6() -> RadarFamily:
    from cosmos_framework.data.tokenizer.radar.multi_radar_constants import HELLA_GEN6_A_BAND

    lo, hi = HELLA_GEN6_A_BAND
    centre, half = (lo + hi) / 2.0, (hi - lo) / 2.0
    # Accept the census band extended by half a span on each side, as for the ARS 620.
    return RadarFamily(
        name=FAMILY_HELLA_GEN6,
        azimuth_ambiguity_high_rad=1.396,
        max_returns=frozenset({1000}),
        a_centre_mps=centre,
        a_half_span_mps=half,
        a_accept_min_mps=lo - half,
        a_accept_max_mps=hi + half,
    )


HELLA_GEN6 = _hella_gen6()
FAMILIES: dict[str, RadarFamily] = {family.name: family for family in (ARS620, HELLA_GEN6)}


@dataclass(frozen=True)
class RadarSensor:
    """One radar of the rig: its parquet prefix in the raw tar, its rig name and its family."""

    sensor_id: int
    name: str
    rig_name: str
    family: str


# Sensor ids are network embedding rows: append only, never renumber. Id 0 is the front ARS 620, the only sensor of
# every pre-12mr data path, so a batch without ``radar_sensor_id`` is the front.
SENSORS: tuple[RadarSensor, ...] = (
    RadarSensor(0, "radar_front_center", "radar:front:center", FAMILY_ARS620),
    RadarSensor(1, "radar_rear_left", "radar:rear:left", FAMILY_ARS620),
    RadarSensor(2, "radar_rear_right", "radar:rear:right", FAMILY_ARS620),
    RadarSensor(3, "radar_corner_front_left", "radar:corner:front:left", FAMILY_HELLA_GEN6),
    RadarSensor(4, "radar_corner_front_right", "radar:corner:front:right", FAMILY_HELLA_GEN6),
    RadarSensor(5, "radar_corner_rear_left", "radar:corner:rear:left", FAMILY_HELLA_GEN6),
    RadarSensor(6, "radar_corner_rear_right", "radar:corner:rear:right", FAMILY_HELLA_GEN6),
)
SENSORS_BY_NAME: dict[str, RadarSensor] = {sensor.name: sensor for sensor in SENSORS}
NUM_SENSORS = len(SENSORS)
FRONT_SENSOR_ID = 0
assert [sensor.sensor_id for sensor in SENSORS] == list(range(NUM_SENSORS))

# Rig roll within this many degrees of 0 is upright; within it of +/-180 is upside down. Anything else is refused.
MOUNT_ROLL_TOLERANCE_DEG = 5.0


def resolve_sensor_weights(weights: dict[str, float]) -> tuple[tuple[RadarSensor, ...], tuple[float, ...]]:
    """Sensors with positive weight and their normalised draw probabilities (ids ascending)."""
    unknown = set(weights) - set(SENSORS_BY_NAME)
    if unknown:
        raise ValueError(f"unknown radar sensors {sorted(unknown)}; known: {sorted(SENSORS_BY_NAME)}")
    for name, weight in weights.items():
        if not np.isfinite(weight) or weight < 0.0:
            raise ValueError(f"sensor weight for {name} must be finite and >= 0, got {weight}")
    chosen = tuple(sensor for sensor in SENSORS if weights.get(sensor.name, 0.0) > 0.0)
    if not chosen:
        raise ValueError("at least one radar sensor needs a positive weight")
    total = sum(weights[sensor.name] for sensor in chosen)
    return chosen, tuple(weights[sensor.name] / total for sensor in chosen)


def parse_sensor_weights(text: str) -> dict[str, float]:
    """``"radar_front_center=0.3,radar_rear_left=0.1"`` -> ``{name: weight}``."""
    weights: dict[str, float] = {}
    for item in filter(None, (part.strip() for part in text.split(","))):
        name, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"sensor weight {item!r} must be name=weight")
        if name in weights:
            raise ValueError(f"sensor {name} listed twice")
        weights[name] = float(value)
    resolve_sensor_weights(weights)
    return weights


def mount_is_flipped(rig_json: dict[str, Any], rig_name: str) -> bool:
    """True when the rig mounts ``rig_name`` upside down (roll +/-180 deg); refuses any other roll."""
    sensors = rig_json.get("rig", {}).get("sensors")
    if not isinstance(sensors, list):
        raise ValueError("rig has no sensor list")
    entry = next((s for s in sensors if isinstance(s, dict) and s.get("name") == rig_name), None)
    if entry is None:
        raise ValueError(f"rig has no {rig_name!r} sensor")
    nominal = entry.get("nominalSensor2Rig_FLU", {}).get("roll-pitch-yaw")
    if not isinstance(nominal, list) or len(nominal) != 3:
        raise ValueError(f"{rig_name}: rig has no nominal roll-pitch-yaw")
    correction = entry.get("correction_sensor_R_FLU", {}).get("roll-pitch-yaw") or [0.0, 0.0, 0.0]
    # Both rotations are in degrees, as mount.sensor_to_rig_from_rig_json reads them (the front's mount check).
    roll = float(nominal[0]) + float(correction[0])
    folded = (roll + 180.0) % 360.0 - 180.0  # (-180, 180]
    if abs(folded) <= MOUNT_ROLL_TOLERANCE_DEG:
        return False
    if abs(abs(folded) - 180.0) <= MOUNT_ROLL_TOLERANCE_DEG:
        return True
    raise ValueError(f"{rig_name}: rig roll {roll:.2f} deg is neither upright nor upside down")


@dataclass(frozen=True)
class SensorWindow:
    """One sensor's scans ready to rasterize: the clip (mount-corrected) and its valid scan ids in cycle order."""

    sensor: RadarSensor
    clip: Ars620Clip
    scan_ids: np.ndarray  # [S] int64, cycle order, only scans whose metadata passes the family check
    scan_ambiguity_mps: np.ndarray  # [S] float32, the true per-scan Doppler ambiguity


def available_sensors(raw_tar: bytes) -> frozenset[str]:
    """Sensor names whose scans and detections parquets are both in ``raw_tar``."""
    with tarfile.open(fileobj=io.BytesIO(raw_tar), mode="r:*") as tar:
        names = tar.getnames()
    present = set()
    for sensor in SENSORS:
        if any(n.endswith(f"{sensor.name}_scans.parquet") for n in names) and any(
            n.endswith(f"{sensor.name}_detections.parquet") for n in names
        ):
            present.add(sensor.name)
    return frozenset(present)


def load_sensor_window(raw_tar: bytes, sensor: RadarSensor, *, rig_json: dict[str, Any], clip_key: str) -> SensorWindow:
    """Parse one sensor of a raw radar tar, check its family signature and undo an upside-down mount."""
    family = FAMILIES[sensor.family]
    with tarfile.open(fileobj=io.BytesIO(raw_tar), mode="r:*") as tar:
        scans = _read_parquet_from_tar(tar, f"{sensor.name}_scans.parquet")
        dets = _read_parquet_from_tar(tar, f"{sensor.name}_detections.parquet")
    max_returns = _column(scans, "max_returns").astype(np.int64)
    az_high = _column(scans, "azimuth_ambiguity_high").astype(np.float64)
    ambiguity = _column(scans, "doppler_ambiguity").astype(np.float64)
    scan_ids = _column(scans, "scan_index").astype(np.int64)
    num_returns = _column(scans, "num_returns").astype(np.int64)
    # A scan whose metadata is all zero (max_returns 0, ambiguity 0) carries no measurement; it must also carry no
    # detections. Every other scan must show the family's signature.
    empty_meta = (max_returns == 0) & (ambiguity == 0.0)
    if np.any(empty_meta & (num_returns > 0)):
        raise ValueError(f"{clip_key}: {sensor.name} has detections on scans with empty metadata")
    meta = ~empty_meta
    if not meta.any():
        raise ValueError(f"{clip_key}: {sensor.name} has no scan with metadata")
    if np.any(~np.isin(max_returns[meta], sorted(family.max_returns))) or np.any(
        np.abs(az_high[meta] - family.azimuth_ambiguity_high_rad) > 1e-3
    ):
        raise ValueError(
            f"{clip_key}: {sensor.name} scan parameters (max_returns {sorted(set(max_returns[meta].tolist()))[:3]}, "
            f"azimuth ambiguity {sorted(set(np.round(az_high[meta], 3).tolist()))[:3]}) are not the "
            f"{family.name} signature ({sorted(family.max_returns)}, {family.azimuth_ambiguity_high_rad})"
        )
    # Empty-metadata scans would fail the shared ambiguity check of ``_build_ars620_clip``; drop them first (they
    # have no detections, checked above).
    if not meta.all():
        import pyarrow as pa

        scans = scans.filter(pa.array(meta))
    clip = _build_ars620_clip(
        scans=scans, dets=dets, clip_key=clip_key, framerate=30.0, num_frames=300, time_source="sensor"
    )
    if mount_is_flipped(rig_json, sensor.rig_name):
        # Roll 180 deg about x maps (x, y, z) -> (x, -y, -z): azimuth and elevation change sign.
        xyz = clip.xyz.copy()
        xyz[:, 1:] *= -1.0
        flipped = {"azimuth": -clip.azimuth, "elevation": -clip.elevation, "xyz": xyz}
        clip = Ars620Clip(**{field: flipped.get(field, getattr(clip, field)) for field in clip.__slots__})
    order = np.argsort(clip.scans.scan_index, kind="stable")
    ids = clip.scans.scan_index[order]
    amb = clip.scans.doppler_ambiguity[order].astype(np.float32)
    bad = (amb < family.a_accept_min_mps) | (amb > family.a_accept_max_mps)
    if np.any(bad):
        raise ValueError(
            f"{clip_key}: {sensor.name} Doppler ambiguity outside the {family.name} band "
            f"[{family.a_accept_min_mps:.2f}, {family.a_accept_max_mps:.2f}] m/s "
            f"(min {float(amb.min()):.2f}, max {float(amb.max()):.2f})"
        )
    return SensorWindow(sensor=sensor, clip=clip, scan_ids=ids, scan_ambiguity_mps=amb)


def model_ambiguity(ambiguity_mps: np.ndarray, family: str) -> np.ndarray:
    """True per-scan ``A`` (m/s) -> the family-normalised ``A'`` the model reads (identity for the ARS 620)."""
    spec = FAMILIES[family]
    normalised = (np.asarray(ambiguity_mps, dtype=np.float64) - spec.a_centre_mps) / spec.a_half_span_mps
    return (A_CENTER_MPS + A_HALF_SPAN_MPS * normalised).astype(np.float32)


def true_ambiguity(model_ambiguity_mps: np.ndarray, family: str) -> np.ndarray:
    """Inverse of ``model_ambiguity``: a decoded ``A'`` (m/s, ARS 620 units) -> the family's true ``A`` (m/s)."""
    spec = FAMILIES[family]
    normalised = (np.asarray(model_ambiguity_mps, dtype=np.float64) - A_CENTER_MPS) / A_HALF_SPAN_MPS
    return (spec.a_centre_mps + spec.a_half_span_mps * normalised).astype(np.float32)


def rasterize_window(window: SensorWindow, scan_ids: np.ndarray, norms: dict[str, Any]) -> np.ndarray:
    """``[T, 6, H, W]`` rasters of ``scan_ids`` on the v8 grid (the processing rasterizer, as the front's processed tars)."""
    from cosmos_framework.data.tokenizer.radar.rasterizer import rasterize_radar

    frames = [rasterize_radar(window.clip, int(scan), norms)[0] for scan in scan_ids]
    return np.stack(frames, axis=0).astype(np.float32)


def load_rig_json(payload: bytes) -> dict[str, Any]:
    rig = json.loads(payload)
    if not isinstance(rig, dict):
        raise ValueError("rig JSON must be an object")
    return rig
