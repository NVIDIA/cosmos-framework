# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# -----------------------------------------------------------------------------

"""Raw multi-radar parsing, mounts, family checks and rasterization (ported with multi_radar.py; v8 grid only)."""

from __future__ import annotations

import io
import tarfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from cosmos_framework.data.tokenizer.radar import mount, multi_radar
from cosmos_framework.data.tokenizer.radar.grid import GRID, MASK

CLIP_KEY = "00000000-0000-4000-8000-000000000001_7745289900_7755289900"
SENSOR_T0_US = 7745300000


def _parquet(table: dict) -> bytes:
    sink = io.BytesIO()
    pq.write_table(pa.table(table), sink)
    return sink.getvalue()


def _sensor_members(
    name: str,
    *,
    family: str,
    n_scans: int = 12,
    azimuth: np.ndarray,
    distance: np.ndarray,
    empty_first_scan: bool = False,
) -> dict[str, bytes]:
    """One sensor's scans + detections parquets; every scan holds the same detections."""
    ars = family == multi_radar.FAMILY_ARS620
    scan_index = np.arange(1000, 1000 + n_scans, dtype=np.int64)
    sensor_ts = SENSOR_T0_US + np.arange(n_scans, dtype=np.int64) * 50_000
    per_scan = len(azimuth)
    num_returns = np.full(n_scans, per_scan, dtype=np.int64)
    max_returns = np.full(n_scans, 1056 if ars else 1000, dtype=np.int64)
    ambiguity = np.full(n_scans, 21.5 if ars else 56.24, dtype=np.float32)
    az_high = np.full(n_scans, 0.34 if ars else 1.396, dtype=np.float32)
    if empty_first_scan:
        num_returns[0], max_returns[0], ambiguity[0], az_high[0] = 0, 0, 0.0, 0.0
    scans = {
        "scan_index": scan_index,
        "timestamp": sensor_ts + 60_000,
        "sensor_timestamp": sensor_ts,
        "num_returns": num_returns,
        "doppler_ambiguity": ambiguity,
        "max_returns": max_returns,
        "azimuth_ambiguity_high": az_high,
    }
    rows = [s for s, n in zip(scan_index, num_returns, strict=True) for _ in range(int(n))]
    count = len(rows)
    reps = count // per_scan if per_scan else 0
    detections = {
        "scan_index": np.asarray(rows, dtype=np.int64),
        "azimuth": np.tile(azimuth.astype(np.float32), reps),
        "elevation": np.tile(np.linspace(-0.05, 0.05, per_scan).astype(np.float32), reps),
        "elevation_validity": np.ones(count, dtype=bool),
        "distance": np.tile(distance.astype(np.float32), reps),
        "radial_velocity": np.tile(np.linspace(-5.0, 5.0, per_scan).astype(np.float32), reps),
        "rcs": np.tile(np.linspace(-10.0, 20.0, per_scan).astype(np.float32), reps),
        "snr": np.tile(np.linspace(10.0, 40.0, per_scan).astype(np.float32), reps),
    }
    return {
        f"./{CLIP_KEY}.{name}_scans.parquet": _parquet(scans),
        f"./{CLIP_KEY}.{name}_detections.parquet": _parquet(detections),
    }


def _raw_tar(members: dict[str, bytes]) -> bytes:
    sink = io.BytesIO()
    with tarfile.open(fileobj=sink, mode="w") as tar:
        for name, payload in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))
    return sink.getvalue()


def _rig(rolls: dict[str, float]) -> dict:
    return {
        "rig": {
            "sensors": [
                {"name": rig_name, "nominalSensor2Rig_FLU": {"roll-pitch-yaw": [roll, 0.0, 0.0]}}
                for rig_name, roll in rolls.items()
            ]
        }
    }


AZ = np.radians(np.array([-65.0, -30.0, 0.0, 12.5, 45.0, 65.0]))
DIST = np.array([10.0, 20.0, 50.0, 100.0, 150.0, 200.0])


@pytest.mark.L0
@pytest.mark.CPU
def test_sensor_table_and_weights() -> None:
    assert multi_radar.SENSORS[multi_radar.FRONT_SENSOR_ID].name == "radar_front_center"
    assert {s.family for s in multi_radar.SENSORS[:3]} == {multi_radar.FAMILY_ARS620}
    assert {s.family for s in multi_radar.SENSORS[3:]} == {multi_radar.FAMILY_HELLA_GEN6}
    weights = multi_radar.parse_sensor_weights("radar_front_center=0.3,radar_corner_front_left=0.1")
    sensors, probs = multi_radar.resolve_sensor_weights(weights)
    assert [s.name for s in sensors] == ["radar_front_center", "radar_corner_front_left"]
    assert probs == pytest.approx((0.75, 0.25))
    with pytest.raises(ValueError, match="unknown"):
        multi_radar.parse_sensor_weights("radar_side_left=1")
    with pytest.raises(ValueError, match="positive weight"):
        multi_radar.resolve_sensor_weights({"radar_front_center": 0.0})


@pytest.mark.L0
@pytest.mark.CPU
def test_mount_flip_reads_roll_and_refuses_other_rolls() -> None:
    rig = _rig({"radar:a": 0.0, "radar:b": 180.0, "radar:c": -180.0, "radar:d": 90.0})
    assert not multi_radar.mount_is_flipped(rig, "radar:a")
    assert multi_radar.mount_is_flipped(rig, "radar:b")
    assert multi_radar.mount_is_flipped(rig, "radar:c")
    with pytest.raises(ValueError, match="neither upright nor upside down"):
        multi_radar.mount_is_flipped(rig, "radar:d")
    with pytest.raises(ValueError, match="no 'radar:e'"):
        multi_radar.mount_is_flipped(rig, "radar:e")


@pytest.mark.L0
@pytest.mark.CPU
def test_family_ambiguity_normalisation() -> None:
    a = np.array([17.98, 22.0, 25.99], dtype=np.float32)
    np.testing.assert_allclose(multi_radar.model_ambiguity(a, multi_radar.FAMILY_ARS620), a, atol=1e-5)
    lo, hi = (
        multi_radar.HELLA_GEN6.a_centre_mps - multi_radar.HELLA_GEN6.a_half_span_mps,
        (multi_radar.HELLA_GEN6.a_centre_mps + multi_radar.HELLA_GEN6.a_half_span_mps),
    )
    mapped = multi_radar.model_ambiguity(np.array([lo, hi]), multi_radar.FAMILY_HELLA_GEN6)
    np.testing.assert_allclose(mapped, [22.0 - 4.1, 22.0 + 4.1], atol=1e-4)
    back = multi_radar.true_ambiguity(mapped, multi_radar.FAMILY_HELLA_GEN6)
    np.testing.assert_allclose(back, [lo, hi], atol=1e-4)


def _two_sensor_tar(*, corner_family_ok: bool = True, empty_first_scan: bool = False) -> bytes:
    members = _sensor_members("radar_front_center", family=multi_radar.FAMILY_ARS620, azimuth=AZ, distance=DIST)
    members |= _sensor_members(
        "radar_corner_front_right",
        family=multi_radar.FAMILY_HELLA_GEN6 if corner_family_ok else multi_radar.FAMILY_ARS620,
        azimuth=AZ,
        distance=DIST,
        empty_first_scan=empty_first_scan,
    )
    return _raw_tar(members)


@pytest.mark.L0
@pytest.mark.CPU
def test_load_sensor_window_flips_an_upside_down_mount() -> None:
    tar = _two_sensor_tar()
    rig = _rig({"radar:front:center": 0.0, "radar:corner:front:right": 180.0})
    assert multi_radar.available_sensors(tar) == {"radar_front_center", "radar_corner_front_right"}
    front = multi_radar.load_sensor_window(
        tar, multi_radar.SENSORS_BY_NAME["radar_front_center"], rig_json=rig, clip_key=CLIP_KEY
    )
    corner = multi_radar.load_sensor_window(
        tar, multi_radar.SENSORS_BY_NAME["radar_corner_front_right"], rig_json=rig, clip_key=CLIP_KEY
    )
    np.testing.assert_allclose(corner.clip.azimuth, -front.clip.azimuth)
    np.testing.assert_allclose(corner.clip.elevation, -front.clip.elevation)
    np.testing.assert_allclose(corner.clip.xyz[:, 1:], -front.clip.xyz[:, 1:], atol=1e-5)
    np.testing.assert_allclose(corner.clip.xyz[:, 0], front.clip.xyz[:, 0], atol=1e-5)
    assert corner.scan_ambiguity_mps == pytest.approx(np.full(12, 56.24), abs=1e-4)


@pytest.mark.L0
@pytest.mark.CPU
def test_load_sensor_window_refuses_the_wrong_family_and_drops_empty_metadata_scans() -> None:
    rig = _rig({"radar:front:center": 0.0, "radar:corner:front:right": 0.0})
    corner = multi_radar.SENSORS_BY_NAME["radar_corner_front_right"]
    with pytest.raises(ValueError, match="hella_gen6 signature"):
        multi_radar.load_sensor_window(_two_sensor_tar(corner_family_ok=False), corner, rig_json=rig, clip_key=CLIP_KEY)
    window = multi_radar.load_sensor_window(
        _two_sensor_tar(empty_first_scan=True), corner, rig_json=rig, clip_key=CLIP_KEY
    )
    assert window.scan_ids.tolist() == list(range(1001, 1012))


@pytest.mark.L0
@pytest.mark.CPU
def test_rasterize_window_matches_the_processing_rasterizer_on_the_native_grid() -> None:
    from cosmos_framework.data.tokenizer.radar.ars620 import load_ars620_from_bytes
    from cosmos_framework.data.tokenizer.radar.rasterizer import (
        DEFAULT_CONSTANTS_DIR,
        load_constants,
        rasterize_radar,
    )

    norms, _ = load_constants(DEFAULT_CONSTANTS_DIR)
    tar = _two_sensor_tar()
    rig = _rig({"radar:front:center": 0.0, "radar:corner:front:right": 0.0})
    window = multi_radar.load_sensor_window(tar, multi_radar.SENSORS[0], rig_json=rig, clip_key=CLIP_KEY)
    frames = multi_radar.rasterize_window(window, window.scan_ids[:3], norms)
    reference = load_ars620_from_bytes(tar, framerate=30.0, num_frames=300, clip_key=CLIP_KEY, time_source="sensor")
    for t, scan in enumerate(window.scan_ids[:3]):
        np.testing.assert_array_equal(frames[t], rasterize_radar(reference, int(scan), norms)[0])
    # +/-65 deg is outside the native +/-60 deg field of view and inside +/-70 deg.
    assert int(frames[0, MASK].sum()) == 4
    assert frames.shape[-2:] == (GRID.range_bins, GRID.azimuth_cols)


@pytest.mark.L0
@pytest.mark.CPU
def test_mount_flip_reads_the_roll_correction_in_degrees_as_the_front_mount_check_does() -> None:
    """A 0.8 deg roll correction keeps an upright mount upright (it is not 0.8 rad = 45.8 deg)."""
    rig = _rig({"radar:a": 0.0, "radar:b": -180.0})
    for sensor, roll in (("radar:a", 0.8), ("radar:b", -0.8)):
        entry = next(s for s in rig["rig"]["sensors"] if s["name"] == sensor)
        entry["correction_sensor_R_FLU"] = {"roll-pitch-yaw": [roll, 0.0, -1.575]}
        expected = mount.is_upside_down(mount.sensor_to_rig_from_rig_json(rig, sensor_name=sensor))
        assert multi_radar.mount_is_flipped(rig, sensor) is expected
    assert not multi_radar.mount_is_flipped(rig, "radar:a") and multi_radar.mount_is_flipped(rig, "radar:b")
