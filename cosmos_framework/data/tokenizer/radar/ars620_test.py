# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# -----------------------------------------------------------------------------

"""Regression tests for scan/detection joins in the ARS 620 loader."""

from __future__ import annotations  # noqa: I001

import numpy as np
import pyarrow as pa
import pytest
from cosmos_framework.data.tokenizer.radar import alignment
from cosmos_framework.data.tokenizer.radar import rasterizer as R
from cosmos_framework.data.tokenizer.radar.ars620 import _build_ars620_clip, validate_ars620_rig


def _detections(scan_index: list[int], elevation: list[float], elevation_validity: list[bool]) -> pa.Table:
    count = len(scan_index)
    return pa.table(
        {
            "scan_index": scan_index,
            "azimuth": np.linspace(-0.1, 0.1, count, dtype=np.float32),
            "elevation": elevation,
            "elevation_validity": elevation_validity,
            "distance": np.full(count, 10.0, dtype=np.float32),
            "radial_velocity": np.zeros(count, dtype=np.float32),
            "rcs": np.ones(count, dtype=np.float32),
            "snr": np.ones(count, dtype=np.float32),
        }
    )


@pytest.mark.L0
@pytest.mark.CPU
def test_loader_joins_scan_metadata_by_scan_index_and_keeps_empty_scans() -> None:
    scans = pa.table(
        {
            "scan_index": [12, 10, 11],
            "timestamp": [300_000, 100_000, 200_000],
            "doppler_ambiguity": np.asarray([24.0, 20.0, 22.0], dtype=np.float32),
            "num_returns": [1, 2, 0],
        }
    )
    detections = _detections([10, 12, 10], [0.0, 7.0, 0.0], [True, False, True])

    clip = _build_ars620_clip(
        scans=scans,
        dets=detections,
        clip_key="session_0_1000000",
        framerate=30.0,
        num_frames=30,
        time_source="host",
    )

    np.testing.assert_array_equal(clip.timestamp_us, [100_000, 300_000, 100_000])
    assert clip.scans.sensor_timestamp_us is None
    np.testing.assert_allclose(clip.doppler_ambiguity, [20.0, 24.0, 20.0])
    np.testing.assert_array_equal(clip.scans.scan_index, [12, 10, 11])
    assert clip.scans.num_returns[2] == 0
    assert clip.elevation[1] == 0.0
    assert clip.xyz[1, 2] == 0.0
    subset = clip.select(np.asarray([True, False, False]))
    assert len(subset) == 1
    np.testing.assert_array_equal(subset.scans.scan_index, clip.scans.scan_index)
    detection_frames, _ = alignment.build_fractional_frame(
        clip,
        "session_0_1000000",
        framerate=30.0,
        num_frames=30,
        mode="symmetric",
    )
    scan_frames, _ = alignment.build_fractional_scan_frame(
        clip,
        "session_0_1000000",
        framerate=30.0,
        num_frames=30,
        mode="symmetric",
    )
    assert set(R.median_frame_by_cycle(clip, detection_frames, scan_frames)) == {10, 11, 12}


@pytest.mark.L0
@pytest.mark.CPU
def test_loader_rejects_per_cycle_count_mismatch() -> None:
    scans = pa.table(
        {
            "scan_index": [10, 11],
            "timestamp": [100_000, 200_000],
            "doppler_ambiguity": np.asarray([20.0, 22.0], dtype=np.float32),
            "num_returns": [1, 1],
        }
    )
    detections = _detections([10, 10], [0.0, 0.0], [True, True])

    with pytest.raises(ValueError, match="per-cycle detection counts"):
        _build_ars620_clip(
            scans=scans,
            dets=detections,
            clip_key="session_0_1000000",
            framerate=30.0,
            num_frames=30,
            time_source="host",
        )


# Host arrival lags the PTP measurement by a different amount every scan
# (63-132 ms on real ARS 620 data); keep these unequal so no constant offset
# can pass the tests.
_LATENCY_US = np.asarray([71_000, 95_500, 123_250], dtype=np.int64)


def _clocked_scans(sensor_us: list[int], latency_us: np.ndarray = _LATENCY_US) -> pa.Table:
    """Scan table in permuted row order, carrying both the host and the sensor clock."""
    sensor = np.asarray(sensor_us, dtype=np.int64)
    return pa.table(
        {
            "scan_index": [12, 10, 11],
            "timestamp": sensor + latency_us,
            "sensor_timestamp": sensor,
            "doppler_ambiguity": np.asarray([24.0, 20.0, 22.0], dtype=np.float32),
            "num_returns": [1, 2, 0],
        }
    )


@pytest.mark.L0
@pytest.mark.CPU
def test_sensor_time_places_scans_at_their_own_sensor_time() -> None:
    sensor = [500_000, 400_000, 450_000]  # rows for scan_index 12, 10, 11
    scans = _clocked_scans(sensor)
    detections = _detections([10, 12, 10], [0.0, 0.0, 0.0], [True, True, True])

    clip = _build_ars620_clip(
        scans=scans, dets=detections, clip_key="session_0_1000000", framerate=30.0, num_frames=30, time_source="sensor"
    )

    assert clip.scans.time_source == "sensor"
    np.testing.assert_array_equal(clip.scans.timestamp_us, sensor)
    np.testing.assert_array_equal(clip.scans.sensor_timestamp_us, sensor)
    np.testing.assert_array_equal(clip.scans.host_timestamp_us, np.asarray(sensor) + _LATENCY_US)
    # Detections take their own cycle's sensor time, joined by scan_index.
    np.testing.assert_array_equal(clip.timestamp_us, [400_000, 500_000, 400_000])
    # The nearest-frame index follows the sensor time as well.
    start = alignment.video_start_us_symmetric("session_0_1000000", framerate=30.0, num_frames=30)
    np.testing.assert_array_equal(clip.frame_index, np.rint((clip.timestamp_us - start) / 1e6 * 30.0))

    host = _build_ars620_clip(
        scans=scans,
        dets=detections,
        clip_key="session_0_1000000",
        framerate=30.0,
        num_frames=30,
        time_source="host",
    )
    assert host.scans.time_source == "host"
    # Unset, the loader keeps the pre-fix host clock.
    unset = _build_ars620_clip(
        scans=scans, dets=detections, clip_key="session_0_1000000", framerate=30.0, num_frames=30
    )
    assert unset.scans.time_source == "host"
    np.testing.assert_array_equal(unset.timestamp_us, host.timestamp_us)
    np.testing.assert_array_equal(host.scans.timestamp_us, np.asarray(sensor) + _LATENCY_US)
    np.testing.assert_array_equal(host.timestamp_us - clip.timestamp_us, _LATENCY_US[[1, 0, 1]])
    np.testing.assert_array_equal(host.xyz, clip.xyz)
    np.testing.assert_array_equal(host.radial_velocity, clip.radial_velocity)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("scans", "match"),
    [
        (
            pa.table(
                {
                    "scan_index": [12, 10, 11],
                    "timestamp": [300_000, 100_000, 200_000],
                    "doppler_ambiguity": np.asarray([24.0, 20.0, 22.0], dtype=np.float32),
                    "num_returns": [1, 2, 0],
                }
            ),
            "no sensor_timestamp column",
        ),
        (_clocked_scans([400_000, 500_000, 450_000]), "does not increase strictly"),
        (_clocked_scans([0, -50_000, -25_000]), "must be positive"),
        (_clocked_scans([500_000, 400_000, 450_000], np.asarray([80_000, -1_000, 90_000])), "not on the system clock"),
        (_clocked_scans([500_000, 400_000, 450_000], np.asarray([80_000, 600_000, 90_000])), "not on the system clock"),
    ],
)
def test_sensor_time_rejects_unusable_sensor_clocks(scans: pa.Table, match: str) -> None:
    detections = _detections([10, 12, 10], [0.0, 0.0, 0.0], [True, True, True])
    with pytest.raises(ValueError, match=match):
        _build_ars620_clip(
            scans=scans,
            dets=detections,
            clip_key="session_0_1000000",
            framerate=30.0,
            num_frames=30,
            time_source="sensor",
        )


@pytest.mark.L0
@pytest.mark.CPU
def test_loader_rejects_unknown_time_source() -> None:
    detections = _detections([10, 12, 10], [0.0, 0.0, 0.0], [True, True, True])
    with pytest.raises(ValueError, match="time_source"):
        _build_ars620_clip(
            scans=_clocked_scans([500_000, 400_000, 450_000]),
            dets=detections,
            clip_key="session_0_1000000",
            framerate=30.0,
            num_frames=30,
            time_source="camera",  # type: ignore[arg-type]
        )


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    "platform_name",
    [
        "hy8.1_jlr_l560v2_ts3",
        "hy8.1_jlr_x260_ts3",
        "customer_hy8.1_future_platform",
    ],
)
def test_rig_validation_accepts_hy8p1_platforms(platform_name: str) -> None:
    rig = {
        "rig": {
            "properties": {"platform_name": platform_name},
            "sensors": [
                {
                    "name": "radar:front:center",
                    "parameter": "file=radar.bin,codec=radar/conti_ars620_oms/310",
                }
            ],
        }
    }

    validate_ars620_rig(rig, clip_key="clip")


@pytest.mark.L0
@pytest.mark.CPU
def test_rig_validation_rejects_hy8_daimler_platform() -> None:
    rig = {
        "rig": {
            "properties": {"platform_name": "hy8_daimler"},
            "sensors": [{"name": "radar:front:center", "parameter": "file=radar.bin"}],
        }
    }

    with pytest.raises(ValueError, match="is not an ARS 620 platform"):
        validate_ars620_rig(rig, clip_key="clip")


@pytest.mark.L0
@pytest.mark.CPU
def test_camera_timestamp_alignment_rejects_incomplete_exposure_bounds() -> None:
    with pytest.raises(ValueError, match="requires at least 3 exposure bounds"):
        alignment.build_fractional_timestamps(
            np.asarray([150.0]),
            "session_0_1000000",
            framerate=30.0,
            num_frames=3,
            camera_start_us=np.asarray([100.0, 200.0]),
            camera_end_us=np.asarray([110.0, 210.0]),
            mode="camera_timestamp",
        )


def _exposure_bounds(
    *,
    framerate: float = 30.0,
    num_frames: int = 24,
    video_start_us: float = 1_000_000.0,
    scale: float = 1.0,
    offset_us: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame exposure bounds for a camera running at ``framerate``."""
    period_us = 1e6 / framerate
    start_us = video_start_us + np.arange(num_frames) * period_us
    return (start_us * scale + offset_us, (start_us + period_us) * scale + offset_us)


@pytest.mark.L0
@pytest.mark.CPU
def test_camera_timestamp_alignment_maps_a_scan_to_its_exposure_midpoint() -> None:
    """The accepting path, which the rest of the suite only ever rejects."""
    start_us, end_us = _exposure_bounds()
    midpoint_of_frame_7 = (start_us[7] + end_us[7]) / 2.0

    frames, label = alignment.build_fractional_timestamps(
        np.asarray([midpoint_of_frame_7]),
        "session_1000000_1500000",
        framerate=30.0,
        num_frames=24,
        camera_start_us=start_us,
        camera_end_us=end_us,
        mode="camera_timestamp",
    )

    np.testing.assert_allclose(frames, [7.0])
    assert label == alignment.CAMERA_TIMESTAMP_ALIGNMENT


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"scale": 1000.0}, "advance"),
        ({"framerate": 10.0}, "advance"),
        ({"offset_us": 3.6e9}, "do not overlap"),
    ],
    ids=["nanosecond_units", "wrong_frame_rate", "another_clips_window"],
)
def test_camera_timestamp_alignment_rejects_bounds_from_the_wrong_clock(
    kwargs: dict[str, float],
    match: str,
) -> None:
    """Self-consistent bounds can still belong to another clip or scale.

    Finite, ordered, strictly increasing bounds pass every value check yet
    assign every scan to the wrong frame, so the rate and the clip window have
    to be checked too. A shift of a frame or two is still undetectable here --
    that needs a trusted cross-reference, not a sanity bound.
    """
    start_us, end_us = _exposure_bounds(**kwargs)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match=match):
        alignment.build_fractional_timestamps(
            np.asarray([1_250_000.0]),
            "session_1000000_1500000",
            framerate=30.0,
            num_frames=24,
            camera_start_us=start_us,
            camera_end_us=end_us,
            mode="camera_timestamp",
        )


@pytest.mark.L0
@pytest.mark.CPU
def test_camera_timestamp_alignment_admits_real_period_jitter() -> None:
    """Real clips run 33,331-33,349 us per frame against a nominal 33,333.3.

    The rate check has to be loose enough for that and for the slightly longer
    period of the 354-frame clips, or it rejects good data.
    """
    for period_us in (33_331.5, 33_333.0, 33_349.0):
        start_us = 1_000_000.0 + np.arange(24) * period_us
        frames, label = alignment.build_fractional_timestamps(
            np.asarray([1_000_000.0 + period_us / 2.0]),
            "session_1000000_1500000",
            framerate=30.0,
            num_frames=24,
            camera_start_us=start_us,
            camera_end_us=start_us + period_us,
            mode="camera_timestamp",
        )
        np.testing.assert_allclose(frames, [0.0], atol=1e-9)
        assert label == alignment.CAMERA_TIMESTAMP_ALIGNMENT


@pytest.mark.L0
@pytest.mark.CPU
def test_auto_alignment_falls_back_when_camera_timestamps_are_incomplete() -> None:
    frames, label = alignment.build_fractional_timestamps(
        np.asarray([100_000.0]),
        "session_0_1000000",
        framerate=30.0,
        num_frames=30,
        camera_start_us=np.asarray([100.0, 200.0]),
        camera_end_us=np.asarray([110.0, 210.0]),
        mode="auto",
    )

    np.testing.assert_allclose(frames, [3.0])
    assert label == alignment.SYMMETRIC_ALIGNMENT


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("start_us", "end_us", "match"),
    [
        (np.asarray([100.0, np.nan, 300.0]), np.asarray([110.0, 210.0, 310.0]), "must be finite"),
        (np.asarray([100.0, 200.0, 300.0]), np.asarray([110.0, 190.0, 310.0]), "must not precede"),
        (np.asarray([100.0, 300.0, 200.0]), np.asarray([110.0, 310.0, 210.0]), "strictly increasing"),
    ],
    ids=["non_finite", "reversed_exposure", "non_monotonic_midpoints"],
)
def test_auto_alignment_rejects_malformed_camera_timestamps(
    start_us: np.ndarray,
    end_us: np.ndarray,
    match: str,
) -> None:
    """Corrupt bounds must reject the clip rather than degrade to symmetric.

    Bulk preprocessing runs in ``auto``, and it skips a clip that raises. Silently
    substituting the heuristic would instead write a mis-aligned raster into the
    dataset, where nothing downstream can tell it apart from a good one.
    """
    with pytest.raises(ValueError, match=match):
        alignment.build_fractional_timestamps(
            np.asarray([100_000.0]),
            "session_0_1000000",
            framerate=30.0,
            num_frames=3,
            camera_start_us=start_us,
            camera_end_us=end_us,
            mode="auto",
        )


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("start_us", "end_us", "match"),
    [
        (np.asarray([100.0, np.nan]), np.asarray([110.0, 210.0]), "must be finite"),
        (np.asarray([100.0, 200.0]), np.asarray([110.0, 190.0]), "must not precede"),
        (np.asarray([300.0, 200.0]), np.asarray([310.0, 210.0]), "strictly increasing"),
    ],
    ids=["non_finite", "reversed_exposure", "non_monotonic_midpoints"],
)
def test_auto_alignment_rejects_malformed_bounds_even_when_coverage_is_short(
    start_us: np.ndarray,
    end_us: np.ndarray,
    match: str,
) -> None:
    """Short coverage must not excuse corrupt values.

    Judging the length first classified a truncated array of corrupt bounds as
    merely incomplete, so ``auto`` swapped in the symmetric heuristic and wrote
    the clip. Corruption is evidence the record is untrustworthy at any length,
    while only wholly absent bounds are missing data.
    """
    with pytest.raises(ValueError, match=match):
        alignment.build_fractional_timestamps(
            np.asarray([100_000.0]),
            "session_0_1000000",
            framerate=30.0,
            num_frames=30,
            camera_start_us=start_us,
            camera_end_us=end_us,
            mode="auto",
        )


@pytest.mark.L0
@pytest.mark.CPU
def test_camera_timestamp_alignment_rejects_scans_outside_exposure_coverage() -> None:
    frames = alignment.fractional_frame_from_camera_timestamps(
        np.asarray([50.0, 150.0, 350.0]),
        start_us=np.asarray([100.0, 200.0, 300.0]),
        end_us=np.asarray([100.0, 200.0, 300.0]),
    )

    assert np.isnan(frames[0])
    assert frames[1] == 0.5
    assert np.isnan(frames[2])
