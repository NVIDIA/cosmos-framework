# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Regression tests for ARS 620 Doppler and object-motion rasterization."""

from __future__ import annotations  # noqa: I001

import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pytest
from cosmos_framework.data.tokenizer.radar import labels as V
from cosmos_framework.data.tokenizer.radar import rasterizer as R
from scipy.spatial.transform import Rotation


def _box(object_id: str, x: float) -> V.ObjectBox:
    object_to_world = np.eye(4)
    object_to_world[0, 3] = x
    return V.ObjectBox(
        object_id=object_id,
        object_type="Automobile",
        is_moving=True,
        object_to_world=object_to_world,
        lwh=np.asarray([4.0, 2.0, 1.5]),
    )


@pytest.mark.L0
@pytest.mark.CPU
def test_load_class_geometry_groups_label_subtypes(tmp_path: Path) -> None:
    payload = json.dumps(
        {
            "labels": [
                {
                    "labelData": {
                        "shape3d": {
                            "polyline3d": {"vertices": [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]},
                            "attributes": [{"name": "pole_type", "text": "TREE"}],
                        }
                    }
                }
            ]
        }
    ).encode()
    tar_path = tmp_path / "3d_poles.tar"
    with tarfile.open(tar_path, mode="w") as archive:
        member = tarfile.TarInfo("labels.json")
        member.size = len(payload)
        archive.addfile(member, io.BytesIO(payload))

    geometry = V.load_class_geometry(tmp_path)

    assert list(geometry) == ["poles:TREE"]
    np.testing.assert_array_equal(geometry["poles:TREE"][0], [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])


@pytest.mark.L0
@pytest.mark.CPU
def test_phase_round_trip_wraps_into_ambiguity_interval() -> None:
    velocity = np.asarray([-40.0, -12.0, -1.0, 0.0, 2.0, 11.0, 35.0])
    ambiguity = np.asarray([18.59, 20.0, 22.18, 22.18, 24.0, 25.98, 25.98])
    sine, cosine = R.phase_of(velocity, ambiguity)
    decoded = R.velocity_of(sine, cosine, ambiguity)
    half = ambiguity / 2.0
    expected = np.mod(velocity + half, ambiguity) - half
    np.testing.assert_allclose(decoded, expected, atol=1e-12)
    np.testing.assert_allclose(sine**2 + cosine**2, 1.0, atol=1e-12)


@pytest.mark.L0
@pytest.mark.CPU
def test_both_azimuth_boundaries_land_inside_grid() -> None:
    row, col, inside = R.cell_of(
        np.asarray([1.0, 1.0, 1.0]),
        np.asarray([R.GRID.azimuth_span_deg, -R.GRID.azimuth_span_deg, R.GRID.azimuth_span_deg + 0.01]),
    )
    np.testing.assert_array_equal(row, [4, 4, 4])
    np.testing.assert_array_equal(col, [0, R.GRID.azimuth_cols - 1, 0])
    np.testing.assert_array_equal(inside, [True, True, False])


@pytest.mark.L0
@pytest.mark.CPU
def test_range_rate_uses_negative_closing_sign() -> None:
    line_of_sight = np.asarray([[1.0, 0.0, 0.0]])
    ego_velocity = np.asarray([12.0, 0.0, 0.0])
    np.testing.assert_allclose(R.range_rate(line_of_sight, ego_velocity, np.zeros(3)), [-12.0])
    np.testing.assert_allclose(R.range_rate(line_of_sight, ego_velocity, ego_velocity), [0.0])
    np.testing.assert_allclose(R.range_rate(line_of_sight, ego_velocity, np.asarray([-3.0, 0.0, 0.0])), [-15.0])


@pytest.mark.L0
@pytest.mark.CPU
def test_sensor_velocity_includes_rotating_mount_lever_arm() -> None:
    framerate = 30.0
    angular_rate = 0.4
    half_step_seconds = 0.5 / framerate
    transforms = np.repeat(np.eye(4)[None], 3, axis=0)
    # Shape (N, 1) rather than (N,): scipy 1.18 requires the last axis of
    # ``angles`` to match the number of axes in the sequence, so a flat list of
    # three angles against the single-axis "z" is rejected there. The 2-D form
    # means one angle per rotation on both the older and newer scipy.
    yaw_per_frame = np.asarray([[-angular_rate * half_step_seconds], [0.0], [angular_rate * half_step_seconds]])
    transforms[:, :3, :3] = Rotation.from_euler("z", yaw_per_frame).as_matrix()
    sensor_to_rig = np.eye(4)
    sensor_to_rig[0, 3] = 3.8
    velocity = R.sensor_velocity_from_transforms(transforms, sensor_to_rig, framerate)
    expected_y = angular_rate * sensor_to_rig[0, 3]
    np.testing.assert_allclose(velocity, [0.0, expected_y, 0.0], atol=1e-4)


@pytest.mark.L0
@pytest.mark.CPU
def test_pose_interpolation_never_reuses_another_clips_rotations() -> None:
    """A freed pose array's address must not resolve to its Slerp.

    Clips are processed in sequence and each frees its poses before the next
    allocates, so CPython readily hands the next clip the same address. Keying
    the cache on that address alone returned the earlier clip's rotations while
    translations were still read from the new array, which paints every map and
    object cell of the clip at the wrong heading.
    """
    frames = np.asarray([2.5, 4.0])

    def poses_with_heading(yaw_deg: float) -> np.ndarray:
        rotation = Rotation.from_euler("z", yaw_deg, degrees=True).as_matrix()
        track = np.repeat(np.eye(4)[None], 8, axis=0)
        track[:, :3, :3] = rotation
        return track

    headings = []
    for yaw in (0.0, 90.0, -45.0, 180.0):
        poses = poses_with_heading(yaw)
        interpolated = R.interpolate_poses_at(poses, frames)
        headings.append(Rotation.from_matrix(interpolated[:, :3, :3]).as_euler("xyz", degrees=True)[:, 2])
        del poses  # mimic the per-clip lifetime in process_one_shard

    for yaw, recovered in zip((0.0, 90.0, -45.0, 180.0), headings, strict=True):
        np.testing.assert_allclose(np.abs(recovered), abs(yaw), atol=1e-9)


@pytest.mark.L0
@pytest.mark.CPU
def test_object_velocity_uses_central_and_one_sided_differences() -> None:
    boxes = [
        [_box("persistent", 0.0)],
        [_box("persistent", 1.0), _box("appearing", 10.0), _box("disappearing", 19.5)],
        [_box("persistent", 2.0), _box("appearing", 10.5), _box("disappearing", 20.0)],
        [_box("persistent", 3.0), _box("appearing", 11.0)],
    ]
    middle = R.object_velocities(boxes, 2, framerate=10.0)
    np.testing.assert_allclose(middle["persistent"], [10.0, 0.0, 0.0])
    np.testing.assert_allclose(middle["appearing"], [5.0, 0.0, 0.0])
    np.testing.assert_allclose(middle["disappearing"], [5.0, 0.0, 0.0])

    first = R.object_velocities(boxes, 0, framerate=10.0)
    np.testing.assert_allclose(first["persistent"], [10.0, 0.0, 0.0])


def _accelerating_clip_tables(latency_us: np.ndarray) -> tuple[object, object]:
    """Five ARS 620 scans 50 ms apart on the sensor clock, each arriving after its own latency."""
    import pyarrow as pa

    scan_index = np.arange(5, dtype=np.int64)
    sensor_us = 600_000 + 50_000 * scan_index
    scans = pa.table(
        {
            "scan_index": scan_index,
            "timestamp": sensor_us + latency_us,
            "sensor_timestamp": sensor_us,
            "doppler_ambiguity": np.full(5, 20.0, dtype=np.float32),
            "num_returns": np.ones(5, dtype=np.int64),
        }
    )
    detections = pa.table(
        {
            "scan_index": scan_index,
            "azimuth": np.zeros(5, dtype=np.float32),
            "elevation": np.zeros(5, dtype=np.float32),
            "elevation_validity": np.ones(5, dtype=bool),
            "distance": np.full(5, 10.0, dtype=np.float32),
            "radial_velocity": np.zeros(5, dtype=np.float32),
            "rcs": np.ones(5, dtype=np.float32),
            "snr": np.ones(5, dtype=np.float32),
        }
    )
    return scans, detections


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("time_source", ["sensor", "host"])
def test_dump_clip_evaluates_pose_and_frame_tags_at_the_chosen_scan_time(tmp_path: Path, time_source: str) -> None:
    """Under constant acceleration the ego speed pins down the time the pose was evaluated at."""
    from cosmos_framework.data.tokenizer.radar import alignment
    from cosmos_framework.data.tokenizer.radar.ars620 import _build_ars620_clip

    framerate, num_frames, accel = 30.0, 60, 4.0
    clip_key = "session_0_2000000"  # 2 s window == 60 frames, so frame = t_us * 30 / 1e6
    latency_us = np.asarray([71_000, 88_000, 104_500, 123_000, 79_250], dtype=np.int64)  # varies per scan
    scans, detections = _accelerating_clip_tables(latency_us)
    clip = _build_ars620_clip(
        scans=scans,
        dets=detections,
        clip_key=clip_key,
        framerate=framerate,
        num_frames=num_frames,
        time_source=time_source,  # type: ignore[arg-type]
    )
    poses = np.repeat(np.eye(4)[None], num_frames, axis=0)
    seconds = np.arange(num_frames) / framerate
    poses[:, 0, 3] = 0.5 * accel * seconds**2
    frames, label = alignment.build_fractional_frame(
        clip, clip_key, framerate=framerate, num_frames=num_frames, mode="symmetric"
    )
    scan_frames, _ = alignment.build_fractional_scan_frame(
        clip, clip_key, framerate=framerate, num_frames=num_frames, mode="symmetric"
    )
    norms, codes = R.load_constants(R.DEFAULT_CONSTANTS_DIR)
    returnability = R.load_returnability(R.DEFAULT_CONSTANTS_DIR)
    R.dump_clip(
        clip,
        frames,
        R.prepare_static_samples({}, codes, returnability),
        R.empty_object_boxes(num_frames),
        poses,
        np.eye(4),
        norms,
        codes,
        returnability,
        tmp_path,
        clip_key=clip_key,
        framerate=framerate,
        num_frames=num_frames,
        stride=1,
        alignment=label,
        scan_frame_axis=scan_frames,
        workers=1,
    )
    manifest = json.loads((tmp_path / "manifest.json").read_text())

    sensor_us = 600_000 + 50_000 * np.arange(5)
    host_us = sensor_us + latency_us
    placed_us = sensor_us if time_source == "sensor" else host_us
    assert manifest["time_source"] == time_source
    assert [scan["sensor_timestamp_us"] for scan in manifest["scans"]] == sensor_us.tolist()
    assert [scan["host_timestamp_us"] for scan in manifest["scans"]] == host_us.tolist()
    assert [scan["timestamp_us"] for scan in manifest["scans"]] == placed_us.tolist()
    expected_frame = placed_us * framerate / 1e6
    np.testing.assert_allclose([scan["video_frame"] for scan in manifest["scans"]], expected_frame, atol=1e-9)
    assert [scan["camera_frame_id"] for scan in manifest["scans"]] == np.rint(expected_frame).astype(int).tolist()
    # Central differences of a quadratic path are exact: speed = a * t at the scan's own time.
    np.testing.assert_allclose(
        [scan["ego_speed_mps"] for scan in manifest["scans"]], accel * placed_us / 1e6, rtol=1e-9
    )


@pytest.mark.L0
@pytest.mark.CPU
def test_output_prefix_must_match_time_source() -> None:
    from cosmos_framework.data.tokenizer.radar import mads as M

    root = "s3://bucket/mads-large-dm/v1/Germany_20s/resolution_1080/aspect_ratio_16_9/frames_10_30"
    with pytest.raises(ValueError, match="must contain 'sensortime'"):
        M.check_output_prefix_matches_time_source(f"{root}/{M.OUTPUT_RADAR_BEV_PREFIX}/", "sensor")
    with pytest.raises(ValueError, match="must contain 'sensortime'"):
        M.check_output_prefix_matches_time_source(f"{root}/{M.OUTPUT_RADAR_BEV_PREFIX_LEGACY}", "sensor")
    with pytest.raises(ValueError, match="sensor-time prefix"):
        M.check_output_prefix_matches_time_source(f"{root}/{M.OUTPUT_RADAR_BEV_PREFIX_SENSOR_TIME}", "host")
    M.check_output_prefix_matches_time_source(f"{root}/{M.OUTPUT_RADAR_BEV_PREFIX_SENSOR_TIME}", "sensor")
    M.check_output_prefix_matches_time_source(f"{root}/{M.OUTPUT_RADAR_BEV_PREFIX}", "host")
    assert M.curated_radar_bev_kind("sensor") == M.OUTPUT_RADAR_BEV_PREFIX_SENSOR_TIME
    assert M.curated_radar_bev_kind("host") == M.OUTPUT_CURATED_RADAR_BEV_KEY


@pytest.mark.L0
@pytest.mark.CPU
def test_custom_output_prefix_holds_one_clock(tmp_path: Path) -> None:
    """A custom destination is either sensor-time (named so) or host-time, never both: an interrupted
    host-time run cannot be resumed in sensor mode under the same root, nor the reverse."""
    from cosmos_framework.data.tokenizer.radar import mads as M

    for custom in ("s3://bucket/radar-custom", str(tmp_path / "out")):
        M.check_output_prefix_matches_time_source(custom, "host")
        with pytest.raises(ValueError, match="must contain 'sensortime'"):
            M.check_output_prefix_matches_time_source(custom, "sensor")
    for custom in ("s3://bucket/radar-custom-sensortime", str(tmp_path / "radar_sensortime" / "out")):
        M.check_output_prefix_matches_time_source(custom, "sensor")
        with pytest.raises(ValueError, match="sensor-time prefix"):
            M.check_output_prefix_matches_time_source(custom, "host")


@pytest.mark.L0
@pytest.mark.CPU
def test_rasterizer_cli_checks_every_destination_clock_before_writing(tmp_path: Path) -> None:
    """Regression: the standalone rasterizer wrote ``--out`` / ``--dump-dir`` without the clock check."""
    inputs = ["--radar-tar", str(tmp_path / "missing.tar"), "--src", str(tmp_path / "src"), "--clip-key", "k"]
    host_out, sensor_out = tmp_path / "out", tmp_path / "out_sensortime"
    with pytest.raises(ValueError, match="must contain 'sensortime'"):
        R.main([*inputs, "--out", str(host_out), "--time-source", "sensor"])
    with pytest.raises(ValueError, match="sensor-time prefix"):
        R.main([*inputs, "--out", str(sensor_out)])  # host time is the default
    with pytest.raises(ValueError, match="must contain 'sensortime'"):
        R.main([*inputs, "--out", str(sensor_out), "--time-source", "sensor", "--dump", "--dump-dir", str(host_out)])
    assert not host_out.exists() and not sensor_out.exists()  # refused before any write


@pytest.mark.L0
@pytest.mark.CPU
def test_unset_time_source_keeps_host_time() -> None:
    """Callers and CLIs that do not pass a time source keep the pre-fix (host arrival) clock."""
    import inspect

    from cosmos_framework.data.tokenizer.radar import ars620

    assert ars620.DEFAULT_TIME_SOURCE == "host"
    for fn in (ars620.load_ars620, ars620.load_ars620_from_bytes, R.process_clip):
        assert inspect.signature(fn).parameters["time_source"].default == "host"


@pytest.mark.L0
@pytest.mark.CPU
def test_wide_projection_pairs_returns_and_map_without_changing_default_grid() -> None:
    norms, codes = R.load_constants(R.DEFAULT_CONSTANTS_DIR)
    shape = R.Grid(range_bins=128, azimuth_cols=192, range_span_m=326.0, azimuth_span_deg=90.0)
    angle = np.radians(75.0)
    static = [(1.0, "painted_marking", "point", np.array([[300 * np.cos(angle), 300 * np.sin(angle), 0.0]]))]
    for projection, expected_count in [(shape, 1), (R.GRID, 0)]:
        target, row, col = R.rasterize_detections(
            distance=np.array([300.0]),
            azimuth=np.array([angle]),
            elevation=np.zeros(1),
            radial_velocity=np.array([-10.0]),
            doppler_ambiguity=np.array([115.08]),
            rcs=np.zeros(1),
            snr=np.zeros(1),
            norms=norms,
            shape=projection,
        )
        control, _, map_row, map_col = R.rasterize_map(
            static,
            [],
            np.eye(4),
            np.array([2.0, 0.0, 0.0]),
            115.08,
            norms,
            codes,
            {},
            {},
            shape=projection,
        )
        assert target.shape == control.shape == (6, projection.range_bins, projection.azimuth_cols)
        assert len(row) == expected_count
        np.testing.assert_array_equal(map_row, row)
        np.testing.assert_array_equal(map_col, col)
        if expected_count:
            _, azimuths = R.cell_centres(projection)
            np.testing.assert_allclose(
                R.velocity_of(control[R.SIN_PHASE, row, col], control[R.COS_PHASE, row, col], 115.08),
                -2 * np.cos(azimuths[col]),
                atol=1e-5,
            )
