# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# -----------------------------------------------------------------------------

"""Round 12mr sensor map: the SD-map raster in any radar's frame.

Ported to the surround radar DiT branch without the tokenizer's raw Lance loader tests (that loader is not on this branch;
the DiT's own surround window extraction is tested in ``datasets/multiview/surround_radar_test.py``)."""

from __future__ import annotations

import io
import json
import os
import tarfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cosmos_framework.data.tokenizer.radar import multi_radar, sensor_map
from cosmos_framework.data.tokenizer.radar.grid import ELEVATION, GRID, MASK, unpack_occupied
from cosmos_framework.data.tokenizer.radar.multi_radar_test import (
    AZ,
    CLIP_KEY,
    DIST,
    _raw_tar,
    _sensor_members,
)
from cosmos_framework.data.tokenizer.radar.rasterizer import (
    DEFAULT_CONSTANTS_DIR,
    load_constants,
    load_returnability,
)

CLIP_START_US = 7745289900
NUM_FRAMES = 300
FRAME_US = 1e6 / 30.0
EGO_MPS = 10.0
SIGN_WORLD = np.array([40.0, 12.0, 1.5])  # a traffic sign ahead-left of the start pose
CORNER_RIG = {"t": [3.7, -0.9, 0.6]}


def _tar_of(members: dict[str, bytes]) -> bytes:
    sink = io.BytesIO()
    with tarfile.open(fileobj=sink, mode="w") as tar:
        for name, payload in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))
    return sink.getvalue()


def _npy(array: np.ndarray) -> bytes:
    sink = io.BytesIO()
    np.save(sink, array)
    return sink.getvalue()


def _map_payloads(sign_world: np.ndarray = SIGN_WORLD) -> dict[str, bytes]:
    """Ego driving +x at 10 m/s; one traffic sign; one car parked beside the road; camera at 30 fps."""
    poses = {}
    for frame in range(NUM_FRAMES):
        pose = np.eye(4)
        pose[0, 3] = EGO_MPS * frame / 30.0
        poses[f"{CLIP_KEY}.{frame:06d}.vehicle_pose.npy"] = _npy(pose)
    stamps = {
        f"{CLIP_KEY}.{frame:06d}.start_end_timestamp.json": json.dumps(
            {
                "start_microseconds_system": CLIP_START_US + frame * FRAME_US,
                "end_microseconds_system": CLIP_START_US + frame * FRAME_US + 8000.0,
            }
        ).encode()
        for frame in range(NUM_FRAMES)
    }
    sign = {"labels": [{"labelData": {"shape3d": {"polyline3d": {"vertices": [sign_world.tolist()]}}}}]}
    car = np.eye(4)
    car[:3, 3] = [25.0, -6.0, 0.8]
    objects = {
        f"{CLIP_KEY}.{frame:06d}.all_object_info.json": json.dumps(
            {
                "car0": {
                    "object_type": "Automobile",
                    "object_is_moving": False,
                    "object_to_world": car.tolist(),
                    "object_lwh": [4.5, 1.9, 1.5],
                }
            }
        ).encode()
        for frame in range(NUM_FRAMES)
    }
    return {
        sensor_map.POSE_STREAM_ID: _tar_of(poses),
        sensor_map.CAMERA_TIMESTAMP_STREAM_ID: _tar_of(stamps),
        sensor_map.GEOMETRY_STREAM_IDS["3d_traffic_signs"]: _tar_of(
            {f"{CLIP_KEY}.traffic_signs.json": json.dumps(sign).encode()}
        ),
        sensor_map.OBJECT_INFO_STREAM_ID: _tar_of(objects),
    }


def _rig(corner_roll: float) -> dict[str, Any]:
    return {
        "rig": {
            "properties": {"platform_name": "hy8.1_daimler_test"},
            "sensors": [
                {
                    "name": "radar:front:center",
                    "nominalSensor2Rig_FLU": {"roll-pitch-yaw": [0.0, 0.0, 0.0], "t": [3.9, 0.0, 0.6]},
                },
                {
                    "name": "radar:corner:front:left",
                    "nominalSensor2Rig_FLU": {"roll-pitch-yaw": [corner_roll, 0.0, 45.0], **CORNER_RIG},
                },
            ],
        }
    }


def _radar_tar() -> bytes:
    members = _sensor_members(
        "radar_front_center", family=multi_radar.FAMILY_ARS620, azimuth=AZ, distance=DIST, n_scans=40
    ) | _sensor_members(
        "radar_corner_front_left", family=multi_radar.FAMILY_HELLA_GEN6, azimuth=AZ, distance=DIST, n_scans=40
    )
    return _raw_tar(members)


def _constants() -> tuple[dict, dict, dict]:
    norms, codes = load_constants(DEFAULT_CONSTANTS_DIR)
    return norms, codes, load_returnability(DEFAULT_CONSTANTS_DIR)


def _map(
    sensor: str, corner_roll: float = 0.0, *, undo_mount: bool = True, scans: int = 2
) -> tuple[np.ndarray, np.ndarray]:
    norms, codes, ret = _constants()
    rig = _rig(corner_roll)
    window = multi_radar.load_sensor_window(
        _radar_tar(), multi_radar.SENSORS_BY_NAME[sensor], rig_json=rig, clip_key=CLIP_KEY
    )
    context = sensor_map.load_map_context(_map_payloads(), codes=codes, returnability=ret)
    chosen = sensor_map.map_usable_scans(window, context, clip_key=CLIP_KEY)[:scans]
    raster = sensor_map.rasterize_sensor_map(
        window,
        chosen,
        context,
        rig_json=rig,
        clip_key=CLIP_KEY,
        norms=norms,
        codes=codes,
        returnability=ret,
        undo_mount=undo_mount,
    )
    return raster, chosen


@pytest.mark.L0
@pytest.mark.CPU
def test_front_map_matches_the_processing_pipeline() -> None:
    """The on-the-fly front map equals what ``rasterizer.process_clip`` writes for the same inputs."""
    from cosmos_framework.data.tokenizer.radar.rasterizer import process_clip

    raster, chosen = _map("radar_front_center", scans=3)
    payloads = _map_payloads()
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        label_dir = Path(tmp)
        (label_dir / "3d_traffic_signs.tar").write_bytes(payloads[sensor_map.GEOMETRY_STREAM_IDS["3d_traffic_signs"]])
        (label_dir / "all_object_info.tar").write_bytes(payloads[sensor_map.OBJECT_INFO_STREAM_ID])
        front_only = _raw_tar(
            _sensor_members(
                "radar_front_center", family=multi_radar.FAMILY_ARS620, azimuth=AZ, distance=DIST, n_scans=40
            )
        )
        out = process_clip(
            radar_tar=front_only,
            vehicle_pose_tar=payloads[sensor_map.POSE_STREAM_ID],
            rig_json=_rig(0.0),
            clip_key=CLIP_KEY,
            num_frames=NUM_FRAMES,
            framerate=30.0,
            constants_dir=DEFAULT_CONSTANTS_DIR,
            label_src=label_dir,
            timestamp_tar=payloads[sensor_map.CAMERA_TIMESTAMP_STREAM_ID],
            workers=1,
            # The framework's processing default is still host time; the surround map (like v8's data) is sensor time.
            time_source="sensor",
        )
    with tarfile.open(fileobj=io.BytesIO(out)) as tar:
        manifest = json.load(tar.extractfile("manifest.json"))
        by_scan = {scan["scan_index"]: scan for scan in manifest["scans"]}
        for t, scan in enumerate(chosen):
            z = np.load(io.BytesIO(tar.extractfile(by_scan[int(scan)]["file"]).read()))
            reference = unpack_occupied(z["map_row"], z["map_col"], z["map_values"], range_bins=1024, azimuth_cols=1024)
            from cosmos_framework.data.tokenizer.radar.rasterizer import pack_occupied

            ours = unpack_occupied(*pack_occupied(raster[t]), range_bins=1024, azimuth_cols=1024)
            assert int(reference[MASK].sum()) > 0
            np.testing.assert_array_equal(ours, reference)


@pytest.mark.L0
@pytest.mark.CPU
def test_upside_down_corner_map_is_mirrored_back_like_its_detections() -> None:
    upright, _ = _map("radar_corner_front_left", 0.0)
    raw_flipped, _ = _map("radar_corner_front_left", 180.0, undo_mount=False)
    corrected, _ = _map("radar_corner_front_left", 180.0)
    assert int(upright[:, MASK].sum()) > 0
    # Rolled 180 deg the raw-frame map is the mirror image; the corrected map is the upright one (column and
    # elevation sign restored). Elevation normalisation is odd, so the corrected raster equals the upright one.
    assert not np.array_equal(raw_flipped[:, MASK], upright[:, MASK])
    np.testing.assert_array_equal(corrected[:, MASK], upright[:, MASK])
    np.testing.assert_allclose(corrected, upright, atol=1e-6)
    # The corner's detections get the same rule: the roll-180 window's azimuth / elevation are the negated values.
    corner = multi_radar.SENSORS_BY_NAME["radar_corner_front_left"]
    up = multi_radar.load_sensor_window(_radar_tar(), corner, rig_json=_rig(0.0), clip_key=CLIP_KEY)
    fl = multi_radar.load_sensor_window(_radar_tar(), corner, rig_json=_rig(180.0), clip_key=CLIP_KEY)
    np.testing.assert_array_equal(fl.clip.azimuth, -up.clip.azimuth)
    np.testing.assert_array_equal(fl.clip.elevation, -up.clip.elevation)


@pytest.mark.L0
@pytest.mark.CPU
def test_the_sign_lands_where_the_geometry_says_in_each_sensor_frame() -> None:
    """A world point maps to the expected range / azimuth cell in the front and in a yawed corner frame."""
    for sensor, yaw_deg, mount_t in (
        ("radar_front_center", 0.0, np.array([3.9, 0.0, 0.6])),
        ("radar_corner_front_left", 45.0, np.array(CORNER_RIG["t"])),
    ):
        raster, chosen = _map(sensor, scans=1)
        norms, codes, ret = _constants()
        window = multi_radar.load_sensor_window(
            _radar_tar(), multi_radar.SENSORS_BY_NAME[sensor], rig_json=_rig(0.0), clip_key=CLIP_KEY
        )
        context = sensor_map.load_map_context(_map_payloads(), codes=codes, returnability=ret)
        frame = sensor_map.scan_frames(window, context, clip_key=CLIP_KEY)[int(chosen[0])]
        ego_x = EGO_MPS * frame / 30.0
        rel = SIGN_WORLD - np.array([ego_x, 0.0, 0.0]) - mount_t
        yaw = np.radians(yaw_deg)
        x = np.cos(yaw) * rel[0] + np.sin(yaw) * rel[1]
        y = -np.sin(yaw) * rel[0] + np.cos(yaw) * rel[1]
        azimuth = np.degrees(np.arctan2(y, x))
        rng = float(np.linalg.norm([x, y, rel[2]]))
        row = int(rng / 0.25)
        col = int((60.0 - azimuth) / 120.0 * 1024)
        occupied = raster[0, MASK] > 0
        window_cells = occupied[max(row - 3, 0) : row + 4, max(col - 3, 0) : col + 4]
        assert window_cells.any(), (sensor, row, col, azimuth, rng)


@pytest.mark.L0
@pytest.mark.CPU
def test_the_sign_lands_where_the_geometry_says_in_the_rear_corner_frames() -> None:
    """Rear corners yawed +/-135 deg look backwards, which the 45 deg corner does not cover.

    A world point behind the ego must land in each rear corner's own cells. The yaws and mounts are the rear corners of
    the rig (packages/cosmos-benchmarks/.../omnidreams/multiview/tests/data/mads_rig.json: yaw +/-135 degrees,
    t = [-0.858, +/-0.723, 0.54]); the right corner's 180 degree roll is left out here, the upside-down mount is covered
    by the flip tests."""
    sign_world = np.array([-8.0, 0.0, 1.5])  # behind the rear axle, on the centre line: in both rear corners' view
    rear_sensors = (
        ("radar_corner_rear_left", "radar:corner:rear:left", 135.0, [-0.858, 0.723, 0.54]),
        ("radar_corner_rear_right", "radar:corner:rear:right", -135.0, [-0.858, -0.723, 0.54]),
    )
    rig = _rig(0.0)
    members: dict[str, bytes] = {}
    for name, rig_name, yaw_deg, mount_t in rear_sensors:
        rig["rig"]["sensors"].append(
            {"name": rig_name, "nominalSensor2Rig_FLU": {"roll-pitch-yaw": [0.0, 0.0, yaw_deg], "t": mount_t}}
        )
        members |= _sensor_members(name, family=multi_radar.FAMILY_HELLA_GEN6, azimuth=AZ, distance=DIST, n_scans=40)
    radar_tar = _raw_tar(members)
    norms, codes, ret = _constants()
    context = sensor_map.load_map_context(_map_payloads(sign_world), codes=codes, returnability=ret)
    for name, rig_name, yaw_deg, mount_t in rear_sensors:
        sensor = multi_radar.SENSORS_BY_NAME[name]
        window = multi_radar.load_sensor_window(radar_tar, sensor, rig_json=rig, clip_key=CLIP_KEY)
        chosen = sensor_map.map_usable_scans(window, context, clip_key=CLIP_KEY)[:1]
        raster = sensor_map.rasterize_sensor_map(
            window,
            chosen,
            context,
            rig_json=rig,
            clip_key=CLIP_KEY,
            norms=norms,
            codes=codes,
            returnability=ret,
            undo_mount=True,
        )
        frame = sensor_map.scan_frames(window, context, clip_key=CLIP_KEY)[int(chosen[0])]
        rel = sign_world - np.array([EGO_MPS * frame / 30.0, 0.0, 0.0]) - np.array(mount_t)
        yaw = np.radians(yaw_deg)
        x = np.cos(yaw) * rel[0] + np.sin(yaw) * rel[1]
        y = -np.sin(yaw) * rel[0] + np.cos(yaw) * rel[1]
        azimuth = np.degrees(np.arctan2(y, x))
        assert abs(azimuth) < 55.0, (name, azimuth)  # inside the sensor's own field of view
        row = int(float(np.linalg.norm([x, y, rel[2]])) / 0.25)
        col = int((60.0 - azimuth) / 120.0 * 1024)
        occupied = raster[0, MASK] > 0
        assert occupied[max(row - 3, 0) : row + 4, max(col - 3, 0) : col + 4].any(), (name, row, col, azimuth)


@pytest.mark.L0
@pytest.mark.CPU
def test_map_context_needs_its_required_streams() -> None:
    _, codes, ret = _constants()
    with pytest.raises(ValueError, match="map streams missing"):
        sensor_map.load_map_context({}, codes=codes, returnability=ret)


@pytest.mark.L1
@pytest.mark.CPU
def test_real_heldout_front_map_matches_the_registered_processed_raster() -> None:
    """Real-data parity (needs SENSOR_MAP_PARITY_DIR with <key>.raw.tar, <key>.proc.tar and <key>/ map assets)."""
    root = os.environ.get("SENSOR_MAP_PARITY_DIR")
    if not root:
        pytest.skip("SENSOR_MAP_PARITY_DIR not set")
    from cosmos_framework.data.tokenizer.radar.rasterizer import pack_occupied

    norms, codes, ret = _constants()
    root_path = Path(root)
    keys = sorted(p.name.removesuffix(".proc.tar") for p in root_path.glob("*.proc.tar"))
    assert keys
    for key in keys:
        extras = root_path / key
        payloads = {p.stem: p.read_bytes() for p in extras.iterdir() if p.suffix == ".tar"}
        rig = json.loads((extras / "rdshq_rig.json").read_bytes())
        context = sensor_map.load_map_context(payloads, codes=codes, returnability=ret)
        window = multi_radar.load_sensor_window(
            (root_path / f"{key}.raw.tar").read_bytes(), multi_radar.SENSORS[0], rig_json=rig, clip_key=key
        )
        with tarfile.open(root_path / f"{key}.proc.tar") as proc:
            manifest = json.load(proc.extractfile("manifest.json"))
            for scan in manifest["scans"][:: max(1, len(manifest["scans"]) // 4)][:4]:
                z = np.load(io.BytesIO(proc.extractfile(scan["file"]).read()))
                reference = unpack_occupied(
                    z["map_row"], z["map_col"], z["map_values"], range_bins=1024, azimuth_cols=1024
                )
                ours = sensor_map.rasterize_sensor_map(
                    window,
                    np.array([scan["scan_index"]]),
                    context,
                    rig_json=rig,
                    clip_key=key,
                    norms=norms,
                    codes=codes,
                    returnability=ret,
                    undo_mount=False,
                )[0]
                np.testing.assert_array_equal(
                    unpack_occupied(*pack_occupied(ours), range_bins=1024, azimuth_cols=1024), reference
                )
    assert GRID.name == "uniform1024" and ELEVATION != MASK


@pytest.mark.L0
@pytest.mark.CPU
def test_sensor_velocities_are_each_mounts_own_motion_with_the_yaw_lever_arm() -> None:
    """A yawing rig: each radar's velocity is v_rig + w x r at its own mount, rotated into its frame (not the front's)."""
    speed, yaw_rate, frames = 12.0, 0.3, 90  # m/s, rad/s, camera frames at 30 fps
    poses = np.repeat(np.eye(4)[None], frames, axis=0)
    for frame in range(frames):
        heading = yaw_rate * frame / 30.0
        c, s = np.cos(heading), np.sin(heading)
        poses[frame, :3, :3] = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        # Circle of radius speed / yaw_rate: the rig's own (rear-axle) velocity is (speed, 0, 0) in the rig frame.
        poses[frame, :2, 3] = speed / yaw_rate * np.array([s, 1.0 - c])
    at = np.array([30.0, 45.5])
    for roll in (0.0, 180.0):
        rig = _rig(roll)
        front = sensor_map.sensor_velocities(poses, at, rig_json=rig, rig_name="radar:front:center")
        corner = sensor_map.sensor_velocities(poses, at, rig_json=rig, rig_name="radar:corner:front:left")
        omega = np.array([0.0, 0.0, yaw_rate])
        for velocity, lever, yaw_deg in (
            (front, np.array([3.9, 0.0, 0.6]), 0.0),
            (corner, np.array(CORNER_RIG["t"]), 45.0),
        ):
            rig_velocity = np.array([speed, 0.0, 0.0]) + np.cross(omega, lever)  # rig frame
            yaw = np.radians(yaw_deg)
            # Rig -> sensor frame (sensor yawed by yaw_deg; an upside-down mount is mirrored back, so it reads the same).
            expected = np.array(
                [
                    np.cos(yaw) * rig_velocity[0] + np.sin(yaw) * rig_velocity[1],
                    -np.sin(yaw) * rig_velocity[0] + np.cos(yaw) * rig_velocity[1],
                    rig_velocity[2],
                ]
            )
            np.testing.assert_allclose(velocity, np.repeat(expected[None], len(at), axis=0), atol=2e-3)
        # The front's speed is not the corner's (different lever arms), and the corner's motion is off its boresight.
        assert abs(np.linalg.norm(front[0]) - np.linalg.norm(corner[0])) > 0.2
        assert corner[0, 1] < -0.5 * np.linalg.norm(corner[0])
