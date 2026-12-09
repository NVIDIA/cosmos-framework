# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# -----------------------------------------------------------------------------

"""The SD-map control rasterized on the fly in any radar's own polar frame (ported from the research tokenizer branch
r12mr-sensormap 2ff69e8 for the surround radar DiT).

The processed ``radar_bev`` tars carry the map raster only for the front ARS 620. Every input that raster was made
from is also an asset of the MADS Lance row:

* ``vehicle_pose`` (rig -> clip-origin world per camera frame), ``rdshq_front_camera_timestamp`` (exposure bounds);
* the SD-map geometry products ``rdshq_3d_{road_boundaries,poles,road_markings,crosswalks,wait_lines,lanelines,
  traffic_lights,traffic_signs}`` (the processing pipeline's ``labels.load_class_geometry`` products);
* ``rdshq_all_object_info`` (object boxes per camera frame);
* ``rdshq_rig`` (each radar's extrinsic).

``rasterize_sensor_map`` reproduces ``data/rasterizer.process_clip``'s map for one sensor and window: each scan is
placed on the camera clock by the sensor-time alignment the processing uses (``alignment.build_fractional_scan_frame``,
front-camera exposure bounds, ``auto``), the ego pose and velocity are interpolated there
(``rasterizer.build_cycle_pose_context``), and ``rasterizer.rasterize_map`` paints the world map through that
sensor's ``inv(sensor_to_rig)`` with the scan's true Doppler ambiguity (v8's box-difference object velocity; the
track fit is not used, so the map is the one v8 trained on). For the front ARS 620 this is the processing pipeline's
own computation, which the parity test checks against the registered processed rasters.

The map is painted in the radar's raw sensor frame, the same frame as its detections. A radar mounted upside down
reports both mirrored, and ``multi_radar.load_sensor_window`` flips its detections back; the map raster gets the same
flip here (azimuth columns reversed, elevation negated, as ``mount.undo_upside_down_mount``), so a sensor's map and
radar always agree with +azimuth to the sensor's left.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from cosmos_framework.data.tokenizer.radar import alignment as radar_alignment
from cosmos_framework.data.tokenizer.radar import labels, mount, multi_radar
from cosmos_framework.data.tokenizer.radar.grid import ELEVATION

POSE_STREAM_ID = "vehicle_pose"
CAMERA_TIMESTAMP_STREAM_ID = "rdshq_front_camera_timestamp"
OBJECT_INFO_STREAM_ID = "rdshq_all_object_info"
# Lance stream id of each geometry product the processing pipeline reads (``labels.GEOMETRY_PRODUCT_STEMS``).
GEOMETRY_STREAM_IDS: dict[str, str] = {stem: f"rdshq_{stem}" for stem in labels.GEOMETRY_PRODUCT_STEMS}
REQUIRED_MAP_STREAM_IDS: tuple[str, ...] = (POSE_STREAM_ID, CAMERA_TIMESTAMP_STREAM_ID)
OPTIONAL_MAP_STREAM_IDS: tuple[str, ...] = (OBJECT_INFO_STREAM_ID, *GEOMETRY_STREAM_IDS.values())
CAMERA_FRAMERATE = 30.0


@dataclass(frozen=True)
class MapContext:
    """Everything the map raster needs that does not depend on the sensor: poses, labels, camera clock."""

    poses: np.ndarray  # [F, 4, 4] rig -> clip-origin world, one per camera frame
    boxes: list[list[labels.ObjectBox]]  # per camera frame
    static_jobs: list[tuple[float, str, str, np.ndarray]]  # ``rasterizer.prepare_static_samples``
    camera_start_us: np.ndarray | None  # [F] front-camera exposure start (system clock)
    camera_end_us: np.ndarray | None
    num_frames: int


def load_map_context(
    payloads: dict[str, bytes],
    *,
    codes: dict[str, tuple[int, int]],
    returnability: dict[str, float],
) -> MapContext:
    """Decode a row's map streams (``stream_id -> bytes``) into a ``MapContext``.

    Pose and camera timestamps are required (no pose, no map); a missing object or geometry product is an empty
    product, exactly as the processing pipeline treats an absent label tar.
    """
    from cosmos_framework.data.tokenizer.radar.mads import load_front_camera_timestamps_from_bytes
    from cosmos_framework.data.tokenizer.radar.rasterizer import (
        empty_object_boxes,
        prepare_static_samples,
    )

    missing = [stream for stream in REQUIRED_MAP_STREAM_IDS if stream not in payloads]
    if missing:
        raise ValueError(f"map streams missing: {missing}")
    poses = labels.load_vehicle_poses_from_bytes(payloads[POSE_STREAM_ID])
    object_payload = payloads.get(OBJECT_INFO_STREAM_ID)
    boxes = labels.load_object_boxes_from_bytes(object_payload) if object_payload else empty_object_boxes(len(poses))
    geometry = labels.load_class_geometry_from_bytes(
        {stem: payloads[stream] for stem, stream in GEOMETRY_STREAM_IDS.items() if stream in payloads}
    )
    _, start_us, end_us = load_front_camera_timestamps_from_bytes(payloads[CAMERA_TIMESTAMP_STREAM_ID])
    return MapContext(
        poses=poses,
        boxes=boxes,
        static_jobs=prepare_static_samples(geometry, codes, returnability),
        camera_start_us=np.asarray(start_us, dtype=np.float64),
        camera_end_us=np.asarray(end_us, dtype=np.float64),
        num_frames=len(poses),
    )


def scan_frames(window: multi_radar.SensorWindow, context: MapContext, *, clip_key: str) -> dict[int, float]:
    """Fractional camera frame of every scan of the window's sensor (the processing pipeline's sensor-time axis)."""
    frames, _ = radar_alignment.build_fractional_scan_frame(
        window.clip,
        clip_key,
        framerate=CAMERA_FRAMERATE,
        num_frames=context.num_frames,
        camera_start_us=context.camera_start_us,
        camera_end_us=context.camera_end_us,
        mode="auto",
    )
    return {int(scan): float(frame) for scan, frame in zip(window.clip.scans.scan_index, frames, strict=True)}


def map_usable_scans(window: multi_radar.SensorWindow, context: MapContext, *, clip_key: str) -> np.ndarray:
    """``window.scan_ids`` whose time lies inside the interpolatable pose range (``rasterizer.cycles_in_pose_window``)."""
    frame_of = scan_frames(window, context, clip_key=clip_key)
    upper = len(context.poses) - 2.0
    return np.asarray([scan for scan in window.scan_ids if 1.0 <= frame_of[int(scan)] <= upper], dtype=np.int64)


def sensor_velocities(
    poses: np.ndarray,
    frames: np.ndarray | list[float],
    *,
    rig_json: dict[str, Any],
    rig_name: str,
    undo_mount: bool = True,
) -> np.ndarray:
    """``[T, 3]`` velocity (m/s) of the radar's own origin in its sensor frame at each fractional camera frame.

    This is the motion the radar senses, the rig's motion moved to the mount (``v_rig + w x r``) and rotated into the
    sensor frame, from that sensor's production extrinsic: ``rasterizer.sensor_velocity``, the same function the map
    raster's expected Doppler uses (``build_cycle_pose_context``). A static target along unit direction ``u`` (sensor
    frame) has range rate ``-v . u``. ``undo_mount`` mirrors an upside-down mount as the rasters are (``(v_x, -v_y,
    -v_z)``), so the velocity is in the frame the sensor's detections and map are delivered in.
    """
    from cosmos_framework.data.tokenizer.radar.rasterizer import sensor_velocity

    sensor_to_rig = mount.sensor_to_rig_from_rig_json(rig_json, sensor_name=rig_name)
    velocity = np.zeros((len(frames), 3), dtype=np.float64)
    for index, frame in enumerate(frames):
        velocity[index] = sensor_velocity(poses, float(frame), sensor_to_rig, CAMERA_FRAMERATE)
    if undo_mount and multi_radar.mount_is_flipped(rig_json, rig_name):
        # Roll 180 deg about x: (x, y, z) -> (x, -y, -z), as for the detections and the map raster.
        velocity *= np.array([1.0, -1.0, -1.0])
    return velocity


def rasterize_sensor_map(
    window: multi_radar.SensorWindow,
    scan_ids: np.ndarray,
    context: MapContext,
    *,
    rig_json: dict[str, Any],
    clip_key: str,
    norms: dict[str, Any],
    codes: dict[str, tuple[int, int]],
    returnability: dict[str, float],
    undo_mount: bool = True,
) -> np.ndarray:
    """``[T, 6, H, W]`` SD-map rasters of ``scan_ids`` in the window's sensor frame (v8 grid only).

    ``undo_mount=False`` keeps the raw sensor frame (the processed tars' convention; used by the parity test).
    """
    from cosmos_framework.data.tokenizer.radar.rasterizer import (
        _cycle_ambiguity,
        build_cycle_pose_context,
        rasterize_map,
    )

    sensor = window.sensor
    frame_of = scan_frames(window, context, clip_key=clip_key)
    sensor_to_rig = mount.sensor_to_rig_from_rig_json(rig_json, sensor_name=sensor.rig_name)
    flip = undo_mount and multi_radar.mount_is_flipped(rig_json, sensor.rig_name)
    upper = len(context.poses) - 2.0
    frames = []
    for scan in scan_ids:
        frame = frame_of[int(scan)]
        if not 1.0 <= frame <= upper:
            raise ValueError(f"{clip_key}: {sensor.name} scan {int(scan)} at frame {frame:.2f} is outside the poses")
        pose = build_cycle_pose_context(context.boxes, context.poses, frame, sensor_to_rig, CAMERA_FRAMERATE)
        raster, _, _, _ = rasterize_map(
            context.static_jobs,
            context.boxes[pose.frame_index],
            pose.sensor_from_world,
            pose.velocity,
            _cycle_ambiguity(window.clip, int(scan)),
            norms,
            codes,
            returnability,
            pose.object_velocity,
        )
        if flip:
            # Roll 180 deg: azimuth and elevation change sign; columns are symmetric about boresight.
            raster = np.ascontiguousarray(raster[:, :, ::-1])
            raster[ELEVATION] = -raster[ELEVATION]
        frames.append(raster)
    return np.stack(frames, axis=0).astype(np.float32)
