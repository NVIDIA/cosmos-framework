# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# -----------------------------------------------------------------------------

"""Rig, pose, object-label, and kinematics helpers for ARS 620 preprocessing."""

from __future__ import annotations  # noqa: I001

import io
import json
import tarfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from cosmos_framework.data.tokenizer.radar import alignment, mount
from cosmos_framework.data.tokenizer.radar.ars620 import Ars620Clip, unwrap_doppler
from scipy.spatial.transform import Rotation, Slerp

SUBTYPE_ATTRIBUTE: dict[str, str] = {
    "3d_road_boundaries": "boundary_type",
    "3d_poles": "pole_type",
    "3d_road_markings": "road_marking_class",
    "3d_crosswalks": "type",
    "3d_wait_lines": "type",
}
FLAT_GEOMETRY_PRODUCTS: tuple[str, ...] = ("3d_lanelines", "3d_traffic_lights", "3d_traffic_signs")


def _shape_vertices(shape: dict) -> list[np.ndarray]:
    """Extract vertex arrays from MADS polyline and surface encodings."""
    vertices: list[np.ndarray] = []
    if "polyline3d" in shape:
        vertices.append(np.asarray(shape["polyline3d"]["vertices"], dtype=np.float64))
    if "polylines3d" in shape:
        for line in shape["polylines3d"].get("polylines", []):
            vertices.append(np.asarray(line["vertices"], dtype=np.float64))
    if "surface" in shape:
        surface = shape["surface"]
        for key in ("vertices", "polygon"):
            if key in surface:
                vertices.append(np.asarray(surface[key], dtype=np.float64))
    return [array for array in vertices if array.ndim == 2 and len(array) >= 1 and array.shape[1] == 3]


def _label_json_from_archive(archive: tarfile.TarFile) -> dict | None:
    """The first JSON member of a label product tar, or None."""
    member = next((item for item in archive.getmembers() if item.name.endswith(".json")), None)
    if member is None:
        return None
    handle = archive.extractfile(member)
    if handle is None:
        return None
    raw = json.load(handle)
    return raw if isinstance(raw, dict) else None


def _add_class_geometry(groups: dict[str, list[np.ndarray]], raw: dict, stem: str, attribute_name: str | None) -> None:
    for label in raw.get("labels", []):
        shape = label.get("labelData", {}).get("shape3d")
        if not isinstance(shape, dict):
            continue
        subtype = None
        if attribute_name is not None:
            subtype = next(
                (
                    attribute.get("text")
                    for attribute in shape.get("attributes", [])
                    if isinstance(attribute, dict) and attribute.get("name") == attribute_name
                ),
                None,
            )
        name = stem.removeprefix("3d_")
        class_name = f"{name}:{subtype}" if subtype not in (None, "None") else name
        for vertices in _shape_vertices(shape):
            groups.setdefault(class_name, []).append(vertices)


def _geometry_products() -> list[tuple[str, str | None]]:
    products: list[tuple[str, str | None]] = list(SUBTYPE_ATTRIBUTE.items())
    products.extend((stem, None) for stem in FLAT_GEOMETRY_PRODUCTS)
    return products


# Stems of every SD-map geometry product (``<stem>.tar`` on disk; Lance stream ``rdshq_<stem>``).
GEOMETRY_PRODUCT_STEMS: tuple[str, ...] = tuple(stem for stem, _ in _geometry_products())


def load_class_geometry(src: Path) -> dict[str, list[np.ndarray]]:
    """Load world-frame label vertices grouped by product and subtype."""
    groups: dict[str, list[np.ndarray]] = {}
    for stem, attribute_name in _geometry_products():
        path = src / f"{stem}.tar"
        if not path.exists():
            continue
        with tarfile.open(path) as archive:
            raw = _label_json_from_archive(archive)
        if raw is not None:
            _add_class_geometry(groups, raw, stem, attribute_name)
    return groups


def load_class_geometry_from_bytes(payloads: dict[str, bytes]) -> dict[str, list[np.ndarray]]:
    """``load_class_geometry`` for in-memory product tars keyed by stem (``GEOMETRY_PRODUCT_STEMS``); absent = empty."""
    groups: dict[str, list[np.ndarray]] = {}
    for stem, attribute_name in _geometry_products():
        payload = payloads.get(stem)
        if payload is None:
            continue
        with tarfile.open(fileobj=io.BytesIO(payload), mode="r:*") as archive:
            raw = _label_json_from_archive(archive)
        if raw is not None:
            _add_class_geometry(groups, raw, stem, attribute_name)
    return groups


def load_sensor_to_rig_from_rig_json(rig_json: dict | str, sensor_name: str = "radar:front:center") -> np.ndarray:
    """Compose the sensor-FLU -> rig-FLU transform from inline MADS ``rig_json``.

    Delegates to :mod:`radar_tokenizer.mount`, which owns this composition so the
    mount check a dataloader worker runs and the extrinsic the rasterizer uses
    can never drift apart.
    """
    return mount.sensor_to_rig_from_rig_json(rig_json, sensor_name=sensor_name)


def load_sensor_to_rig(rig_path: Path, sensor_name: str = "radar:front:center") -> np.ndarray:
    """Compose the sensor-FLU -> rig-FLU transform for one DriveWorks rig sensor.

    Follows the same convention as the camera and lidar loaders in this repo:
    the nominal rotation is right-multiplied by the correction rotation, and the
    optional rig-frame correction translation is added to the nominal offset.
    """
    return load_sensor_to_rig_from_rig_json(json.loads(rig_path.read_text()), sensor_name=sensor_name)


def transform_points(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    """Apply one rigid 4x4 transform to an (N, 3) point set."""
    return points @ transform[:3, :3].T + transform[:3, 3]


def sensor_from_world_at(sensor_to_rig: np.ndarray, poses: np.ndarray, frame_index: int) -> np.ndarray:
    """Clip-origin world -> radar sensor frame at one video frame.

    Detections are already native to the sensor frame, and range/azimuth are
    measured from the sensor origin, so the labels are brought to the radar
    rather than the radar being pushed out to the rig.
    """
    return np.linalg.inv(sensor_to_rig) @ np.linalg.inv(poses[frame_index])


def load_vehicle_poses_from_bytes(pose_tar_bytes: bytes) -> np.ndarray:
    """Read per-frame rig -> clip-origin transforms from an in-memory tar."""
    with tarfile.open(fileobj=io.BytesIO(pose_tar_bytes), mode="r:*") as tar:
        members = sorted(tar.getmembers(), key=lambda m: m.name)
        poses = []
        for member in members:
            payload = tar.extractfile(member)
            assert payload is not None
            poses.append(np.load(io.BytesIO(payload.read())))
    return np.stack(poses).astype(np.float64)


def load_vehicle_poses(pose_tar: Path) -> np.ndarray:
    """Read per-frame rig -> clip-origin transforms, ordered by frame index."""
    return load_vehicle_poses_from_bytes(pose_tar.read_bytes())


def fractional_frame(clip: Ars620Clip, clip_key: str, *, framerate: float, num_frames: int) -> np.ndarray:
    """Position of every detection on the video frame axis, as a float.

    The nearest-frame index on `Ars620Clip` is too coarse for ego-motion
    compensation: a 33 ms rounding error is ~0.6 m of travel at 18 m/s.

    The clip-key window is shorter than the encoded video. Until per-frame
    camera timestamps exist, centre the video on that window: frame 0 is as far
    before `start_us` as the last frame is after `end_us`. `num_frames` is read
    from the pose/label tar, not derived from the name (351 or 354 for 10 s
    clips, 651 or 654 for 20 s).
    """
    return alignment.fractional_frame_symmetric(
        clip.timestamp_us,
        clip_key,
        framerate=framerate,
        num_frames=num_frames,
    )


def fractional_frame_from_camera_timestamps(
    clip: Ars620Clip,
    *,
    start_us: np.ndarray,
    end_us: np.ndarray,
) -> np.ndarray:
    """Map radar scan timestamps to the video frame axis via front-camera exposure bounds.

    Uses the midpoint of each frame's ``start/end_microseconds_system`` and linear
    interpolation. Pose is keyed to the starting timestamp, so this is the
    authoritative alignment when ``front_camera_timestamp`` is available.
    """
    return alignment.fractional_frame_from_camera_timestamps(clip.timestamp_us, start_us=start_us, end_us=end_us)


def interpolate_poses(poses: np.ndarray, frames: np.ndarray) -> np.ndarray:
    """Interpolate rig poses at fractional frame positions (slerp + lerp)."""
    clamped = np.clip(frames, 0.0, len(poses) - 1.0)
    rotations = Slerp(np.arange(len(poses)), Rotation.from_matrix(poses[:, :3, :3]))(clamped)

    lower = np.clip(np.floor(clamped).astype(int), 0, len(poses) - 2)
    weight = (clamped - lower)[:, None]
    translations = poses[lower, :3, 3] * (1.0 - weight) + poses[lower + 1, :3, 3] * weight

    out = np.zeros((len(frames), 4, 4))
    out[:, :3, :3] = rotations.as_matrix()
    out[:, :3, 3] = translations
    out[:, 3, 3] = 1.0
    return out


def apply_transforms(transforms: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply a per-point stack of 4x4 transforms to Nx3 points."""
    return np.einsum("nij,nj->ni", transforms[:, :3, :3], points) + transforms[:, :3, 3]


def static_range_rate(
    clip: Ars620Clip,
    sensor_to_rig: np.ndarray,
    poses: np.ndarray,
    frames: np.ndarray,
    *,
    framerate: float,
) -> np.ndarray:
    """Range rate a static target would report, given the ego trajectory.

    A sensor translating at ``v`` closes on a static target along the line of
    sight ``u`` at ``-u . v``, matching the sensor's negative-is-closing sign.
    The sensor velocity is differenced from the interpolated rig trajectory at
    the sensor's mounting offset, which also picks up the rotation-induced
    component from the 3.8 m lever arm during turns.
    """
    delta_frames = 0.5
    origin = sensor_to_rig[:3, 3]

    def sensor_origin_world(at_frames: np.ndarray) -> np.ndarray:
        return apply_transforms(interpolate_poses(poses, at_frames), np.broadcast_to(origin, (len(at_frames), 3)))

    ahead = sensor_origin_world(frames + delta_frames)
    behind = sensor_origin_world(frames - delta_frames)
    velocity_world = (ahead - behind) / (2.0 * delta_frames / framerate)

    # Rotate the world-frame velocity into the sensor frame.
    rig_from_world = np.transpose(interpolate_poses(poses, frames)[:, :3, :3], (0, 2, 1))
    velocity_rig = np.einsum("nij,nj->ni", rig_from_world, velocity_world)
    velocity_sensor = velocity_rig @ sensor_to_rig[:3, :3]

    line_of_sight = clip.xyz / np.maximum(np.linalg.norm(clip.xyz, axis=1, keepdims=True), 1e-6)
    return -np.sum(line_of_sight * velocity_sensor, axis=1)


def resolve_doppler(clip: Ars620Clip, static: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unwrap the stored velocity and split out the target-relative component.

    Returns the absolute range rate and the ego-compensated residual, which is
    zero for static world and non-zero only for genuinely moving targets.
    """
    absolute = unwrap_doppler(clip.radial_velocity, clip.doppler_ambiguity, static)
    return absolute, absolute - static


@dataclass(frozen=True, slots=True)
class ObjectBox:
    """One annotated 3D object at one frame, in the clip-origin world frame."""

    object_id: str
    object_type: str
    is_moving: bool
    object_to_world: np.ndarray  # (4, 4)
    lwh: np.ndarray  # (3,) length, width, height in metres


def _object_boxes_from_archive(tar: tarfile.TarFile) -> list[list[ObjectBox]]:
    members = sorted(tar.getmembers(), key=lambda m: m.name)
    per_frame: list[list[ObjectBox]] = []
    for member in members:
        payload = tar.extractfile(member)
        assert payload is not None
        frame = json.loads(payload.read())
        per_frame.append(
            [
                ObjectBox(
                    object_id=object_id,
                    object_type=entry["object_type"],
                    is_moving=bool(entry["object_is_moving"]),
                    object_to_world=np.asarray(entry["object_to_world"], dtype=np.float64),
                    lwh=np.asarray(entry["object_lwh"], dtype=np.float64),
                )
                for object_id, entry in sorted(frame.items())
            ]
        )
    return per_frame


def load_object_boxes(tar_path: Path) -> list[list[ObjectBox]]:
    """Read `all_object_info` into a per-video-frame list of boxes.

    `object_to_world` shares the clip-origin frame that `vehicle_pose` maps into,
    confirmed by transforming boxes into the rig frame and matching them against
    the radar returns and the front camera.
    """
    with tarfile.open(tar_path) as tar:
        return _object_boxes_from_archive(tar)


def load_object_boxes_from_bytes(payload: bytes) -> list[list[ObjectBox]]:
    """``load_object_boxes`` for an in-memory ``all_object_info`` tar."""
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:*") as tar:
        return _object_boxes_from_archive(tar)


def box_footprint(box: ObjectBox, sensor_from_world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return a closed BEV footprint and a heading segment, both in sensor XY.

    The transforms are composed rather than applied to points so the box keeps
    its own orientation instead of being reduced to a centre.
    """
    transform = sensor_from_world @ box.object_to_world
    half_length, half_width = box.lwh[0] / 2.0, box.lwh[1] / 2.0
    corners = np.array(
        [
            [half_length, half_width],
            [half_length, -half_width],
            [-half_length, -half_width],
            [-half_length, half_width],
            [half_length, half_width],
        ]
    )
    rotation, centre = transform[:2, :2], transform[:2, 3]
    footprint = corners @ rotation.T + centre
    heading = np.stack([centre, np.array([half_length * 1.6, 0.0]) @ rotation.T + centre])
    return footprint, heading
