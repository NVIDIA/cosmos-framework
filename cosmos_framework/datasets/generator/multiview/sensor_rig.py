# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Corrected MADS sensor extrinsics in the physical FLU rig frame."""

import io
import pickle
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from cosmos_framework.data.tokenizer.radar.mount import (
    SENSOR_RIG_NAME,
    is_radar_upside_down,
    is_upside_down,
)
from cosmos_framework.data.tokenizer.radar.multi_radar import SENSORS_BY_NAME
from cosmos_framework.datasets.generator.multiview.camera_geometry_contract import (
    validate_camera_to_world_matrix,
)

LIDAR_SENSORS = ("lidar:gt:top:p128", "lidar:gt:top:p128:v4p5")


class _NumpyPoseUnpickler(pickle.Unpickler):
    """Read the numeric arrays published by the Action AV exporter, without arbitrary globals."""

    def find_class(self, module: str, name: str) -> Any:
        if module == "numpy" and name in ("ndarray", "dtype"):
            return getattr(np, name)
        if module in ("numpy.core.multiarray", "numpy._core.multiarray") and name == "_reconstruct":
            return np.core.multiarray._reconstruct
        raise ValueError(f"Unsupported camera pose pickle global: {module}.{name}")


def read_restricted_array_pickle(payload: bytes, *, label: str = "exported camera-to-rig pickle") -> Any:
    """Decode one NumPy array pickle payload without allowing arbitrary globals."""
    stream = io.BytesIO(payload)
    try:
        value = _NumpyPoseUnpickler(stream).load()
    except (pickle.UnpicklingError, EOFError, OverflowError) as error:
        raise ValueError(f"Invalid {label}") from error
    if stream.read(1):
        raise ValueError(f"Trailing bytes in {label}")
    return value


def read_camera_to_rig_pickle(payload: bytes) -> list[list[float]]:
    """Decode the export's OpenCV camera-to-vehicle FLU matrix, without inversion.

    ``run_action_data_pipeline.load_t_ego_cam`` writes corrected sensor-to-rig
    composed with OpenCV-to-FLU, despite some older URL fields saying ego-to-camera.
    """
    value = read_restricted_array_pickle(payload, label="exported camera-to-rig pickle")
    if not isinstance(value, np.ndarray) or value.shape != (4, 4) or value.dtype.kind != "f":
        raise ValueError("Exported camera-to-rig pose must be one floating [4,4] array")
    matrix = tuple(tuple(float(x) for x in row) for row in value)
    validate_camera_to_world_matrix(matrix, label="camera-to-rig export")
    return value.tolist()


def sensor_to_rig(sensor: dict[str, Any]) -> list[list[float]]:
    """Match the MADS pose export's nominal-plus-correction transform convention."""
    nominal = sensor["nominalSensor2Rig_FLU"]
    correction = sensor.get("correction_sensor_R_FLU", {}).get("roll-pitch-yaw", [0.0, 0.0, 0.0])
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = (
        Rotation.from_euler("xyz", nominal["roll-pitch-yaw"], degrees=True).as_matrix()
        @ Rotation.from_euler("xyz", correction, degrees=True).as_matrix()
    )
    translation_correction = sensor.get("correction_rig_T")
    if isinstance(translation_correction, dict):
        translation_correction = translation_correction.get("t")
    if translation_correction is None:
        translation_correction = [0.0, 0.0, 0.0]
    transform[:3, 3] = np.asarray(nominal["t"]) + np.asarray(translation_correction)
    if sensor["name"].startswith("camera:"):
        # Exported camera rays use OpenCV axes; LiDAR rays already use sensor FLU.
        transform[:3, :3] = transform[:3, :3] @ np.asarray([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
    values = transform.tolist()
    validate_camera_to_world_matrix(tuple(tuple(row) for row in values), label=sensor["name"])
    return values


def parse_sensor_rig(
    payload: dict[str, Any],
    *,
    camera_keys: Sequence[str] | None = None,
    include_lidar: bool = True,
    include_radar: bool = False,
    correct_radar_mount: bool = True,
    radar_sensor_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Read corrected extrinsics, optionally restricted to participating sensors.

    The original full-rig caller still requires cameras and top LiDAR. A sampled
    caller leaves missing transforms absent for whole-sample CaPE fallback; an
    unselected sensor's missing or malformed calibration never affects it.
    """
    sensors = payload["rig"]["sensors"]
    named = {sensor["name"]: sensor for sensor in sensors}
    lidar_names = [name for name in LIDAR_SENSORS if name in named]
    # H10 names the top unit by position. Require its declared codec before using
    # its pose for the P128 ranges; another lidar model can occupy that position.
    top_center = named.get("lidar:top:center", {})
    parameters = top_center.get("parameter")
    if isinstance(parameters, str) and "codec=lidar/hesai/p128" in parameters.split(","):
        lidar_names.append("lidar:top:center")
    if len(named) != len(sensors) or (camera_keys is None and len(lidar_names) != 1):
        raise ValueError("Rig needs unique sensor names and the calibrated top Pandar128 LiDAR")
    cameras = {
        name.replace(":", "_"): sensor_to_rig(sensor)
        for name, sensor in named.items()
        if name.startswith("camera:") and (camera_keys is None or name.replace(":", "_") in camera_keys)
    }
    if not cameras and camera_keys is None:
        raise ValueError("Rig contains no camera extrinsics")
    radar_to_rig = None
    if include_radar and SENSOR_RIG_NAME in named:
        radar = np.asarray(sensor_to_rig(named[SENSOR_RIG_NAME]))  # [4,4]
        if correct_radar_mount and is_radar_upside_down(payload):
            # The production reader corrects raster (x,y,z) to (x,-y,-z).
            radar = radar @ np.diag([1.0, -1.0, -1.0, 1.0])  # [4,4]
        radar_to_rig = radar.tolist()
    radar_poses: dict[str, Any] = {}
    if radar_sensor_names is not None:
        for name in radar_sensor_names:
            sensor = named.get(SENSORS_BY_NAME[name].rig_name)
            pose = None
            if sensor is not None:
                transform = np.asarray(sensor_to_rig(sensor))  # [4,4]
                if correct_radar_mount and is_upside_down(transform):
                    transform = transform @ np.diag([1.0, -1.0, -1.0, 1.0])  # [4,4]
                pose = transform.tolist()
            radar_poses[name] = pose
    return {
        **({"radar_to_rig_by_sensor": radar_poses} if radar_sensor_names is not None else {}),
        **({"radar_to_rig": radar_to_rig} if include_radar else {}),
        "camera_to_rig": cameras,
        "lidar_to_rig": sensor_to_rig(named[lidar_names[0]]) if include_lidar and len(lidar_names) == 1 else None,
        "lidar_sensor": lidar_names[0] if len(lidar_names) == 1 else None,
    }
