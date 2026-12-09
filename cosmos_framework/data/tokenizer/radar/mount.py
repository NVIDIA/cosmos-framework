# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# -----------------------------------------------------------------------------

"""Upside-down ARS 620 mounts: detect them from the rig, undo them on the raster.

Some MADS vehicles carry the front radar rolled 180 deg. ``rasterize_radar``
paints detections in the raw sensor frame while ``rasterize_map`` transforms the
world scenario map through ``inv(sensor_to_rig)``, so on those clips the two
rasters agree with each other and both read mirrored left-right against the
camera. 29% of the tier-1 eval clips are mounted this way.

The mount is a property of the rig, so detection never touches the point cloud,
and undoing a 180 deg roll on the polar grid is exact: ``(x, y, z) -> (x, -y,
-z)`` leaves range alone, negates azimuth and negates elevation. Azimuth
columns are uniform and symmetric about boresight, so negating azimuth is
``col -> azimuth_cols - 1 - col``; the elevation normalization is odd
(``lo=-20, mid=0, hi=+20`` deg), so negating degrees is negating the stored
value. Radiometry, occupancy and the Doppler phase pair are all invariant --
a rotation cannot change the radial projection of a velocity.

Nothing in a ``radar_bev`` tar records the mount, so a reader that wants the
correction has to carry the rig alongside the raster.
"""

from __future__ import annotations  # noqa: I001

import json

import numpy as np
import torch
from cosmos_framework.data.tokenizer.radar.grid import ELEVATION, NUM_CHANNELS
from scipy.spatial.transform import Rotation

# DriveWorks rig name of the one radar the tokenizer reads, mirroring
# ``ars620.FRONT_SENSOR_RIG_NAME``. Held here too so a dataloader worker can
# check the mount without importing the parquet reader.
SENSOR_RIG_NAME = "radar:front:center"


class MissingRadarSensor(KeyError):
    """The rig describes no ``radar:front:center``, so the mount is unknown."""


def _correction_translation(sensor: dict) -> np.ndarray:
    """Read ``correction_rig_T``, which may be a vector or ``{"t": [...]}`` dict."""
    correction = sensor.get("correction_rig_T")
    if correction is None:
        return np.zeros(3, dtype=np.float64)
    if isinstance(correction, dict):
        return np.asarray(correction.get("t", [0.0, 0.0, 0.0]), dtype=np.float64)
    return np.asarray(correction, dtype=np.float64)


def sensor_to_rig_from_rig_json(rig_json: dict | str, sensor_name: str = SENSOR_RIG_NAME) -> np.ndarray:
    """Compose the sensor-FLU -> rig-FLU transform from inline MADS ``rig_json``.

    The nominal rotation is right-multiplied by the correction rotation and the
    optional rig-frame correction translation is added to the nominal offset,
    matching the camera and lidar loaders in this repo.
    """
    rig = json.loads(rig_json) if isinstance(rig_json, str) else rig_json
    sensor = next((s for s in rig["rig"]["sensors"] if s["name"] == sensor_name), None)
    if sensor is None:
        raise MissingRadarSensor(sensor_name)

    nominal = sensor["nominalSensor2Rig_FLU"]
    nominal_rotation = Rotation.from_euler("xyz", nominal["roll-pitch-yaw"], degrees=True)
    translation = np.asarray(nominal.get("t", [0.0, 0.0, 0.0]), dtype=np.float64)

    correction = sensor.get("correction_sensor_R_FLU", {}).get("roll-pitch-yaw", [0.0, 0.0, 0.0])
    correction_rotation = Rotation.from_euler("xyz", correction, degrees=True)
    translation = translation + _correction_translation(sensor)

    transform = np.eye(4)
    transform[:3, :3] = nominal_rotation.as_matrix() @ correction_rotation.as_matrix()
    transform[:3, 3] = translation
    return transform


def is_upside_down(sensor_to_rig: np.ndarray) -> bool:
    """Whether the sensor's own up axis, expressed in rig FLU, points at the ground.

    ``sensor_to_rig[2, 2]`` is the rig-up component of the sensor's up axis, so a
    negative value means the mount is rolled past horizontal. The audited rigs
    are unambiguous -- nominal roll is exactly 0 or +-180 deg and the value lands
    within 4e-3 of +-1 -- and every one of them has ``sensor_to_rig[0, 0]``
    positive, so no rig is yawed backwards. This test would not see that case.
    """
    return bool(sensor_to_rig[2, 2] < 0.0)


def is_radar_upside_down(rig_json: dict | str, sensor_name: str = SENSOR_RIG_NAME) -> bool:
    """Read the rig and report whether that clip's radar is mounted upside down."""
    return is_upside_down(sensor_to_rig_from_rig_json(rig_json, sensor_name=sensor_name))


def undo_upside_down_mount(grid: torch.Tensor) -> torch.Tensor:
    """Roll a radar or HD-map raster back upright, on the grid rather than the cloud.

    Accepts any raster whose leading dimension is the 6 channels and whose last
    dimension is the azimuth axis, so both the ``[6,H,W]`` scan and the
    ``[6,T,H,W]`` clip work. Only valid at the tar's native grid: the azimuth
    mirror assumes the last column is the last azimuth bin, which a padded
    canvas breaks.
    """
    if grid.ndim < 3 or grid.shape[0] != NUM_CHANNELS:
        raise ValueError(f"Expected a raster [{NUM_CHANNELS},...,H,W], got {tuple(grid.shape)}")
    corrected = grid.flip(-1)
    corrected[ELEVATION] = -corrected[ELEVATION]
    return corrected
