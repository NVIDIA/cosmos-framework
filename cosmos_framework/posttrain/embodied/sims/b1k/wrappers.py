# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""The B1K eval wrapper. Subclasses an omnigibson type, so import it only after the engine has booted
(``hydra.utils.instantiate`` does, by ``_target_``)."""

from __future__ import annotations

import os

from omnigibson.envs import Environment, EnvironmentWrapper
from omnigibson.eval.utils.eval_utils import EVAL_CAMERA_ROLES, get_robot_camera_names, set_sensor_modalities
from omnigibson.utils.ui_utils import create_module_logger

logger = create_module_logger(module_name=__name__)

# Production sets B1K_HEAD_RES=720, B1K_WRIST_RES=480; the defaults are the fork's.
HEAD_RESOLUTION = (int(os.environ.get("B1K_HEAD_RES", 512)),) * 2
WRIST_RESOLUTION = (int(os.environ.get("B1K_WRIST_RES", 256)),) * 2


class RGBHiResWrapper(EnvironmentWrapper):
    """RGB only: the ``head`` camera at ``HEAD_RESOLUTION``, the others at ``WRIST_RESOLUTION``.

    :meth:`camera_spec` is baked into the robot config before the env is built (``lanes.build_og_config``);
    ``__init__`` only resizes a sensor the spec did not cover. Tiled rendering is refused: it changes the images.
    """

    @classmethod
    def camera_spec(cls) -> dict:
        resolution = {role: (HEAD_RESOLUTION if role == "head" else WRIST_RESOLUTION) for role in EVAL_CAMERA_ROLES}
        return {"modalities": ["rgb"], "resolution": resolution}

    def __init__(self, env: Environment) -> None:
        super().__init__(env=env)
        if getattr(env, "_tiled_sensor", None) is not None:
            raise RuntimeError(
                "RGBHiResWrapper refuses tiled rendering (OMNIGIBSON_ENABLE_TILED_RENDERING): it darkens images "
                "and bypasses per-sensor resolution. Unset the variable."
            )
        robot_eval_config = getattr(env, "_eval_robot_config", {})
        scenes = getattr(env, "scenes", None)
        robots = [r for scene in scenes for r in scene.robots] if scenes is not None else list(env.robots)
        n_resized = 0
        for robot_idx, robot in enumerate(robots):
            roles = {
                camera_name.split("::")[1]: camera_id
                for camera_id, camera_name in get_robot_camera_names(robot.name, robot_eval_config).items()
            }
            for sensor_name, sensor in robot.sensors.items():
                if not hasattr(sensor, "image_height") or not hasattr(sensor, "image_width"):
                    continue
                set_sensor_modalities(sensor, {"rgb"})
                target = HEAD_RESOLUTION if roles.get(sensor_name) == "head" else WRIST_RESOLUTION
                if (sensor.image_height, sensor.image_width) != target:
                    sensor.image_height, sensor.image_width = target
                    n_resized += 1
                # The env's observation space is built from scene 0's robot only (all scenes share it).
                if robot_idx == 0 and env.observation_space is not None:
                    env.observation_space.spaces[robot.name].spaces[sensor_name] = sensor.load_observation_space()
        logger.info(
            f"RGBHiResWrapper: head={HEAD_RESOLUTION}, wrists={WRIST_RESOLUTION}, rgb-only, "
            f"{len(robots)} robot(s), {n_resized} runtime resize(s)."
        )
