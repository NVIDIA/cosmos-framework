# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Lanes of ONE ``og.Environment(num_envs=N)`` on upstream BEHAVIOR-1K v3.9.3.

The env owns N scenes and one shared ``BehaviorTask`` with per-env state. :class:`LaneView` is the per-scene
facade the backend and the omnigibson metrics (``env_accessor=lane``) are bound to. A turn runs the order the
r8–r10 collections ran (:func:`prepare_turn`, then the caller's metric reset, then :func:`prime_observations`),
not upstream ``BatchedEvaluator.load_batch``.

Engine imports are function-local: this module must import without omnigibson.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


class LaneTask:
    """Lane ``idx``'s view of the shared task: per-env members overridden, the rest forwarded."""

    def __init__(self, env: Any, idx: int) -> None:
        self._env = env
        self._idx = int(idx)

    @property
    def success(self) -> bool:
        return bool(self._env.task.success[self._idx])

    @property
    def object_scope(self) -> dict:
        return self._env.task.object_scopes[self._idx]

    def _evaluate_predicate(self, predicate_name: str, *entities: Any) -> Any:
        return self._env.task._evaluate_predicate(self._idx, predicate_name, *entities)

    def get_goal_option_satisfaction(self) -> Any:
        return self._env.task.get_goal_option_satisfaction(self._idx)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._env.task, name)


class LaneView:
    """Scene ``idx`` of a shared env, in upstream's ``InstanceEnvAccessor`` shape. Metrics compare their
    accessor with ``is``: pass the SAME object as ``env_accessor=`` and as ``env`` to step/reset/aggregate."""

    def __init__(self, env: Any, idx: int) -> None:
        self.shared_env = getattr(env, "unwrapped", env)
        self.env_idx = int(idx)
        self.task = LaneTask(self.shared_env, self.env_idx)
        self.instance_id: int | None = None

    @property
    def scene(self) -> Any:
        return self.shared_env.scenes[self.env_idx]

    @property
    def robot(self) -> Any:
        (robot,) = self.scene.robots
        return robot

    @property
    def object_scope(self) -> dict:
        return self.task.object_scope

    @property
    def success(self) -> bool:
        return self.task.success

    def get_goal_option_satisfaction(self) -> Any:
        return self.task.get_goal_option_satisfaction()


@dataclass
class VecEnvHandle:
    env: Any  # the raw og.Environment
    lanes: list[LaneView]
    human_stats: dict
    robot_eval_config: dict

    @property
    def num_envs(self) -> int:
        return int(self.env.num_envs)


def _scene_is_identity(scene: Any) -> bool:
    import torch as th

    pos, ori = scene.get_position_orientation()
    return bool(
        th.all(th.as_tensor(pos) == 0)
        and th.equal(th.as_tensor(ori, dtype=th.float32), th.tensor([0.0, 0.0, 0.0, 1.0]))
    )


def rebase_tro_entry(scene: Any, state: Any) -> Any:
    """Move one TRO object state, authored with the scene at the origin, into ``scene``'s frame."""
    import torch as th

    if not isinstance(state, dict) or _scene_is_identity(scene):
        return state
    pos, ori = scene.get_position_orientation()
    rebased = type(scene)._rebase_registry_state_poses(
        {"object_registry": {"_": state}}, th.as_tensor(pos, dtype=th.float32), th.as_tensor(ori, dtype=th.float32)
    )
    return rebased["object_registry"]["_"]


def load_instance_into_env(lane: LaneView, robot: Any, instance_id: int, tro_file_path: str) -> None:
    """Apply a cached TRO instance to ONE lane. Steps the SHARED simulator 3 + 25 times and pins only this lane's
    objects during the settle, so load every lane first and reset the scenes after (:func:`prepare_turn`)."""
    import omnigibson as og
    import torch as th
    from omnigibson.utils.bddl_utils import is_system_bddl_inst
    from omnigibson.utils.python_utils import recursively_convert_to_torch

    lane.instance_id = int(instance_id)
    scene, object_scope = lane.scene, lane.object_scope
    with open(tro_file_path, encoding="utf-8") as f:
        tro_state = recursively_convert_to_torch(json.load(f))
    robot_poses = tro_state.pop("robot_poses", None)

    # Lanes are reused across turns, and Robot.reset() does not release an assisted grasp.
    for arm in getattr(robot, "arm_names", []):
        try:
            robot.release_grasp_immediately(arm=arm)
        except Exception:  # noqa: BLE001 -- nothing grasped
            pass
    try:
        robot.reset()
    except Exception:  # noqa: BLE001
        pass
    for _ in range(3):
        og.sim.step_physics()

    for key, state in tro_state.items():
        entity = object_scope.get(key)
        if entity is not None and getattr(entity, "synset", None) != "agent":
            entity.load_state(rebase_tro_entry(scene, state), serialized=False)

    if robot_poses is not None:
        keys = {str(k).lower(): k for k in robot_poses}
        model = getattr(robot, "model_name", getattr(robot, "model", None))
        pose_key = keys.get("robot", keys.get(str(model).lower()))
        if pose_key is None:
            raise KeyError(f"no presampled robot pose for {model} in {tro_file_path}")
        pose = robot_poses[pose_key][0]
        robot.set_position_orientation(pose["position"], pose["orientation"], frame="scene")
        # Reset controller goals to the teleported pose.
        robot.keep_still()
        if getattr(robot, "n_joints", 0) > 0:
            q = robot.get_joint_positions()
            robot.set_joint_positions(positions=q, drive=False)
            robot.set_joint_velocities(velocities=th.zeros_like(q), drive=False)
    scene.write_task_metadata(key="robot_poses", data=robot_poses)

    for _ in range(25):
        og.sim.step_physics()
        for inst, entity in object_scope.items():
            if entity is not None and not is_system_bddl_inst(inst):
                entity.keep_still()
    scene.update_initial_file()


def resolve_tro_path(lane: LaneView, instance_id: int, mode: str) -> str:
    from omnigibson.utils.asset_utils import get_task_instance_path

    task = lane.task
    scene_model = task.scene_name
    filename = task.get_cached_activity_scene_filename(
        scene_model=scene_model,
        activity_name=task.activity_name,
        activity_definition_id=task.activity_definition_id,
        activity_instance_id=instance_id,
    )
    path = get_task_instance_path(
        scene_model, f"{scene_model}_task_{task.activity_name}_instances/{filename}-tro_state", mode=mode
    )
    if path is None:
        raise FileNotFoundError(f"no {mode} task instance {instance_id} for {task.activity_name} in {scene_model}")
    return path


def build_og_config(cfg: Any, num_envs: int) -> tuple[dict, Any]:
    """The env config upstream ``BatchedEvaluator.load_env`` builds, without creating the env.

    Returns ``(og_cfg, proto)``: ``proto`` is the ``Evaluator`` shell whose ``robot_eval_config`` (the camera-role
    map) and ``human_stats`` were filled on the way. The wrapper's ``camera_spec()`` sizes are baked into the robot's
    per-link ``sensor_config``.
    """
    from gello.utils.og_teleop_cfg import DISABLED_TRANSITION_RULES
    from gello.utils.og_teleop_utils import load_available_tasks
    from hydra.utils import get_class
    from omnigibson.eval.evaluator import Evaluator
    from omnigibson.eval.utils.eval_utils import (
        EVAL_TIMEOUT_MULTIPLIER,
        TASK_NAMES_TO_ROOMS,
        generate_basic_environment_config,
    )
    from omnigibson.eval.utils.score_utils import load_human_stats

    proto = Evaluator.__new__(Evaluator)
    proto.cfg = cfg
    proto.robot_eval_config = {}
    for rule in DISABLED_TRANSITION_RULES:
        rule.ENABLED = False

    task_name = cfg.task.name
    available = load_available_tasks()
    if task_name not in available:
        raise ValueError(f"unknown BEHAVIOR-1K task {task_name!r}")
    proto.human_stats = load_human_stats(task_name)
    task_cfg = available[task_name][0]
    og_cfg = generate_basic_environment_config(task_name=task_name, task_cfg=task_cfg)
    if cfg.partial_scene_load:
        og_cfg["scene"]["load_room_instances"] = TASK_NAMES_TO_ROOMS[task_name]

    robot_cfg = proto._build_robot_config(task_name=task_name, task_cfg=task_cfg)
    og_cfg["robots"] = [robot_cfg]
    spec = get_class(cfg.env_wrapper["_target_"]).camera_spec()
    robot_cfg["obs_modalities"] = ["proprio", *spec["modalities"]]
    sensor_config = robot_cfg.setdefault("sensor_config", {})
    for role, sensor_name in proto.robot_eval_config.get("camera_sensor_names", {}).items():
        if role in spec["resolution"]:
            height, width = spec["resolution"][role]
            sensor_config[sensor_name.split(":", 1)[1]] = {
                "sensor_kwargs": {"image_height": height, "image_width": width}
            }

    max_steps = cfg.max_steps
    if max_steps is None:
        max_steps = proto.human_stats["length"] * EVAL_TIMEOUT_MULTIPLIER
    og_cfg["task"]["termination_config"]["max_steps"] = int(max_steps)
    og_cfg["task"]["include_obs"] = False
    og_cfg.setdefault("env", {})["num_envs"] = int(num_envs)
    return og_cfg, proto


def apply_robot_eval_settings(lanes: Sequence[LaneView], robot_eval_config: dict) -> None:
    """Head aperture on every lane, then ONE stop/play cycle setting every r1/r1pro base-link mass."""
    import omnigibson as og
    from omnigibson.eval.evaluator import EVAL_BASE_LINK_MASS, EVAL_HEAD_HORIZONTAL_APERTURE
    from omnigibson.eval.utils.eval_utils import get_robot_camera_names

    for lane in lanes:
        head = get_robot_camera_names(lane.robot.name, robot_eval_config).get("head")
        if head is not None and head.split("::")[1] in lane.robot.sensors:
            lane.robot.sensors[head.split("::")[1]].horizontal_aperture = EVAL_HEAD_HORIZONTAL_APERTURE
    heavy = [lane.robot for lane in lanes if lane.robot.model in ("r1", "r1pro")]
    if heavy:
        og.sim.stop()
        for robot in heavy:
            robot.base_footprint_link.mass = EVAL_BASE_LINK_MASS
        og.sim.play()
        og.sim.update_handles()


def build_vec_env(cfg: Any, num_envs: int) -> VecEnvHandle:
    """Config -> ``og.Environment`` -> the eval wrapper (once) -> ``update_handles`` -> robot eval settings."""
    import omnigibson as og
    from hydra.utils import instantiate

    og_cfg, proto = build_og_config(cfg, num_envs)
    env = og.Environment(configs=og_cfg)
    env._eval_robot_config = proto.robot_eval_config  # read by the wrapper to find the head camera
    instantiate(cfg.env_wrapper, env=env)
    og.sim.update_handles()
    lanes = [LaneView(env, i) for i in range(env.num_envs)]
    apply_robot_eval_settings(lanes, proto.robot_eval_config)
    return VecEnvHandle(env, lanes, proto.human_stats, proto.robot_eval_config)


def prepare_turn(env: Any, lanes: Sequence[LaneView], instance_ids: Sequence[int], mode: str) -> list[int]:
    """Bind ``instance_ids[k]`` to ``lanes[k]``; returns the active env indices. Unbound lanes keep their restored
    previous state and are stepped with zeros."""
    import torch as th

    if len(instance_ids) > len(lanes):
        raise ValueError(f"{len(instance_ids)} instances for {len(lanes)} lanes")
    active = list(lanes[: len(instance_ids)])
    env.reset(get_obs=False)  # get_obs=True would run a global og.sim.step()
    for lane, iid in zip(active, instance_ids):
        load_instance_into_env(lane, lane.robot, int(iid), resolve_tro_path(lane, int(iid), mode))
    for lane in active:  # after ALL loads: each load's settle moves the other lanes
        lane.scene.reset()
    idx = [lane.env_idx for lane in active]
    env.reset(env_indices=th.tensor(idx, dtype=th.long), get_obs=False)
    return idx


def prime_observations(env: Any, env_indices: Sequence[int]) -> list[dict]:
    """One shared render, then the lanes' observations: every reset above skipped get_obs, so the sensor buffers
    still hold the previous frame."""
    import omnigibson as og

    og.sim.step()
    obs_list, _ = env.get_obs(env_indices=list(env_indices))
    return obs_list


def stack_actions(actions: Mapping[int, Any], num_envs: int, action_dim: int) -> Any:
    """``{lane: (A,)}`` -> ``(num_envs, A)`` float32; lanes not named get zeros."""
    import torch as th

    out = th.zeros((int(num_envs), int(action_dim)), dtype=th.float32)
    for lane, act in actions.items():
        out[int(lane)] = th.as_tensor(act, dtype=th.float32).reshape(-1)
    return out
