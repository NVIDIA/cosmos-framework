# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Contract tests for the BEHAVIOR-1K-specific AgiBot action adapter."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cosmos_framework.datasets.generator.action.behavior1k_fk import (
    BEHAVIOR1K_R1PRO_QPOS_DIM,
    _build_r1pro_qpos,
    _compute_r1pro_fk_poses,
    _integrate_r1pro_base,
    _load_r1pro_fk_model,
    build_behavior1k_r1pro_qpos_from_state,
    build_behavior1k_state_fk_action,
)
from cosmos_framework.datasets.generator.action.robot_assets import get_action_robot_asset_path


@pytest.mark.L0
@pytest.mark.CPU
def test_committed_r1pro_preserves_source_fk_without_meshes() -> None:
    """Reference poses came from the pinned source URDF with its 36 OBJ meshes."""
    path = get_action_robot_asset_path("behavior1k/r1pro_source.urdf")
    assert path.is_file()
    pytest.importorskip("mujoco")
    qpos = np.linspace(-0.3, 0.3, 28, dtype=np.float32)[None]  # [1,28]
    base = np.eye(4, dtype=np.float32)[None]  # [1,4,4]
    expected = {
        "head_camera": [
            [-0.098061264, -0.157851607, 0.982581675, -0.275396407],
            [-0.995003819, 0.034149814, -0.093814820, 0.053163398],
            [-0.018746166, -0.986872137, -0.160411701, 1.601431847],
        ],
        "left_wrist": [
            [0.962505758, 0.120541044, -0.243007332, -0.111312650],
            [-0.122945920, 0.992399216, 0.005303066, 0.210998848],
            [0.241799518, 0.024772529, 0.970009983, 0.882961929],
        ],
        "right_wrist": [
            [0.901997566, -0.193179309, 0.386111617, -0.314119399],
            [0.322169453, 0.896517992, -0.304076135, -0.156867594],
            [-0.287414789, 0.398669273, 0.870893538, 0.845678687],
        ],
    }
    poses = _compute_r1pro_fk_poses(qpos, base, urdf_path=path)  # {name:[1,4,4]}
    for name, reference in expected.items():
        np.testing.assert_allclose(poses[name][0, :3], reference, rtol=0, atol=1e-6)
    model = _load_r1pro_fk_model(str(path)).model
    assert model.nq == 28
    assert model.ngeom == model.nmesh == 0


@pytest.mark.L0
@pytest.mark.CPU
def test_r1pro_qpos_mapping_keeps_shared_gripper_open_fraction() -> None:
    action = np.zeros((2, 23), dtype=np.float32)
    action[:, 14] = 1.0
    action[:, 22] = -1.0

    qpos = _build_r1pro_qpos(action)

    np.testing.assert_allclose(qpos[:, 17:19], 0.05)
    np.testing.assert_allclose(qpos[:, 26:28], 0.0)


@pytest.mark.L0
@pytest.mark.CPU
def test_r1pro_qpos_from_state_preserves_bilateral_measured_configuration() -> None:
    state = np.zeros((2, 61), dtype=np.float32)  # [T+1,61]
    state[:, 3:10] = np.arange(7, dtype=np.float32)  # [T+1,7] left arm
    state[:, 28:35] = np.arange(7, 14, dtype=np.float32)  # [T+1,7] right arm
    state[:, 49:51] = 0.025  # [T+1,2] right fingers, half-open
    state[:, 24:26] = 0.01  # [T+1,2] left fingers
    state[:, 53:57] = np.arange(4, dtype=np.float32)  # [T+1,4] trunk

    qpos = build_behavior1k_r1pro_qpos_from_state(state)

    assert qpos.shape == (2, 28)
    np.testing.assert_allclose(qpos[:, 6:10], state[:, 53:57])
    np.testing.assert_allclose(qpos[:, 10:17], state[:, 3:10])
    np.testing.assert_allclose(qpos[:, 17:19], 0.01)
    np.testing.assert_allclose(qpos[:, 19:26], state[:, 28:35])
    np.testing.assert_allclose(qpos[:, 26:28], 0.025)


@pytest.mark.L0
@pytest.mark.CPU
def test_r1pro_base_integration_uses_local_velocity_and_fps() -> None:
    action = np.zeros((3, 23), dtype=np.float32)
    action[1:, 0] = 0.3

    base_poses = _integrate_r1pro_base(action, fps=30.0)

    np.testing.assert_allclose(base_poses[:, 0, 3], [0.0, 0.01, 0.02], atol=1e-6)
    np.testing.assert_allclose(base_poses[:, :2, :2], np.tile(np.eye(2), (3, 1, 1)), atol=1e-6)


@pytest.mark.L0
@pytest.mark.CPU
def test_state_fk_uses_measured_base_velocity(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import cosmos_framework.datasets.generator.action.behavior1k_fk as behavior1k_fk

    urdf_path = tmp_path / "r1pro_source.urdf"
    urdf_path.write_text("<robot name='r1pro'/>")
    captured: dict[str, np.ndarray] = {}

    def fake_compute_fk(
        qpos: np.ndarray,
        base_poses: np.ndarray,
        *,
        urdf_path: object,
    ) -> dict[str, np.ndarray]:
        del urdf_path
        captured["qpos"] = qpos
        captured["base_poses"] = base_poses
        identity = np.tile(np.eye(4, dtype=np.float32), (base_poses.shape[0], 1, 1))  # [T+1,4,4]
        return {name: identity.copy() for name in ("head_camera", "left_wrist", "right_wrist")}

    monkeypatch.setattr(behavior1k_fk, "_compute_r1pro_fk_poses", fake_compute_fk)
    state = np.zeros((3, 61), dtype=np.float32)  # [T+1,61]
    state[:, 0] = 0.3  # measured base_qvel x

    build_behavior1k_state_fk_action(state, urdf_path=urdf_path)

    np.testing.assert_allclose(captured["base_poses"][:, 0, 3], [0.0, 0.01, 0.02], atol=1e-6)


@pytest.mark.L0
@pytest.mark.CPU
def test_state_fk_prefers_absolute_raw_replay_base_pose(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import cosmos_framework.datasets.generator.action.behavior1k_fk as behavior1k_fk

    urdf_path = tmp_path / "r1pro_source.urdf"
    urdf_path.write_text("<robot name='r1pro'/>")
    captured: dict[str, np.ndarray] = {}

    def fake_compute_fk(
        qpos: np.ndarray,
        base_poses: np.ndarray,
        *,
        urdf_path: object,
    ) -> dict[str, np.ndarray]:
        del qpos, urdf_path
        captured["base_poses"] = base_poses
        identity = np.tile(np.eye(4, dtype=np.float32), (base_poses.shape[0], 1, 1))  # [T+1,4,4]
        return {name: identity.copy() for name in ("head_camera", "left_wrist", "right_wrist")}

    monkeypatch.setattr(behavior1k_fk, "_compute_r1pro_fk_poses", fake_compute_fk)
    state = np.zeros((3, 61), dtype=np.float32)  # [T+1,61]
    state[:, 0] = 0.3  # Must not be integrated when absolute poses are supplied.
    absolute_base_poses = np.tile(np.eye(4, dtype=np.float32), (3, 1, 1))  # [T+1,4,4]
    absolute_base_poses[1, 0, 3] = 4.0
    absolute_base_poses[2, 0, 3] = 9.0

    _, extras = build_behavior1k_state_fk_action(
        state,
        urdf_path=urdf_path,
        base_poses=absolute_base_poses,
        base_pose_source="behavior1k_rawdata_omnigibson_world_base_pose",
    )

    np.testing.assert_allclose(captured["base_poses"], absolute_base_poses)
    assert extras["base_pose_source"] == "behavior1k_rawdata_omnigibson_world_base_pose"
    np.testing.assert_allclose(extras["initial_base_pose"].numpy(), absolute_base_poses[0])


@pytest.mark.L0
@pytest.mark.CPU
def test_state_fk_uses_state_derived_gripper_openness(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import cosmos_framework.datasets.generator.action.behavior1k_fk as behavior1k_fk

    urdf_path = tmp_path / "r1pro_source.urdf"
    urdf_path.write_text("<robot name='r1pro'/>")

    def fake_compute_fk(
        qpos: np.ndarray,
        base_poses: np.ndarray,
        *,
        urdf_path: object,
    ) -> dict[str, np.ndarray]:
        del qpos, urdf_path
        identity = np.tile(np.eye(4, dtype=np.float32), (base_poses.shape[0], 1, 1))
        return {name: identity.copy() for name in ("head_camera", "left_wrist", "right_wrist")}

    monkeypatch.setattr(behavior1k_fk, "_compute_r1pro_fk_poses", fake_compute_fk)
    state = np.zeros((3, 61), dtype=np.float32)
    state[1:, 24:26] = 0.025  # left finger qpos -> 0.5 open
    state[1:, 49:51] = 0.05  # right finger qpos -> fully open

    action, _ = build_behavior1k_state_fk_action(state, urdf_path=urdf_path)

    np.testing.assert_allclose(action[:, 18].numpy(), 1.0)  # right gripper
    np.testing.assert_allclose(action[:, 28].numpy(), 0.5)  # left gripper


class _StubMjModel:
    """Minimal stand-in for a compiled MuJoCo model."""

    def __init__(self, nq: int, body_ids: dict[str, int]) -> None:
        self.nq = nq
        self.body_ids = body_ids


class _StubMjData:
    """Minimal stand-in for MuJoCo's mutable per-call simulation state."""

    def __init__(self, model: _StubMjModel) -> None:
        self.qpos = np.zeros(model.nq, dtype=np.float64)  # [nq]
        body_count = len(model.body_ids)
        self.xpos = np.zeros((body_count, 3), dtype=np.float64)  # [B,3]
        self.xmat = np.tile(np.eye(3, dtype=np.float64).reshape(9), (body_count, 1))  # [B,9]


def _install_stub_mujoco(
    monkeypatch: pytest.MonkeyPatch, compiled_paths: list[str], *, nq: int = BEHAVIOR1K_R1PRO_QPOS_DIM
) -> None:
    """Replace MuJoCo with a stub that records every model compilation."""
    body_ids = {"zed_link": 0, "left_arm_link7": 1, "right_arm_link7": 2}

    def from_xml_path(path: str) -> _StubMjModel:
        compiled_paths.append(path)
        return _StubMjModel(nq=nq, body_ids=body_ids)

    stub: Any = types.ModuleType("mujoco")
    stub.MjModel = types.SimpleNamespace(from_xml_path=from_xml_path)
    stub.MjData = _StubMjData
    stub.mjtObj = types.SimpleNamespace(mjOBJ_BODY=1)
    stub.mj_name2id = lambda model, _obj_type, name: model.body_ids.get(name, -1)
    stub.mj_forward = lambda _model, _data: None
    monkeypatch.setitem(sys.modules, "mujoco", stub)


@pytest.mark.L0
@pytest.mark.CPU
def test_r1pro_fk_model_is_compiled_once_per_urdf(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """FK runs once per training item, so the compiled model must outlive one window."""
    compiled_paths: list[str] = []
    _install_stub_mujoco(monkeypatch, compiled_paths)
    urdf_path = tmp_path / "r1pro_source.urdf"
    urdf_path.write_text("<robot name='r1pro'/>")
    qpos = np.zeros((3, BEHAVIOR1K_R1PRO_QPOS_DIM), dtype=np.float32)  # [T+1,28]
    base_poses = np.tile(np.eye(4, dtype=np.float32), (3, 1, 1))  # [T+1,4,4]

    _load_r1pro_fk_model.cache_clear()
    try:
        for _ in range(4):
            poses = _compute_r1pro_fk_poses(qpos, base_poses, urdf_path=urdf_path)
    finally:
        _load_r1pro_fk_model.cache_clear()

    assert compiled_paths == [str(urdf_path)]
    assert set(poses) == {"head_camera", "left_wrist", "right_wrist"}
    assert poses["head_camera"].shape == (3, 4, 4)


@pytest.mark.L0
@pytest.mark.CPU
def test_r1pro_fk_rejects_a_urdf_with_too_few_joints(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A short URDF must fail at model load rather than silently truncating qpos."""
    compiled_paths: list[str] = []
    _install_stub_mujoco(monkeypatch, compiled_paths, nq=BEHAVIOR1K_R1PRO_QPOS_DIM - 1)
    urdf_path = tmp_path / "short.urdf"
    urdf_path.write_text("<robot name='short'/>")

    _load_r1pro_fk_model.cache_clear()
    try:
        with pytest.raises(ValueError, match="expected at least 28"):
            _compute_r1pro_fk_poses(
                np.zeros((2, BEHAVIOR1K_R1PRO_QPOS_DIM), dtype=np.float32),
                np.tile(np.eye(4, dtype=np.float32), (2, 1, 1)),
                urdf_path=urdf_path,
            )
    finally:
        _load_r1pro_fk_model.cache_clear()


@pytest.mark.L0
@pytest.mark.CPU
def test_fk_is_independent_of_the_state_frame_encoder_correction(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Changing the proprio-frame default must not move the reconstructed trajectory.

    ``base_vel_state_scale`` aligns the state frame with the action's numeric range for
    the shared action encoder. FK instead reconstructs physical motion from measured
    proprioception, so it pins 1.0 explicitly; inheriting the encoder default would
    integrate a base trajectory 1/scale longer than the robot actually travelled.
    """
    import cosmos_framework.datasets.generator.action.behavior1k_lerobot_dataset_config as config_mod

    urdf_path = tmp_path / "r1pro_source.urdf"
    urdf_path.write_text("<robot name='r1pro'/>")
    captured: dict[str, np.ndarray] = {}

    def fake_compute_fk(qpos, base_poses, *, urdf_path):  # noqa: ANN001, ANN202
        del qpos, urdf_path
        captured["base_poses"] = base_poses
        identity = np.tile(np.eye(4, dtype=np.float32), (base_poses.shape[0], 1, 1))  # [T+1,4,4]
        return {name: identity.copy() for name in ("head_camera", "left_wrist", "right_wrist")}

    import cosmos_framework.datasets.generator.action.behavior1k_fk as behavior1k_fk

    monkeypatch.setattr(behavior1k_fk, "_compute_r1pro_fk_poses", fake_compute_fk)
    state = np.zeros((3, 61), dtype=np.float32)  # [T+1,61]
    state[:, 0] = 0.3  # measured base_qvel x

    original = config_mod.state61_to_action23

    def scaled_default(state_tensor, base_vel_state_scale=0.5):  # noqa: ANN001, ANN202
        """Stand in for a different encoder-side default."""
        return original(state_tensor, base_vel_state_scale=base_vel_state_scale)

    monkeypatch.setattr(config_mod, "state61_to_action23", scaled_default)
    build_behavior1k_state_fk_action(state, urdf_path=urdf_path)

    # 0.3 m/s measured at 30 fps is 0.01 m per frame, whatever the encoder default is.
    np.testing.assert_allclose(captured["base_poses"][:, 0, 3], [0.0, 0.01, 0.02], atol=1e-6)
