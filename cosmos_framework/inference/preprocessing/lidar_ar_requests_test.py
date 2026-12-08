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

"""The LiDAR side of the multiview causal arm at admission (RF-032-4 T4d J4): legacy's sweep arithmetic and control reader semantics
over the route's rangemap readers, the causal entry's loader-level checks, the projection cross-check, the field gate."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from omegaconf import OmegaConf

from cosmos_framework.configs.core import LazyCall
from cosmos_framework.data.tokenizer.lidar.range_projection import LidarRangeProjectionConfig
from cosmos_framework.inference.preprocessing import lidar_ar_requests
from cosmos_framework.inference.preprocessing.omni_requests import OmniSampleOverrides

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_FIXTURES = Path(__file__).resolve().parent.parent / "config" / "tests" / "fixtures"


def _root(name: str) -> dict[str, Any]:
    return json.loads((_FIXTURES / f"causal-student.{name}.config.json").read_text())


def _projection() -> LidarRangeProjectionConfig:
    values = dict(_root("mv_simauto")["model"]["config"]["lidar_tokenizer"]["range_projection"])
    values.pop("_target", None)
    return LidarRangeProjectionConfig.from_dict(values)


def _control_clip(num_sweeps: int, width: int) -> torch.Tensor:  # [3,T,128,W]
    return torch.rand(3, num_sweeps, 128, width, dtype=torch.float32)


def _views(tmp_path: Path) -> list[dict[str, str]]:
    views = []
    for camera in ("camera_front_wide_120fov", "camera_cross_left_120fov"):
        control = tmp_path / f"{camera}.mp4"
        control.touch()
        views.append({"camera_key": camera, "control_path": str(control)})
    return views


def _joint_sample(tmp_path: Path, control: Path, *, num_frames: int = 7, **fields: Any):
    """A built joint camera + LiDAR request on the real-config student (fps 30, the lidar hint beside wsm)."""
    request = OmniSampleOverrides(
        name="joint",
        output_dir=tmp_path / "out",
        prompt="A car.",
        num_frames=num_frames,
        fps=30,
        wsm=fields.pop("wsm", {}),
        lidar=fields.pop("lidar", {"control_path": str(control)}),
        multiview=fields.pop("multiview", {"views": _views(tmp_path), "load_caption_from_data": False}),
        **fields,
    )
    return request.build_sample(model_config=OmegaConf.create(_root("mv_simauto")["model"]["config"]))


def test_the_sweep_arithmetic_is_legacys(tmp_path: Path) -> None:
    """transfer.py:444-467: 10 Hz sweeps on the 30 fps clock, ids at the exact stride (B's row: 49 frames -> 16 sweeps)."""
    assert lidar_ar_requests.joint_lidar_num_sweeps(49, camera_fps=30.0, lidar_fps=10.0) == 16
    assert lidar_ar_requests.joint_lidar_num_sweeps(1, camera_fps=30.0, lidar_fps=10.0) == 1
    assert lidar_ar_requests.joint_lidar_sweep_ids(4, camera_fps=30.0, lidar_fps=10.0).tolist() == [0, 3, 6, 9]
    with pytest.raises(ValueError, match="num_camera_frames must be positive"):
        lidar_ar_requests.joint_lidar_num_sweeps(0, camera_fps=30.0, lidar_fps=10.0)
    with pytest.raises(ValueError, match="num_sweeps must be positive"):
        lidar_ar_requests.joint_lidar_sweep_ids(0, camera_fps=30.0, lidar_fps=10.0)


def test_tensor_controls_follow_legacys_clip_coercion_and_width_rule(tmp_path: Path) -> None:
    """_coerce_lidar_clip + _conform_lidar_control_width: [T,C,H,W] and batched clips accepted, the semantic width padded to the
    model width (1800 -> 1808 circular pad), a foreign width refused with legacy's text."""
    projection = _projection()
    assert (projection.semantic_width, projection.model_width, projection.model_width_transform) == (
        1800,
        1808,
        "circular_pad",
    )
    path = tmp_path / "control.pt"
    torch.save(_control_clip(3, 1800).permute(1, 0, 2, 3).unsqueeze(0), path)  # [1,T,C,H,W]
    clip, frame_ids = lidar_ar_requests.load_lidar_transfer_control(path, max_frames=2, range_projection=projection)
    assert tuple(clip.shape) == (3, 2, 128, 1800) and frame_ids is None and clip.dtype == torch.float32
    conformed = lidar_ar_requests.conform_lidar_control_width(clip, range_projection=projection, control_path=str(path))
    assert tuple(conformed.shape) == (3, 2, 128, 1808)
    with pytest.raises(ValueError, match="columns wide, but this tokenizer reads 1808"):
        lidar_ar_requests.conform_lidar_control_width(
            _control_clip(2, 1700), range_projection=projection, control_path="x.pt"
        )
    with pytest.raises(ValueError, match="Unsupported LiDAR control"):
        lidar_ar_requests.load_lidar_transfer_control(
            tmp_path / "control.npy", max_frames=None, range_projection=projection
        )


@pytest.mark.parametrize("training_config", [False, True])
def test_the_projection_comes_from_the_published_config_and_matches_the_bundled_tokenizer(
    tmp_path: Path, training_config: bool
) -> None:
    """Narrowing (a): the projection is read from model.config.lidar_tokenizer.range_projection and cross-checked once against
    loading/lidar.py's reading of the bundled lidar_vae document (QA 2026-10-30)."""
    settings = OmegaConf.create(_root("mv_simauto")["model"]["config"])
    if training_config:
        # Use the same constructor-config factory as training; do not sanitize its
        # transport metadata in the fixture before inference reads it.
        settings.lidar_tokenizer.range_projection = LazyCall(LidarRangeProjectionConfig)(**_projection().to_dict())
    before = OmegaConf.to_container(settings, resolve=False)
    projection = lidar_ar_requests.lidar_range_projection(settings)
    assert OmegaConf.to_container(settings, resolve=False) == before
    assert projection == _projection() and projection.model_width == 1808
    with pytest.raises(TypeError, match="explicit LidarRangeProjectionConfig"):
        lidar_ar_requests.lidar_range_projection({"lidar_tokenizer": {}})
    # a duck-typed snapshot: the published root document + the bundled tokenizer document in lidar_vae/
    snapshot_dir = tmp_path / "snapshot"
    (snapshot_dir / "lidar_vae").mkdir(parents=True)
    shutil.copy(
        _FIXTURES / "causal-student.mv_simauto.lidar_vae.config.json", snapshot_dir / "lidar_vae" / "config.json"
    )
    (snapshot_dir / "lidar_vae" / "diffusion_pytorch_model.safetensors").touch()
    snapshot = SimpleNamespace(path=snapshot_dir, config=_root("mv_simauto"), transformer={})
    control = tmp_path / "control.pt"
    torch.save(_control_clip(2, 1808), control)
    sample = _joint_sample(tmp_path, control)
    inputs = lidar_ar_requests.lidar_ar_inputs(
        sample, settings=settings, total_frames=7, camera_fps=30.0, snapshot=snapshot
    )
    assert inputs.range_projection == projection and inputs.lidar_fps == 10.0
    drifted = OmegaConf.create(_root("mv_simauto")["model"]["config"])
    drifted.lidar_tokenizer.range_projection.model_width_transform = "resize"
    with pytest.raises(ValueError, match="differs from the one the snapshot's bundled tokenizer declares"):
        lidar_ar_requests.lidar_ar_inputs(sample, settings=drifted, total_frames=7, camera_fps=30.0, snapshot=snapshot)


def test_the_admission_reads_the_control_as_prepare_joint_batch_does(tmp_path: Path) -> None:
    """inference_simulation.py:561-600 at admission: sweeps from the horizon, the control cut to them, legacy's texts for a short
    control; the wsm weight rule; no frame ids for a tensor clip."""
    settings = OmegaConf.create(_root("mv_simauto")["model"]["config"])
    control = tmp_path / "control.pt"
    torch.save(
        _control_clip(5, 1800), control
    )  # more sweeps than needed: cut to the horizon's, padded to the model width
    sample = _joint_sample(tmp_path, control)
    assert sample.is_joint_cam_lidar_transfer and sample.autoregressive and sample.guidance == 1.0
    inputs = lidar_ar_requests.lidar_ar_inputs(sample, settings=settings, total_frames=7, camera_fps=30.0)
    assert inputs.num_lidar_sweeps == 2 and inputs.sweep_ids == (0, 3) and inputs.frame_ids is None
    assert tuple(inputs.control.shape) == (3, 2, 128, 1808) and inputs.control.dtype == torch.float32
    assert inputs.condition is None and inputs.prefix_sweeps == 0 and inputs.control_weight == 1.0
    assert inputs.lidar_fps == 10.0 and inputs.camera_fps == 30.0 and inputs.control_path == str(control)
    short = tmp_path / "short.pt"
    torch.save(_control_clip(1, 1808), short)
    with pytest.raises(ValueError, match="Joint LiDAR control needs 2 sweeps, got 1"):
        lidar_ar_requests.lidar_ar_inputs(
            _joint_sample(tmp_path, short), settings=settings, total_frames=7, camera_fps=30.0
        )
    weighted = _joint_sample(tmp_path, control, wsm={"weight": 0.5})
    assert (
        lidar_ar_requests.lidar_ar_inputs(weighted, settings=settings, total_frames=7, camera_fps=30.0).control_weight
        == 0.5
    )


def test_a_measured_lidar_prefix_is_admitted_and_legacys_own_rules_keep_their_message(tmp_path: Path) -> None:
    """Retirement row 2 (map 3b) lifted RF-032-4 narrowing (b): ``lidar.condition_path`` is read at admission through ``lidar_prefix``
    (legacy ``_load_joint_lidar_condition``): one metric sweep on the control's grid, conformed to the model width, ``prefix_sweeps == 1``;
    the prepared-tensor arm (``num_lidar_condition_frames=1`` + ``lidar_condition_path``) reads only the first sweep of its tensor.
    Legacy's own rule stays first where it applies: two sweeps are refused at build (SIM:144-145)."""
    settings = OmegaConf.create(_root("mv_simauto")["model"]["config"])
    control = tmp_path / "control.pt"
    torch.save(_control_clip(2, 1808), control)
    prefix = tmp_path / "prefix.pt"
    measured = _control_clip(1, 1800)
    torch.save(measured, prefix)
    sample = _joint_sample(tmp_path, control, lidar={"control_path": str(control), "condition_path": str(prefix)})
    assert lidar_ar_requests.requests_lidar_prefix(sample) is True and sample.lidar.num_conditional_sweeps == 1
    inputs = lidar_ar_requests.lidar_ar_inputs(sample, settings=settings, total_frames=7, camera_fps=30.0)
    assert tuple(inputs.condition.shape) == (3, 1, 128, 1808) and inputs.prefix_sweeps == 1
    torch.testing.assert_close(
        inputs.condition[..., 4:-4], measured
    )  # circular pad 1800 -> 1808 keeps the measured values
    # the prepared-tensor arm: a complete clip is supplied, only its first sweep is consumed (SIM:593-597)
    prepared = tmp_path / "prepared.pt"
    torch.save(_control_clip(2, 1808), prepared)
    legacy_arm = _joint_sample(tmp_path, control, lidar_condition_path=str(prepared), num_lidar_condition_frames=1)
    inputs = lidar_ar_requests.lidar_ar_inputs(legacy_arm, settings=settings, total_frames=7, camera_fps=30.0)
    assert tuple(inputs.condition.shape) == (3, 1, 128, 1808) and inputs.prefix_sweeps == 1
    torch.testing.assert_close(inputs.condition, torch.load(prepared, weights_only=True)[:, :1])
    # legacy's own rule stays first where it applies: two sweeps are refused at build (SIM:144-145)
    with pytest.raises(ValueError, match="only one initial LiDAR sweep"):
        _joint_sample(
            tmp_path,
            control,
            lidar={"control_path": str(control), "condition_path": str(prefix), "num_conditional_sweeps": 2},
        )
    # SIM:598-600: the prefix must sit on the control's grid
    narrow = tmp_path / "narrow.pt"
    torch.save(torch.rand(3, 1, 64, 1808), narrow)
    with pytest.raises(ValueError, match="finite sweep with the same channels and spatial shape"):
        lidar_ar_requests.lidar_ar_inputs(
            _joint_sample(tmp_path, control, lidar={"control_path": str(control), "condition_path": str(narrow)}),
            settings=settings,
            total_frames=7,
            camera_fps=30.0,
        )


def test_the_field_gate_admits_the_lidar_hint_only_for_a_student_with_a_lidar_tokenizer(tmp_path: Path) -> None:
    """D6 lifted for the joint arm: lidar admitted with the allowance, refused with the D6 message without it; radar never."""
    from cosmos_framework.inference import inferencer
    from cosmos_framework.inference.preprocessing import ar_requests

    control = tmp_path / "control.pt"
    control.touch()
    request = OmniSampleOverrides(
        name="joint",
        output_dir=tmp_path / "out",
        prompt="A car.",
        num_frames=7,
        fps=30,
        wsm={},
        lidar={"control_path": str(control)},
        multiview={"views": _views(tmp_path), "load_caption_from_data": False},
    )
    inferencer._validate_supported(request, allow_autoregressive=True, allow_joint_lidar=True)
    with pytest.raises(ValueError, match="Joint camera \\+ lidar generation is not supported"):
        inferencer._validate_supported(request, allow_autoregressive=True)
    radar = request.model_copy(update={"radar": request.lidar, "lidar": None})
    with pytest.raises(ValueError, match="Joint camera \\+ radar generation is not supported"):
        inferencer._validate_supported(radar, allow_autoregressive=True, allow_joint_lidar=True)
    student = ar_requests.recognise_causal_student(
        _root("mv_simauto")["model"]["config"], root_config=_root("mv_simauto")
    )
    assert ar_requests.joint_lidar_admitted(student) is True
    single = ar_requests.recognise_causal_student(_root("tf")["model"]["config"])
    assert ar_requests.joint_lidar_admitted(single) is False and ar_requests.joint_lidar_admitted(None) is False
