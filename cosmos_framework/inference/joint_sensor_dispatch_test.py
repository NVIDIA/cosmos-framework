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

"""The inferencer's joint sensor arm (retirement row 14): legacy's batch assertions (``inference.py:4000-4001``), the
sampler on every rank, the saver on the writing rank only."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from cosmos_framework.inference import joint_sensor_dispatch as dispatch

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _sample(**flags: bool) -> SimpleNamespace:
    return SimpleNamespace(
        is_joint_cam_lidar_radar_transfer=flags.get("tri", False),
        is_joint_cam_lidar_transfer=flags.get("lidar", False),
        is_joint_cam_radar_transfer=flags.get("radar", False),
    )


def test_the_batch_rules_are_legacys() -> None:
    assert dispatch.joint_sensor_job([_sample()]) is None
    joint = _sample(lidar=True)
    assert dispatch.joint_sensor_job([joint]) is joint
    with pytest.raises(ValueError, match="Cannot mix joint cam\\+lidar and other samples in a batch"):
        dispatch.joint_sensor_job([joint, _sample()])
    with pytest.raises(ValueError, match="Batching is not supported for joint cam\\+radar inference"):
        dispatch.joint_sensor_job([_sample(radar=True), _sample(radar=True)])
    with pytest.raises(ValueError, match="Cannot mix joint cam\\+lidar\\+radar and other samples in a batch"):
        dispatch.joint_sensor_job([_sample(tri=True, lidar=True), _sample()])


def test_the_arm_samples_on_every_rank_and_saves_on_the_writer_only(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, Any] = {"generate": [], "save": []}
    output = object()

    def generate(sample: Any, executor: Any, *, per_view_captions: bool, seed: int, device: Any) -> object:
        calls["generate"].append((sample, executor, per_view_captions, seed, device))
        return output

    def save(sample: Any, joint_output: Any, *, pipeline: Any, run_video_guardrail: Any) -> str:
        calls["save"].append((sample, joint_output, pipeline, run_video_guardrail))
        return "receipt"

    monkeypatch.setattr(dispatch.joint_sensor_transfer, "generate_joint_sensor_sample", generate)
    monkeypatch.setattr(dispatch.joint_sensor_outputs, "save_joint_sensor_outputs", save)
    timers: list[str] = []

    class _Timer:
        def __init__(self, name: str) -> None:
            timers.append(name)

        def __enter__(self) -> None:
            return None

        def __exit__(self, *exc: Any) -> None:
            return None

    pipeline = object()
    executor = SimpleNamespace(pipeline=pipeline)
    sample = _sample(lidar=True)
    guardrail = object()
    assert (
        dispatch.run_joint_sensor_sample(
            sample,  # type: ignore[arg-type]
            executor=executor,
            seed=5,
            saving=False,
            per_view_captions=True,
            timer=_Timer,
            video_guardrail=guardrail,  # type: ignore[arg-type]
            device="cpu",
        )
        is None
    )
    assert calls["generate"] == [(sample, executor, True, 5, "cpu")] and calls["save"] == []
    assert timers == ["OmniMoTModel.generate_samples_from_batch"]
    receipt = dispatch.run_joint_sensor_sample(
        sample,  # type: ignore[arg-type]
        executor=executor,
        seed=5,
        saving=True,
        per_view_captions=False,
        video_guardrail=guardrail,  # type: ignore[arg-type]
        device="cpu",
    )
    assert receipt == "receipt" and calls["save"] == [(sample, output, pipeline, guardrail)]
