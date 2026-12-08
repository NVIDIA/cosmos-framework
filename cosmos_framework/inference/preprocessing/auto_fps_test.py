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

"""Auto-only clock validation and output retiming, without loading model weights (public auto_fps_test.py port)."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import tyro
from omegaconf import OmegaConf

from cosmos_framework.inference import inferencer
from cosmos_framework.inference.preprocessing.auto_fps import (
    attach_auto_camera_fps,
    auto_camera_fps,
    request_settings,
)
from cosmos_framework.inference.preprocessing.omni_requests import (
    OmniSampleOverrides,
    check_auto_fps_options,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.fixture
def request_data(tmp_path: Path) -> dict[str, Any]:
    control = tmp_path / "wsm.mp4"
    control.touch()
    return {
        "name": "scene",
        "output_dir": str(tmp_path),
        "prompt": "An overcast road.",
        "num_frames": 33,
        "seed": 0,
        "wsm": {},
        "multiview": {
            "views": [{"camera_key": "camera_front_wide_120fov", "control_path": str(control)}],
        },
    }


@pytest.fixture(params=[False, True], ids=["transfer-auto", "sim-auto"])
def model_config(request: pytest.FixtureRequest) -> SimpleNamespace:
    # Existing fields in both published Auto configs; no new checkpoint metadata.
    metadata = {"per_view_captions": True, "per_view_caption_task": "av_joint_camera_lidar_transfer"}
    causal = request.param
    return SimpleNamespace(
        _auto_camera_fps=auto_camera_fps(metadata),
        action_gen=False,
        sound_gen=False,
        resolution="480",
        tokenizer=SimpleNamespace(temporal_compression_factor=4),
        vlm_config=SimpleNamespace(model_name="Qwen/Qwen3-VL-8B-Instruct"),
        video_temporal_causal=causal,
        teacher_forcing_kv_implementation="multiview_maskless_kv" if causal else None,
        diffusion_expert_config=SimpleNamespace(base_fps=30),
        fixed_step_sampler_config=None,
        lidar_tokenizer=object(),
    )


@pytest.mark.parametrize("output_fps", [None, 10, 30])
def test_auto_defaults_and_output_only_change(
    request_data: dict[str, Any], model_config: SimpleNamespace, output_fps: int | None
) -> None:
    baseline = OmniSampleOverrides(**request_data).build_sample(model_config=model_config)
    sample = OmniSampleOverrides(**request_data, output_fps=output_fps).build_sample(model_config=model_config)
    assert sample.fps == 30
    assert sample.video_output_fps == (output_fps or 30)
    assert sample.output_fps == sample.video_output_fps
    # The multiview writers read the saved-video clock from the multiview block.
    assert sample.multiview.output_fps == sample.video_output_fps
    assert sample.model_dump(exclude={"output_fps", "multiview"}) == baseline.model_dump(
        exclude={"output_fps", "multiview"}
    )
    assert sample.duration == baseline.duration


@pytest.mark.parametrize("source", ["request", "cli", "defaults"])
def test_explicit_bad_fps_is_not_silently_overwritten(
    tmp_path: Path, request_data: dict[str, Any], model_config: SimpleNamespace, source: str
) -> None:
    data = dict(request_data)
    cli = None
    if source == "request":
        data["fps"] = 10
    elif source == "cli":
        cli = tyro.cli(OmniSampleOverrides, args=["--fps", "10"])
    else:
        defaults = tmp_path / "defaults.json"
        defaults.write_text(json.dumps({"fps": 10}))
        data["defaults_file"] = str(defaults)
    input_file = tmp_path / "input.jsonl"
    input_file.write_text(json.dumps(data) + "\n")
    sample = OmniSampleOverrides.from_files([input_file], overrides=cli)[0]
    with pytest.raises(ValueError, match="requires model conditioning fps=30.*--output-fps 10"):
        sample.build_sample(model_config=model_config)


def test_cli_output_fps_and_cli_precedence(
    tmp_path: Path, request_data: dict[str, Any], model_config: SimpleNamespace
) -> None:
    input_file = tmp_path / "input.json"
    input_file.write_text(json.dumps(request_data | {"fps": 10}))
    cli = tyro.cli(OmniSampleOverrides, args=["--fps", "30", "--output-fps", "10"])
    sample = OmniSampleOverrides.from_files([input_file], overrides=cli)[0].build_sample(model_config=model_config)
    assert (sample.fps, sample.output_fps) == (30, 10)


def test_joint_and_lidar_only_clocks(
    tmp_path: Path, request_data: dict[str, Any], model_config: SimpleNamespace
) -> None:
    control = tmp_path / "lidar.tar"
    control.touch()
    joint = request_data | {"lidar": {"control_path": str(control)}}
    sample = OmniSampleOverrides(**joint).build_sample(model_config=model_config)
    assert (sample.fps, sample.output_fps) == (30, 30)
    with pytest.raises(ValueError, match="Joint RGB/LiDAR retiming is not supported"):
        OmniSampleOverrides(**joint, output_fps=10).build_sample(model_config=model_config)
    lidar_only = {key: value for key, value in joint.items() if key not in {"wsm", "multiview"}}
    sample = OmniSampleOverrides(**lidar_only, fps=10).build_sample(model_config=model_config)
    assert sample.fps == 10
    assert sample.output_fps is None
    with pytest.raises(ValueError, match="only supported for identified Auto camera models"):
        OmniSampleOverrides(**lidar_only, output_fps=10).build_sample(model_config=model_config)


@pytest.mark.parametrize("fps", [10, 24, 30])
def test_other_models_keep_existing_fps_behavior(
    request_data: dict[str, Any], model_config: SimpleNamespace, fps: int
) -> None:
    del model_config._auto_camera_fps
    sample = OmniSampleOverrides(**request_data, fps=fps).build_sample(model_config=model_config)
    assert sample.fps == fps
    assert sample.output_fps is None
    with pytest.raises(ValueError, match="only supported for identified Auto camera models"):
        OmniSampleOverrides(**request_data, fps=fps, output_fps=10).build_sample(model_config=model_config)


def test_modified_built_sample_is_also_validated(request_data: dict[str, Any], model_config: SimpleNamespace) -> None:
    sample = OmniSampleOverrides(**request_data).build_sample(model_config=model_config)
    with pytest.raises(ValueError, match="requires model conditioning fps=30"):
        check_auto_fps_options(sample.model_copy(update={"fps": 10}), model_config)


def test_identification_is_not_a_path_or_architecture_guess() -> None:
    assert auto_camera_fps({"per_view_caption_task": "av_multiview_transfer"}) == 30
    for name in ("nvidia/Cosmos3-Nano-Transfer-Auto", "nvidia/Cosmos3-Nano-Sim-Auto"):
        assert auto_camera_fps(None, repository=name) == 30
    assert auto_camera_fps(None, repository="/checkpoints/Cosmos3-Nano-Sim-Auto") is None
    assert auto_camera_fps({"per_view_captions": True, "base_fps": 30, "num_view_embeddings": 12}) is None


def test_request_settings_carry_the_auto_clock_on_struct_configs() -> None:
    model = {"config": {"resolution": "480", "diffusion_expert_config": {"base_fps": 30}}}
    auto_view = {"model": model, "per_view_captions": True, "per_view_caption_task": "av_joint_camera_lidar_transfer"}
    assert request_settings(auto_view)._auto_camera_fps == 30
    assert request_settings({"model": model})._auto_camera_fps is None
    # A training-config export is a struct-mode node that refuses unknown keys without open_dict.
    struct = OmegaConf.structured({"resolution": "480"}) if False else OmegaConf.create({"resolution": "480"})
    OmegaConf.set_struct(struct, True)
    attach_auto_camera_fps(struct, 30)
    assert struct._auto_camera_fps == 30


@pytest.mark.parametrize("source", ["cli", "json", "nested", "both", "conflict"])
def test_auto_output_fps_through_request_validation(
    tmp_path: Path, request_data: dict[str, Any], model_config: SimpleNamespace, source: str
) -> None:
    request_data["fps"] = 30
    if source in {"json", "both", "conflict"}:
        request_data["output_fps"] = 10
    if source in {"nested", "both", "conflict"}:
        request_data["multiview"]["output_fps"] = 20 if source == "conflict" else 10
    path = tmp_path / "input.json"
    path.write_text(json.dumps(request_data))
    cli = tyro.cli(OmniSampleOverrides, args=["--output-fps", "10"]) if source == "cli" else None
    request = OmniSampleOverrides.from_files([path], overrides=cli)[0]
    settings = OmegaConf.create(
        {"_auto_camera_fps": 30, "vlm_config": {"model_name": model_config.vlm_config.model_name}}
    )
    inferencer._validate_request(request, settings)
    if source == "conflict":
        with pytest.raises(ValueError, match="output_fps and multiview.output_fps disagree"):
            request.build_sample(model_config=model_config)
    else:
        sample = request.build_sample(model_config=model_config)
        assert (sample.fps, sample.output_fps, sample.multiview.output_fps) == (30, 10, 10)
