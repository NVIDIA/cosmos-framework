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

"""Published-document checks only; real tokenizer execution has a separate GPU probe."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from cosmos_framework.checkpoint.formats.diffusers import DiffusersSnapshot
from cosmos_framework.inference.loading.lidar import published_lidar_tokenizer_settings

pytestmark = [pytest.mark.L0, pytest.mark.CPU]
_FIXTURES = Path(__file__).parents[1] / "config/tests/fixtures"


def _publication(tmp_path: Path) -> DiffusersSnapshot:
    config = json.loads((_FIXTURES / "Cosmos3-Nano-Transfer-Auto.b8dcc2f7.config.json").read_text())
    transformer = json.loads((_FIXTURES / "Cosmos3-Nano-Transfer-Auto.b8dcc2f7.transformer.config.json").read_text())
    directory = tmp_path / "lidar_vae"
    directory.mkdir()
    (directory / "config.json").write_text(json.dumps(transformer["multiview"]["lidar"]))
    # Only path binding is tested here. This is intentionally not a codec/weights smoke.
    (directory / "diffusion_pytorch_model.safetensors").touch()
    return DiffusersSnapshot(path=tmp_path, config=config, transformer=transformer, vae={}, weight_map={})


def test_real_published_sensor_document_is_received_without_mutation(tmp_path: Path) -> None:
    snapshot = _publication(tmp_path)
    before = deepcopy((snapshot.config, snapshot.transformer))
    settings = published_lidar_tokenizer_settings(snapshot)
    assert settings.latent_channels == 128
    assert settings.fps == 10.0
    assert settings.constructor["dtype"] == "float32"
    assert settings.constructor["spatial_compression"] == [16, 16]
    assert settings.constructor["sample_posterior"] is False
    assert settings.range_projection.semantic_width == 1800
    assert settings.range_projection.model_width == 1808
    assert len(settings.camera_keys) == 11
    assert settings.weights == tmp_path / "lidar_vae/diffusion_pytorch_model.safetensors"
    assert (snapshot.config, snapshot.transformer) == before


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("lidar_state_ch", 64, "latent channels"),
        ("lidar_fps", 30.0, "fps"),
    ],
)
def test_model_sensor_mismatch_is_refused(tmp_path: Path, field: str, value: Any, message: str) -> None:
    snapshot = _publication(tmp_path)
    snapshot.config["model"]["config"][field] = value
    with pytest.raises(ValueError, match=message):
        published_lidar_tokenizer_settings(snapshot)


@pytest.mark.parametrize(("field", "value"), [("dtype", "bfloat16"), ("sample_posterior", True)])
def test_model_cannot_silently_change_codec_policy(tmp_path: Path, field: str, value: Any) -> None:
    snapshot = _publication(tmp_path)
    snapshot.config["model"]["config"]["lidar_tokenizer"][field] = value
    with pytest.raises(ValueError, match=field):
        published_lidar_tokenizer_settings(snapshot)


def test_seven_camera_student_cannot_inherit_unrelated_eleven_camera_rig(tmp_path: Path) -> None:
    snapshot = _publication(tmp_path)
    cameras = snapshot.transformer["multiview"]["cameras"]
    with pytest.raises(ValueError, match="expected training rig"):
        published_lidar_tokenizer_settings(snapshot, expected_training_cameras=cameras[:7])
    published_lidar_tokenizer_settings(snapshot, expected_training_cameras=cameras)


def test_bundle_grid_must_match_physical_projection(tmp_path: Path) -> None:
    snapshot = _publication(tmp_path)
    path = snapshot.path / "lidar_vae/config.json"
    bundle = json.loads(path.read_text())
    bundle["network_config"]["resolution"] = [128, 1800]
    path.write_text(json.dumps(bundle))
    with pytest.raises(ValueError, match="resolution"):
        published_lidar_tokenizer_settings(snapshot)


def test_rig_lidar_id_must_not_collide_with_camera_id(tmp_path: Path) -> None:
    snapshot = _publication(tmp_path)
    snapshot.transformer["multiview"]["rig_view_embedding"]["lidar_id"] = 0
    with pytest.raises(ValueError, match="overlapping"):
        published_lidar_tokenizer_settings(snapshot)


def test_missing_local_weights_never_falls_back_to_published_object_store_alias(tmp_path: Path) -> None:
    snapshot = _publication(tmp_path)
    (snapshot.path / "lidar_vae/diffusion_pytorch_model.safetensors").unlink()
    with pytest.raises(FileNotFoundError, match="lidar_vae/config.json"):
        published_lidar_tokenizer_settings(snapshot)


def test_random_weight_construction_is_not_accepted_as_a_published_codec(tmp_path: Path) -> None:
    snapshot = _publication(tmp_path)
    snapshot.config["model"]["config"]["lidar_tokenizer"]["load_checkpoint"] = False
    with pytest.raises(ValueError, match="real checkpoint loading"):
        published_lidar_tokenizer_settings(snapshot)


@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
def test_matching_documents_cannot_lower_native_codec_precision(tmp_path: Path, dtype: str) -> None:
    snapshot = _publication(tmp_path)
    snapshot.config["model"]["config"]["lidar_tokenizer"]["dtype"] = dtype
    snapshot.transformer["multiview"]["lidar"]["dtype"] = dtype
    path = snapshot.path / "lidar_vae/config.json"
    bundle = json.loads(path.read_text())
    bundle["dtype"] = dtype
    path.write_text(json.dumps(bundle))
    with pytest.raises(ValueError, match="float32 codec policy"):
        published_lidar_tokenizer_settings(snapshot)


@pytest.mark.parametrize("fps", [float("nan"), float("inf")])
def test_nonfinite_sensor_clock_is_refused(tmp_path: Path, fps: float) -> None:
    snapshot = _publication(tmp_path)
    path = snapshot.path / "lidar_vae/config.json"
    bundle = json.loads(path.read_text())
    bundle["fps"] = fps
    path.write_text(json.dumps(bundle))
    with pytest.raises(ValueError, match="fps"):
        published_lidar_tokenizer_settings(snapshot)
