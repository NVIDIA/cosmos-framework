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

"""Published settings remain data, including the packaged Edge fallback."""

import json
from copy import deepcopy
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from cosmos_framework.checkpoint.formats.diffusers import DiffusersSnapshot
from cosmos_framework.inference.config.document import make_inference_document
from cosmos_framework.inference.loading.settings import (
    WAN_DEFAULT_ENCODE_CHUNK_FRAMES,
    published_codec_object_store,
    published_codec_policy,
    published_inference_config,
)
from cosmos_framework.inference.preprocessing.omni_requests import (
    OmniSampleOverrides,
    _load_modality_defaults,
)

pytestmark = [pytest.mark.L1, pytest.mark.CPU]


def test_embedded_settings_take_precedence_and_are_copied(tmp_path: Path) -> None:
    config = {"model_type": "cosmos3_edge", "model": {"config": {"resolution": "480", "seed": 43}}}
    snapshot = DiffusersSnapshot(tmp_path, config, {}, {}, {})
    view = published_inference_config(snapshot)
    assert view["model"] == config["model"]
    view["model"]["config"]["seed"] = 7
    assert config["model"]["config"]["seed"] == 43


def test_edge_uses_existing_packaged_request_defaults(tmp_path: Path) -> None:
    snapshot = DiffusersSnapshot(tmp_path, {"model_type": "cosmos3_edge"}, {}, {}, {})
    view = published_inference_config(snapshot)
    settings = view["model"]["config"]
    assert settings["precision"] == "bfloat16"
    assert settings["vlm_config"]["use_system_prompt"] is False
    assert settings["tokenizer"]["temporal_compression_factor"] == 4
    assert snapshot.config == {"model_type": "cosmos3_edge"}


def test_codec_policy_follows_the_published_settings_precedence(tmp_path: Path) -> None:
    """Root block, else the packaged Edge document, else the original interface's defaults -- the source the original's
    Wan interface read; Edge's root has no model block, so the route's codec used to fall back to its own 4-frame window."""
    embedded = {"encode_chunk_frames": {"256": 68, "480": 24, "720": 12}, "encode_exact_durations": [17, 61, 73]}
    nano_like = DiffusersSnapshot(tmp_path, {"model": {"config": {"tokenizer": dict(embedded)}}}, {}, {}, {})
    assert published_codec_policy(nano_like) == ({"256": 68, "480": 24, "720": 12}, [17, 61, 73])

    edge_like = DiffusersSnapshot(tmp_path, {"model_type": "cosmos3_edge"}, {}, {}, {})
    assert published_codec_policy(edge_like) == ({"256": 68, "480": 24}, [17, 61, 73])

    # A block without the keys (or no tokenizer block at all) takes the original interface's defaults:
    # tokenizers/wan2pt2_vae_4x16x16.py:1663-1668 replaces an int encode_chunk_frames by this table, :1644 keeps
    # encode_exact_durations None.
    for config in ({"model": {"config": {"tokenizer": {}}}}, {"model": {"config": {}}}, {"model": {}}):
        assert published_codec_policy(DiffusersSnapshot(tmp_path, config, {}, {}, {})) == (
            {"256": 68, "480": 24, "720": 8},
            None,
        )
    assert WAN_DEFAULT_ENCODE_CHUNK_FRAMES == {"256": 68, "480": 24, "720": 8}


def test_codec_object_store_is_the_published_tokenizer_blocks_bucket_and_credential(tmp_path: Path) -> None:
    """The source the original's Wan interface kept for its TAEHV Super decoder (inference.py:3319-3324): the values as
    published -- Nano's ``bucket`` with a null credential, Edge's empty bucket -- and ``""`` for an omitted key
    (tokenizers/wan2pt2_vae_4x16x16.py:1655-1656)."""
    for tokenizer, expected in (
        (
            {"bucket_name": "tokenizer-bucket", "object_store_credential_path_pretrained": "credentials/s3.secret"},
            ("tokenizer-bucket", "credentials/s3.secret"),
        ),
        ({"bucket_name": "bucket", "object_store_credential_path_pretrained": None}, ("bucket", None)),
        ({"bucket_name": ""}, ("", "")),
        ({}, ("", "")),
    ):
        snapshot = DiffusersSnapshot(tmp_path, {"model": {"config": {"tokenizer": tokenizer}}}, {}, {}, {})
        assert published_codec_object_store(snapshot) == expected
    for config in ({"model": {"config": {}}}, {"model": {}}):
        assert published_codec_object_store(DiffusersSnapshot(tmp_path, config, {}, {}, {})) == ("", "")
    edge_like = DiffusersSnapshot(tmp_path, {"model_type": "cosmos3_edge"}, {}, {}, {})
    assert published_codec_object_store(edge_like) == ("", "credentials/gcp_checkpoint.secret")


@pytest.mark.parametrize("embedded", [True, False], ids=["embedded-hf", "edge-fallback"])
@pytest.mark.parametrize("deterministic,benchmark", [(False, False), (False, True), (True, False), (True, True)])
def test_published_settings_preserve_ambient_cudnn_flags(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    embedded: bool,
    deterministic: bool,
    benchmark: bool,
) -> None:
    monkeypatch.setattr(torch.backends.cudnn, "deterministic", deterministic)
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", benchmark)
    config = {"model": {"config": {"resolution": "256"}}} if embedded else {"model_type": "cosmos3_edge"}
    original = deepcopy(config)
    view = published_inference_config(DiffusersSnapshot(tmp_path, config, {}, {}, {}))

    assert view["cudnn_deterministic"] is deterministic
    assert view["cudnn_benchmark"] is benchmark
    assert torch.backends.cudnn.deterministic is deterministic
    assert torch.backends.cudnn.benchmark is benchmark
    assert config == original


@pytest.mark.parametrize("ambient", [False, True])
@pytest.mark.parametrize("explicit", [None, False, True])
def test_published_bimanual_benchmark(tmp_path, monkeypatch, ambient, explicit):
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", ambient)
    config = {"model": {"config": {}}, "cosmos3_nano_sim_bimanual": {}}
    expected = ambient
    expected = True
    if explicit is not None:
        config["trainer"] = {"cudnn": {"benchmark": explicit}}
        expected = explicit
    view = published_inference_config(DiffusersSnapshot(tmp_path, config, {}, {}, {}))
    assert view["cudnn_benchmark"] is expected
    assert torch.backends.cudnn.benchmark is ambient


@pytest.mark.parametrize("nested", [False, True], ids=["direct", "trainer-alias"])
@pytest.mark.parametrize("field", ["deterministic", "benchmark"])
def test_explicit_published_cudnn_setting_overrides_ambient_without_changing_other_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, nested: bool, field: str
) -> None:
    monkeypatch.setattr(torch.backends.cudnn, "deterministic", False)
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", False)
    config = {"model": {"config": {"runtime_flag": f"${{cudnn_{field}}}"}}}
    if nested:
        config["trainer"] = {"cudnn": {field: True}}
    else:
        config[f"cudnn_{field}"] = True
    original = deepcopy(config)
    view = published_inference_config(DiffusersSnapshot(tmp_path, config, {}, {}, {}))

    assert view[f"cudnn_{field}"] is True
    other = "benchmark" if field == "deterministic" else "deterministic"
    assert view[f"cudnn_{other}"] is False
    assert view["model"]["config"]["runtime_flag"] is True
    assert config == original


def test_model_interpolations_observe_ambient_cudnn_values(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.backends.cudnn, "deterministic", True)
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", False)
    config = {"model": {"config": {"deterministic": "${cudnn_deterministic}", "benchmark": "${cudnn_benchmark}"}}}
    view = published_inference_config(DiffusersSnapshot(tmp_path, config, {}, {}, {}))
    assert view["model"]["config"] == {"deterministic": True, "benchmark": False}


@pytest.mark.parametrize("missing", [None, "cudnn_deterministic"])
def test_published_export_preserves_explicit_runtime_settings_and_requires_complete_document(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing: str | None
) -> None:
    monkeypatch.setattr(torch.backends.cudnn, "deterministic", False)
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", False)
    view = published_inference_config(DiffusersSnapshot(tmp_path, {"model": {"config": {}}}, {}, {}, {}))
    view.update(cudnn_deterministic=True, cudnn_benchmark=True, job_name="exported")
    document = make_inference_document(view)
    if missing is not None:
        document.pop(missing)
        with pytest.raises(ValueError, match="Incomplete exported inference configuration"):
            published_inference_config(DiffusersSnapshot(tmp_path, document, {}, {}, {}))
    else:
        assert published_inference_config(DiffusersSnapshot(tmp_path, document, {}, {}, {})) == view


@pytest.mark.parametrize("mode", ["text2image", "text2video"])
@pytest.mark.parametrize("resolution,expected_shift", [("256", 3.0), ("480", 5.0), ("720", 10.0)])
@pytest.mark.parametrize("explicit_shift", [None, 7.0])
def test_edge_request_resolves_missing_shift_and_preserves_explicit_override(
    tmp_path: Path, mode: str, resolution: str, expected_shift: float, explicit_shift: float | None
) -> None:
    snapshot = DiffusersSnapshot(tmp_path, {"model_type": "cosmos3_edge"}, {}, {}, {})
    view = published_inference_config(snapshot)
    defaults = deepcopy(_load_modality_defaults(mode))
    defaults.pop("shift", None)
    defaults_file = tmp_path / "defaults.json"
    defaults_file.write_text(json.dumps(defaults), encoding="utf-8")
    request = OmniSampleOverrides(
        name="edge-request",
        prompt="A red boat on calm water.",
        model_mode=mode,
        resolution=resolution,
        shift=explicit_shift,
        defaults_file=defaults_file,
        output_dir=tmp_path / "output",
    )
    sample = request.build_sample(model_config=OmegaConf.create(view["model"]["config"]))
    assert sample.shift == (expected_shift if explicit_shift is None else explicit_shift)
    assert sample.prompt == "A red boat on calm water."
    assert sample.action_path is None


@pytest.mark.parametrize("model_type", ["unknown", "qwen3_vl"])
def test_missing_settings_do_not_invent_family_defaults(tmp_path: Path, model_type: str) -> None:
    snapshot = DiffusersSnapshot(tmp_path, {"model_type": model_type}, {}, {}, {})
    with pytest.raises(ValueError, match="resolved inference settings"):
        published_inference_config(snapshot)
