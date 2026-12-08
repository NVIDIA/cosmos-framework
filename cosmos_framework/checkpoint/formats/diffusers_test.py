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

"""Published layout, strict FP8 data and real CPU DTensor transport regressions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from cosmos_framework.checkpoint.formats.diffusers import (
    DiffusersSnapshot,
    _checkpoint_plan,
    load_diffusers_weights,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _metadata(path: Path, *, edge: bool = False) -> None:
    (path / "transformer").mkdir()
    (path / "vae").mkdir()
    config = {
        "model_type": "cosmos3_edge" if edge else "cosmos3_omni",
        "text_config": {"model_type": "cosmos3_edge_text" if edge else "qwen3_vl_text"},
        "vision_config": {},
    }
    architecture: dict[str, Any] = {
        "_class_name": "Cosmos3OmniTransformer",
        "latent_channel": 2,
        "latent_patch_size": 2,
        "patch_latent_dim": 8,
    }
    architecture["backbone_type" if edge else "model_type"] = "cosmos3_edge_nemotron_dense" if edge else "qwen3_vl_text"
    for name, value in (
        ("config.json", config),
        ("transformer/config.json", architecture),
        ("vae/config.json", {"z_dim": 2}),
    ):
        (path / name).write_text(json.dumps(value))


@pytest.mark.parametrize("edge", [False, True])
def test_component_only_index_and_explicit_family_metadata(tmp_path: Path, edge: bool) -> None:
    _metadata(tmp_path, edge=edge)
    (tmp_path / "transformer/diffusion_pytorch_model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"proj_in.weight": "weights.safetensors"}})
    )
    snapshot = DiffusersSnapshot.from_pretrained(tmp_path)
    assert snapshot.weight_map == {"proj_in.weight": "transformer/weights.safetensors"}
    assert snapshot.family == ("nemotron" if edge else "qwen3_vl")
    if edge:
        assert "model_type" not in snapshot.transformer
        assert "model" not in snapshot.config


def test_edge_component_generator_k_norm_overrides_stale_root_name(tmp_path: Path) -> None:
    _metadata(tmp_path, edge=True)
    stale = "layers.layers.0.self_attn.k_norm_und_for_gen.weight"
    canonical = "layers.0.self_attn.k_norm_und_for_gen.weight"
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {stale: "transformer/stale.safetensors"}})
    )
    index = tmp_path / "transformer/diffusion_pytorch_model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {canonical: "correct.safetensors"}}))
    assert DiffusersSnapshot.from_pretrained(tmp_path).weight_map == {canonical: "transformer/correct.safetensors"}
    index.write_text(json.dumps({"weight_map": {"proj_in.weight": "correct.safetensors"}}))
    with pytest.raises(ValueError, match="no component index entry"):
        DiffusersSnapshot.from_pretrained(tmp_path)


def test_conflicting_family_metadata_is_rejected(tmp_path: Path) -> None:
    _metadata(tmp_path, edge=True)
    config_path = tmp_path / "config.json"
    config = json.loads(config_path.read_text())
    config["text_config"]["model_type"] = "qwen3_vl_text"
    config_path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="Conflicting"):
        DiffusersSnapshot.from_pretrained(tmp_path)


def _fp8_fixture(path: Path) -> tuple[nn.Module, DiffusersSnapshot, dict[str, torch.Tensor]]:
    (path / "transformer").mkdir(exist_ok=True)
    model = nn.Module()
    model.vae2llm = nn.Linear(3, 2, device="meta", dtype=torch.bfloat16)
    model.language_model = nn.Module()
    model.language_model.lm_head = nn.Linear(3, 2, bias=False, device="meta", dtype=torch.bfloat16)
    tensors = {
        "proj_in.weight": torch.arange(6, dtype=torch.bfloat16).reshape(2, 3),
        "proj_in.bias": torch.tensor([2, 3], dtype=torch.bfloat16),
        "lm_head.weight": torch.arange(6, dtype=torch.float32).reshape(2, 3).to(torch.float8_e4m3fn),
    }
    scales = {"lm_head.weight_scale": torch.tensor(0.25), "lm_head.input_scale": torch.tensor(0.5)}
    save_file(tensors, path / "transformer/weights.safetensors")
    save_file(scales, path / "transformer/scales.safetensors")
    (path / "hf_quant_config.json").write_text(json.dumps({"quant_method": "modelopt", "quant_algo": "FP8"}))
    weight_map = {key: "transformer/weights.safetensors" for key in tensors}
    weight_map.update({key: "transformer/scales.safetensors" for key in scales})
    return model, DiffusersSnapshot(path, {}, {}, {}, weight_map), tensors


@pytest.mark.parametrize(
    "failure", ["missing", "orphan", "zero", "negative", "nan", "vector", "integer", "wrong_dtype", "undeclared"]
)
def test_bad_fp8_publication_fails_before_any_destination_write(tmp_path: Path, failure: str) -> None:
    model, snapshot, tensors = _fp8_fixture(tmp_path)
    model.to_empty(device="cpu")
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.fill_(17)
    scales = {"lm_head.weight_scale": torch.tensor(0.25), "lm_head.input_scale": torch.tensor(0.5)}
    if failure == "missing":
        del snapshot.weight_map["lm_head.input_scale"]
    elif failure == "orphan":
        snapshot.weight_map["extra.weight_scale"] = "transformer/scales.safetensors"
        scales["extra.weight_scale"] = torch.tensor(1.0)
    elif failure == "wrong_dtype":
        tensors["lm_head.weight"] = tensors["lm_head.weight"].to(torch.float8_e5m2)
        save_file(tensors, tmp_path / "transformer/weights.safetensors")
    elif failure == "undeclared":
        (tmp_path / "hf_quant_config.json").unlink()
    else:
        scales["lm_head.input_scale"] = {
            "zero": torch.tensor(0.0),
            "negative": torch.tensor(-1.0),
            "nan": torch.tensor(float("nan")),
            "vector": torch.ones(2),
            "integer": torch.tensor(1),
        }[failure]
    save_file(scales, tmp_path / "transformer/scales.safetensors")
    with pytest.raises(ValueError, match="scale|FP8|floating"):
        load_diffusers_weights(model, snapshot)
    assert all(torch.all(parameter == 17) for parameter in model.parameters())


def test_fp8_without_preparation_cannot_silently_cast_weights(tmp_path: Path) -> None:
    model, snapshot, _ = _fp8_fixture(tmp_path)
    model.to_empty(device="cpu")
    with pytest.raises(ValueError, match="Prepare ModelOpt"):
        load_diffusers_weights(model, snapshot)


def test_fp8_does_not_relax_complete_normal_weight_coverage(tmp_path: Path) -> None:
    model, snapshot, _ = _fp8_fixture(tmp_path)
    del snapshot.weight_map["proj_in.bias"]
    with pytest.raises(ValueError, match="missing 1 model tensors"):
        _checkpoint_plan(model, snapshot)


def test_quantization_declarations_allow_runtime_only_differences(tmp_path: Path) -> None:
    model, snapshot, _ = _fp8_fixture(tmp_path)
    snapshot.transformer["quantization_config"] = {
        "quant_method": "modelopt",
        "quant_algo": "FP8",
        "runtime": {"diffusion_step_policy": {"first": 3, "last": 3}},
    }
    assert snapshot.is_modelopt_fp8
    assert len(_checkpoint_plan(model, snapshot)) == 3
    assert "runtime" not in snapshot.quantization_config


@pytest.mark.parametrize("location", ["root", "transformer", "hf"])
@pytest.mark.parametrize(
    "declaration",
    [
        {"quant_method": "other"},
        {"quant_algo": "INT8"},
        {"quant_type": "FP8_WEIGHT_ONLY"},
        {"weight_only": True},
        {"config_groups": {"linear": {"input_activations": {"dynamic": True}}}},
        {"config_groups": {"linear": {"weights": {"strategy": "channel"}}}},
    ],
)
def test_conflicting_quantization_declarations_fail_before_loading(
    tmp_path: Path, location: str, declaration: dict[str, Any]
) -> None:
    model, snapshot, _ = _fp8_fixture(tmp_path)
    if location == "hf":
        metadata = {"quant_method": "modelopt", "quant_algo": "FP8", **declaration}
        (tmp_path / "hf_quant_config.json").write_text(json.dumps(metadata))
    elif location == "root":
        snapshot.config["quantization_config"] = declaration
    else:
        snapshot.transformer["quantization_config"] = declaration
    with pytest.raises(ValueError, match="must declare"):
        _checkpoint_plan(model, snapshot)
    assert all(parameter.is_meta for parameter in model.parameters())


def test_embedded_quantization_cannot_replace_missing_publication_declaration(tmp_path: Path) -> None:
    model, snapshot, _ = _fp8_fixture(tmp_path)
    snapshot.transformer["quantization_config"] = {"quant_method": "modelopt", "quant_algo": "FP8"}
    (tmp_path / "hf_quant_config.json").unlink()
    with pytest.raises(ValueError, match="requires hf_quant_config"):
        _checkpoint_plan(model, snapshot)


@pytest.mark.parametrize("failure", [None, "orphan", "unknown", "nonfinite", "absent"])
def test_only_finite_calibration_records_for_actual_fp8_weights_are_accepted(
    tmp_path: Path, failure: str | None
) -> None:
    model, snapshot, _ = _fp8_fixture(tmp_path)
    calibration = {
        "lm_head.input_quantizer._amax": torch.tensor(224.0),
        "lm_head.weight_quantizer._amax": torch.tensor(112.0),
        "lm_head.weight_quantizer._scale": torch.tensor(0.25),
    }
    if failure == "orphan":
        calibration["proj_in.input_quantizer._amax"] = torch.tensor(1.0)
    elif failure == "unknown":
        calibration["lm_head.input_quantizer.surprise"] = torch.tensor(1.0)
    elif failure == "nonfinite":
        calibration["lm_head.input_quantizer._amax"] = torch.tensor(float("inf"))
    snapshot.weight_map.update({key: "transformer/calibration.safetensors" for key in calibration})
    if failure == "absent":
        del calibration["lm_head.input_quantizer._amax"]
    save_file(calibration, tmp_path / "transformer/calibration.safetensors")
    if failure is None:
        assert set(_checkpoint_plan(model, snapshot)) == {
            "vae2llm.weight",
            "vae2llm.bias",
            "language_model.lm_head.weight",
        }
    else:
        with pytest.raises((KeyError, ValueError)):
            _checkpoint_plan(model, snapshot)
    assert all(parameter.is_meta for parameter in model.parameters())


def _dtensor_worker(rank: int, path: str) -> None:
    import torch.distributed as dist
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.tensor import Replicate, Shard, distribute_tensor

    root = Path(path)
    dist.init_process_group("gloo", init_method=f"file://{root / 'rendezvous'}", rank=rank, world_size=2)
    try:
        mesh = DeviceMesh("cpu", [0, 1])
        expected_weight = torch.arange(15, dtype=torch.float32).reshape(5, 3)
        expected_bias = torch.arange(5, dtype=torch.float32)
        snapshot = DiffusersSnapshot(
            root,
            {},
            {},
            {},
            {"proj_in.weight": "transformer/weights.safetensors", "proj_in.bias": "transformer/weights.safetensors"},
        )
        for placement in (Shard(0), Shard(1), Replicate()):
            model = nn.Module()
            model.vae2llm = nn.Linear(3, 5)
            model.vae2llm.weight = nn.Parameter(distribute_tensor(torch.full((5, 3), -10.0), mesh, [placement]))
            model.vae2llm.bias = nn.Parameter(distribute_tensor(torch.full((5,), -10.0), mesh, [Replicate()]))
            assert load_diffusers_weights(model, snapshot) == frozenset({"vae2llm.weight", "vae2llm.bias"})
            torch.testing.assert_close(model.vae2llm.weight.full_tensor(), expected_weight)
            torch.testing.assert_close(model.vae2llm.bias.full_tensor(), expected_bias)
    finally:
        dist.destroy_process_group()


# Two spawned gloo ranks: 15 s alone, 59-60 s when the two shadow CPU jobs share a runner;
# budget it like the other multi-process tests (safetensors_loader_parity_test).
@pytest.mark.timeout(240)
def test_real_dtensor_uneven_shards_and_replication(tmp_path: Path) -> None:
    (tmp_path / "transformer").mkdir()
    save_file(
        {
            "proj_in.weight": torch.arange(15, dtype=torch.float32).reshape(5, 3),
            "proj_in.bias": torch.arange(5, dtype=torch.float32),
        },
        tmp_path / "transformer/weights.safetensors",
    )
    torch.multiprocessing.spawn(_dtensor_worker, args=(str(tmp_path),), nprocs=2, join=True)
