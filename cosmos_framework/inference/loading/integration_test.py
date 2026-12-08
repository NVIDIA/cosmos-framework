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

"""Published loader integration using complete native tiny-network checkpoints."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from cosmos_framework.inference.loading.mot import (
    DiffusersSnapshot,
    _inference_parallel_dims,
    build_mot_network,
    load_mot_network,
)
from cosmos_framework.inference.loading.mot_test import _write_snapshot_metadata

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def write_native_checkpoint(path: Path, *, edge: bool = False) -> dict[str, torch.Tensor]:
    """Write every native parameter through the supported published index namespace."""
    _write_snapshot_metadata(path)
    if edge:
        from cosmos_framework.inference.loading.families_test import _metadata

        source, architecture, vae = _metadata(edge=True)
        architecture["_class_name"] = "Cosmos3OmniTransformer"
        architecture["patch_latent_dim"] = 8
        vae["z_dim"] = 2
        for filename, metadata in (
            ("config.json", source),
            ("transformer/config.json", architecture),
            ("vae/config.json", vae),
        ):
            (path / filename).write_text(json.dumps(metadata))
    metadata_path = path / "config.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["text_config"]["num_key_value_heads"] = 2
    metadata_path.write_text(json.dumps(metadata))
    snapshot = DiffusersSnapshot.from_pretrained(path)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(341)
        model = build_mot_network(snapshot, device="cpu", dtype=torch.float32)
        model.init_weights(buffer_device=torch.device("cpu"))
    state = {name: value.detach().clone().contiguous() for name, value in model.state_dict().items()}
    tensors = {"model.net." + name: value for name, value in state.items()}
    save_file(tensors, path / "transformer/native.safetensors")
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {name: "transformer/native.safetensors" for name in tensors}})
    )
    return state


def write_native_fp8_checkpoint(path: Path) -> dict[str, torch.Tensor]:
    """Quantize two fixture weights once, then publish their exact bytes and scales."""
    state = write_native_checkpoint(path)
    for projection in ("q_proj", "q_proj_moe_gen"):
        name = f"language_model.model.layers.0.self_attn.{projection}"
        state[f"{name}.weight"] = (state[f"{name}.weight"] / 0.02).to(torch.float8_e4m3fn)
        state[f"{name}.weight_scale"] = torch.tensor(0.02)
        state[f"{name}.input_scale"] = torch.tensor(0.03)
    tensors = {"model.net." + name: value for name, value in state.items()}
    save_file(tensors, path / "transformer/native.safetensors")
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {name: "transformer/native.safetensors" for name in tensors}})
    )
    (path / "hf_quant_config.json").write_text(json.dumps({"quant_method": "modelopt", "quant_algo": "FP8"}))
    return state


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_complete_native_checkpoint_loads_every_tensor(tmp_path: Path, dtype: torch.dtype) -> None:
    expected = write_native_checkpoint(tmp_path)
    model = load_mot_network(tmp_path, device="cpu", dtype=dtype)
    actual = model.state_dict()
    assert actual.keys() == expected.keys()
    for name, value in actual.items():
        torch.testing.assert_close(value, expected[name].to(dtype=dtype), rtol=0, atol=0)
    assert model.inference_dtype is dtype
    assert model.parallel_dims is None
    assert not model.training
    assert all(not parameter.requires_grad for parameter in model.parameters())
    assert all(not buffer.is_meta and torch.isfinite(buffer).all() for buffer in model.buffers())


def test_complete_edge_checkpoint_uses_published_compute_dtype(tmp_path: Path) -> None:
    expected = write_native_checkpoint(tmp_path, edge=True)
    assert "dtype" not in json.loads((tmp_path / "transformer/config.json").read_text())
    model = load_mot_network(tmp_path, device="cpu")
    assert model.inference_dtype is torch.bfloat16
    assert model.state_dict().keys() == expected.keys()
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, expected[name].to(dtype=torch.bfloat16), rtol=0, atol=0)


# The fresh interpreter imports torch and the loading stack (20-30 s alone, 60 s+ when the two
# shadow CPU jobs share a runner); budget it like the other subprocess parity tests.
@pytest.mark.timeout(240)
@pytest.mark.parametrize("fp8", [False, True])
def test_complete_loading_in_fresh_interpreter_does_not_import_training(tmp_path: Path, fp8: bool) -> None:
    if fp8:
        write_native_fp8_checkpoint(tmp_path)
    else:
        write_native_checkpoint(tmp_path)
    code = """
import importlib.abc
import importlib.machinery
import sys
from pathlib import Path

# Allowance 7B-ASM-GUARD-01 (Area A, MR-O A5-9) until the RF-016B imaginaire.utils row split: the retained camera
# geometry's own import of imaginaire.utils.log (retained-external) is admitted from that importer only, and only
# these three modules resolve from the checkout (argv[2]); the program's PYTHONPATH stays the shadow root.
ALLOWED_RETAINED_IMPORTER = 'cosmos_framework.datasets.generator.multiview.camera_geometry'
CHECKOUT = sys.argv[2]
ALLOWED_RETAINED_EXTERNAL = {'imaginaire', 'imaginaire.utils', 'imaginaire.utils.log'}

def importer():
    frame = sys._getframe(2)
    while frame is not None and frame.f_globals.get('__name__', '').partition('.')[0] in ('importlib', '_frozen_importlib', '_frozen_importlib_external'):
        frame = frame.f_back
    return None if frame is None else frame.f_globals.get('__name__')

class BlockTraining(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        roots = ('imaginaire', 'projects', 'cosmos_framework.trainer', 'cosmos_framework.callbacks', 'cosmos_framework.configs.base.config')
        shared_config = {'cosmos_framework.trainer', 'cosmos_framework.trainer.pipelines', 'cosmos_framework.trainer.pipelines.mot', 'cosmos_framework.trainer.pipelines.mot.config'}
        if fullname not in shared_config and (any(fullname == root or fullname.startswith(root + '.') for root in roots if root != 'projects') or ((fullname == 'projects' or fullname.startswith('projects.')) and not (fullname in ('projects', 'projects.cosmos3') or fullname == 'cosmos_framework' or fullname.startswith('cosmos_framework.')))):
            if fullname in ALLOWED_RETAINED_EXTERNAL and importer() == ALLOWED_RETAINED_IMPORTER:
                return importlib.machinery.PathFinder.find_spec(fullname, path if path is not None else [CHECKOUT])
            raise AssertionError('Training import: ' + fullname)

sys.meta_path.insert(0, BlockTraining())
import torch
from cosmos_framework.inference.loading.mot import load_mot_network

model = load_mot_network(Path(sys.argv[1]), device='cpu', dtype=torch.bfloat16)
assert model.inference_dtype is torch.bfloat16
assert all(not parameter.is_meta for parameter in model.parameters())
"""
    env = {
        **os.environ,
        "COSMOS_TRAINING": "1",
        "COSMOS_INTERNAL": "0",
        "PYTHONPATH": str(Path(__file__).resolve().parents[3]),
    }
    result = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path), str(Path(__file__).resolve().parents[3])],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_complete_fp8_checkpoint_preserves_native_bytes_and_scales(tmp_path: Path, dtype: torch.dtype) -> None:
    from torchao.prototype.quantization.float8_static_quant.prototype_float8_tensor import PrototypeFloat8Tensor

    expected = write_native_fp8_checkpoint(tmp_path)
    model = load_mot_network(tmp_path, device="cpu", dtype=dtype)
    assert model.inference_dtype is dtype
    state = model.state_dict()
    assert state.keys() == {name for name in expected if not name.endswith((".weight_scale", ".input_scale"))}
    for name, value in state.items():
        if expected[name].dtype == torch.float8_e4m3fn:
            assert isinstance(value, PrototypeFloat8Tensor)
            torch.testing.assert_close(value.qdata.view(torch.uint8), expected[name].view(torch.uint8), rtol=0, atol=0)
            prefix = name.removesuffix(".weight")
            torch.testing.assert_close(value.scale, expected[prefix + ".weight_scale"].reshape(1, 1), rtol=0, atol=0)
            torch.testing.assert_close(
                value.act_quant_scale, expected[prefix + ".input_scale"].reshape(1, 1), rtol=0, atol=0
            )
        else:
            torch.testing.assert_close(value, expected[name].to(dtype=dtype), rtol=0, atol=0)
    for projection, pathway in (("q_proj", "reasoner"), ("q_proj_moe_gen", "generation")):
        module = model.get_submodule(f"language_model.model.layers.0.self_attn.{projection}")
        assert module._mixed_precision_path == pathway
    assert all(not parameter.requires_grad for parameter in model.parameters())


@pytest.mark.parametrize("dp_shard_size", [1, 2])
@pytest.mark.parametrize("invalid_scale", ["missing", "zero", "nonfinite", "nonscalar"])
def test_malformed_fp8_fails_before_module_mutation_or_materialization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dp_shard_size: int, invalid_scale: str
) -> None:
    from safetensors.torch import load_file

    write_native_fp8_checkpoint(tmp_path)
    shard = tmp_path / "transformer/native.safetensors"
    tensors = load_file(shard)
    # Damage the second quantized module: validating only the current module
    # while replacing earlier ones would violate the no-partial-mutation rule.
    scale_name = "model.net.language_model.model.layers.0.self_attn.q_proj_moe_gen.input_scale"
    if invalid_scale == "missing":
        del tensors[scale_name]
    else:
        tensors[scale_name] = {
            "zero": torch.tensor(0.0),
            "nonfinite": torch.tensor(float("nan")),
            "nonscalar": torch.tensor([0.03, 0.04]),
        }[invalid_scale]
    save_file(tensors, shard)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    captured: list[tuple[torch.nn.Module, dict[str, torch.nn.Module], dict[str, torch.Tensor]]] = []

    def capture_model(*args: object, **kwargs: object) -> torch.nn.Module:
        model = build_mot_network(*args, **kwargs)
        captured.append((model, dict(model.named_modules()), dict(model.named_parameters())))
        return model

    def unexpected_materialization(*args: object, **kwargs: object) -> None:
        raise AssertionError("Malformed FP8 publication reached parallelization or device allocation")

    monkeypatch.setattr("cosmos_framework.inference.loading.mot.build_mot_network", capture_model)
    monkeypatch.setattr(
        "cosmos_framework.runtime.manifests.mot_hf.parallelize_inference_network",
        unexpected_materialization,
    )
    monkeypatch.setattr(torch.nn.Module, "to_empty", unexpected_materialization)
    with pytest.raises((ValueError, KeyError), match="[Ss]cale"):
        load_mot_network(tmp_path, device="cuda", dtype=torch.bfloat16, dp_shard_size=dp_shard_size)
    assert len(captured) == 1
    model, modules, parameters = captured[0]
    assert all(model.get_submodule(name) is value for name, value in modules.items())
    assert all(model.get_parameter(name) is value for name, value in parameters.items())
    assert all(value.is_meta for value in parameters.values())
    assert not hasattr(model, "_modelopt_fp8_targets")


def test_fp8_loading_and_finalization_preserve_prepared_parameter_identity(tmp_path: Path) -> None:
    from cosmos_framework.inference.loading.mot import load_diffusers_weights
    from cosmos_framework.inference.loading.quantization import (
        finalize_published_quantization,
        prepare_published_quantization,
    )

    write_native_fp8_checkpoint(tmp_path)
    snapshot = DiffusersSnapshot.from_pretrained(tmp_path)
    model = build_mot_network(snapshot, device="meta", dtype=torch.bfloat16)
    targets = prepare_published_quantization(model, snapshot)
    assert len(targets) == 2
    model.to_empty(device="cpu")
    model.init_weights(buffer_device=torch.device("cpu"))
    parameters = dict(model.named_parameters())
    load_diffusers_weights(model, snapshot)
    assert all(model.get_parameter(name) is value for name, value in parameters.items())
    assert finalize_published_quantization(model, snapshot) == targets
    assert all(model.get_parameter(name) is value for name, value in parameters.items())
    assert all(not value.is_meta for value in model.parameters())


@pytest.mark.parametrize("local_files_only", [False])
def test_edge_visual_loading_requires_the_selected_snapshot_bundle(tmp_path: Path, local_files_only: bool) -> None:
    snapshot = DiffusersSnapshot(
        tmp_path,
        {"model_type": "cosmos3_edge", "text_config": {"model_type": "nemotron_h"}},
        {"model_type": "cosmos3_edge_text"},
        {},
        {},
    )
    with pytest.raises(FileNotFoundError, match="vision_encoder bundle in the selected snapshot"):
        load_mot_network(snapshot, device="cpu", include_visual=True, local_files_only=local_files_only)


def test_invalid_complete_checkpoint_fails_before_device_allocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_native_checkpoint(tmp_path)
    index_path = tmp_path / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    index["weight_map"].pop("model.net.vae2llm.weight")
    index_path.write_text(json.dumps(index))

    def unexpected_allocation(self: torch.nn.Module, *args: object, **kwargs: object) -> None:
        raise AssertionError("Invalid checkpoint reached device allocation")

    monkeypatch.setattr(torch.nn.Module, "to_empty", unexpected_allocation)
    with pytest.raises(ValueError, match="Missing|missing"):
        load_mot_network(tmp_path, device="cpu")


@pytest.mark.parametrize("name", ["dp_shard_size", "cp_size", "cfgp_size"])
@pytest.mark.parametrize("value", [0, True, 1.5])
def test_parallel_degrees_must_be_explicit_positive_integers(name: str, value: int) -> None:
    degrees = dict(dp_shard_size=1, cp_size=1, cfgp_size=1)
    degrees[name] = value
    with pytest.raises(ValueError, match=name):
        _inference_parallel_dims(
            torch.device("cpu"),
            dp_shard_size=degrees["dp_shard_size"],
            cp_size=degrees["cp_size"],
            cfgp_size=degrees["cfgp_size"],
        )


def test_distributed_loading_does_not_initialize_a_process_group(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    with pytest.raises(ValueError, match="initialized.*process group"):
        _inference_parallel_dims(torch.device("cuda"), dp_shard_size=2, cp_size=1, cfgp_size=1)


@pytest.mark.parametrize("name", ["dp_shard_size", "cp_size", "cfgp_size"])
def test_parallel_degrees_are_not_silently_clamped(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    degrees = dict(dp_shard_size=1, cp_size=1, cfgp_size=1)
    degrees[name] = 4
    with pytest.raises(ValueError, match="must divide"):
        _inference_parallel_dims(
            torch.device("cuda"),
            dp_shard_size=degrees["dp_shard_size"],
            cp_size=degrees["cp_size"],
            cfgp_size=degrees["cfgp_size"],
        )


def test_default_loading_stays_replicated_inside_torchrun(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 4)
    assert _inference_parallel_dims(torch.device("cuda"), dp_shard_size=1, cp_size=1, cfgp_size=1) is None


@pytest.mark.parametrize("separate_reasoner_mlp", [False, True])
def test_inference_mesh_keeps_overlay_degrees(monkeypatch: pytest.MonkeyPatch, separate_reasoner_mlp: bool) -> None:
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 4)
    dims = _inference_parallel_dims(
        torch.device("cuda"), dp_shard_size=2, cp_size=2, cfgp_size=2, fsdp_separate_reasoner_mlp=separate_reasoner_mlp
    )
    assert dims is not None
    assert (dims.dp_shard, dims.dp_replicate, dims.cp, dims.cfgp) == (2, 2, 2, 2)
    assert dims.enable_inference_mode
    assert dims.fsdp_separate_reasoner_mlp is separate_reasoner_mlp
    assert dims._meshes == {}


def test_incompatible_context_guidance_overlay_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    with pytest.raises(ValueError, match="Invalid parallel dims"):
        _inference_parallel_dims(torch.device("cuda"), dp_shard_size=1, cp_size=2, cfgp_size=2)
