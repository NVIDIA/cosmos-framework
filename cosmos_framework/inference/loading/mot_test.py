# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Real indexed-shard loading tests, independent of Trainer and recipe composition."""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from cosmos_framework.inference.loading.mot import (
    DiffusersSnapshot,
    build_mot_network,
    load_diffusers_weights,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _snapshot(tmp_path: Path, weights: dict[str, str]) -> DiffusersSnapshot:
    return DiffusersSnapshot(tmp_path, {}, {}, {}, weights)


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _write_snapshot_metadata(tmp_path: Path) -> None:
    _write_json(
        tmp_path / "config.json",
        {
            "text_config": {
                "vocab_size": 32,
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 8,
                "rope_scaling": {"rope_type": "default", "mrope_section": [1, 1, 2]},
            },
            "vision_config": {},
            "tie_word_embeddings": False,
            # This deliberately invalid target must never be resolved.
            "model": {"_target_": "invalid.training.Trainer"},
        },
    )
    _write_json(
        tmp_path / "transformer/config.json",
        {
            "_class_name": "Cosmos3OmniTransformer",
            "model_type": "qwen3_vl_text",
            "dtype": "float32",
            "latent_channel": 2,
            "latent_patch_size": 2,
            "patch_latent_dim": 8,
            "qk_norm_for_text": True,
            "qk_norm_for_diffusion": True,
            "use_moe": True,
            "enable_fps_modulation": True,
            "base_fps": 24,
            "action_gen": False,
            "sound_gen": False,
            "max_action_dim": 64,
            "num_embodiment_domains": 32,
            "sound_dim": 64,
            "sound_latent_fps": 25,
            "joint_attn_implementation": "two_way",
            "timestep_scale": 0.001,
            "temporal_compression_factor_sound": 1,
            "video_temporal_causal": False,
        },
    )
    _write_json(tmp_path / "vae/config.json", {"z_dim": 2, "scale_factor_spatial": 16, "scale_factor_temporal": 4})
    _write_json(
        tmp_path / "model.safetensors.index.json", {"weight_map": {"proj_in.weight": "transformer/a.safetensors"}}
    )


def test_metadata_merges_generation_index_without_evaluating_legacy_config(tmp_path: Path) -> None:
    _write_snapshot_metadata(tmp_path)
    _write_json(
        tmp_path / "transformer/diffusion_pytorch_model.safetensors.index.json",
        {
            "weight_map": {
                "proj_in.weight": "ignored.safetensors",
                "layers.0.mlp_moe_gen.up_proj.weight": "gen.safetensors",
            }
        },
    )
    snapshot = DiffusersSnapshot.from_pretrained(tmp_path)
    assert snapshot.weight_map == {
        "proj_in.weight": "transformer/a.safetensors",
        "layers.0.mlp_moe_gen.up_proj.weight": "transformer/gen.safetensors",
    }


@pytest.mark.parametrize(
    "shard", ["/outside.safetensors", "../outside.safetensors", "transformer/../../outside.safetensors", "model.bin"]
)
def test_snapshot_rejects_invalid_shard_locations(tmp_path: Path, shard: str) -> None:
    _write_snapshot_metadata(tmp_path)
    _write_json(tmp_path / "model.safetensors.index.json", {"weight_map": {"proj_in.weight": shard}})
    with pytest.raises(ValueError, match="safetensors|relative path"):
        DiffusersSnapshot.from_pretrained(tmp_path)


def test_snapshot_rejects_mismatched_component_geometry(tmp_path: Path) -> None:
    _write_snapshot_metadata(tmp_path)
    _write_json(tmp_path / "vae/config.json", {"z_dim": 3})
    with pytest.raises(ValueError, match="latent_channel"):
        DiffusersSnapshot.from_pretrained(tmp_path)


def test_loads_real_shards_with_mapping_and_dtype_conversion(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file

    model = torch.nn.Module()
    model.vae2llm = torch.nn.Linear(3, 2).to(torch.float64)
    weight = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    bias = torch.tensor([7.0, 8.0])
    (tmp_path / "transformer").mkdir()
    save_file({"proj_in.weight": weight}, tmp_path / "transformer/a.safetensors")
    save_file({"proj_in.bias": bias}, tmp_path / "transformer/b.safetensors")
    snapshot = _snapshot(
        tmp_path, {"proj_in.weight": "transformer/a.safetensors", "proj_in.bias": "transformer/b.safetensors"}
    )
    loaded = load_diffusers_weights(model, snapshot)
    assert loaded == frozenset({"vae2llm.weight", "vae2llm.bias"})
    torch.testing.assert_close(model.vae2llm.weight, weight.to(torch.float64), rtol=0, atol=0)
    torch.testing.assert_close(model.vae2llm.bias, bias.to(torch.float64), rtol=0, atol=0)


@pytest.mark.parametrize("failure", ["missing", "shape", "duplicate", "unmapped", "absent_shard", "absent_tensor"])
def test_invalid_checkpoint_fails_before_mutating_model(tmp_path: Path, failure: str) -> None:
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file

    model = torch.nn.Module()
    model.vae2llm = torch.nn.Linear(3, 2)
    before = {name: value.clone() for name, value in model.state_dict().items()}
    (tmp_path / "transformer").mkdir()
    tensors = {"proj_in.weight": torch.zeros(2, 3), "proj_in.bias": torch.zeros(2)}
    weights = {key: "transformer/a.safetensors" for key in tensors}
    if failure == "missing":
        del weights["proj_in.bias"]
    elif failure == "shape":
        tensors["proj_in.bias"] = torch.zeros(3)
    elif failure == "duplicate":
        weights["vae2llm.weight"] = "transformer/a.safetensors"
    elif failure == "unmapped":
        weights["unexpected.weight"] = "transformer/a.safetensors"
    elif failure == "absent_shard":
        weights["proj_in.bias"] = "transformer/missing.safetensors"
    elif failure == "absent_tensor":
        del tensors["proj_in.bias"]
    save_file(tensors, tmp_path / "transformer/a.safetensors")
    with pytest.raises((ValueError, KeyError, FileNotFoundError)):
        load_diffusers_weights(model, _snapshot(tmp_path, weights))
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


def test_build_uses_canonical_network_without_legacy_config(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from cosmos_framework.model.mot.network import Cosmos3VFMNetwork

    _write_snapshot_metadata(tmp_path)
    snapshot = DiffusersSnapshot.from_pretrained(tmp_path)
    network = build_mot_network(snapshot, device="meta", dtype=torch.bfloat16)
    assert type(network) is Cosmos3VFMNetwork
    assert network.vae2llm.weight.shape == (16, 8)
    assert network.vae2llm.weight.dtype == torch.bfloat16
    assert network.vae2llm.weight.is_meta
    assert not network.training
    assert all(not parameter.requires_grad for parameter in network.parameters())
    assert "language_model.model.layers.0.self_attn.q_proj_moe_gen.weight" in network.state_dict()


def test_hf_built_network_binds_the_network_level_reasoner_entry(tmp_path: Path) -> None:
    """The published route must expose the same non-owning reasoner entry as the training route."""
    torch = pytest.importorskip("torch")
    from cosmos_framework.runtime.manifests import mot as mot_manifest

    _write_snapshot_metadata(tmp_path)
    snapshot = DiffusersSnapshot.from_pretrained(tmp_path)
    network = build_mot_network(snapshot, device="meta", dtype=torch.bfloat16)
    bound = network.generate_reasoner_text
    assert callable(bound) and bound.__self__ is network
    assert bound.__func__ is mot_manifest.generate_reasoner_text
    assert callable(network.language_model.generate_reasoner_text)
    assert "generate_reasoner_text" not in network.state_dict()


# The fresh interpreter imports torch and the loading stack (45 s observed when the two shadow
# CPU jobs share a runner, against the 60 s default); budget it like the other subprocess tests.
@pytest.mark.timeout(240)
def test_fresh_interpreter_build_does_not_import_training(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    _write_snapshot_metadata(tmp_path)
    code = """
import importlib.abc
import importlib.machinery
import sys
from pathlib import Path
# Allowance 7B-ASM-GUARD-01 (Area A, MR-O A5-9) until the RF-016B imaginaire.utils row split: the retained camera
# geometry's own import of imaginaire.utils.log (retained-external) is admitted from that importer only, and only
# these three modules resolve from the checkout (argv[2]); the program's PYTHONPATH stays the shadow root.
ALLOWED_RETAINED_IMPORTER = "cosmos_framework.datasets.generator.multiview.camera_geometry"
CHECKOUT = sys.argv[2]
ALLOWED_RETAINED_EXTERNAL = {"imaginaire", "imaginaire.utils", "imaginaire.utils.log"}
def importer():
    frame = sys._getframe(2)
    while frame is not None and frame.f_globals.get("__name__", "").partition(".")[0] in ("importlib", "_frozen_importlib", "_frozen_importlib_external"):
        frame = frame.f_back
    return None if frame is None else frame.f_globals.get("__name__")
class BlockTraining(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        roots = ("imaginaire", "projects", "cosmos_framework.trainer", "cosmos_framework.callbacks", "cosmos_framework.configs.base.config")
        shared_config = {"cosmos_framework.trainer", "cosmos_framework.trainer.pipelines", "cosmos_framework.trainer.pipelines.mot", "cosmos_framework.trainer.pipelines.mot.config"}
        if fullname not in shared_config and (any(fullname == root or fullname.startswith(root + ".") for root in roots if root != "projects") or ((fullname == "projects" or fullname.startswith("projects.")) and not (fullname in ("projects", "projects.cosmos3") or fullname == "cosmos_framework" or fullname.startswith("cosmos_framework.")))):
            if fullname in ALLOWED_RETAINED_EXTERNAL and importer() == ALLOWED_RETAINED_IMPORTER:
                return importlib.machinery.PathFinder.find_spec(fullname, path if path is not None else [CHECKOUT])
            raise AssertionError("Training import: " + fullname)
sys.meta_path.insert(0, BlockTraining())
from cosmos_framework.inference.loading.mot import DiffusersSnapshot, build_mot_network
from cosmos_framework.inference.loading.pipeline import load_mot_inference
network = build_mot_network(DiffusersSnapshot.from_pretrained(Path(sys.argv[1])))
assert network.vae2llm.weight.is_meta
"""
    env = {
        **os.environ,
        "COSMOS_TRAINING": "1",
        "COSMOS_INTERNAL": "1",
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


@pytest.mark.parametrize("precision", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("joint_attention", ["two_way", "three_way"])
def test_resolved_pipeline_config_is_network_semantic_source(
    tmp_path: Path, precision: str, joint_attention: str
) -> None:
    import copy

    import torch

    from cosmos_framework.inference.config.hf import pipeline_config_from_hf
    from cosmos_framework.runtime.manifests.mot import build_model

    _write_snapshot_metadata(tmp_path)
    snapshot = DiffusersSnapshot.from_pretrained(tmp_path)
    snapshot.transformer.update(
        action_gen=True,
        sound_gen=True,
        joint_attn_implementation=joint_attention,
        qk_norm_for_text=False,
        temporal_compression_factor_sound=2,
    )
    snapshot.vae.update(scale_factor_spatial=8, scale_factor_temporal=8)
    scheduler = {
        "_class_name": "UniPCMultistepScheduler",
        "prediction_type": "flow_prediction",
        "num_train_timesteps": 2048,
        "flow_shift": 3.25,
        "use_dynamic_shifting": True,
    }
    inputs = copy.deepcopy((snapshot.config, snapshot.transformer, snapshot.vae, scheduler))
    config = pipeline_config_from_hf(*inputs, precision=precision)
    assert inputs == (snapshot.config, snapshot.transformer, snapshot.vae, scheduler)
    assert config.precision == precision
    assert config.rectified_flow_inference_config.num_train_timesteps == 2048
    assert config.rectified_flow_inference_config.shift == 3.25
    assert config.rectified_flow_inference_config.use_dynamic_shifting is True

    # After adaptation, raw snapshot architecture cannot override the selected
    # pipeline config. Both constructors consume the same resolved declaration.
    snapshot.transformer.update(action_gen=False, sound_gen=False, joint_attn_implementation="invalid")
    snapshot.vae.update(scale_factor_spatial=16, scale_factor_temporal=4)
    network = build_mot_network(snapshot, pipeline_config=config)
    with torch.device("meta"):
        canonical = build_model(config)
    assert network.config.to_dict() == canonical.config.to_dict()
    assert network.config.latent_downsample_factor == config.latent_downsample_factor == 8
    assert network.config.temporal_compression_factor_vision == config.temporal_compression_factor_vision == 8
    assert network.config.temporal_compression_factor_sound == config.temporal_compression_factor_sound == 2
    assert network.config.action_gen is config.action_gen is True
    assert network.config.sound_gen is config.sound_gen is True
    assert network.config.joint_attn_implementation == config.joint_attn_implementation == joint_attention
    assert network.config.timestep_scale == pytest.approx(0.001)
    assert isinstance(network.language_model.model.layers[0].self_attn.q_norm, torch.nn.Identity)
    assert all(parameter.dtype == getattr(torch, precision) for parameter in network.parameters())
    with pytest.raises(ValueError, match="Compute dtype must agree"):
        build_mot_network(snapshot, pipeline_config=config, dtype=torch.float64)


def test_training_and_inference_sampler_read_pipeline_configuration(tmp_path: Path) -> None:
    from types import SimpleNamespace

    import torch

    from cosmos_framework.inference.config.execution import InferenceExecutionConfig
    from cosmos_framework.inference.config.hf import pipeline_config_from_hf
    from cosmos_framework.trainer.pipelines.mot.executor import MoTPipelineExecutor

    _write_snapshot_metadata(tmp_path)
    snapshot = DiffusersSnapshot.from_pretrained(tmp_path)
    config = pipeline_config_from_hf(snapshot.config, snapshot.transformer, snapshot.vae)
    config.rectified_flow_inference_config.num_train_timesteps = 2048
    config.rectified_flow_inference_config.shift = 2.5
    config.rectified_flow_inference_config.use_dynamic_shifting = True
    for lifecycle in (SimpleNamespace(enable_inference_mode=False), InferenceExecutionConfig()):
        # Exercise the real lazy sampler property without building training resources.
        executor = object.__new__(MoTPipelineExecutor)
        # The mother's receiver (def540ef5884) builds the UniPC sampler from ``pipeline.tensor_kwargs``, the pair the
        # pipeline sets in set_precision / _set_up_loaded_components; the double carries it as those methods would.
        executor.pipeline = SimpleNamespace(
            config=config,
            device=torch.device("cpu"),
            dtype=torch.float32,
            tensor_kwargs={"device": torch.device("cpu"), "dtype": torch.float32},
        )
        executor.config = lifecycle
        sampler = executor.sampler
        assert sampler.cfg.num_train_timesteps == 2048
        assert sampler.cfg.shift == 2.5
        assert sampler.cfg.use_dynamic_shifting is True
    with pytest.raises(TypeError):
        InferenceExecutionConfig(shift=7.0)


@pytest.mark.parametrize(
    "field,value",
    [
        ("precision", "float16"),
        ("latent_downsample_factor", 8),
        ("temporal_compression_factor_vision", 8),
        ("action_gen", True),
        ("sound_gen", True),
        ("joint_attn_implementation", "three_way"),
    ],
)
def test_adoption_rejects_config_component_disagreement(tmp_path: Path, field: str, value: Any) -> None:
    from types import SimpleNamespace

    from cosmos_framework.inference.config.hf import pipeline_config_from_hf
    from cosmos_framework.runtime.manifests.mot_inference import build_mot_inference_executor

    _write_snapshot_metadata(tmp_path)
    snapshot = DiffusersSnapshot.from_pretrained(tmp_path)
    config = pipeline_config_from_hf(snapshot.config, snapshot.transformer, snapshot.vae)
    network = build_mot_network(snapshot, device="cpu", pipeline_config=config)
    setattr(config, field, value)
    codec = SimpleNamespace(latent_ch=2, spatial_compression_factor=16, temporal_compression_factor=4)
    with pytest.raises(ValueError, match="does not match"):
        build_mot_inference_executor(network, codec, None, snapshot, config=config)


@pytest.mark.parametrize("precision", ["float32", "float16", "bfloat16"])
def test_pipeline_loader_consumes_its_final_owned_config(tmp_path: Path, precision: str) -> None:
    from types import SimpleNamespace

    from cosmos_framework.contracts.inference import LoadedPipelineComponents
    from cosmos_framework.inference.config.hf import pipeline_config_from_hf
    from cosmos_framework.runtime.manifests.mot_inference import build_mot_executor_from_hf

    _write_snapshot_metadata(tmp_path)
    snapshot = DiffusersSnapshot.from_pretrained(tmp_path)
    config = pipeline_config_from_hf(snapshot.config, snapshot.transformer, snapshot.vae, precision=precision)
    config.rectified_flow_inference_config.shift = 2.75
    seen: list[Any] = []

    def load(owned_config: Any) -> LoadedPipelineComponents:
        seen.append(owned_config)
        assert owned_config is not config
        network = build_mot_network(snapshot, device="cpu", pipeline_config=owned_config)
        codec = SimpleNamespace(latent_ch=2, spatial_compression_factor=16, temporal_compression_factor=4)
        tokenizer = SimpleNamespace(
            special_tokens_map={"additional_special_tokens": ["<|vision_start|>", "<|vision_end|>"]},
            convert_tokens_to_ids=lambda token: {"<|vision_start|>": 1, "<|vision_end|>": 2}[token],
            eos_token_id=3,
        )
        return LoadedPipelineComponents(network, codec, tokenizer, snapshot)

    executor = build_mot_executor_from_hf(snapshot, component_loader=load, config=config)
    assert seen == [executor.pipeline.config]
    assert seen[0] is executor.pipeline.config
    assert executor.pipeline.config.precision == precision
    assert str(executor.pipeline.dtype) == "torch." + precision
    assert executor.sampler.cfg.shift == 2.75
    assert executor.pipeline.net.config.latent_downsample_factor == 16
    config.rectified_flow_inference_config.shift = 9
    assert executor.pipeline.config.rectified_flow_inference_config.shift == 2.75


@pytest.mark.parametrize(
    ("use_cuda_graphs", "ar_post_saturation_mode", "expected_cuda_graphs"),
    [(False, "default", False), (True, "default", True), (False, "cuda-graph", True)],
)
def test_reconfigure_passes_the_cuda_graph_setting_to_every_expert(
    use_cuda_graphs: bool, ar_post_saturation_mode: str, expected_cuda_graphs: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch

    from cosmos_framework.configs.base.defaults.compile import CompileConfig
    from cosmos_framework.inference.loading.mot import reconfigure_moe_backend
    from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.contracts import MoEBackendConfig
    from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.interface import MoEExperts

    model = torch.nn.ModuleList([MoEExperts(16, 8, 4, 2).eval(), MoEExperts(16, 8, 4, 2).eval()])
    calls: list[tuple[torch.nn.Module, bool]] = []

    def reconfigure(self: MoEExperts, config: MoEBackendConfig, *, use_cuda_graphs: bool = False) -> bool:
        calls.append((self, use_cuda_graphs))
        return False

    monkeypatch.setattr(MoEExperts, "reconfigure_moe_backend", reconfigure)
    config = CompileConfig(use_cuda_graphs=use_cuda_graphs, ar_post_saturation_mode=ar_post_saturation_mode)
    reconfigure_moe_backend(model, config, None)
    assert calls == [(module, expected_cuda_graphs) for module in model]


def _moe_towers() -> Any:
    import torch

    from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts import (
        MoEBackendConfig,
        MoEExperts,
    )

    constructed = MoEExperts(16, 8, 4, 2)  # the factory's default: native BF16
    configured = MoEExperts(16, 8, 4, 2, backend_config=MoEBackendConfig("flash_infer_cutlass"))
    quantized = MoEExperts(16, 8, 4, 2, backend_config=MoEBackendConfig("flash_infer_cutlass", "nvfp4"))
    return torch.nn.ModuleList([constructed, configured, quantized])


@pytest.mark.parametrize("moe_backend", [None, "native", "flash_infer_hopper_mega_moe", "deep_gemm"])
def test_reconfigure_moe_backend(moe_backend: str | None) -> None:
    from cosmos_framework.configs.base.defaults.compile import CompileConfig
    from cosmos_framework.inference.loading.mot import reconfigure_moe_backend
    from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts import MoEBackendConfig

    towers = _moe_towers()  # includes NVFP4 experts, in training mode so nothing is reordered
    configured = [module.backend_config for module in towers]
    towers[0]._requires_native = True  # stale preparation state is cleared when the backend is applied
    if moe_backend == "deep_gemm":
        with pytest.raises(ValueError, match="moe_backend must be one of"):
            reconfigure_moe_backend(towers, CompileConfig(), moe_backend)
        assert [module.backend_config for module in towers] == configured
        return
    reconfigure_moe_backend(towers, CompileConfig(), moe_backend)
    assert not any(module._requires_native for module in towers)
    if moe_backend is None:
        # Unset keeps every configured backend, including NVFP4.
        assert [module.backend_config for module in towers] == configured
        return
    # Both explicit choices run BF16, so the NVFP4 expert's precision is reset rather than rejected.
    assert [module.backend_config for module in towers] == [MoEBackendConfig(moe_backend)] * 3


@pytest.mark.parametrize("moe_backend", [None, "native"])
def test_reconfigure_moe_backend_keeps_the_native_grouped_gemm(moe_backend: str | None) -> None:
    """An explicit inference backend replaces backend and precision only: the grouped GEMM the loader selected from
    ``model.config.moe`` (``configure_moe_grouped_gemm``) stays."""
    from cosmos_framework.configs.base.defaults.compile import CompileConfig
    from cosmos_framework.inference.loading.mot import reconfigure_moe_backend

    towers = _moe_towers()  # in training mode, so nothing is reordered
    for module in towers:
        module.backend_config = dataclasses.replace(module.backend_config, grouped_gemm="quack_dynamic")
    reconfigure_moe_backend(towers, CompileConfig(), moe_backend)
    assert [module.backend_config.grouped_gemm for module in towers] == ["quack_dynamic"] * 3
    if moe_backend is not None:
        assert [(module.backend_config.backend, module.backend_config.precision) for module in towers] == [
            (moe_backend, "bf16")
        ] * 3
