# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""RF-033-1: the compile switches reach the loader and the network through the thin hooks of
``inference/loading/pipeline.py``, ``inference/loading/mot.py`` and ``runtime/manifests/mot_hf.py``, in the original
order (compile at construction, before the weight load), while the eager route only gains the process-wide
Dynamo settings the original set on every load (``before_load_model``)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from omegaconf import OmegaConf

from cosmos_framework.checkpoint.formats.diffusers import _canonical_state_dict
from cosmos_framework.configs.base.defaults.compile import CompileConfig
from cosmos_framework.inference.loading import pipeline as loading_pipeline
from cosmos_framework.inference.loading.integration_test import write_native_checkpoint
from cosmos_framework.inference.loading.mot import (
    DiffusersSnapshot,
    _pipeline_config_from_snapshot,
    load_mot_network,
)
from cosmos_framework.parallelism.strategies.context_parallel_inputs import ContextParallelInput
from cosmos_framework.runtime.manifests import mot as mot_manifest
from cosmos_framework.runtime.manifests import mot_hf

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

OptimizedModule = torch._dynamo.eval_frame.OptimizedModule


@pytest.fixture(autouse=True)
def _restore_compiler_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """The hooks set process-wide Dynamo settings; every test starts and ends with the interpreter's values."""
    import torch._dynamo.config as dynamo_config
    import torch.fx.experimental._config as fx_config

    for name in ("recompile_limit", "accumulated_recompile_limit"):
        monkeypatch.setattr(dynamo_config, name, getattr(dynamo_config, name))
    monkeypatch.setattr(fx_config, "use_duck_shape", fx_config.use_duck_shape)


def _compiler_settings() -> tuple[int, int, bool]:
    import torch._dynamo.config as dynamo_config
    import torch.fx.experimental._config as fx_config

    return dynamo_config.recompile_limit, dynamo_config.accumulated_recompile_limit, fx_config.use_duck_shape


def _config(tmp_path: Path, **compile_fields: Any) -> tuple[DiffusersSnapshot, Any]:
    snapshot = DiffusersSnapshot.from_pretrained(tmp_path)
    config = _pipeline_config_from_snapshot(snapshot, dtype=torch.float32)
    config.compile = CompileConfig(**compile_fields)
    return snapshot, config


def _assert_loaded_exactly(network: torch.nn.Module, expected: dict[str, torch.Tensor]) -> None:
    actual = _canonical_state_dict(network)
    assert set(actual) == set(expected)
    for name, value in expected.items():
        torch.testing.assert_close(actual[name], value, rtol=0, atol=0)


def test_single_device_compile_reaches_parallelize_model_with_the_pipeline_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    expected = write_native_checkpoint(tmp_path)
    snapshot, config = _config(tmp_path, enabled=True, use_cuda_graphs=True, compiled_region="language")
    calls: list[tuple[Any, ...]] = []

    def parallelize_model(model: torch.nn.Module, **kwargs: Any) -> torch.nn.Module:
        calls.append((model, kwargs))
        return model

    monkeypatch.setattr(mot_manifest, "parallelize_model", parallelize_model)
    network = load_mot_network(snapshot, device="cpu", dtype=torch.float32, pipeline_config=config)
    assert len(calls) == 1
    model, kwargs = calls[0]
    assert model is network
    assert kwargs["parallel_dims"] is None and kwargs["compile_config"] is config.compile
    assert kwargs["ac_config"].mode == "none"
    # pad_for_cuda_graphs at construction (omni_mot_model.py:621); no mesh on a single device.
    assert network.pad_for_cuda_graphs is True and network.parallel_dims is None
    # before_load_model's effective state after the (here stood-in) parallelize_model: 8, 4096, duck shape off.
    assert _compiler_settings() == (8, 4096, False)
    _assert_loaded_exactly(network, expected)


def test_compile_off_keeps_the_eager_single_device_route(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    expected = write_native_checkpoint(tmp_path)
    snapshot, config = _config(tmp_path)  # CompileConfig(): enabled False
    monkeypatch.setattr(
        mot_manifest, "parallelize_model", lambda *args, **kwargs: pytest.fail("the eager route never parallelizes")
    )
    network = load_mot_network(snapshot, device="cpu", dtype=torch.float32, pipeline_config=config)
    assert network.pad_for_cuda_graphs is False and network.parallel_dims is None
    # RF-056 sync 4 (main a835c1bc4a7; RR-01 option A): the CP-disabled build binds the assembly binder over
    # parallel_dims None (prepare is ContextParallelInput.from_packed), no longer LocalSequenceExecution.
    assert network.sequence_execution.sequence_shard_size == 1
    assert network.sequence_execution.prepare.func == ContextParallelInput.from_packed
    assert network.sequence_execution.prepare.keywords["parallel_dims"] is None
    assert all(not isinstance(block, OptimizedModule) for block in network.language_model.model.layers)
    # before_load_model ran on every load (model.py:536), compile on or off: the eager route gets the same state.
    assert _compiler_settings() == (8, 4096, False)
    _assert_loaded_exactly(network, expected)


def test_parallelize_inference_network_forwards_the_config_and_binds_a_mesh_only_with_dims(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(mot_manifest, "parallelize_model", lambda model, **kwargs: calls.append(kwargs) or model)
    model = torch.nn.Linear(1, 1)
    config = CompileConfig(enabled=True, compile_dynamic=False)
    assert mot_hf.parallelize_inference_network(model, None, torch.device("cpu"), compile_config=config) is model
    assert calls[-1]["parallel_dims"] is None and calls[-1]["compile_config"] is config
    assert calls[-1]["ac_config"].mode == "none" and not hasattr(model, "parallel_dims")
    # Without a config: the former hard-coded default.
    mot_hf.parallelize_inference_network(model, None, torch.device("cpu"))
    assert calls[-1]["compile_config"] == CompileConfig(enabled=False)
    # With a mesh the dims are built and bound as before, and the config is still forwarded.
    built: list[str] = []
    dims = SimpleNamespace(build_meshes=lambda device_type: built.append(device_type))
    mot_hf.parallelize_inference_network(model, dims, torch.device("cpu"), compile_config=config)
    assert built == ["cpu"] and model.parallel_dims is dims
    assert calls[-1]["parallel_dims"] is dims and calls[-1]["compile_config"] is config


def test_load_mot_inference_places_the_compile_config_on_the_pipeline_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_native_checkpoint(tmp_path)
    (tmp_path / "scheduler").mkdir()
    (tmp_path / "scheduler" / "scheduler_config.json").write_text("{}")
    captured: dict[str, Any] = {}
    monkeypatch.setattr(
        loading_pipeline,
        "build_mot_executor_from_hf",
        lambda snapshot, **kwargs: captured.update(snapshot=snapshot, **kwargs) or "executor",
    )
    config = CompileConfig(enabled=True, use_cuda_graphs=True)
    assert (
        loading_pipeline.load_mot_inference(tmp_path, device="cpu", dtype=torch.float32, compile_config=config)
        == "executor"
    )
    # On the pipeline config (model.config.compile in the original), not as a loader keyword.
    assert captured["config"].compile is config
    assert captured["component_loader"].keywords == {
        "device": "cpu",
        "dp_shard_size": 1,
        "cp_size": 1,
        "cfgp_size": 1,
        "ep_size": 1,
    }
    captured.clear()
    loading_pipeline.load_mot_inference(tmp_path, device="cpu", dtype=torch.float32)
    assert captured["config"].compile == CompileConfig()


def test_the_attention_io_layout_goes_from_the_pipeline_config_to_parallelize_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_native_checkpoint(tmp_path)
    (tmp_path / "scheduler").mkdir()
    (tmp_path / "scheduler" / "scheduler_config.json").write_text("{}")
    captured: dict[str, Any] = {}
    monkeypatch.setattr(
        loading_pipeline,
        "build_mot_executor_from_hf",
        lambda snapshot, **kwargs: captured.update(snapshot=snapshot, **kwargs) or "executor",
    )
    loading_pipeline.load_mot_inference(tmp_path, device="cpu", dtype=torch.float32)
    assert captured["config"].attention_io_layout == "sequence_sharded"
    loading_pipeline.load_mot_inference(tmp_path, device="cpu", dtype=torch.float32, attention_io_layout="replicated")
    # On the pipeline config (model.config.attention_io_layout in the original), which the executor reads too; not a
    # component-loader keyword.
    assert captured["config"].attention_io_layout == "replicated"
    assert captured["component_loader"].keywords == {
        "device": "cpu",
        "dp_shard_size": 1,
        "cp_size": 1,
        "cfgp_size": 1,
        "ep_size": 1,
    }

    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(mot_manifest, "parallelize_model", lambda model, **kwargs: calls.append(kwargs) or model)
    # The network loader hands the hook its pipeline config's layout ...
    snapshot, config = _config(tmp_path, enabled=True)
    load_mot_network(snapshot, device="cpu", dtype=torch.float32, pipeline_config=config)
    assert calls[-1]["attention_io_layout"] == "sequence_sharded"
    config.attention_io_layout = "replicated"
    load_mot_network(snapshot, device="cpu", dtype=torch.float32, pipeline_config=config)
    assert len(calls) == 2 and calls[-1]["attention_io_layout"] == "replicated"
    # ... and the hook forwards it; its own default is the config default.
    model = torch.nn.Linear(1, 1)
    mot_hf.parallelize_inference_network(model, None, torch.device("cpu"), attention_io_layout="replicated")
    assert calls[-1]["attention_io_layout"] == "replicated"
    mot_hf.parallelize_inference_network(model, None, torch.device("cpu"))
    assert calls[-1]["attention_io_layout"] == "sequence_sharded"


def test_component_loader_compiles_the_network_through_the_pipelines_config_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from transformers import AutoTokenizer

    from cosmos_framework.inference.codecs.wan import WanVideoCodec

    expected = write_native_checkpoint(tmp_path)
    snapshot, config = _config(tmp_path, enabled=True, use_cuda_graphs=True, compiled_region="all")
    monkeypatch.setattr(WanVideoCodec, "from_pretrained", lambda *args, **kwargs: "codec")
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *args, **kwargs: "tokenizer")
    # MoTPipeline hands its component loader an OmegaConf copy of the pipeline config (pipeline.py:171).
    copied = OmegaConf.create(config, flags={"allow_objects": True})
    components = loading_pipeline._load_components(snapshot, copied, device="cpu")
    network = components.network
    assert type(network).__name__ == "Cosmos3VFMNetwork" and not isinstance(network.language_model, OptimizedModule)
    blocks = list(network.language_model.model.layers)
    # The real parallelize_model: every decoder block wrapped (apply_compile), the heads compiled (region "all").
    assert blocks and all(isinstance(block, OptimizedModule) for block in blocks)
    assert all(name in vars(network) for name in ("_encode_text", "_encode_vision", "_decode_vision"))
    assert network.pad_for_cuda_graphs is True and network.parallel_dims is None
    assert network.inference_dtype is torch.float32
    # configure_torch_compiler (512 / 4096) then before_load_model (8 / duck shape off): legacy's effective state.
    assert _compiler_settings() == (8, 4096, False)
    # The weights were loaded after compilation, by canonical names, exactly.
    _assert_loaded_exactly(network, expected)
    assert (components.video_tokenizer, components.text_tokenizer, components.snapshot) == (
        "codec",
        "tokenizer",
        snapshot,
    )


@pytest.mark.parametrize("moe_backend", [None, "native", "flash_infer_hopper_mega_moe"])
def test_loader_applies_the_moe_backend_after_loading_canonical_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, moe_backend: str | None
) -> None:
    from cosmos_framework.inference.loading import mot as mot_loading

    expected = write_native_checkpoint(tmp_path)
    snapshot, config = _config(tmp_path)
    order: list[tuple[Any, ...]] = []
    load, reconfigure = mot_loading.load_diffusers_weights, mot_loading.reconfigure_moe_backend

    def record_load(model: torch.nn.Module, source: DiffusersSnapshot) -> frozenset[str]:
        order.append(("load",))
        return load(model, source)

    def record_reconfigure(model: torch.nn.Module, compile_config: CompileConfig, backend: str | None) -> None:
        order.append(("reconfigure", backend))
        reconfigure(model, compile_config, backend)

    monkeypatch.setattr(mot_loading, "load_diffusers_weights", record_load)
    monkeypatch.setattr(mot_loading, "reconfigure_moe_backend", record_reconfigure)
    network = load_mot_network(
        snapshot, device="cpu", dtype=torch.float32, pipeline_config=config, moe_backend=moe_backend
    )
    # The weights load canonically first, then every expert applies the backend (Hopper experts reorder their rows).
    assert order == [("load",), ("reconfigure", moe_backend)]
    _assert_loaded_exactly(network, expected)


def test_published_loader_forwards_only_an_explicit_moe_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_native_checkpoint(tmp_path)
    (tmp_path / "scheduler").mkdir()
    (tmp_path / "scheduler" / "scheduler_config.json").write_text("{}")
    captured: dict[str, Any] = {}
    monkeypatch.setattr(
        loading_pipeline,
        "build_mot_executor_from_hf",
        lambda snapshot, **kwargs: captured.update(snapshot=snapshot, **kwargs) or "executor",
    )
    loading_pipeline.load_mot_inference(tmp_path, device="cpu", dtype=torch.float32, moe_backend="native")
    assert captured["component_loader"].keywords["moe_backend"] == "native"
    loaded: dict[str, Any] = {}

    def load_network(snapshot: DiffusersSnapshot, **kwargs: Any) -> torch.nn.Module:
        loaded.update(kwargs)
        raise RuntimeError("stop after the network loader")

    monkeypatch.setattr(loading_pipeline, "load_mot_network", load_network)
    with pytest.raises(RuntimeError, match="stop after the network loader"):
        captured["component_loader"](captured["config"])
    assert loaded["moe_backend"] == "native"
