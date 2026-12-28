# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""``source_model`` drift guard (RF-032-4 section 41.4, QA condition): the document-derived source architecture equals
the network the route builds on the meta device from the same published document (Cosmos3-Nano e59a53c2 fixtures).
Assembled overlay venue: the network import crosses the retained-dataset boundary."""

from __future__ import annotations

import contextlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pytest
import torch
from accelerate import init_empty_weights
from safetensors.torch import load_file, save_file
from torch.distributed.checkpoint import FileSystemReader, save

from cosmos_framework.checkpoint.formats.checkpoint_readers import (
    MappedCheckpointSource,
    build_mapped_tensor_sources,
    key_mapping,
)
from cosmos_framework.checkpoint.formats.diffusers import DiffusersSnapshot
from cosmos_framework.inference.loading.mot import build_mot_network
from cosmos_framework.model.mot.complementary_kv import ComplementaryKVLinear
from cosmos_framework.tools.export import _convert_model_to_diffusers as converter
from cosmos_framework.tools.export import source_model
from cosmos_framework.tools.export._convert_model_to_diffusers import (
    _network_to_diffusers_key,
    _stream_transformer_weights,
)
from cosmos_framework.tools.export.export_model import (
    _coerce_to_base_model,
    _stream_model_weights,
    _write_hf_config_json,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_FIXTURES = Path(__file__).resolve().parents[2] / "checkpoint/formats/tests/fixtures"
_NETWORK_FACTS = (
    "hidden_size",
    "num_heads",
    "num_und_kv_heads",
    "head_dim",
    "num_hidden_layers",
    "patch_latent_dim",
    "latent_patch_size",
    "latent_channel",
    "timestep_scale",
)
_PROJECTORS = ("action2llm", "llm2action", "action_modality_embed", "sound2llm", "llm2sound", "sound_modality_embed")
# network.py:556 / :568-569 -- attached to the target transformer by the converter, so shapes must match the built network
_SENSOR_MODULES = ("rig_view_embed", "lidar2llm", "llm2lidar")
_TEXT_CONFIG = (
    "hidden_size",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "num_hidden_layers",
    "hidden_act",
    "intermediate_size",
    "rms_norm_eps",
    "rope_theta",
    "vocab_size",
    "attention_bias",
    "attention_dropout",
    "rope_scaling",
)


def _nano_snapshot(tmp_path: Path, *, model_overrides: dict[str, object] | None = None) -> DiffusersSnapshot:
    for source, target in (
        ("Cosmos3-Nano.e59a53c2.config.json", "config.json"),
        ("Cosmos3-Nano.e59a53c2.transformer.config.json", "transformer/config.json"),
        ("Cosmos3-Nano.e59a53c2.scheduler_config.json", "scheduler/scheduler_config.json"),
        ("Cosmos3-Nano.e59a53c2.model_index.json", "model_index.json"),
    ):
        (tmp_path / target).parent.mkdir(parents=True, exist_ok=True)
        text = (_FIXTURES / source).read_text(encoding="utf-8")
        if target == "config.json" and model_overrides:
            document = json.loads(text)
            for dotted, value in model_overrides.items():
                node = document["model"]
                *parents, leaf = dotted.split(".")
                for key in parents:
                    node = node[key]
                node[leaf] = value
            text = json.dumps(document)
        (tmp_path / target).write_text(text, encoding="utf-8")
    # The loader needs the VAE component configuration; the published Cosmos3-Nano values (vae/config.json @ e59a53c2) that
    # pipeline_config_from_hf reads (z_dim, the two scale factors).
    (tmp_path / "vae").mkdir()
    (tmp_path / "vae/config.json").write_text(
        json.dumps(
            {"_class_name": "AutoencoderKLWan", "z_dim": 48, "scale_factor_spatial": 16, "scale_factor_temporal": 4}
        )
    )
    # The loader wants a weight index; the meta-device build touches no weights, so a one-entry map suffices.
    (tmp_path / "transformer/diffusion_pytorch_model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"proj_in.weight": "diffusion_pytorch_model-00001-of-00001.safetensors"}})
    )
    return DiffusersSnapshot.from_pretrained(tmp_path)


def test_the_document_derived_architecture_matches_the_network_built_on_meta(tmp_path: Path) -> None:
    snapshot = _nano_snapshot(tmp_path)
    with init_empty_weights():
        network = build_mot_network(snapshot, device="meta")
    derived = source_model.source_architecture(json.loads((tmp_path / "config.json").read_text())["model"])
    for name in _NETWORK_FACTS:
        expected, actual = getattr(network, name), getattr(derived.net, name)
        assert actual == pytest.approx(expected) if isinstance(expected, float) else actual == expected, name
    for name in _PROJECTORS:
        assert hasattr(derived.net, name) == hasattr(network, name), name
    for name in _SENSOR_MODULES:  # the Nano document is camera-only without rig embeddings: none of the three exists
        assert not hasattr(derived.net, name) and not hasattr(network, name), name
    assert derived.net.config.base_fps == network.config.base_fps
    assert bool(derived.net.config.enable_fps_modulation) == bool(network.config.enable_fps_modulation)
    built, read = network.language_model.config.get_text_config(), derived.net.language_model.config.get_text_config()
    for name in _TEXT_CONFIG:
        assert getattr(read, name, None) == getattr(built, name, None), name
    # _tmp.config reads the converter makes
    assert derived.config.max_action_dim == network.config.action_dim
    assert isinstance(derived.config.diffusion_expert_config.unified_3d_mrope_reset_spatial_ids, bool)


def test_load_source_state_dict_prefixes_the_trainer_namespace(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import cosmos_framework.inference.loading.mot as loading

    module = torch.nn.Linear(2, 3)
    calls: list[dict[str, object]] = []

    def load_mot_network(snapshot: object, **kwargs: object) -> torch.nn.Module:
        calls.append(kwargs)
        return module

    monkeypatch.setattr(loading, "load_mot_network", load_mot_network)
    monkeypatch.setattr(source_model, "DiffusersSnapshot", None, raising=False)
    import cosmos_framework.checkpoint.formats.diffusers as diffusers

    monkeypatch.setattr(diffusers.DiffusersSnapshot, "from_pretrained", classmethod(lambda cls, path: path))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {}}), encoding="utf-8")
    (tmp_path / "model_index.json").write_text("{}", encoding="utf-8")
    state = source_model.load_source_state_dict(tmp_path)
    assert set(state) == {"net.weight", "net.bias"}
    assert torch.equal(state["net.weight"], module.weight)
    # A path stand-in carries no weight map: no visual tower is requested.
    assert calls == [{"device": "cpu", "include_visual": False}]

    # A Qwen3-VL publication that bundles vision_encoder/ converts with its visual tower, as the public converter did.
    bundled = SimpleNamespace(
        path=tmp_path,
        weight_map={"language_model.visual.blocks.0.attn.qkv.weight": "vision_encoder/model.safetensors"},
        family="qwen3_vl",
    )
    monkeypatch.setattr(diffusers.DiffusersSnapshot, "from_pretrained", classmethod(lambda cls, path: bundled))
    monkeypatch.setattr(source_model, "_source_network_construction", lambda snapshot: (None, contextlib.nullcontext()))
    source_model.load_source_state_dict(tmp_path)
    assert calls[-1] == {"device": "cpu", "include_visual": True}


def _sensor_module_shapes(owner: object) -> dict[str, tuple[tuple[int, ...], bool]]:
    """(weight shape, has bias) of each sensor-side module present on ``owner`` -- what the converter's state_dict sees."""
    shapes: dict[str, tuple[tuple[int, ...], bool]] = {}
    for name in _SENSOR_MODULES:
        module = getattr(owner, name, None)
        if module is not None:
            shapes[name] = (tuple(module.weight.shape), getattr(module, "bias", None) is not None)
    return shapes


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        # camera-only rig student (Transfer-Auto class without LiDAR): the rig embedding only (tracked change note 82803364, case 1)
        ({"config.diffusion_expert_config.num_view_embeddings": 12}, ("rig_view_embed",)),
        # joint camera + LiDAR rig student (the published Sim-Auto / Transfer-Auto documents): all three (cases 2-3)
        (
            {
                "config.diffusion_expert_config.num_view_embeddings": 12,
                "config.diffusion_expert_config.lidar_patch_spatial_hw": 1,
                "config.lidar_state_ch": 128,
            },
            ("rig_view_embed", "lidar2llm", "llm2lidar"),
        ),
        # LiDAR without a rig embedding, patch defaulting to the camera patch (network.py:159-160)
        ({"config.lidar_state_ch": 128}, ("lidar2llm", "llm2lidar")),
    ],
    ids=["camera-only-rig", "joint-camera-lidar-rig", "lidar-default-patch"],
)
def test_the_document_derived_architecture_carries_the_sensor_modules_the_converter_attaches(
    tmp_path: Path, overrides: dict[str, object], expected: tuple[str, ...]
) -> None:
    snapshot = _nano_snapshot(tmp_path, model_overrides=overrides)
    with init_empty_weights():
        network = build_mot_network(snapshot, device="meta")
    derived = source_model.source_architecture(json.loads((tmp_path / "config.json").read_text())["model"])
    built, read = _sensor_module_shapes(network), _sensor_module_shapes(derived.net)
    assert tuple(sorted(read)) == tuple(sorted(expected))
    # the converter attaches these modules to the target transformer and reads names / shapes / dtypes from its state_dict:
    # a mismatch here is exactly the dropped ``rig_view_embed.weight`` / refused joint checkpoint of the review finding
    assert read == built
    for name in expected:
        module = getattr(derived.net, name)
        assert module.weight.device.type == "meta", name  # weight-free, like legacy's architecture-only construction


def test_the_converter_retains_the_sensor_weights_only_when_the_architecture_carries_the_modules(
    tmp_path: Path,
) -> None:
    """The streaming path keeps a source tensor only if its mapped target name is in the target state dict
    (checkpoint_readers.build_mapped_tensor_sources, ``target_metadata``). With the modules attached the way the converter
    does (``transformer.rig_view_embed`` / ``lidar_proj_in`` / ``lidar_proj_out``) every sensor weight has a target; without
    them the rig embedding is silently dropped -- the incomplete export of the review finding."""
    overrides = {
        "config.diffusion_expert_config.num_view_embeddings": 12,
        "config.diffusion_expert_config.lidar_patch_spatial_hw": 1,
        "config.lidar_state_ch": 128,
    }
    _nano_snapshot(tmp_path, model_overrides=overrides)
    derived = source_model.source_architecture(json.loads((tmp_path / "config.json").read_text())["model"])
    source_names = ["rig_view_embed.weight", "lidar2llm.weight", "lidar2llm.bias", "llm2lidar.weight", "llm2lidar.bias"]
    source_shapes = {
        "rig_view_embed.weight": (12, derived.net.hidden_size),
        "lidar2llm.weight": (derived.net.hidden_size, 128),
        "lidar2llm.bias": (derived.net.hidden_size,),
        "llm2lidar.weight": (128, derived.net.hidden_size),
        "llm2lidar.bias": (128,),
    }
    meta = lambda name: torch.empty(source_shapes[name], device="meta")  # noqa: E731
    source = MappedCheckpointSource(source_names, meta, meta, key_mapping(_network_to_diffusers_key))

    # the target transformer stand-in, with the modules attached exactly as _convert_model_to_diffusers.py:1775-1784 does
    with torch.device("meta"):
        transformer = torch.nn.Module()
        transformer.lidar_proj_in = derived.net.lidar2llm
        transformer.lidar_proj_out = derived.net.llm2lidar
        transformer.rig_view_embed = derived.net.rig_view_embed
    retained = build_mapped_tensor_sources([source], target_metadata=dict(transformer.state_dict()))
    assert sorted(retained) == [
        "lidar_proj_in.bias",
        "lidar_proj_in.weight",
        "lidar_proj_out.bias",
        "lidar_proj_out.weight",
        "rig_view_embed.weight",
    ]
    for target_name, tensor_source in retained.items():
        assert tuple(tensor_source.metadata.shape) == tuple(dict(transformer.state_dict())[target_name].shape), (
            target_name
        )

    # without the modules (the pre-fix architecture) the same source loses every sensor tensor without an error
    dropped = build_mapped_tensor_sources([source], target_metadata=dict(torch.nn.Module().state_dict()))
    assert dropped == {}


@pytest.mark.parametrize("checkpoint_format", ["dcp", "hf"])
def test_radar_weights_stream_to_diffusers(tmp_path: Path, checkpoint_format: str) -> None:
    document = json.loads((_FIXTURES / "Cosmos3-Nano.e59a53c2.config.json").read_text())["model"]
    config = document["config"]
    config.update(state_ch=2, enable_input_bias=False, radar_state_ch=2, radar_sensor_embedding_slots=5)
    config["diffusion_expert_config"].update(patch_spatial=1, radar_patch_spatial_hw=[1, 2])
    net = source_model.source_architecture(document).net
    hidden_size = net.hidden_size
    camera_weight = torch.zeros(hidden_size, 2, dtype=torch.bfloat16)
    radar_weights = {
        "radar2llm.weight": torch.full((hidden_size, 4), 1, dtype=torch.bfloat16),
        "llm2radar.weight": torch.full((4, hidden_size), 2, dtype=torch.bfloat16),
        "llm2radar.bias": torch.full((4,), 3, dtype=torch.bfloat16),
        "radar_sensor_embed.weight": torch.full((5, hidden_size), 4, dtype=torch.bfloat16),
    }
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    source = {
        f"model.net.{name}": tensor for name, tensor in {"vae2llm.weight": camera_weight, **radar_weights}.items()
    }
    if checkpoint_format == "dcp":
        save(source, checkpoint_id=checkpoint, no_dist=True)
    else:
        save_file(source, checkpoint / "model.safetensors")

    transformer = torch.nn.Module()
    transformer.proj_in = torch.nn.Linear(2, hidden_size, bias=False, device="meta")
    transformer.radar_proj_in = net.radar2llm
    transformer.radar_proj_out = net.llm2radar
    transformer.radar_sensor_embed = net.radar_sensor_embed
    out = tmp_path / "transformer"
    _stream_transformer_weights(
        checkpoint_path=checkpoint,
        output_dir=out,
        target_state_dict=dict(transformer.state_dict()),
        dtype=torch.bfloat16,
        reasoner_path=None,
        use_ema_weights=False,
        max_shard_size=1 << 20,
        max_load_size=1 << 20,
    )
    torch.testing.assert_close(
        load_file(out / "diffusion_pytorch_model.safetensors"),
        {
            "proj_in.weight": camera_weight,
            "radar_proj_in.weight": radar_weights["radar2llm.weight"],
            "radar_proj_out.weight": radar_weights["llm2radar.weight"],
            "radar_proj_out.bias": radar_weights["llm2radar.bias"],
            "radar_sensor_embed.weight": radar_weights["radar_sensor_embed.weight"],
        },
    )


@pytest.mark.parametrize(
    ("checkpoint_format", "stream_fragments"),
    [("dcp", False), ("dcp", True), ("hf", False)],
    ids=["dcp", "dcp-fragments", "hf"],
)
def test_complementary_kv_stream_to_diffusers(tmp_path: Path, checkpoint_format: str, stream_fragments: bool) -> None:
    dtype = torch.bfloat16
    scale = 0.5
    generator = torch.Generator().manual_seed(7)
    inputs = torch.randn(3, 6, generator=generator, dtype=dtype)
    state = {}
    expected = {}
    targets = {}
    for kind in ("k", "v"):
        native = ComplementaryKVLinear(6, 8, head_dim=4, rank=2, delta_lambda=scale).to(dtype)
        with torch.no_grad():
            for parameter in native.parameters():
                parameter.copy_(torch.randn(parameter.shape, generator=generator))
        prefix = f"language_model.model.layers.0.self_attn.{kind}_proj_moe_gen"
        state.update({f"{prefix}.{name}": tensor for name, tensor in native.state_dict().items()})
        target = f"layers.0.self_attn.add_{kind}_proj.weight"
        expected[target] = native(inputs)
        targets[target] = torch.empty_like(native.weight, device="meta")

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    if checkpoint_format == "dcp":
        weights = {f"net_ema.{name}": tensor for name, tensor in state.items()}
        weights.update({f"net.{name}": torch.zeros_like(tensor) for name, tensor in state.items()})
        save(weights, checkpoint_id=checkpoint, no_dist=True)
    else:
        save_file({f"model.net.{name}": tensor for name, tensor in state.items()}, checkpoint / "model.safetensors")

    output = tmp_path / "diffusers"
    with patch.object(torch.distributed.checkpoint, "load", wraps=torch.distributed.checkpoint.load) as load:
        _stream_transformer_weights(
            checkpoint_path=checkpoint,
            output_dir=output,
            target_state_dict=targets,
            dtype=dtype,
            reasoner_path=None,
            use_ema_weights=True,
            max_shard_size=1 << 20,
            max_load_size=1 << 20,
            gen_kv_delta_rank=2,
            gen_kv_delta_lambda=scale,
            stream_fragments=stream_fragments,
        )
    assert load.call_count == (2 if stream_fragments else 1)
    exported = load_file(output / "diffusion_pytorch_model.safetensors")
    assert exported.keys() == expected.keys()
    for name, tensor in exported.items():
        torch.testing.assert_close(torch.nn.functional.linear(inputs, tensor), expected[name], rtol=0, atol=0)


@pytest.mark.parametrize("indexed", [False, True], ids=["single-file", "indexed"])
def test_direct_vision_reads_the_flat_export_reasoner_weights(tmp_path: Path, indexed: bool) -> None:
    name = "model.visual.patch_embed.weight" if indexed else "visual.patch_embed.weight"
    filename = "model-00001-of-00001.safetensors" if indexed else "model.safetensors"
    weight = torch.tensor([2.0], dtype=torch.bfloat16)
    save_file({name: weight, "model.language_model.embed_tokens.weight": torch.ones(1)}, tmp_path / filename)
    if indexed:
        (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {name: filename}}))
    torch.testing.assert_close(converter._load_reasoner_vision_state_dict(tmp_path), {"patch_embed.weight": weight})


@pytest.mark.parametrize("stream_fragments", [False, True], ids=["stream", "copy-und-and-stream-gen"])
@pytest.mark.parametrize("legacy_experts", [False, True], ids=["native-gen", "legacy-gen"])
def test_direct_dcp_preserves_flat_export_reasoner_and_ema_weights(
    tmp_path: Path, stream_fragments: bool, legacy_experts: bool
) -> None:
    checkpoint = tmp_path / "dcp"
    reasoner = tmp_path / "reasoner"
    reasoner.mkdir()
    stage1 = tmp_path / "hf"
    stage1.mkdir()
    generator = torch.full((2, 2), 5, dtype=torch.float32)
    bias = torch.tensor([0.010033, -0.026017], dtype=torch.float32)
    bias_name = "layers.0.mlp_moe_gen.expert_bias"
    expert_name = "layers.0.mlp_moe_gen.experts.gate_up_proj"
    expert = torch.arange(24, dtype=torch.float32).reshape(2, 4, 3) / 3
    und_norm = torch.tensor([1.3, 2.7], dtype=torch.float32)
    lm_embed = torch.full((2, 2), 7, dtype=torch.bfloat16)
    save(
        {
            "net.vae2llm.weight": torch.zeros_like(generator),
            "net_ema.vae2llm.weight": generator,
            f"net_ema.language_model.model.{bias_name}": bias,
            f"net_ema.language_model.model.{expert_name}": expert.mT.contiguous() if legacy_experts else expert,
            "net_ema.language_model.model.embed_tokens.weight": torch.zeros_like(lm_embed),
        },
        checkpoint_id=checkpoint,
        no_dist=True,
    )
    save_file(
        {
            "model.embed_tokens.weight": torch.zeros_like(lm_embed),
            "model.language_model.embed_tokens.weight": lm_embed,
            "model.language_model.norm.weight": und_norm,
            "sound_und_model.fixture": torch.ones(1),
        },
        reasoner / "model.safetensors",
    )
    _stream_model_weights(
        storage_reader=FileSystemReader(checkpoint),
        output_dir=stage1,
        use_ema_weights=True,
        reasoner_path=reasoner,
        checkpoint_format=None,
        include_reasoner=True,
        include_vision=False,
        max_load_size=1 << 20,
        rank=0,
        world_size=1,
    )
    options = dict(
        target_state_dict={
            "proj_in.weight": torch.empty_like(generator, device="meta"),
            bias_name: torch.empty_like(bias, device="meta", dtype=torch.bfloat16),
            expert_name: torch.empty_like(expert, device="meta"),
            "norm.weight": torch.empty_like(und_norm, device="meta"),
            "embed_tokens.weight": torch.empty_like(lm_embed, device="meta"),
            "lm_head.weight": torch.empty_like(lm_embed, device="meta"),
        },
        dtype=torch.bfloat16,
        use_ema_weights=True,
        max_shard_size=1 << 20,
        max_load_size=1 << 20,
    )
    standard = tmp_path / "standard"
    direct = tmp_path / "direct"
    source_shard = reasoner / "model.safetensors"
    source_bytes = source_shard.read_bytes()
    _stream_transformer_weights(checkpoint_path=stage1, output_dir=standard, reasoner_path=None, **options)

    sidecar_calls = []

    def save_sidecar(component: str) -> None:
        assert submit.call_count == 1
        sidecar_calls.append(component)

    pipeline_exports = (lambda: save_sidecar("pipeline"), lambda: save_sidecar("vision")) if stream_fragments else ()

    with (
        patch.object(ThreadPoolExecutor, "submit", autospec=True, side_effect=ThreadPoolExecutor.submit) as submit,
        patch.object(converter, "copy_safetensors_shard", wraps=converter.copy_safetensors_shard) as copy_shard,
    ):
        _stream_transformer_weights(
            checkpoint_path=checkpoint,
            output_dir=direct,
            reasoner_path=reasoner,
            use_stage1_reasoner_mapping=True,
            stream_fragments=stream_fragments,
            pipeline_exports=pipeline_exports,
            **options,
        )
    assert sidecar_calls == (["pipeline", "vision"] if stream_fragments else [])
    assert copy_shard.call_count == int(stream_fragments)
    assert source_shard.read_bytes() == source_bytes

    expected = {
        "proj_in.weight": generator.bfloat16(),
        bias_name: bias,
        expert_name: expert.bfloat16(),
        "embed_tokens.weight": lm_embed,
        "lm_head.weight": lm_embed,
        "norm.weight": und_norm.bfloat16(),
    }
    torch.testing.assert_close(load_file(standard / "diffusion_pytorch_model.safetensors"), expected, rtol=0, atol=0)
    if stream_fragments:
        index = json.loads((direct / "diffusion_pytorch_model.safetensors.index.json").read_text())
        assert index["weight_map"].keys() == expected.keys()
        assert index["metadata"]["total_size"] == sum(tensor.nbytes for tensor in expected.values())
        filenames = [f"diffusion_pytorch_model-{i:05d}-of-00002.safetensors" for i in (1, 2)]
        assert set(index["weight_map"].values()) == set(filenames)
        for filename in filenames:
            torch.testing.assert_close(
                load_file(direct / filename),
                {name: expected[name] for name, shard in index["weight_map"].items() if shard == filename},
                rtol=0,
                atol=0,
            )
    else:
        torch.testing.assert_close(load_file(direct / "diffusion_pytorch_model.safetensors"), expected, rtol=0, atol=0)


