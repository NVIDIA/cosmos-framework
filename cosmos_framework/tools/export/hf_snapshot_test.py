# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""A synthetic DCP checkpoint (``net.`` + ``net_ema.`` namespaces, fp32) round-trips into the published layout.

The base snapshot is a miniature of ``nvidia/Cosmos3-Nano``: a two-shard ``transformer/`` with the published names
of one layer, ``vae/``, ``scheduler/``, tokenizer files, ``model_index.json`` and a root ``config.json`` with a
``model.config`` block. The export must write the EMA weights (bf16), the legacy shard names and index, copy the
frozen components, keep or replace the ``model`` block, and refuse a checkpoint whose tensors are not the base's.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed.checkpoint as dcp
from safetensors import safe_open
from safetensors.torch import save_file

from cosmos_framework.checkpoint.formats.diffusers import _diffusers_to_net_key
from cosmos_framework.checkpoint.formats.diffusers_export import _network_to_diffusers_key
from cosmos_framework.tools.export import hf_snapshot

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

# published name -> shape (one layer of a tiny Nano: 4 hidden, 2 heads of 2, vocab 8, latent 3, action 5)
PUBLISHED: dict[str, tuple[int, ...]] = {
    "embed_tokens.weight": (8, 4),
    "layers.0.self_attn.to_q.weight": (4, 4),
    "layers.0.self_attn.to_k.weight": (4, 4),
    "layers.0.self_attn.add_q_proj.weight": (4, 4),
    "layers.0.self_attn.norm_added_k.weight": (2,),
    "layers.0.mlp.gate_proj.weight": (6, 4),
    "norm.weight": (4,),
    "norm_moe_gen.weight": (4,),
    "lm_head.weight": (8, 4),
    "proj_in.weight": (4, 3),
    "proj_out.bias": (3,),
    "action_proj_in.fc.weight": (4, 5),
    "action_proj_out.bias": (5,),
    "audio_proj_in.weight": (4, 2),
    "audio_proj_out.bias": (2,),
    "audio_modality_embed": (4,),
    "action_modality_embed": (4,),
    "time_embedder.linear_1.weight": (4, 4),
    "time_embedder.linear_2.bias": (4,),
}
STEP_ID = {"layers.0.mlp.gate_proj.weight": torch.int64}  # not floating: must not be cast


def _net_state(seed: int) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    state: dict[str, torch.Tensor] = {}
    for published, shape in PUBLISHED.items():
        net_name = _diffusers_to_net_key(published, "transformer/x.safetensors")
        assert net_name is not None
        if published in STEP_ID:
            state[net_name] = torch.randint(0, 9, shape, generator=generator)
        else:
            state[net_name] = torch.randn(shape, generator=generator, dtype=torch.float32)
    return state


def _write_dcp(
    path: Path, *, ema: bool = True, extra: dict[str, torch.Tensor] | None = None
) -> dict[str, torch.Tensor]:
    """Write ``net.`` (seed 1) and, when requested, ``net_ema.`` (seed 2) plus the optimizer-like noise DCP keeps."""
    regular = _net_state(1)
    ema_state = _net_state(2) if ema else {}
    state: dict[str, torch.Tensor] = {}
    state.update({f"net.{name}": tensor for name, tensor in regular.items()})
    state.update({f"net_ema.{name}": tensor for name, tensor in ema_state.items()})
    state["net.latent_pos_embed.seq"] = torch.arange(6, dtype=torch.float32)  # rebuilt at load, never published
    state["optim.step"] = torch.tensor(3)
    state.update(extra or {})
    dcp.save(state, checkpoint_id=str(path), no_dist=True)
    return ema_state if ema else regular


def _write_base_snapshot(path: Path) -> None:
    transformer = path / "transformer"
    transformer.mkdir(parents=True)
    names = list(PUBLISHED)
    halves = (names[: len(names) // 2], names[len(names) // 2 :])
    weight_map: dict[str, str] = {}
    for index, half in enumerate(halves, start=1):
        shard = f"diffusion_pytorch_model-{index:05d}-of-00002.safetensors"
        tensors = {
            name: (
                torch.zeros(PUBLISHED[name], dtype=torch.int64)
                if name in STEP_ID
                else torch.zeros(PUBLISHED[name], dtype=torch.bfloat16)
            )
            for name in half
        }
        save_file(tensors, transformer / shard, {"format": "pt"})
        weight_map.update(dict.fromkeys(half, shard))
    (transformer / "diffusion_pytorch_model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map})
    )
    (transformer / "config.json").write_text(json.dumps({"_class_name": "Cosmos3OmniTransformer", "hidden_size": 4}))
    for component in ("vae", "scheduler", "text_tokenizer", "vision_encoder"):
        (path / component).mkdir()
    (path / "vae" / "config.json").write_text(json.dumps({"_class_name": "AutoencoderKLWan"}))
    save_file({"decoder.w": torch.ones(2, dtype=torch.bfloat16)}, path / "vae" / "diffusion_pytorch_model.safetensors")
    (path / "scheduler" / "scheduler_config.json").write_text(json.dumps({"_class_name": "UniPCMultistepScheduler"}))
    (path / "text_tokenizer" / "tokenizer.json").write_text("{}")
    save_file({"blocks.0.w": torch.ones(1, dtype=torch.bfloat16)}, path / "vision_encoder" / "model.safetensors")
    (path / "model_index.json").write_text(
        json.dumps(
            {
                "_class_name": "Cosmos3OmniDiffusersPipeline",
                "_diffusers_version": "0.37.1",
                "transformer": ["diffusers", "Cosmos3OmniTransformer"],
                "vae": ["diffusers", "AutoencoderKLWan"],
            }
        )
    )
    (path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Cosmos3OmniModel"],
                "model_type": "cosmos3_omni",
                "model": {"_target": "x.OmniMoTModel", "config": {"ema": {"enabled": False}, "state_ch": 3}},
            }
        )
    )
    (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"stale": "transformer/old"}}))
    (path / "modular_model_index.json").write_text("{}")
    (path / ".gitattributes").write_text("*.safetensors filter=lfs\n")


def _read_transformer(output: Path) -> dict[str, torch.Tensor]:
    """Read back through the index when the export was split, else the single legacy-named file."""
    index_path = output / "transformer" / "diffusion_pytorch_model.safetensors.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text())["weight_map"]
    else:
        single = output / "transformer" / "diffusion_pytorch_model.safetensors"
        with safe_open(str(single), framework="pt", device="cpu") as file:
            weight_map = dict.fromkeys(file.keys(), single.name)
    tensors: dict[str, torch.Tensor] = {}
    for name, shard in weight_map.items():
        with safe_open(str(output / "transformer" / shard), framework="pt", device="cpu") as file:
            tensors[name] = file.get_tensor(name)
    return tensors


def test_export_writes_the_ema_weights_in_the_published_layout(tmp_path: Path) -> None:
    ema = _write_dcp(tmp_path / "dcp")
    base = tmp_path / "base"
    _write_base_snapshot(base)
    out = tmp_path / "out"
    summary = hf_snapshot.export_snapshot(
        checkpoint_path=tmp_path / "dcp", base_snapshot=base, output=out, max_shard_size=200, log=lambda *_: None
    )
    assert summary["source_namespace"] == "net_ema." and summary["transformer_tensors"] == len(PUBLISHED)
    assert summary["dropped_source_tensors"] == []  # latent_pos_embed.seq sits in net., not in the EMA namespace
    exported = _read_transformer(out)
    assert set(exported) == set(PUBLISHED)
    for published, tensor in exported.items():
        net_name = _diffusers_to_net_key(published, "transformer/x.safetensors")
        expected = ema[net_name]
        if published in STEP_ID:
            assert tensor.dtype == torch.int64 and torch.equal(tensor, expected)
        else:
            assert tensor.dtype == torch.bfloat16 and torch.equal(tensor, expected.to(torch.bfloat16))
    shards = sorted(p.name for p in (out / "transformer").glob("*.safetensors"))
    assert len(shards) > 1 and all(name.startswith("diffusion_pytorch_model-") for name in shards)
    with safe_open(str(out / "transformer" / shards[0]), framework="pt", device="cpu") as file:
        assert file.metadata() == {"format": "pt"}
    # components copied, regenerated files regenerated, nothing stale survives
    assert (out / "vae" / "diffusion_pytorch_model.safetensors").read_bytes() == (
        base / "vae" / "diffusion_pytorch_model.safetensors"
    ).read_bytes()
    assert (out / "scheduler" / "scheduler_config.json").exists() and (
        out / "text_tokenizer" / "tokenizer.json"
    ).exists()
    assert json.loads((out / "transformer" / "config.json").read_text()) == {
        "_class_name": "Cosmos3OmniTransformer",
        "hidden_size": 4,
    }
    root_index = json.loads((out / "model.safetensors.index.json").read_text())
    assert set(root_index["weight_map"]) == set(PUBLISHED) | {"blocks.0.w"}
    assert root_index["weight_map"]["blocks.0.w"] == "vision_encoder/model.safetensors"
    modular = json.loads((out / "modular_model_index.json").read_text())
    assert (
        modular["_class_name"] == "Cosmos3OmniModularPipeline"
        and modular["transformer"][2]["pretrained_model_name_or_path"] == "out"
    )
    assert json.loads((out / "config.json").read_text())["model"]["config"]["state_ch"] == 3
    assert not (out / ".gitattributes").exists()
    assert json.loads((out / "export_summary.json").read_text())["model_config_source"] == "base snapshot"


STUDENT_DOCUMENT = {
    # a causal, distilled, single-view student of the base: no action / sound pathways, three-way attention, 4 fixed steps
    "_target": "x.OmniMoTCausalModel",
    "_recursive_": False,
    "config": {
        "_type": "omni_mot_causal_model_config",
        "state_ch": 3,
        "state_t": 7,
        "max_action_dim": 5,
        "action_gen": False,
        "sound_gen": False,
        "sound_dim": None,
        "sound_latent_fps": 25,
        "num_embodiment_domains": 32,
        "joint_attn_implementation": "three_way",
        "video_temporal_causal": True,
        "vision_gen": True,
        "ema": {"enabled": False},
        "diffusion_expert_config": {
            "base_fps": 24,
            "enable_fps_modulation": True,
            "patch_spatial": 2,
            "timestep_range": 1.0,
            "unified_3d_mrope_reset_spatial_ids": True,
            "unified_3d_mrope_temporal_modality_margin": 15000,
            "enable_action_modality_embedding": True,
            "enable_sound_modality_embedding": True,
        },
        "rectified_flow_inference_config": {"num_train_timesteps": 1000, "shift": 5.0},
        "fixed_step_sampler_config": {"sample_type": "sde", "t_list": [1.0, 0.9375, 0.8333333333333334, 0.625]},
        "teacher_forcing_frames_per_chunk": 1,
        "kv_cache_inference_size": 51,
        "vlm_config": {"model_instance": {"config": {"qk_norm_for_text": True}}},
    },
}
NON_GENERATION_NAMES = {
    "proj_in.weight",
    "proj_out.bias",
    "action_proj_in.fc.weight",
    "audio_modality_embed",
    "action_modality_embed",
}


def _student_names() -> list[str]:
    return [
        n
        for n in PUBLISHED
        if not (n.startswith(("action_proj_", "audio_proj_")) or n in ("audio_modality_embed", "action_modality_embed"))
    ]


def _write_flat_export(
    path: Path, *, document: dict | None = None, extra_root: dict | None = None
) -> dict[str, torch.Tensor]:
    """The legacy stage-1 export layout: model.net.* keys over two shards, an index, checkpoint.json and config.json."""
    path.mkdir(parents=True)
    state = _net_state(3)
    names = _student_names()
    tensors = {
        f"model.net.{_diffusers_to_net_key(n, 'transformer/x.safetensors')}": state[
            _diffusers_to_net_key(n, "transformer/x.safetensors")
        ]
        for n in names
    }
    keys = sorted(tensors)
    halves = (keys[: len(keys) // 2], keys[len(keys) // 2 :])
    weight_map: dict[str, str] = {}
    for index, half in enumerate(halves, start=1):
        shard = f"model-{index:05d}-of-00002.safetensors"
        save_file(
            {k: tensors[k].to(torch.bfloat16) if tensors[k].is_floating_point() else tensors[k] for k in half},
            path / shard,
            {"format": "pt"},
        )
        weight_map.update(dict.fromkeys(half, shard))
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map})
    )
    (path / "checkpoint.json").write_text(
        json.dumps({"checkpoint_type": "hf", "source_weights": "ema", "student_only": True})
    )
    root = {
        "architectures": ["Cosmos3OmniModel"],
        "model_type": "cosmos3_omni",
        "dtype": "bfloat16",
        "model": document or STUDENT_DOCUMENT,
    }
    root.update(extra_root or {})
    (path / "config.json").write_text(json.dumps(root))
    return {k.removeprefix("model.net."): v for k, v in tensors.items()}


def _full_model_document() -> dict[str, Any]:
    # the DCP carries the base's full tensor set, so the document must describe the base architecture (action + sound)
    document = json.loads(json.dumps(STUDENT_DOCUMENT))
    document["config"].update(
        {
            "action_gen": True,
            "sound_gen": True,
            "sound_dim": 64,
            "joint_attn_implementation": "two_way",
            "video_temporal_causal": False,
        }
    )
    return document


@pytest.mark.parametrize("base_geometry", [None, True])
@pytest.mark.parametrize(
    "source",
    [None, {}, {"generation_geometry_captions": False}, {"generation_geometry_captions": True}],
    ids=["use-base", "unspecified", "disabled", "enabled"],
)
def test_dcp_geometry_captions_follow_the_selected_model_document(
    tmp_path: Path, base_geometry: bool | None, source: dict[str, bool] | None
) -> None:
    from cosmos_framework.checkpoint.formats.diffusers import DiffusersSnapshot
    from cosmos_framework.inference.loading.settings import published_inference_config

    _write_dcp(tmp_path / "dcp")
    base = tmp_path / "base"
    _write_base_snapshot(base)
    base_config = json.loads((base / "config.json").read_text())
    base_config["per_view_captions"] = True
    if base_geometry is not None:
        base_config["generation_geometry_captions"] = base_geometry
    (base / "config.json").write_text(json.dumps(base_config))

    document = None if source is None else {**_full_model_document(), "per_view_captions": True, **source}
    out = tmp_path / "out"
    hf_snapshot.export_snapshot(
        checkpoint_path=tmp_path / "dcp", base_snapshot=base, output=out, model_config=document, log=lambda *_: None
    )
    root = json.loads((out / "config.json").read_text())
    view = published_inference_config(DiffusersSnapshot(out, root, {}, {}, {}))
    expected = base_geometry if source is None else source.get("generation_geometry_captions")
    assert view["per_view_captions"] is True
    assert view.get("generation_geometry_captions") is expected


def test_no_ema_selects_the_regular_namespace_and_a_document_drives_the_metadata(tmp_path: Path) -> None:
    _write_dcp(tmp_path / "dcp")
    regular = _net_state(1)
    base = tmp_path / "base"
    _write_base_snapshot(base)
    out = tmp_path / "out"
    document = _full_model_document()
    summary = hf_snapshot.export_snapshot(
        checkpoint_path=tmp_path / "dcp",
        base_snapshot=base,
        output=out,
        use_ema_weights=False,
        model_config=document,
        log=lambda *_: None,
    )
    assert summary["source_namespace"] == "net." and summary["model_config_source"] == "--model-config"
    assert summary["dropped_source_tensors"] == ["net.latent_pos_embed.seq"]
    assert summary["generation_flags"] == {"action_gen": True, "sound_gen": True}
    exported = _read_transformer(out)
    assert torch.equal(exported["proj_in.weight"], regular["vae2llm.weight"].to(torch.bfloat16))
    assert json.loads((out / "config.json").read_text())["model"] == document
    # distilled document: the legacy FlowMatchEuler scheduler replaces the base's and is named in model_index.json
    scheduler = json.loads((out / "scheduler" / "scheduler_config.json").read_text())
    assert scheduler["_class_name"] == "FlowMatchEulerDiscreteScheduler" and scheduler["stochastic_sampling"] is True
    assert scheduler["fixed_step_sampler_config"] == {
        "t_list": [1.0, 0.9375, 0.8333333333333334, 0.625],
        "sample_type": "sde",
    }
    assert scheduler["fixed_step_requires_explicit_sigmas"] is True and scheduler["num_train_timesteps"] == 1000
    assert json.loads((out / "model_index.json").read_text())["scheduler"] == [
        "diffusers",
        "FlowMatchEulerDiscreteScheduler",
    ]
    assert json.loads((out / "modular_model_index.json").read_text())["is_distilled"] is True
    assert summary["scheduler"] == "FlowMatchEulerDiscreteScheduler"


def test_a_flat_stage_one_export_of_a_causal_student_reaches_the_published_layout(tmp_path: Path) -> None:
    student = _write_flat_export(tmp_path / "flat", extra_root={"per_view_captions": False})
    base = tmp_path / "base"
    _write_base_snapshot(base)
    out = tmp_path / "out"
    summary = hf_snapshot.export_snapshot(
        checkpoint_path=tmp_path / "flat", base_snapshot=base, output=out, log=lambda *_: None
    )
    assert summary["checkpoint_kind"] == "flat" and summary["source_namespace"] == "model.net."
    assert summary["model_config_source"] == "the flat export's config.json"
    assert summary["generation_flags"] == {"action_gen": False, "sound_gen": False}
    exported = _read_transformer(out)
    assert set(exported) == set(_student_names())
    for published, tensor in exported.items():
        net_name = _diffusers_to_net_key(published, "transformer/x.safetensors")
        assert torch.equal(
            tensor, student[net_name].to(torch.bfloat16) if student[net_name].is_floating_point() else student[net_name]
        )
    transformer = json.loads((out / "transformer" / "config.json").read_text())
    assert (
        transformer["_class_name"] == "Cosmos3OmniTransformer" and transformer["hidden_size"] == 4
    )  # reasoner-derived: base
    root = json.loads((out / "config.json").read_text())
    assert (
        root["model"] == STUDENT_DOCUMENT
        and root["per_view_captions"] is False
        and root["architectures"] == ["Cosmos3OmniModel"]
    )
    assert json.loads((out / "model_index.json").read_text())["scheduler"] == [
        "diffusers",
        "FlowMatchEulerDiscreteScheduler",
    ]
    assert set(json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]) == set(
        _student_names()
    ) | {"blocks.0.w"}


def test_a_document_that_enables_a_module_the_base_lacks_is_refused(tmp_path: Path) -> None:
    document = json.loads(json.dumps(STUDENT_DOCUMENT))
    document["config"]["lidar_state_ch"] = 128
    _write_flat_export(tmp_path / "flat", document=document)
    base = tmp_path / "base"
    _write_base_snapshot(base)
    with pytest.raises(hf_snapshot.ExportError, match="LiDAR"):
        hf_snapshot.export_snapshot(
            checkpoint_path=tmp_path / "flat", base_snapshot=base, output=tmp_path / "out", log=lambda *_: None
        )


def test_a_flat_export_whose_tensors_disagree_with_its_document_is_refused(tmp_path: Path) -> None:
    # the document says action_gen=False / sound_gen=False, but the weights carry an action projection: legacy resolves
    # action_gen from the weights, so the derived set then demands every action tensor the base ships
    _write_flat_export(tmp_path / "flat")
    shard = tmp_path / "flat" / "model-00001-of-00002.safetensors"
    with safe_open(str(shard), framework="pt", device="cpu") as file:
        tensors = {name: file.get_tensor(name) for name in file.keys()}
    tensors["model.net.action2llm.fc.weight"] = torch.zeros(4, 5, dtype=torch.bfloat16)
    save_file(tensors, shard, {"format": "pt"})
    index_path = tmp_path / "flat" / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    index["weight_map"]["model.net.action2llm.fc.weight"] = shard.name
    index_path.write_text(json.dumps(index))
    base = tmp_path / "base"
    _write_base_snapshot(base)
    with pytest.raises(hf_snapshot.ExportError, match="expected tensors are absent"):
        hf_snapshot.export_snapshot(
            checkpoint_path=tmp_path / "flat", base_snapshot=base, output=tmp_path / "out", log=lambda *_: None
        )


def test_a_checkpoint_without_ema_falls_back_to_the_regular_namespace(tmp_path: Path) -> None:
    regular = _write_dcp(tmp_path / "dcp", ema=False)
    base = tmp_path / "base"
    _write_base_snapshot(base)
    summary = hf_snapshot.export_snapshot(
        checkpoint_path=tmp_path / "dcp", base_snapshot=base, output=tmp_path / "out", log=lambda *_: None
    )
    assert summary["source_namespace"] == "net."
    assert torch.equal(
        _read_transformer(tmp_path / "out")["norm.weight"],
        regular["language_model.model.norm.weight"].to(torch.bfloat16),
    )


@pytest.mark.parametrize("defect", ["shape", "extra", "missing", "vision_tower"])
def test_a_checkpoint_that_is_not_the_base_architecture_is_refused_before_writing(tmp_path: Path, defect: str) -> None:
    base = tmp_path / "base"
    _write_base_snapshot(base)
    extra: dict[str, torch.Tensor] = {}
    if defect == "extra":
        extra["net.language_model.model.layers.1.self_attn.q_proj.weight"] = torch.zeros(4, 4)
        extra["net_ema.language_model.model.layers.1.self_attn.q_proj.weight"] = torch.zeros(4, 4)
    if defect == "vision_tower":
        extra["net.language_model.visual.blocks.0.w"] = torch.zeros(1)
        extra["net_ema.language_model.visual.blocks.0.w"] = torch.zeros(1)
    _write_dcp(tmp_path / "dcp", extra=extra)
    if defect == "shape":
        base_index = base / "transformer" / "diffusion_pytorch_model.safetensors.index.json"
        weight_map = json.loads(base_index.read_text())["weight_map"]
        shard = base / "transformer" / weight_map["norm.weight"]
        with safe_open(str(shard), framework="pt", device="cpu") as file:
            tensors = {name: file.get_tensor(name) for name in file.keys()}
        tensors["norm.weight"] = torch.zeros(5, dtype=torch.bfloat16)
        save_file(tensors, shard, {"format": "pt"})
    if defect == "missing":
        base_index = base / "transformer" / "diffusion_pytorch_model.safetensors.index.json"
        weight_map = json.loads(base_index.read_text())["weight_map"]
        shard = base / "transformer" / weight_map["norm.weight"]
        with safe_open(str(shard), framework="pt", device="cpu") as file:
            tensors = {name: file.get_tensor(name) for name in file.keys()}
        tensors["layers.0.extra.weight"] = torch.zeros(1, dtype=torch.bfloat16)
        save_file(tensors, shard, {"format": "pt"})
    out = tmp_path / "out"
    with pytest.raises(hf_snapshot.ExportError):
        hf_snapshot.export_snapshot(
            checkpoint_path=tmp_path / "dcp", base_snapshot=base, output=out, log=lambda *_: None
        )
    assert not out.exists() or not any(out.iterdir())


def test_output_first_moe_experts_export_in_the_published_layout(tmp_path: Path) -> None:
    """Checkpoints store experts as [E,2I,D] / [E,D,I]; the published Diffusers layout is [E,D,2I] / [E,I,D]."""
    base = tmp_path / "base"
    _write_base_snapshot(base)
    published = {"layers.0.mlp.experts.gate_up_proj": (2, 4, 6), "layers.0.mlp.experts.down_proj": (2, 3, 4)}
    base_index = base / "transformer" / "diffusion_pytorch_model.safetensors.index.json"
    index = json.loads(base_index.read_text())
    shard = base / "transformer" / index["weight_map"]["norm.weight"]
    with safe_open(str(shard), framework="pt", device="cpu") as file:
        tensors = {name: file.get_tensor(name) for name in file.keys()}
    tensors.update({name: torch.zeros(shape, dtype=torch.bfloat16) for name, shape in published.items()})
    bias_name = "layers.0.mlp_moe_gen.expert_bias"
    bias = torch.tensor([0.010033, -0.026017], dtype=torch.float32)
    tensors[bias_name] = torch.zeros_like(bias, dtype=torch.bfloat16)
    save_file(tensors, shard, {"format": "pt"})
    index["weight_map"].update(dict.fromkeys((*published, bias_name), shard.name))
    base_index.write_text(json.dumps(index))
    experts = {name: torch.randn(shape[0], shape[2], shape[1]) for name, shape in published.items()}  # output-first
    extra = {
        f"{namespace}.{_diffusers_to_net_key(name, 'transformer/x.safetensors')}": tensor
        for namespace in ("net", "net_ema")
        for name, tensor in {**experts, bias_name: bias}.items()
    }
    _write_dcp(tmp_path / "dcp", extra=extra)

    out = tmp_path / "out"
    hf_snapshot.export_snapshot(checkpoint_path=tmp_path / "dcp", base_snapshot=base, output=out, log=lambda *_: None)

    exported = _read_transformer(out)
    for name, tensor in experts.items():
        assert exported[name].shape == published[name]
        assert torch.equal(exported[name], tensor.mT.to(torch.bfloat16))
    torch.testing.assert_close(exported[bias_name], bias, rtol=0, atol=0)


def test_a_vision_tower_equal_to_the_base_vision_encoder_is_exported_from_the_copied_encoder(tmp_path: Path) -> None:
    base = tmp_path / "base"
    _write_base_snapshot(base)
    frozen = torch.ones(1, dtype=torch.bfloat16)  # the base vision_encoder/'s blocks.0.w
    _write_dcp(
        tmp_path / "dcp",
        extra={"net.language_model.visual.blocks.0.w": frozen, "net_ema.language_model.visual.blocks.0.w": frozen},
    )
    out = tmp_path / "out"
    hf_snapshot.export_snapshot(checkpoint_path=tmp_path / "dcp", base_snapshot=base, output=out, log=lambda *_: None)
    assert not any("visual" in name for name in _read_transformer(out))
    with safe_open(str(out / "vision_encoder" / "model.safetensors"), framework="pt", device="cpu") as file:
        assert torch.equal(file.get_tensor("blocks.0.w"), frozen)


@pytest.mark.parametrize("include_visual", [None, True], ids=["document_without_vision_tower", "include_visual"])
def test_a_flat_export_vision_tower_is_checked_only_when_the_document_builds_one(
    tmp_path: Path, include_visual: bool | None
) -> None:
    # export_model.py bundles the reasoner checkpoint's ViT into the flat export whether or not the model builds one
    document = json.loads(json.dumps(STUDENT_DOCUMENT))
    if include_visual is not None:
        document["config"]["vlm_config"]["model_instance"]["config"]["include_visual"] = include_visual
    _write_flat_export(tmp_path / "flat", document=document)
    shard = tmp_path / "flat" / "model-00001-of-00002.safetensors"
    with safe_open(str(shard), framework="pt", device="cpu") as file:
        tensors = {name: file.get_tensor(name) for name in file.keys()}
    tensors["model.net.language_model.visual.blocks.0.w"] = torch.zeros(1, dtype=torch.bfloat16)  # base: ones
    save_file(tensors, shard, {"format": "pt"})
    index_path = tmp_path / "flat" / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    index["weight_map"]["model.net.language_model.visual.blocks.0.w"] = shard.name
    index_path.write_text(json.dumps(index))
    base = tmp_path / "base"
    _write_base_snapshot(base)
    out = tmp_path / "out"
    if include_visual:
        with pytest.raises(hf_snapshot.ExportError, match="vision-tower tensors"):
            hf_snapshot.export_snapshot(
                checkpoint_path=tmp_path / "flat", base_snapshot=base, output=out, log=lambda *_: None
            )
        return
    hf_snapshot.export_snapshot(checkpoint_path=tmp_path / "flat", base_snapshot=base, output=out, log=lambda *_: None)
    assert set(_read_transformer(out)) == set(_student_names())
    with safe_open(str(out / "vision_encoder" / "model.safetensors"), framework="pt", device="cpu") as file:
        assert torch.equal(file.get_tensor("blocks.0.w"), torch.ones(1, dtype=torch.bfloat16))


def test_a_non_empty_output_directory_is_refused(tmp_path: Path) -> None:
    _write_dcp(tmp_path / "dcp")
    base = tmp_path / "base"
    _write_base_snapshot(base)
    out = tmp_path / "out"
    out.mkdir()
    (out / "stale").write_text("x")
    with pytest.raises(FileExistsError):
        hf_snapshot.export_snapshot(
            checkpoint_path=tmp_path / "dcp", base_snapshot=base, output=out, log=lambda *_: None
        )


def test_cli_round_trip_and_error_exit(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _write_dcp(tmp_path / "dcp")
    base = tmp_path / "base"
    _write_base_snapshot(base)
    assert (
        hf_snapshot.main(
            [
                "--checkpoint",
                str(tmp_path / "dcp"),
                "--base-snapshot",
                str(base),
                "--output",
                str(tmp_path / "out"),
                "--repo-id",
                "example/Test",
            ]
        )
        == 0
    )
    assert (
        json.loads((tmp_path / "out" / "modular_model_index.json").read_text())["transformer"][2][
            "pretrained_model_name_or_path"
        ]
        == "example/Test"
    )
    assert (
        hf_snapshot.main(
            ["--checkpoint", str(tmp_path / "nope"), "--base-snapshot", str(base), "--output", str(tmp_path / "out2")]
        )
        == 1
    )
    assert "is not a directory" in capsys.readouterr().err


# --- radar: heads added to the base layout, the codec bundled, the declarations written --------------------------------

RADAR_HEADS = {
    "radar2llm.weight": (4, 12),
    "llm2radar.weight": (12, 4),
    "llm2radar.bias": (12,),
}  # 3 channels, patch 2x2


def _radar_base(path: Path) -> None:
    """The miniature base with the root block a published base carries: a camera patch size and null radar fields."""
    _write_base_snapshot(path)
    root = json.loads((path / "config.json").read_text())
    root["model"]["config"].update(
        diffusion_expert_config={"patch_spatial": 2}, radar_state_ch=None, radar_fps=None, radar_tokenizer=None
    )
    (path / "config.json").write_text(json.dumps(root))


def _radar_training_document(base: Path, *, codec_dtype: str = "bfloat16", **config: object) -> dict:
    """What the training recipe's exported ``model`` block carries for a 3-channel front-radar fine-tune: a document of the
    base's architecture with every radar setting of ``hf_snapshot.RADAR_RECIPE_KEYS`` declared (the patch size null: the camera's)."""
    # the miniature DCP carries the base's full tensor set, so the document describes the base architecture (action + sound)
    document = json.loads(json.dumps(STUDENT_DOCUMENT))
    document["config"].update(
        action_gen=True,
        sound_gen=True,
        sound_dim=64,
        joint_attn_implementation="two_way",
        video_temporal_causal=False,
        radar_state_ch=3,
        radar_fps=20.0,
        radar_tokenizer={"dtype": codec_dtype},
        radar_independent_inference_noise=False,
        multiview_attention={"mask": {"radar_attends_captions": False}},
    )
    document["config"]["diffusion_expert_config"]["radar_patch_spatial_hw"] = None
    document["config"].update(config)
    return document


def _fake_radar_codec(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """The registered settings of a 3-channel codec; the bundle writer records its call and writes a stand-in."""
    calls: list[dict] = []
    monkeypatch.setattr(
        hf_snapshot,
        "registered_radar_tokenizer_config",
        lambda name: {"network_config": {"z_dim": 3}, "sample_posterior": False, "temporal_compression_factor": 1},
    )

    def export(checkpoint: Path, output: Path, **kwargs: object) -> dict:
        calls.append({"checkpoint": checkpoint, "output": output, **kwargs})
        (output / "radar_vae").mkdir(parents=True)
        (output / "radar_vae" / "config.json").write_text("{}")
        return {}

    monkeypatch.setattr(hf_snapshot, "export_radar_vae", export)
    return calls


def test_a_radar_fine_tune_publishes_its_heads_codec_and_declarations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    generator = torch.Generator().manual_seed(7)
    heads = {name: torch.randn(shape, generator=generator) for name, shape in RADAR_HEADS.items()}
    _write_dcp(tmp_path / "dcp", ema=False, extra={f"net.{name}": tensor for name, tensor in heads.items()})
    base = tmp_path / "base"
    _radar_base(base)
    (base / "radar_vae").mkdir()
    (base / "radar_vae" / "config.json").write_text('{"from": "base"}')
    tokenizer = tmp_path / "radar.pt"
    tokenizer.write_bytes(b"weights")
    calls = _fake_radar_codec(monkeypatch)
    out = tmp_path / "out"
    summary = hf_snapshot.export_snapshot(
        checkpoint_path=tmp_path / "dcp",
        base_snapshot=base,
        output=out,
        use_ema_weights=False,
        model_config=_radar_training_document(base),
        radar=hf_snapshot.RadarExport(checkpoint=tokenizer, fps=20.0, codec_dtype="bfloat16"),
        log=lambda *_: None,
    )
    exported = _read_transformer(out)
    published = {"radar_proj_in.weight": "radar2llm.weight", "radar_proj_out.weight": "llm2radar.weight"}
    published["radar_proj_out.bias"] = "llm2radar.bias"
    assert set(exported) == set(PUBLISHED) | set(published)
    for name, source in published.items():
        assert torch.equal(exported[name], heads[source].to(torch.bfloat16))
    assert summary["radar"]["heads"] == sorted(published) and summary["radar"]["codec_dtype"] == "bfloat16"
    assert summary["radar"]["sensor_embedding"] is False  # front radar: no per-sensor embedding
    assert calls == [
        {
            "checkpoint": tokenizer,
            "output": out,
            "tokenizer_config": {
                "network_config": {"z_dim": 3},
                "sample_posterior": False,
                "temporal_compression_factor": 1,
            },
            "fps": 20.0,
            "dtype": "bfloat16",
            "log": calls[0]["log"],
        }
    ]
    assert (out / "radar_vae" / "config.json").read_text() == "{}"  # the bundle written, not the base's copied over it
    declared = json.loads((out / "config.json").read_text())["model"]["config"]
    assert (declared["radar_state_ch"], declared["radar_fps"]) == (3, 20.0)
    assert declared["radar_independent_inference_noise"] is False
    tokenizer_block = declared["radar_tokenizer"]
    assert tokenizer_block["_target"] == "radar_tokenizer_interface" and tokenizer_block["dtype"] == "bfloat16"
    assert tokenizer_block["network_config"]["z_dim"] == 3 and tokenizer_block["load_checkpoint"] is True


def test_radar_heads_without_a_bundled_codec_and_a_radar_document_without_one_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    heads = {f"net.{name}": torch.zeros(shape) for name, shape in RADAR_HEADS.items()}
    _write_dcp(tmp_path / "dcp", ema=False, extra=heads)
    base = tmp_path / "base"
    _radar_base(base)
    with pytest.raises(hf_snapshot.ExportError, match="radar_proj_in.weight"):
        hf_snapshot.export_snapshot(
            checkpoint_path=tmp_path / "dcp", base_snapshot=base, output=tmp_path / "a", log=lambda *_: None
        )

    def declare(channels: int) -> None:
        root = json.loads((base / "config.json").read_text())
        root["model"]["config"]["radar_state_ch"] = channels
        (base / "config.json").write_text(json.dumps(root))

    declare(3)
    with pytest.raises(hf_snapshot.ExportError, match="no radar codec is bundled"):
        hf_snapshot.export_snapshot(
            checkpoint_path=tmp_path / "dcp", base_snapshot=base, output=tmp_path / "b", log=lambda *_: None
        )
    # a document whose radar channels disagree with the codec, and a codec that is not a local file
    _fake_radar_codec(monkeypatch)
    tokenizer = tmp_path / "radar.pt"
    tokenizer.write_bytes(b"weights")
    declare(4)
    with pytest.raises(hf_snapshot.ExportError, match="radar_state_ch=4"):
        hf_snapshot.export_snapshot(
            checkpoint_path=tmp_path / "dcp",
            base_snapshot=base,
            output=tmp_path / "c",
            model_config=_radar_training_document(base, radar_state_ch=4),
            radar=hf_snapshot.RadarExport(checkpoint=tokenizer),
            log=lambda *_: None,
        )
    # a training document whose tokenizer block disagrees with the codec being bundled
    declare(3)
    with pytest.raises(hf_snapshot.ExportError, match="radar_tokenizer.dtype='float32' disagrees"):
        hf_snapshot.export_snapshot(
            checkpoint_path=tmp_path / "dcp",
            base_snapshot=base,
            output=tmp_path / "e",
            model_config=_radar_training_document(base, codec_dtype="float32"),
            radar=hf_snapshot.RadarExport(checkpoint=tokenizer, codec_dtype="bfloat16"),
            log=lambda *_: None,
        )
    with pytest.raises(hf_snapshot.ExportError, match="not a local file"):
        hf_snapshot.export_snapshot(
            checkpoint_path=tmp_path / "dcp",
            base_snapshot=base,
            output=tmp_path / "d",
            radar=hf_snapshot.RadarExport(checkpoint=tmp_path / "missing.pt"),
            log=lambda *_: None,
        )
    assert not any((tmp_path / name).exists() for name in "abcde")


class _NamedCheckpoint:
    """A checkpoint stand-in for the planner. Its tensors carry network names (the published names given are mapped
    back with the real reverse map) and ``published_name`` is the REAL network-to-published name map of the export, so
    a tensor the export would drop (``None``) is dropped here too. Every tensor has the given shape."""

    kind = "dcp"
    namespace = "net"

    def __init__(self, published_shapes: dict[str, tuple[int, ...]]) -> None:
        self.shapes: dict[str, tuple[int, ...]] = {}
        for published, shape in published_shapes.items():
            network_name = _diffusers_to_net_key(published, "transformer/a.safetensors")
            assert network_name is not None, published
            self.shapes[network_name] = shape
        self.tensor_names = list(self.shapes)

    def core_name(self, source_name: str) -> str:
        return source_name

    def published_name(self, source_name: str) -> str | None:
        return _network_to_diffusers_key(source_name)

    def metadata(self, source_name: str) -> torch.Tensor:
        return torch.empty(self.shapes[source_name], dtype=torch.float32, device="meta")


def test_the_planner_accepts_the_sensor_embedding_only_when_the_document_declares_surround_sensors() -> None:
    """The expected set the export builds for a radar document (base + ``radar_tensor_shapes``) admits a 5-slot
    ``radar_sensor_embed.weight`` when the document declares 5 radar sensor slots, and refuses it for a front-radar
    document (or at the wrong row count)."""
    base = {name: torch.empty(shape, dtype=torch.bfloat16, device="meta") for name, shape in PUBLISHED.items()}
    heads = {"radar_proj_in.weight": (4, 12), "radar_proj_out.weight": (12, 4), "radar_proj_out.bias": (12,)}

    def plan(slots: int | None, embedding_rows: int) -> tuple[dict[str, str], list[str], list[str]]:
        config: dict = {"radar_state_ch": 3, "diffusion_expert_config": {"patch_spatial": 2}}
        if slots is not None:
            config["radar_sensor_embedding_slots"] = slots
        shapes = hf_snapshot.radar_tensor_shapes(
            {"config": config}, {name: tuple(tensor.shape) for name, tensor in base.items()}
        )
        reference = dict(base)
        reference.update({name: torch.empty(shape, device="meta") for name, shape in shapes.items()})
        checkpoint = _NamedCheckpoint(
            {**PUBLISHED, **heads, "radar_sensor_embed.weight": (embedding_rows, 4)}  # [S,D]
        )
        return hf_snapshot.plan_transformer_export(
            checkpoint,  # type: ignore[arg-type]
            reference,
            torch.bfloat16,
            frozenset(base) | frozenset(shapes),
        )

    mapping, dropped, _ = plan(5, 5)
    assert mapping["radar_sensor_embed.weight"] == "radar_sensor_embed.weight" and not dropped
    for slots in (None, 0):
        with pytest.raises(hf_snapshot.ExportError, match="radar_sensor_embed.weight.*not in the base snapshot"):
            plan(slots, 5)
    with pytest.raises(hf_snapshot.ExportError, match=r"radar_sensor_embed.weight.*\(4, 4\).*\(5, 4\)"):
        plan(5, 4)


def test_a_codec_that_fails_to_bundle_leaves_no_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_dcp(tmp_path / "dcp", ema=False, extra={f"net.{n}": torch.zeros(s) for n, s in RADAR_HEADS.items()})
    base = tmp_path / "base"
    _radar_base(base)
    _fake_radar_codec(monkeypatch)
    tokenizer = tmp_path / "radar.pt"
    tokenizer.write_bytes(b"weights")

    def fail(checkpoint: Path, output: Path, **kwargs: object) -> dict:
        (output / "radar_vae").mkdir(parents=True)
        raise RuntimeError("Incompatible radar tokenizer checkpoint: missing=['encoder.w']")

    monkeypatch.setattr(hf_snapshot, "export_radar_vae", fail)
    with pytest.raises(hf_snapshot.ExportError, match="could not be bundled: Incompatible radar tokenizer"):
        hf_snapshot.export_snapshot(
            checkpoint_path=tmp_path / "dcp",
            base_snapshot=base,
            output=tmp_path / "out",
            use_ema_weights=False,
            model_config=_radar_training_document(base, codec_dtype="float32"),
            radar=hf_snapshot.RadarExport(checkpoint=tokenizer),
            log=lambda *_: None,
        )
    assert not (tmp_path / "out").exists()


def test_a_radar_export_without_the_training_recipe_is_refused_naming_the_missing_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The README invocation (DCP, no --model-config) would take the radar settings from the base, not the recipe."""
    _write_dcp(tmp_path / "dcp", ema=False, extra={f"net.{n}": torch.zeros(s) for n, s in RADAR_HEADS.items()})
    base = tmp_path / "base"
    _radar_base(base)
    calls = _fake_radar_codec(monkeypatch)
    tokenizer = tmp_path / "radar.pt"
    tokenizer.write_bytes(b"weights")

    def export(**kwargs: Any) -> None:
        with pytest.raises(hf_snapshot.ExportError) as error:
            hf_snapshot.export_snapshot(
                checkpoint_path=tmp_path / "dcp",
                base_snapshot=base,
                output=tmp_path / "out",
                use_ema_weights=False,
                radar=hf_snapshot.RadarExport(checkpoint=tokenizer, codec_dtype="bfloat16"),
                log=lambda *_: None,
                **kwargs,
            )
        export.message = str(error.value)  # type: ignore[attr-defined]

    # no document: the base's block declares only the three nulls, so every recipe setting is named
    export()
    for key in hf_snapshot.RADAR_RECIPE_KEYS:
        assert "config." + ".".join(key) in export.message  # type: ignore[attr-defined]
    assert "--model-config" in export.message  # type: ignore[attr-defined]
    # a document that lacks one setting names exactly that one
    for path in hf_snapshot.RADAR_RECIPE_KEYS:
        document = _radar_training_document(base)
        node = document["config"]
        for part in path[:-1]:
            node = node[part]
        del node[path[-1]]
        export(model_config=document)
        listed = export.message.split("; missing ")[1].split(". Pass")[0]  # type: ignore[attr-defined]
        assert listed == "config." + ".".join(path)
    # a null channel count (not a declaration) is missing; a null patch size is the camera's and is accepted
    export(model_config=_radar_training_document(base, radar_state_ch=None))
    assert "config.radar_state_ch" in export.message  # type: ignore[attr-defined]
    assert hf_snapshot.missing_radar_recipe_keys(_radar_training_document(base)) == []
    assert calls == [] and not (tmp_path / "out").exists()


@pytest.mark.parametrize("failing", ["write_root_config", "write_scheduler"])
@pytest.mark.parametrize("preexisting", [False, True], ids=["new_output", "existing_empty_output"])
def test_a_failure_after_the_radar_bundle_removes_what_the_export_created(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failing: str, preexisting: bool
) -> None:
    _write_dcp(tmp_path / "dcp", ema=False, extra={f"net.{n}": torch.zeros(s) for n, s in RADAR_HEADS.items()})
    base = tmp_path / "base"
    _radar_base(base)
    _fake_radar_codec(monkeypatch)
    tokenizer = tmp_path / "radar.pt"
    tokenizer.write_bytes(b"weights")

    def fail(*args: object, **kwargs: object) -> None:
        raise RuntimeError("disk full")

    monkeypatch.setattr(hf_snapshot, failing, fail)
    out = tmp_path / "out"
    if preexisting:
        out.mkdir()
    with pytest.raises(RuntimeError, match="disk full"):
        hf_snapshot.export_snapshot(
            checkpoint_path=tmp_path / "dcp",
            base_snapshot=base,
            output=out,
            use_ema_weights=False,
            model_config=_radar_training_document(base),
            radar=hf_snapshot.RadarExport(checkpoint=tokenizer, codec_dtype="bfloat16"),
            log=lambda *_: None,
        )
    # the bundle and the transformer shards had been written: none of them is left behind
    if preexisting:
        assert out.is_dir() and list(out.iterdir()) == []
    else:
        assert not out.exists()
