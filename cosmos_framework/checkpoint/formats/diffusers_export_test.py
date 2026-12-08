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

"""The forward (export) name map is the exact inverse of the route's reverse (load) map on every published name.

``tests/fixtures/published_transformer_keys.json`` holds the tensor-name templates of the two public ``transformer/``
indexes the route loads (``nvidia/Cosmos3-Nano`` e59a53c2: 814 tensors, ``nvidia/Cosmos3-Nano-Transfer-Auto`` b8dcc2f7:
809 tensors), with the 36 identical layer blocks collapsed to ``layers.{n}``; the test expands them again. The fixture
is generated from the indexes with the one-liner in its ``_generator`` note; a published name the forward map cannot
reproduce fails here before any weight is written.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from cosmos_framework.checkpoint.formats.diffusers import (
    DiffusersSnapshot,
    _diffusers_to_net_key,
    _is_loadable_diffusers_net_key,
    load_diffusers_weights,
)
from cosmos_framework.checkpoint.formats.diffusers_export import (
    REASONER_AUDIO_SUBFOLDER,
    SafetensorsIndex,
    _hf_export_to_diffusers_key,
    _network_to_diffusers_key,
    _reasoner_to_diffusers_key,
    _write_diffusers_weight_index,
    _write_modular_model_index,
    export_reasoner_audio,
    radar_tensor_shapes,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_FIXTURE = Path(__file__).with_name("tests") / "fixtures" / "published_transformer_keys.json"


def _published_names(snapshot: str) -> list[str]:
    entry = json.loads(_FIXTURE.read_text())[snapshot]
    assert entry["layer_indexes_contiguous"]
    names: list[str] = []
    for template in entry["templates"]:
        if "{n}" in template:
            names.extend(template.replace("{n}", str(n)) for n in range(entry["num_layers"]))
        else:
            names.append(template)
    assert len(names) == entry["num_tensors"], (len(names), entry["num_tensors"])
    return names


@pytest.mark.parametrize("snapshot", ["Cosmos3-Nano@e59a53c2", "Cosmos3-Nano-Transfer-Auto@b8dcc2f7"])
def test_forward_map_inverts_the_route_reverse_map_on_every_published_name(snapshot: str) -> None:
    for published in _published_names(snapshot):
        net_name = _diffusers_to_net_key(published, f"transformer/{snapshot}.safetensors")
        assert net_name is not None and _is_loadable_diffusers_net_key(net_name), published
        assert _network_to_diffusers_key(net_name) == published, (published, net_name)
        # and back once more: the canonical name the route would hold reaches the same published name only.
        assert _diffusers_to_net_key(_network_to_diffusers_key(net_name) or "") == net_name


@pytest.mark.parametrize("snapshot", ["Cosmos3-Nano@e59a53c2", "Cosmos3-Nano-Transfer-Auto@b8dcc2f7"])
def test_forward_map_is_injective_on_the_published_name_set(snapshot: str) -> None:
    net_names = [_diffusers_to_net_key(name, "transformer/x.safetensors") for name in _published_names(snapshot)]
    exported = [_network_to_diffusers_key(name or "") for name in net_names]
    assert len(set(exported)) == len(exported)


def test_names_the_publication_does_not_carry_are_dropped() -> None:
    # The vision tower is published under vision_encoder/, the positional cache is rebuilt, unknown roots stay out.
    assert _network_to_diffusers_key("language_model.visual.blocks.0.attn.qkv.weight") is None
    assert _network_to_diffusers_key("latent_pos_embed.seq") is None
    assert _network_to_diffusers_key("something_else.weight") is None


def test_multiview_rows_of_main_reach_the_published_names() -> None:
    # main b488cd1ae36 (the Transfer-Auto publication); absent at T f29a23915ed.
    assert _network_to_diffusers_key("rig_view_embed.weight") == "rig_view_embed.weight"
    assert _network_to_diffusers_key("lidar2llm.bias") == "lidar_proj_in.bias"
    assert _network_to_diffusers_key("llm2lidar.weight") == "lidar_proj_out.weight"


@pytest.mark.parametrize(
    "network,published",
    [
        ("radar2llm.weight", "radar_proj_in.weight"),
        ("radar2llm.bias", "radar_proj_in.bias"),
        ("llm2radar.weight", "radar_proj_out.weight"),
        ("llm2radar.bias", "radar_proj_out.bias"),
    ],
)
def test_radar_heads_are_published_and_load_back_under_their_network_names(network: str, published: str) -> None:
    assert _network_to_diffusers_key(network) == published
    assert _hf_export_to_diffusers_key("model.net." + network) == published
    assert _diffusers_to_net_key(published, "transformer/a.safetensors") == network
    assert _is_loadable_diffusers_net_key(network)


def test_dcp_and_stage_one_prefixes_reach_the_same_published_name() -> None:
    assert _hf_export_to_diffusers_key("model.net.vae2llm.weight") == "proj_in.weight"
    assert _hf_export_to_diffusers_key("net.time_embedder.mlp.2.bias") == "time_embedder.linear_2.bias"
    assert _hf_export_to_diffusers_key("optimizer.step") is None
    assert _reasoner_to_diffusers_key("model.language_model.layers.3.self_attn.q_proj.weight") == (
        "layers.3.self_attn.to_q.weight"
    )
    assert _reasoner_to_diffusers_key("lm_head.weight") == "lm_head.weight"
    assert _reasoner_to_diffusers_key("model.visual.patch_embed.proj.weight") is None


def test_unknown_time_embedder_member_is_an_error() -> None:
    with pytest.raises(ValueError, match="time_embedder"):
        _network_to_diffusers_key("time_embedder.mlp.1.weight")


def _write_shard(path: Path, tensors: dict[str, tuple[int, ...]]) -> None:
    import torch
    from safetensors.torch import save_file

    save_file(
        {name: torch.zeros(shape, dtype=torch.bfloat16) for name, shape in tensors.items()}, path, {"format": "pt"}
    )


def test_root_index_covers_transformer_and_optional_components(tmp_path: Path) -> None:
    (tmp_path / "transformer").mkdir()
    _write_shard(tmp_path / "transformer" / "diffusion_pytorch_model-00001-of-00002.safetensors", {"a": (2, 2)})
    _write_shard(tmp_path / "transformer" / "diffusion_pytorch_model-00002-of-00002.safetensors", {"b": (3,)})
    _write_diffusers_weight_index(tmp_path)
    index = json.loads((tmp_path / "model.safetensors.index.json").read_text())
    assert index == {
        "metadata": {"total_size": 2 * 2 * 2 + 3 * 2},
        "weight_map": {
            "a": "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
            "b": "transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
        },
    }
    (tmp_path / "vision_encoder").mkdir()
    _write_shard(tmp_path / "vision_encoder" / "model.safetensors", {"blocks.0.w": (1,)})
    _write_diffusers_weight_index(tmp_path)
    index = json.loads((tmp_path / "model.safetensors.index.json").read_text())
    assert index["weight_map"]["blocks.0.w"] == "vision_encoder/model.safetensors"
    assert index["metadata"]["total_size"] == 2 * 2 * 2 + 3 * 2 + 2

    (tmp_path / "reasoner_audio").mkdir()
    _write_shard(tmp_path / "reasoner_audio" / "model.safetensors", {"sound_und_model.projector.weight": (2, 3)})
    _write_diffusers_weight_index(tmp_path)
    index = json.loads((tmp_path / "model.safetensors.index.json").read_text())
    assert index["weight_map"]["sound_und_model.projector.weight"] == "reasoner_audio/model.safetensors"
    assert index["metadata"]["total_size"] == 2 * 2 * 2 + 3 * 2 + 2 + 2 * 3 * 2


def test_duplicate_names_across_shards_are_refused(tmp_path: Path) -> None:
    (tmp_path / "transformer").mkdir()
    _write_shard(tmp_path / "transformer" / "diffusion_pytorch_model-00001-of-00002.safetensors", {"a": (1,)})
    _write_shard(tmp_path / "transformer" / "diffusion_pytorch_model-00002-of-00002.safetensors", {"a": (1,)})
    with pytest.raises(ValueError, match="already in weight map"):
        SafetensorsIndex().update_dir(tmp_path / "transformer", "transformer")


@pytest.mark.parametrize("distilled", [False, True])
def test_modular_index_follows_the_pipeline_index_and_the_scheduler(tmp_path: Path, distilled: bool) -> None:
    (tmp_path / "model_index.json").write_text(
        json.dumps(
            {
                "_class_name": "Cosmos3OmniDiffusersPipeline",
                "_diffusers_version": "0.37.1",
                "scheduler": ["diffusers", "UniPCMultistepScheduler"],
                "transformer": ["diffusers", "Cosmos3OmniTransformer"],
                "sound_tokenizer": [None, None],
            }
        )
    )
    (tmp_path / "scheduler").mkdir()
    scheduler = {"_class_name": "UniPCMultistepScheduler"}
    if distilled:
        scheduler = {
            "_class_name": "FlowMatchEulerDiscreteScheduler",
            "fixed_step_sampler_config": {"t_list": [1.0, 0.5]},
        }
    (tmp_path / "scheduler" / "scheduler_config.json").write_text(json.dumps(scheduler))
    _write_modular_model_index(tmp_path, repo_id="example/Cosmos3-Test")
    modular = json.loads((tmp_path / "modular_model_index.json").read_text())
    assert modular["_class_name"] == ("Cosmos3DistilledModularPipeline" if distilled else "Cosmos3OmniModularPipeline")
    assert modular["_blocks_class_name"] == ("Cosmos3DistilledBlocks" if distilled else "Cosmos3OmniBlocks")
    assert modular["_diffusers_version"] == "0.37.1"
    assert modular["is_distilled"] is distilled
    assert ("distilled_sigmas" in modular) is distilled
    if distilled:
        assert modular["distilled_sigmas"] == [1.0, 0.5]
    assert "sound_tokenizer" not in modular
    assert modular["transformer"] == [
        "diffusers",
        "Cosmos3OmniTransformer",
        {
            "pretrained_model_name_or_path": "example/Cosmos3-Test",
            "subfolder": "transformer",
            "type_hint": ["diffusers", "Cosmos3OmniTransformer"],
            "variant": None,
        },
    ]


# --- the document-derived metadata reproduces the legacy conversion's own outputs ---------------------------------

from cosmos_framework.checkpoint.formats.diffusers_export import (  # noqa: E402
    _resolve_fixed_step_sampler_config,
    derive_transformer_metadata,
    distilled_scheduler,
    document_generation_flags,
    document_tensor_names,
)

_FIXTURES = Path(__file__).with_name("tests") / "fixtures"
_PUBLISHED = {
    "Cosmos3-Nano@e59a53c2": ("Cosmos3-Nano.e59a53c2.config.json", "Cosmos3-Nano.e59a53c2.transformer.config.json"),
    "Cosmos3-Nano-Transfer-Auto@b8dcc2f7": (
        "Cosmos3-Nano-Transfer-Auto.b8dcc2f7.config.json",
        "Cosmos3-Nano-Transfer-Auto.b8dcc2f7.transformer.config.json",
    ),
}


def _published(snapshot: str) -> tuple[dict, dict]:
    root, transformer = _PUBLISHED[snapshot]
    return json.loads((_FIXTURES / root).read_text()), json.loads((_FIXTURES / transformer).read_text())


@pytest.mark.parametrize("snapshot", sorted(_PUBLISHED))
def test_the_published_document_reproduces_the_published_transformer_metadata(snapshot: str) -> None:
    root, transformer = _published(snapshot)
    names = _published_names(snapshot)
    flags = document_generation_flags(root["model"], names)
    assert flags == {"action_gen": transformer["action_gen"], "sound_gen": transformer["sound_gen"]}
    derived = derive_transformer_metadata(transformer, root["model"], **flags)
    assert derived == transformer, {
        k: (derived.get(k), transformer.get(k)) for k in transformer if derived.get(k) != transformer[k]
    }


@pytest.mark.parametrize("snapshot", sorted(_PUBLISHED))
def test_the_published_document_reproduces_the_published_tensor_set(snapshot: str) -> None:
    root, transformer = _published(snapshot)
    names = _published_names(snapshot)
    flags = document_generation_flags(root["model"], names)
    assert document_tensor_names(names, root["model"], **flags) == frozenset(names)


def test_disabling_the_generation_pathways_removes_their_tensors_and_metadata() -> None:
    root, transformer = _published("Cosmos3-Nano@e59a53c2")
    names = _published_names("Cosmos3-Nano@e59a53c2")
    document = json.loads(json.dumps(root["model"]))
    document["config"].update(
        {"action_gen": False, "sound_gen": False, "sound_dim": None, "video_temporal_causal": True}
    )
    # the student's weights carry no action / sound tensors: the flags follow the config
    student_names = [
        n
        for n in names
        if not (n.startswith(("action_proj_", "audio_proj_")) or n in ("action_modality_embed", "audio_modality_embed"))
    ]
    assert len(student_names) == len(names) - 10
    flags = document_generation_flags(document, student_names)
    assert flags == {"action_gen": False, "sound_gen": False}
    assert document_tensor_names(names, document, **flags) == frozenset(student_names)
    derived = derive_transformer_metadata(transformer, document, **flags)
    assert derived["action_gen"] is False and derived["sound_gen"] is False and derived["sound_dim"] is None
    assert derived["video_temporal_causal"] is True and derived["hidden_size"] == transformer["hidden_size"]
    # weights win over the flag, as in the legacy conversion
    assert document_generation_flags(document, names) == {"action_gen": True, "sound_gen": True}


def test_a_document_enabling_lidar_over_a_base_without_lidar_is_refused() -> None:
    root, _ = _published("Cosmos3-Nano@e59a53c2")
    document = json.loads(json.dumps(root["model"]))
    document["config"]["lidar_state_ch"] = 128
    with pytest.raises(ValueError, match="LiDAR"):
        document_tensor_names(_published_names("Cosmos3-Nano@e59a53c2"), document, action_gen=True, sound_gen=True)


def test_the_fixed_step_schedule_is_resolved_as_the_legacy_conversion_does() -> None:
    assert _resolve_fixed_step_sampler_config({"fixed_step_sampler_config": None}) is None
    resolved = _resolve_fixed_step_sampler_config(
        {
            "fixed_step_sampler_config": {"t_list": [1.0, 0.5, 0.0]},
            "rectified_flow_inference_config": {"num_train_timesteps": 500},
        }
    )
    assert resolved == {"t_list": [1.0, 0.5], "sample_type": "sde", "num_train_timesteps": 500}
    with pytest.raises(ValueError, match="sample_type"):
        _resolve_fixed_step_sampler_config({"fixed_step_sampler_config": {"t_list": [1.0], "sample_type": "pde"}})
    root, _ = _published("Cosmos3-Nano@e59a53c2")
    assert distilled_scheduler(root["model"]) is None
    scheduler = distilled_scheduler(
        {"config": {"fixed_step_sampler_config": {"t_list": [1.0, 0.5], "sample_type": "ode"}}}
    )
    assert type(scheduler).__name__ == "FlowMatchEulerDiscreteScheduler"
    assert scheduler.config.stochastic_sampling is False and scheduler.config.num_train_timesteps == 1000
    assert scheduler.config.fixed_step_sampler_config == {"t_list": [1.0, 0.5], "sample_type": "ode"}
    assert scheduler.config.fixed_step_requires_explicit_sigmas is True


def test_export_reasoner_audio_extracts_only_audio_weights(tmp_path: Path) -> None:
    """Preserve audio tensors and config while excluding language weights."""
    source, output = tmp_path / "reasoner", tmp_path / "output"
    source.mkdir()
    audio_config = {"token_ids": [11, 12, 13], "config": {"encoder_output_mode": "pre_projection"}}
    (source / "config.json").write_text(json.dumps({"cosmos_audio": audio_config}))
    audio = {
        "sound_und_model.encoder.encoder.conv_out.weight": torch.arange(16).reshape(4, 4).to(torch.bfloat16),
        "sound_und_model.projector.linear_fc1.weight": torch.ones(4, 4, dtype=torch.bfloat16),
    }
    save_file({**audio, "model.language_model.norm.weight": torch.ones(4)}, source / "model.safetensors")

    assert export_reasoner_audio(source, output) == audio_config
    component = output / REASONER_AUDIO_SUBFOLDER
    assert json.loads((component / "config.json").read_text()) == audio_config
    exported = load_file(component / "model.safetensors", device="cpu")
    assert set(exported) == set(audio)
    for name, expected in audio.items():
        assert exported[name].dtype == expected.dtype
        assert torch.equal(exported[name], expected)


def test_radar_heads_are_sized_by_the_network_constructor() -> None:
    """GTC Berlin Nano + front radar (DiT 36k DCP): radar2llm [4096, 512], llm2radar [512, 4096] -- 128 channels, patch 2x2."""
    root, _ = _published("Cosmos3-Nano-Transfer-Auto@b8dcc2f7")
    document = json.loads(json.dumps(root["model"]))
    base = {"proj_in.weight": (4096, 192), "proj_in.bias": (4096,)}
    assert radar_tensor_shapes(document, base) == {}
    document["config"]["radar_state_ch"] = 128
    assert radar_tensor_shapes(document, base) == {
        "radar_proj_in.weight": (4096, 512),
        "radar_proj_in.bias": (4096,),
        "radar_proj_out.weight": (512, 4096),
        "radar_proj_out.bias": (512,),
    }
    # an explicit radar patch and a base without input biases
    document["config"]["diffusion_expert_config"]["radar_patch_spatial_hw"] = [1, 4]
    assert radar_tensor_shapes(document, {"proj_in.weight": (8, 3)}) == {
        "radar_proj_in.weight": (8, 512),
        "radar_proj_out.weight": (512, 8),
        "radar_proj_out.bias": (512,),
    }
    with pytest.raises(ValueError, match="proj_in.weight"):
        radar_tensor_shapes(document, {})


def test_a_surround_radar_document_adds_the_sensor_embedding_to_the_expected_shapes() -> None:
    """Surround radar (front + 4 corners): radar_sensor_embed [5, hidden] joins the heads; front-only documents
    (0 / unset slots) are unchanged, and slots without the radar stream or of the wrong type are refused."""
    root, _ = _published("Cosmos3-Nano-Transfer-Auto@b8dcc2f7")
    document = json.loads(json.dumps(root["model"]))
    document["config"]["radar_state_ch"] = 128
    base = {"proj_in.weight": (4096, 192), "proj_in.bias": (4096,)}
    front = radar_tensor_shapes(document, base)
    assert "radar_sensor_embed.weight" not in front
    document["config"]["radar_sensor_embedding_slots"] = 0
    assert radar_tensor_shapes(document, base) == front
    document["config"]["radar_sensor_embedding_slots"] = 5
    assert radar_tensor_shapes(document, base) == {**front, "radar_sensor_embed.weight": (5, 4096)}
    document["config"]["radar_sensor_embedding_slots"] = 5.0  # integral float, as the inference reader accepts
    assert radar_tensor_shapes(document, base) == {**front, "radar_sensor_embed.weight": (5, 4096)}
    for bad in (-1, 2.5, True, "5"):
        document["config"]["radar_sensor_embedding_slots"] = bad
        with pytest.raises(ValueError, match="radar_sensor_embedding_slots"):
            radar_tensor_shapes(document, base)
    document["config"]["radar_sensor_embedding_slots"] = 5
    document["config"]["radar_state_ch"] = None
    with pytest.raises(ValueError, match="needs the radar stream"):
        radar_tensor_shapes(document, base)


def test_the_sensor_embedding_of_a_surround_export_keeps_its_name_in_every_map() -> None:
    """``radar_sensor_embed.weight`` is published under its network name by both export maps and read back by the
    loader's reverse map; ``radar_tensor_shapes`` declares the same name, so the three agree."""
    name = "radar_sensor_embed.weight"
    assert _network_to_diffusers_key(name) == name
    assert _hf_export_to_diffusers_key("model.net." + name) == name
    assert _hf_export_to_diffusers_key("net." + name) == name
    for prefix in ("", "transformer.", "model.net."):
        assert _diffusers_to_net_key(prefix + name, "transformer/a.safetensors") == name
    assert _is_loadable_diffusers_net_key(name)
    assert _diffusers_to_net_key(name, "vae/a.safetensors") is None  # not a model tensor under another component


def test_a_network_with_radar_sensor_slots_round_trips_through_the_published_names(tmp_path: Path) -> None:
    """A real Cosmos3 network with radar heads and a 5-slot ``radar_sensor_embed`` (the surround network's per-sensor
    embedding, attached under its network name) is exported by the real name map and loaded back by the strict loader:
    nothing is dropped, nothing is missing, every tensor is unchanged."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers", reason="Cosmos3 network tests require transformers.")
    from safetensors.torch import save_file

    from cosmos_framework.model.mot.network import Cosmos3VFMNetworkConfig
    from cosmos_framework.model.mot.network_local_projection_test import _IdentityLanguageModel
    from cosmos_framework.runtime.manifests.mot import build_cosmos3_vfm_network

    slots = 5

    def network(seed: int) -> torch.nn.Module:
        torch.manual_seed(seed)
        backbone = _IdentityLanguageModel()
        net = build_cosmos3_vfm_network(
            backbone,
            Cosmos3VFMNetworkConfig(
                vlm_config=backbone.config,
                latent_channel_size=2,
                latent_patch_size=1,
                radar_latent_channel_size=2,
            ),
        )
        net.radar_sensor_embed = torch.nn.Embedding(slots, net.hidden_size)  # [S,D]: front + four corners
        return net

    source, destination = network(1), network(2)
    published = {_network_to_diffusers_key(name): tensor.contiguous() for name, tensor in source.state_dict().items()}
    assert None not in published, "an export map dropped a tensor the network owns"
    assert {name for name in published if "radar" in name} == {
        "radar_proj_in.weight",
        "radar_proj_in.bias",
        "radar_proj_out.weight",
        "radar_proj_out.bias",
        "radar_sensor_embed.weight",
    }
    (tmp_path / "transformer").mkdir()
    save_file(published, tmp_path / "transformer/a.safetensors")
    snapshot = DiffusersSnapshot(tmp_path, {}, {}, {}, dict.fromkeys(published, "transformer/a.safetensors"))
    load_diffusers_weights(destination, snapshot)
    expected = source.state_dict()
    for name, tensor in destination.state_dict().items():
        torch.testing.assert_close(tensor, expected[name], rtol=0, atol=0, msg=name)
