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

"""Published family construction and processor dispatch without legacy configs."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from cosmos_framework.inference.config.hf import pipeline_config_from_hf
from cosmos_framework.inference.loading.families import (
    load_snapshot_processor,
    tokenize_snapshot_caption,
)
from cosmos_framework.runtime.manifests.mot_hf import (
    build_mot_network,
    normalize_published_architecture,
    published_model_family,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _metadata(edge: bool = False) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    text = {
        "model_type": "cosmos3_edge_text" if edge else "qwen3_vl_text",
        "vocab_size": 32,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
    }
    source = {
        "model_type": "cosmos3_edge" if edge else "cosmos3_omni",
        "text_config": text,
        "vision_config": {},
        "tie_word_embeddings": False,
        "model": {"_target_": "invalid.training.Trainer"},
    }
    architecture = {
        "model_type": "qwen3_vl_text",
        "latent_channel": 2,
        "latent_patch_size": 2,
        "qk_norm_for_text": not edge,
        "qk_norm_for_diffusion": True,
        "use_moe": True,
        "enable_fps_modulation": True,
        "base_fps": 24,
        "action_gen": False,
        "sound_gen": False,
        "max_action_dim": 64,
        "num_embodiment_domains": 32,
        "sound_dim": None,
        "sound_latent_fps": 25,
        "joint_attn_implementation": "two_way",
        "timestep_scale": 0.001,
        "temporal_compression_factor_sound": 1,
        "video_temporal_causal": False,
    }
    if edge:
        text.update(
            dtype="bfloat16",
            hidden_act="relu2",
            rms_norm_eps=0.00002,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [1, 1, 2]},
        )
        for key in (
            "model_type",
            "qk_norm_for_diffusion",
            "use_moe",
            "max_action_dim",
            "joint_attn_implementation",
            "temporal_compression_factor_sound",
            "video_temporal_causal",
        ):
            architecture.pop(key)
        architecture.update(backbone_type="cosmos3_edge_nemotron_dense", action_dim=64, use_und_k_norm_for_gen=True)
    else:
        text["rope_scaling"] = {"rope_type": "default", "mrope_section": [1, 1, 2]}
    return source, architecture, {"scale_factor_spatial": 16, "scale_factor_temporal": 4}


@pytest.mark.parametrize("edge", [False, True])
def test_normalization_preserves_published_inputs(edge: bool) -> None:
    source, architecture, _ = _metadata(edge)
    before = copy.deepcopy((source, architecture))
    normalized = normalize_published_architecture(source, architecture)
    assert (source, architecture) == before
    assert normalized is not architecture
    assert normalized["max_action_dim"] == 64
    assert normalized["qk_norm_for_diffusion"] is True
    assert normalized["use_moe"] is True
    assert normalized["video_temporal_causal"] is False
    if not edge:
        assert normalized == architecture
    else:
        assert normalized["dtype"] == "bfloat16"


@pytest.mark.parametrize("declaration", ["backbone_type", "model_type"])
def test_unknown_transformer_architecture_is_rejected(declaration: str) -> None:
    source, architecture, _ = _metadata()
    architecture[declaration] = "unsupported_architecture"
    with pytest.raises(ValueError, match="Unsupported published architecture"):
        published_model_family(source, architecture)


def test_cross_family_and_moe_declarations_are_rejected() -> None:
    source, architecture, _ = _metadata(True)
    architecture["model_type"] = "qwen3_vl_text"
    with pytest.raises(ValueError, match="conflicting"):
        published_model_family(source, architecture)
    source, architecture, _ = _metadata()
    source["text_config"]["model_type"] = "qwen3_vl_moe_text"
    with pytest.raises(ValueError, match="Unsupported published architecture"):
        published_model_family(source, architecture)
    with pytest.raises(ValueError, match="Missing"):
        published_model_family({}, {})


def test_conflicting_action_geometry_is_rejected() -> None:
    source, architecture, _ = _metadata(True)
    architecture["max_action_dim"] = 128
    with pytest.raises(ValueError, match="action_dim"):
        normalize_published_architecture(source, architecture)


@pytest.mark.parametrize("edge", [False, True])
def test_published_metadata_constructs_canonical_family_on_meta(edge: bool) -> None:
    import torch

    source, architecture, vae = _metadata(edge)
    before = copy.deepcopy((source, architecture, vae))
    network = build_mot_network(pipeline_config_from_hf(source, architecture, vae, precision="bfloat16"))
    assert type(network.language_model).__name__ == (
        "Nemotron3DenseVLTextForCausalLM" if edge else "Qwen3VLTextForCausalLM"
    )
    assert (source, architecture, vae) == before
    assert not network.training
    assert all(not parameter.requires_grad and parameter.device.type == "meta" for parameter in network.parameters())
    assert network.language_model.model.embed_tokens.weight.shape == (32, 16)
    assert network.language_model.model.embed_tokens.weight.dtype == torch.bfloat16
    assert callable(network.language_model.generate_reasoner_text)
    if edge:
        config = network.language_model.config
        assert config.num_hidden_layers == 1
        assert config.mlp_hidden_act == "relu2"
        assert config.layer_norm_epsilon == 0.00002
        assert config.rope_theta == 10000.0
        assert config.mrope_section == [1, 1, 2]
        assert "language_model.model.layers.0.self_attn.k_norm_und_for_gen.weight" in network.state_dict()
        assert callable(network.language_model._ensure_vision_tower)
    else:
        assert "language_model.model.layers.0.self_attn.k_norm_und_for_gen.weight" not in network.state_dict()


def test_edge_visual_construction_defers_native_tower_loading() -> None:
    source, architecture, vae = _metadata(True)
    network = build_mot_network(pipeline_config_from_hf(source, architecture, vae, include_visual=True))
    assert getattr(network.language_model, "visual", None) is None
    assert callable(network.language_model._ensure_vision_tower)


@pytest.mark.parametrize("edge", [False, True])
def test_generation_tokenizer_uses_snapshot_template_without_visual_processor(tmp_path: Path, edge: bool) -> None:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    family = "nemotron" if edge else "qwen3_vl"
    raw = Tokenizer(WordLevel({"[UNK]": 0, "native": 1, "dense": 2, "caption": 3}, unk_token="[UNK]"))
    raw.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]")
    tokenizer.chat_template = ("native " if edge else "dense ") + "{{ messages[-1]['content'] }}"
    tokenizer.save_pretrained(tmp_path / "text_tokenizer")
    source, architecture, _ = _metadata(edge)
    loaded = load_snapshot_processor(tmp_path, source, architecture)
    assert loaded.family == family
    assert loaded.processor is None
    assert loaded.tokenize_caption("caption") == ([1, 3] if edge else [2, 3])
    assert tokenize_snapshot_caption("caption", loaded.tokenizer, family=family) == loaded.tokenize_caption("caption")


def test_published_edge_backend_metadata_loads_native_fast_tokenizer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    tokenizer_path = tmp_path / "text_tokenizer"
    tokenizer_path.mkdir()
    raw = Tokenizer(WordLevel({"<unk>": 0, "<s>": 1, "<|im_end|>": 2, "native": 3, "caption": 4}, unk_token="<unk>"))
    raw.pre_tokenizer = Whitespace()
    raw.save(str(tokenizer_path / "tokenizer.json"))
    # Exact metadata shape published by Edge a9d944e2's text_tokenizer.
    metadata = {
        "add_prefix_space": False,
        "backend": "tokenizers",
        "bos_token": "<s>",
        "clean_up_tokenization_spaces": False,
        "eos_token": "<|im_end|>",
        "is_local": True,
        "local_files_only": False,
        "model_input_names": ["input_ids", "attention_mask"],
        "model_max_length": 262144,
        "pad_token": "<|im_end|>",
        "tokenizer_class": "TokenizersBackend",
        "unk_token": "<unk>",
    }
    config_path = tokenizer_path / "tokenizer_config.json"
    config_path.write_text(json.dumps(metadata), encoding="utf-8")
    (tokenizer_path / "chat_template.jinja").write_text("native {{ messages[-1]['content'] }}", encoding="utf-8")
    original_files = {path.name: path.read_bytes() for path in tokenizer_path.iterdir()}

    def reject_auto(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("TokenizersBackend must bypass the Transformers 4 auto-class lookup.")

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", reject_auto)
    source, architecture, _ = _metadata(True)
    loaded = load_snapshot_processor(tmp_path, source, architecture)
    assert type(loaded.tokenizer) is PreTrainedTokenizerFast
    assert loaded.tokenize_caption("caption") == [3, 4]
    assert loaded.tokenizer.eos_token_id == 2
    assert loaded.tokenizer.model_max_length == 262144
    assert {path.name: path.read_bytes() for path in tokenizer_path.iterdir()} == original_files


def test_unknown_tokenizer_class_does_not_fall_back_to_generic_backend(tmp_path: Path) -> None:
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "UnsupportedTokenizerClass"}), encoding="utf-8"
    )
    source, architecture, _ = _metadata(True)
    with pytest.raises(ValueError, match="UnsupportedTokenizerClass"):
        load_snapshot_processor(tmp_path, source, architecture)


@pytest.mark.parametrize("edge", [False, True])
def test_visual_processor_selection_uses_canonical_native_class(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, edge: bool
) -> None:
    from types import SimpleNamespace

    from transformers import Qwen3VLProcessor

    from cosmos_framework.data.reasoner.processors import cosmos3_edge_processing

    calls = []
    expected = SimpleNamespace(tokenizer=object())

    def load_edge(path: str) -> Any:
        calls.append(("edge", path))
        return expected

    def load_qwen(path: Path, **kwargs: Any) -> Any:
        assert kwargs == {"local_files_only": True, "trust_remote_code": False}
        calls.append(("qwen", str(path)))
        return expected

    monkeypatch.setattr(cosmos3_edge_processing, "build_cosmos3_edge_processor", load_edge)
    monkeypatch.setattr(Qwen3VLProcessor, "from_pretrained", load_qwen)
    source, architecture, _ = _metadata(edge)
    loaded = load_snapshot_processor(tmp_path, source, architecture, include_visual=True)
    assert loaded.processor is expected
    assert loaded.tokenizer is expected.tokenizer
    assert calls == [("edge" if edge else "qwen", str(tmp_path))]
