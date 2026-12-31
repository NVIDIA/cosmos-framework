# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1


from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY, MagicMock, patch

import pytest
import torch
import torch.nn as nn
import yaml
from omegaconf import OmegaConf

from cosmos_framework.configs.base.defaults.parallelism import ParallelismConfig
from cosmos_framework.configs.base.defaults.reasoner_policy import PolicyConfig, VLMModelConfig
from cosmos_framework.configs.base.defaults.sound_understanding import SoundUnderstandingConfig
from cosmos_framework.configs.core.config import CheckpointConfig
from cosmos_framework.data.reasoner.processors.audio_utils import (
    EDGE_REASONER_MODEL_NAME,
    EDGE_RESERVED_AUDIO_TOKENS,
)
from cosmos_framework.model.reasoner.parakeet.parakeet import ParakeetAudioModel
from cosmos_framework.model.reasoner.qwen3_omni_audio.configuration_qwen3_omni_audio import (
    get_qwen3_omni_thinking_audio_encoder_config,
)
from cosmos_framework.model.reasoner.qwen3_omni_audio.qwen3_omni_audio import Qwen3OmniAudioModel
from cosmos_framework.model.reasoner.qwen3_vl.qwen3_vl import Qwen3VLVisionModel
from cosmos_framework.runtime.manifests import reasoner as reasoner_manifest
from cosmos_framework.runtime.manifests.reasoner import build_hf_model
from cosmos_framework.runtime.serialization import from_yaml, to_dict


class _TinyConditionalModel(nn.Module):
    def __init__(self, config: SimpleNamespace, *, vocab_size: int = 32, hidden_size: int = 7) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed_tokens


class _EdgeTokenizer:
    unk_token_id = None

    def __init__(self) -> None:
        self.vocabulary = dict(zip(EDGE_RESERVED_AUDIO_TOKENS, (23, 24, 25), strict=True))

    def get_vocab(self) -> dict[str, int]:
        return dict(self.vocabulary)

    def convert_tokens_to_ids(self, token: str) -> int | None:
        return self.vocabulary.get(token)

    def add_tokens(self, new_tokens: list[str]) -> int:
        raise AssertionError(f"Edge must reuse reserved tokens, not add {new_tokens}")


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("audio_encoder_type", "expected_audio_model_type"),
    [
        ("parakeet", ParakeetAudioModel),
        ("qwen3_omni_thinking", Qwen3OmniAudioModel),
    ],
    ids=["parakeet", "qwen3-omni"],
)
def test_constructor_attaches_audio_to_raw_reasoner_and_derives_hidden_size(
    monkeypatch: pytest.MonkeyPatch,
    audio_encoder_type: str,
    expected_audio_model_type: type[nn.Module],
) -> None:
    hf_config = SimpleNamespace(
        model_type="nemotron_siglip2",
        vision_config=object(),
        auto_map={},
        tie_word_embeddings=False,
    )
    raw_model = None

    def build_raw_model(*args: object, **kwargs: object) -> _TinyConditionalModel:
        nonlocal raw_model
        del args, kwargs
        raw_model = _TinyConditionalModel(hf_config)
        return raw_model

    patch_calls = []

    def record_audio_patch(
        model: nn.Module,
        *,
        audio_token_id: int,
        model_type: str,
        trainable_token_ids: tuple[int, ...] | None = None,
    ) -> None:
        patch_calls.append((model, audio_token_id, model_type, trainable_token_ids))

    monkeypatch.setattr(
        "cosmos_framework.runtime.manifests.reasoner.AutoConfig.from_pretrained",
        lambda *args, **kwargs: hf_config,
    )
    monkeypatch.setattr(
        "cosmos_framework.runtime.manifests.reasoner.AutoModelForImageTextToText.from_config",
        build_raw_model,
    )
    monkeypatch.setattr(
        "cosmos_framework.runtime.manifests.reasoner.AutoTokenizer.from_pretrained",
        lambda *args, **kwargs: _EdgeTokenizer(),
    )
    monkeypatch.setattr(
        "cosmos_framework.runtime.manifests.reasoner.patch_reasoner_audio_forward",
        record_audio_patch,
    )
    if audio_encoder_type == "qwen3_omni_thinking":
        eager_encoder_config = get_qwen3_omni_thinking_audio_encoder_config()
        eager_encoder_config._attn_implementation = "eager"
        monkeypatch.setattr(
            "cosmos_framework.model.reasoner.qwen3_omni_audio."
            "configuration_qwen3_omni_audio.get_qwen3_omni_thinking_audio_encoder_config",
            lambda: eager_encoder_config,
        )

    wrapper = build_hf_model(
        model_name_or_path="/local/cache/without-model-identity",
        configured_model_name_or_path=EDGE_REASONER_MODEL_NAME,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        sound_und=True,
        sound_und_config=SoundUnderstandingConfig(
            audio_encoder_type=audio_encoder_type,
            encoder_checkpoint_enabled=True,
            encoder_checkpoint_path="unused-in-constructor",
        ),
    )

    assert raw_model is wrapper.model
    assert isinstance(raw_model.sound_und_model, expected_audio_model_type)
    assert raw_model.sound_und_model.projector.out_hidden_size == 7
    assert not any(parameter.requires_grad for parameter in raw_model.sound_und_model.encoder.parameters())
    assert all(parameter.requires_grad for parameter in raw_model.sound_und_model.projector.parameters())
    assert next(raw_model.sound_und_model.projector.parameters()).device.type == "meta"
    assert next(raw_model.sound_und_model.projector.parameters()).dtype == torch.bfloat16
    assert wrapper.sound_und_token_id == 24
    assert patch_calls == [(raw_model, 24, "nemotron_siglip2", None)]


class _MeshBuilt(Exception):
    """Stops ``_init_vlm`` once it has chosen the mesh degrees."""


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("saved_degrees", "expected"),
    [({}, (-1, 1)), ({"expert_data_parallel_shard_degree": 2, "expert_data_parallel_replicate_degree": 2}, (2, 2))],
    ids=["saved_before_the_fields", "explicit"],
)
def test_saved_parallelism_without_expert_degrees_builds_the_mesh(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, saved_degrees: dict[str, int], expected: tuple[int, int]
) -> None:
    """A struct config saved before the expert data-parallel degrees existed falls back to their defaults."""
    saved = to_dict(ParallelismConfig())
    for key in ("expert_data_parallel_shard_degree", "expert_data_parallel_replicate_degree"):
        del saved[key]
    parallelism = OmegaConf.create({**saved, **saved_degrees})
    OmegaConf.set_struct(parallelism, True)
    config = VLMModelConfig(policy=PolicyConfig())
    config.policy.backbone.model_name = str(tmp_path)
    monkeypatch.setattr(config, "parallelism", parallelism)
    monkeypatch.setattr(reasoner_manifest, "build_hf_model", lambda **kwargs: MagicMock(sound_und=False))

    with patch.object(reasoner_manifest, "ParallelDims", side_effect=_MeshBuilt) as parallel_dims:
        with pytest.raises(_MeshBuilt):
            reasoner_manifest._init_vlm(SimpleNamespace(), config, CheckpointConfig())

    kwargs = parallel_dims.call_args.kwargs
    assert (kwargs["dp_shard_with_ep"], kwargs["dp_replicate_with_ep"]) == expected




@pytest.mark.L0
@pytest.mark.CPU
def test_local_microbatch_loss_accepts_cp2() -> None:
    config = VLMModelConfig(
        parallelism=ParallelismConfig(context_parallel_shard_degree=2),
        policy=PolicyConfig(
            use_weighted_ce=True,
            enable_fused_weighted_ce=True,
            weighted_ce_exponent=0,
            normalize_loss_per_local_microbatch=True,
        ),
    )
    reasoner_manifest.validate_reasoner_fused_loss(config)


@pytest.mark.L0
@pytest.mark.CPU
def test_legacy_microbatch_override_still_controls_loss_validation() -> None:
    # An older policy that enables local normalization must still require fused CE.
    saved = VLMModelConfig(policy=PolicyConfig(production_microbatch_mean=True))
    with pytest.raises(ValueError, match="normalize_loss_per_local_microbatch"):
        reasoner_manifest.validate_reasoner_fused_loss(saved)

    # An old launch command can explicitly turn off the new recipe default.
    saved.policy.normalize_loss_per_local_microbatch = True
    saved.policy.production_microbatch_mean = False
    reasoner_manifest.validate_reasoner_fused_loss(saved)


@pytest.mark.L0
@pytest.mark.CPU
def test_saved_qwen3_vl_moe_fixed_sum_warns(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    warnings: list[str] = []
    monkeypatch.setattr(reasoner_manifest.log, "warning", lambda message, *args, **kwargs: warnings.append(message))

    # A config.yaml saved before the option was removed: the top-level policy is rebuilt as PolicyConfig.
    saved = to_dict(PolicyConfig())
    saved["qwen3_vl_moe_fixed_sum"] = True
    path = tmp_path / "policy.yaml"
    path.write_text(yaml.safe_dump(saved))
    loaded = from_yaml(str(path), clazz=PolicyConfig)
    assert loaded.qwen3_vl_moe_fixed_sum is True
    reasoner_manifest._warn_deprecated_qwen3_vl_moe_fixed_sum(loaded)
    # model.config.policy reaches the pipeline as a plain DictConfig.
    reasoner_manifest._warn_deprecated_qwen3_vl_moe_fixed_sum(OmegaConf.create({"qwen3_vl_moe_fixed_sum": True}))
    assert warnings == [reasoner_manifest._FIXED_SUM_DEPRECATION] * 2

    reasoner_manifest._warn_deprecated_qwen3_vl_moe_fixed_sum(PolicyConfig())
    reasoner_manifest._warn_deprecated_qwen3_vl_moe_fixed_sum(OmegaConf.create({}))
    assert len(warnings) == 2
