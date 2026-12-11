# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Audio export ABI checks using a small real tokenizer and tensor shapes."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from cosmos_framework.data.reasoner.processors.qwen3_omni_audio_processor import (
    Qwen3OmniAudioProcessor,
)
from cosmos_framework.tools.reasoner.audio_export import (
    AUDIO_ARCHITECTURE,
    extract_audio_features,
    prepare_audio_export,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_serving_audio_frontend_matches_training() -> None:
    waveforms = [np.sin(np.arange(16000, dtype=np.float32) * 0.04), np.zeros(24000, dtype=np.float32)]
    actual = extract_audio_features(waveforms)
    expected = Qwen3OmniAudioProcessor()(waveforms, sampling_rate=16000)
    assert actual.keys() == expected.keys()
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)


def test_audio_export_preserves_backbone_and_registers_audio_tokens(tmp_path: Path) -> None:
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]")))
    tokenizer.chat_template = "{% for message in messages %}{% for content in message.content %}{%- if content.type == 'image' %}IMAGE{%- elif content.type == 'video' or 'video' in content %}VIDEO{%- else %}{{ content.text }}{% endif %}{% endfor %}{% endfor %}"
    tokenizer.save_pretrained(tmp_path)
    original = {"model_type": "qwen3_vl_moe", "text_config": {"hidden_size": 4, "vocab_size": 8}}
    (tmp_path / "config.json").write_text(json.dumps(original))
    weights = {
        "sound_und_model.projector.linear_fc1.weight": torch.zeros(8, 1280),  # [P,D]
        "sound_und_model.projector.linear_fc2.weight": torch.zeros(4, 8),  # [H,P]
    }
    prepare_audio_export(tmp_path, weights)
    config = json.loads((tmp_path / "config.json").read_text())
    assert config["text_config"] == original["text_config"]
    assert config["architectures"] == [AUDIO_ARCHITECTURE]
    audio = config["cosmos_audio"]
    assert audio["config"]["encoder_output_mode"] == "pre_projection"
    assert audio["config"]["projection_hidden_size"] == 8
    restored = AutoTokenizer.from_pretrained(tmp_path)
    assert restored.convert_tokens_to_ids(["<audio_start>", "<audio_pad>", "<audio_end>"]) == audio["token_ids"]
    assert len(set(audio["token_ids"])) == 3 and max(audio["token_ids"]) < 8
    assert set(weights) == {
        "sound_und_model.projector.linear_fc1.weight",
        "sound_und_model.projector.linear_fc2.weight",
    }


def test_audio_export_rejects_native_omni_projection(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "qwen3_vl_moe", "text_config": {"hidden_size": 4, "vocab_size": 8}})
    )
    with pytest.raises(ValueError, match="pre-projection"):
        prepare_audio_export(
            tmp_path,
            {
                "sound_und_model.projector.linear_fc1.weight": torch.zeros(8, 2048),  # [P,D]
                "sound_und_model.projector.linear_fc2.weight": torch.zeros(4, 8),  # [H,P]
            },
        )
