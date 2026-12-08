# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Export metadata for the Run5 Qwen3-VL MoE + Qwen3-Omni audio adapter."""

import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, WhisperFeatureExtractor

from cosmos_framework.model.reasoner.qwen3_omni_audio.configuration_qwen3_omni_audio import (
    Qwen3OmniAudioConfig,
)
from cosmos_framework.model.reasoner.qwen3_omni_audio.qwen3_omni_audio import (
    get_qwen3_omni_audio_output_lengths,
)
from cosmos_framework.tools.reasoner.audio_code_export import package_audio_code

AUDIO_ARCHITECTURE: str = "CosmosQwen3VLMoeAudioForConditionalGeneration"
AUDIO_TOKENS: tuple[str, str, str] = ("<audio_start>", "<audio_pad>", "<audio_end>")


def extract_audio_features(audios: list[np.ndarray]) -> dict[str, torch.Tensor]:
    """Match the training frontend without importing training processor registries."""
    frontend = WhisperFeatureExtractor(
        feature_size=128,
        sampling_rate=16000,
        hop_length=160,
        chunk_length=300,
        n_fft=400,
        padding_value=0.0,
        dither=0.0,
        return_attention_mask=True,
        padding_side="right",
    )
    extracted = frontend(
        audios,
        sampling_rate=16000,
        return_tensors="pt",
        return_attention_mask=True,
        padding=True,
        truncation=False,
    )
    features = torch.as_tensor(extracted["input_features"], dtype=torch.float32)  # [A,128,T]
    mask = torch.as_tensor(extracted["attention_mask"])  # [A,T]
    lengths = mask.sum(dim=1, dtype=torch.long)  # [A]
    return {
        "audio_features": features.transpose(1, 2).contiguous(),  # [A,T,128]
        "audio_feature_lengths": lengths,  # [A]
        "audio_token_lengths": get_qwen3_omni_audio_output_lengths(lengths),  # [A]
    }


def prepare_audio_export(directory: Path, audio_weights: dict[str, torch.Tensor]) -> None:
    """Retain the trained audio branch and reproduce its tokenizer/config ABI.

    This export supports the Run5 pre-projection adapter, not native Omni weights.
    The audio encoder is subsequently loaded strictly by the serving plugin.
    """
    path = directory / "config.json"
    config = json.loads(path.read_text())
    if config.get("model_type") != "qwen3_vl_moe":
        raise ValueError("Audio export requires a Qwen3-VL MoE backbone")
    first = audio_weights["sound_und_model.projector.linear_fc1.weight"]  # [P,1280]
    last = audio_weights["sound_und_model.projector.linear_fc2.weight"]  # [H,P]
    hidden = config["text_config"]["hidden_size"]
    if first.ndim != 2 or last.ndim != 2 or first.shape[1] != 1280 or tuple(last.shape) != (hidden, first.shape[0]):
        raise ValueError("Audio projector does not match the Run5 pre-projection encoder/backbone")
    audio_config = Qwen3OmniAudioConfig(
        projection_hidden_size=first.shape[0],
        out_hidden_size=hidden,
        encoder_output_mode="pre_projection",
    )
    # Training resolves these tokens against the original backbone tokenizer in this order.
    tokenizer = AutoTokenizer.from_pretrained(directory, trust_remote_code=True)
    missing = [token for token in AUDIO_TOKENS if token not in tokenizer.get_vocab()]
    if tokenizer.add_tokens(missing) != len(missing):
        raise ValueError("Tokenizer did not register the required audio tokens")
    token_ids = tokenizer.convert_tokens_to_ids(list(AUDIO_TOKENS))
    vocab_size = config["text_config"]["vocab_size"]
    if len(set(token_ids)) != 3 or any(token_id < 0 or token_id >= vocab_size for token_id in token_ids):
        raise ValueError("Audio tokens exceed the trained embedding table; resizing is unsupported")
    tokenizer.save_pretrained(directory)
    config["architectures"] = [AUDIO_ARCHITECTURE]
    config["cosmos_audio"] = {
        "config": audio_config.to_dict(),
        "token_ids": token_ids,
        "sampling_rate": 16000,
        "layout": "separate_no_timestamps",
    }
    path.write_text(json.dumps(config, indent=2) + "\n")
    package_audio_code(directory)
