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

"""Tests for standalone Parakeet raw-audio preprocessing and feature extraction."""

import os

import numpy as np
import pytest
import torch
from transformers import ParakeetEncoderConfig

from cosmos_framework.checkpoint.formats.huggingface import load_vlm_model
from cosmos_framework.data.reasoner.processors.parakeet_audio_processor import ParakeetAudioProcessor
from cosmos_framework.model.reasoner.parakeet.configuration_parakeet import ParakeetAudioConfig
from cosmos_framework.model.reasoner.parakeet.parakeet import ParakeetAudioModel


class _FakeFeatureExtractor:
    feature_size: int = 128
    hop_length: int = 160
    sampling_rate: int = 16_000

    def __call__(
        self,
        raw_speech: list[np.ndarray],
        *,
        sampling_rate: int,
        return_tensors: str,
        return_attention_mask: bool,
        padding: str,
    ) -> dict[str, torch.Tensor]:
        assert sampling_rate == self.sampling_rate
        assert return_tensors == "pt"
        assert return_attention_mask
        assert padding == "longest"
        feature_lengths = torch.tensor([waveform.shape[0] // self.hop_length for waveform in raw_speech])
        max_frames = int(feature_lengths.max()) + 1
        frame_indexes = torch.arange(max_frames)
        return {
            "input_features": torch.zeros(len(raw_speech), max_frames, self.feature_size),
            "attention_mask": frame_indexes.unsqueeze(0) < feature_lengths.unsqueeze(1),
        }


@pytest.mark.L0
@pytest.mark.CPU
def test_processor_returns_qwen_style_audio_fields_and_exact_lengths() -> None:
    processor = ParakeetAudioProcessor(feature_extractor=_FakeFeatureExtractor())
    audios = [
        torch.linspace(-0.25, 0.25, 16_000),
        np.linspace(-0.5, 0.5, 8_001, dtype=np.float32),
    ]

    outputs = processor(audios, sampling_rate=16_000)

    assert set(outputs) == {"audio_features", "audio_feature_lengths", "audio_token_lengths"}
    assert outputs["audio_features"].shape == (2, 101, 128)
    assert outputs["audio_features"].dtype == torch.float32
    assert torch.equal(outputs["audio_feature_lengths"], torch.tensor([100, 50]))
    assert torch.equal(outputs["audio_token_lengths"], torch.tensor([13, 7]))


@pytest.mark.L0
@pytest.mark.CPU
def test_processor_uses_transformers_feature_extractor_without_network() -> None:
    processor = ParakeetAudioProcessor()

    outputs = processor(np.zeros(320, dtype=np.float32), sampling_rate=16_000)

    assert outputs["audio_features"].shape == (1, 3, 128)
    assert torch.equal(outputs["audio_feature_lengths"], torch.tensor([2]))
    assert torch.equal(outputs["audio_token_lengths"], torch.tensor([1]))


@pytest.mark.L0
@pytest.mark.CPU
def test_raw_waveform_processor_outputs_feed_tiny_audio_model() -> None:
    processor = ParakeetAudioProcessor()
    encoder_config = ParakeetEncoderConfig(
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=32,
        hidden_act="silu",
        attention_bias=False,
        conv_kernel_size=3,
        convolution_bias=False,
        subsampling_factor=8,
        subsampling_conv_channels=4,
        num_mel_bins=processor.num_mel_bins,
        subsampling_conv_kernel_size=3,
        subsampling_conv_stride=2,
        dropout=0.0,
        dropout_positions=0.0,
        layerdrop=0.0,
        activation_dropout=0.0,
        attention_dropout=0.0,
        max_position_embeddings=128,
        scale_input=False,
    )
    model = ParakeetAudioModel(
        ParakeetAudioConfig(
            encoder_config=encoder_config,
            projection_hidden_size=32,
            out_hidden_size=24,
        )
    ).eval()
    processor_outputs = processor(
        [np.zeros(1_280, dtype=np.float32), torch.zeros(1_600)],
        sampling_rate=16_000,
    )

    with torch.no_grad():
        audio_embeddings, output_lengths = model(**processor_outputs)

    assert audio_embeddings.shape == (2, 2, 24)
    assert torch.equal(processor_outputs["audio_feature_lengths"], torch.tensor([8, 10]))
    assert torch.equal(processor_outputs["audio_token_lengths"], torch.tensor([2, 2]))
    assert [
        len(processor.get_token_timestamps(int(feature_length)))
        for feature_length in processor_outputs["audio_feature_lengths"]
    ] == processor_outputs["audio_token_lengths"].tolist()
    assert torch.equal(
        output_lengths.to(dtype=processor_outputs["audio_token_lengths"].dtype),
        processor_outputs["audio_token_lengths"],
    )


@pytest.mark.L0
@pytest.mark.CPU
def test_processor_rejects_invalid_waveforms() -> None:
    processor = ParakeetAudioProcessor(feature_extractor=_FakeFeatureExtractor())
    invalid_inputs = [
        (torch.zeros(8_000), 8_000, ValueError, "does not resample"),
        (np.zeros((2, 320), dtype=np.float32), 16_000, ValueError, "one-dimensional mono waveform"),
        (np.empty(0, dtype=np.float32), 16_000, ValueError, "at least one sample"),
        (np.zeros(319, dtype=np.float32), 16_000, ValueError, "at least 320 samples"),
        (torch.tensor([0.0, float("nan")]), 16_000, ValueError, "NaN or infinite"),
        (np.ones(320, dtype=np.int16), 16_000, TypeError, "floating-point dtype"),
    ]

    for audio, sampling_rate, error_type, match in invalid_inputs:
        with pytest.raises(error_type, match=match):
            processor(audio, sampling_rate=sampling_rate)


@pytest.mark.L1
@pytest.mark.GPU
def test_real_encoder_checkpoint_extracts_features_from_raw_audio() -> None:
    """Smoke-test the complete standalone frontend against the real artifact."""
    checkpoint_path = os.environ.get("PARAKEET_ENCODER_TEST_CHECKPOINT")
    if checkpoint_path is None:
        pytest.skip("PARAKEET_ENCODER_TEST_CHECKPOINT is not configured")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for the real Parakeet encoder smoke test")

    credentials_path = os.environ.get("PARAKEET_ENCODER_TEST_CREDENTIALS", "")
    processor = ParakeetAudioProcessor()
    processor_outputs = processor(torch.linspace(-0.1, 0.1, 16_000), sampling_rate=16_000)
    model = ParakeetAudioModel(
        ParakeetAudioConfig(
            projection_hidden_size=64,
            out_hidden_size=32,
        )
    ).to(device="cuda", dtype=torch.bfloat16)
    loaded_names = load_vlm_model(
        model=model.encoder,
        checkpoint_path=checkpoint_path,
        credential_path=credentials_path or None,
        parallel_dims=None,
    )
    model.eval()
    cuda_inputs = {name: tensor.cuda() for name, tensor in processor_outputs.items()}
    cuda_inputs["audio_features"] = cuda_inputs["audio_features"].to(torch.bfloat16)

    with torch.no_grad():
        features, output_lengths = model(**cuda_inputs)

    assert len(loaded_names) == len(model.encoder.state_dict())
    assert features.shape == (1, int(output_lengths.max()), 32)
    assert torch.equal(output_lengths, cuda_inputs["audio_token_lengths"].to(output_lengths.dtype))
    assert torch.isfinite(features).all()
