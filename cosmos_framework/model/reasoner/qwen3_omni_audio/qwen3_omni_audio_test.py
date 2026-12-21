# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Tests for the Qwen3-Omni Thinking audio frontend."""

from unittest.mock import patch

import pytest
import torch
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import (
    Qwen3OmniMoeAudioEncoderConfig,
)
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeAudioEncoder

from cosmos_framework.model.reasoner.qwen3_omni_audio.configuration_qwen3_omni_audio import (
    Qwen3OmniAudioConfig,
)
from cosmos_framework.model.reasoner.qwen3_omni_audio.qwen3_omni_audio import (
    Qwen3OmniAudioModel,
    Qwen3OmniThinkingAudioEncoder,
    get_qwen3_omni_audio_output_lengths,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _get_tiny_encoder_config() -> Qwen3OmniMoeAudioEncoderConfig:
    return Qwen3OmniMoeAudioEncoderConfig(
        num_mel_bins=128,
        encoder_layers=1,
        encoder_attention_heads=2,
        encoder_ffn_dim=16,
        d_model=8,
        dropout=0.0,
        attention_dropout=0.0,
        activation_function="gelu",
        activation_dropout=0.0,
        scale_embedding=False,
        initializer_range=0.02,
        max_source_positions=32,
        n_window=50,
        output_dim=12,
        n_window_infer=100,
        conv_chunksize=2,
        downsample_hidden_size=2,
        attn_implementation="eager",
    )


def _get_tiny_audio_config() -> Qwen3OmniAudioConfig:
    return Qwen3OmniAudioConfig(
        encoder_config=_get_tiny_encoder_config(),
        projection_hidden_size=24,
        out_hidden_size=10,
    )


def test_output_length_formula_matches_native_window_boundaries() -> None:
    input_lengths = torch.tensor([1, 7, 8, 9, 99, 100, 101, 107, 108, 109, 199, 200])

    output_lengths = get_qwen3_omni_audio_output_lengths(input_lengths)

    assert torch.equal(output_lengths, torch.tensor([1, 1, 1, 2, 13, 13, 14, 14, 14, 15, 26, 26]))


def test_encoder_packs_and_repads_variable_length_clips() -> None:
    torch.manual_seed(11)
    encoder = Qwen3OmniThinkingAudioEncoder(_get_tiny_encoder_config()).eval()
    features = torch.randn(2, 17, 128)
    feature_lengths = torch.tensor([17, 9])

    with torch.no_grad():
        batched, output_lengths = encoder(features, feature_lengths)
        first, _ = encoder(features[:1], feature_lengths[:1])
        second, _ = encoder(features[1:2, :9], feature_lengths[1:])

    assert batched.shape == (2, 3, 12)
    assert torch.equal(output_lengths, torch.tensor([3, 2]))
    torch.testing.assert_close(batched[0, :3], first[0, :3])
    torch.testing.assert_close(batched[1, :2], second[0, :2])
    assert torch.equal(batched[1, 2], torch.zeros_like(batched[1, 2]))


def test_composed_audio_model_projects_and_backpropagates() -> None:
    model = Qwen3OmniAudioModel(_get_tiny_audio_config()).train()
    features = torch.randn(2, 17, 128, requires_grad=True)
    feature_lengths = torch.tensor([17, 9])
    token_lengths = torch.tensor([3, 2])

    embeddings, output_lengths = model(features, feature_lengths, token_lengths)
    embeddings.sum().backward()

    assert embeddings.shape == (2, 3, 10)
    assert torch.equal(output_lengths, token_lengths)
    assert features.grad is not None
    assert model.projector.linear_fc2.weight.grad is not None


def test_encoder_state_dict_matches_standalone_artifact_namespace() -> None:
    state_dict = Qwen3OmniThinkingAudioEncoder(_get_tiny_encoder_config()).state_dict()

    assert state_dict
    assert all(name.startswith("encoder.") for name in state_dict)
    assert "encoder.positional_embedding.positional_embedding" not in state_dict


def test_meta_materialization_rebuilds_positions_and_projector() -> None:
    reference = Qwen3OmniAudioModel(_get_tiny_audio_config())
    reference_positions = reference.encoder.encoder.positional_embedding.positional_embedding.clone()
    with torch.device("meta"):
        model = Qwen3OmniAudioModel(_get_tiny_audio_config())
    model.to_empty(device="cpu")

    model.init_weights(buffer_device=torch.device("cpu"))

    positions = model.encoder.encoder.positional_embedding.positional_embedding
    assert torch.equal(positions, reference_positions)
    assert "encoder.encoder.positional_embedding.positional_embedding" not in model.state_dict()
    assert torch.equal(model.projector.norm.weight, torch.ones_like(model.projector.norm.weight))
    assert torch.equal(model.projector.norm.bias, torch.zeros_like(model.projector.norm.bias))
    assert torch.isfinite(model.projector.linear_fc1.weight).all()
    assert torch.isfinite(model.projector.linear_fc1.bias).all()
    assert torch.isfinite(model.projector.linear_fc2.weight).all()
    assert torch.isfinite(model.projector.linear_fc2.bias).all()


def _stock_encode(
    encoder: Qwen3OmniMoeAudioEncoder,
    features: torch.Tensor,  # [B,T,128]
    lengths: list[int],
) -> tuple[torch.Tensor, torch.Tensor]:  # [N,d_model], [N,output_dim]
    """Run the stock transformers forward on packed log-mels, as the wrapper called it before.

    Returns the native projection's input and the native output.
    """
    packed = torch.cat([features[index, :length].transpose(0, 1) for index, length in enumerate(lengths)], dim=1)
    projection_inputs: list[torch.Tensor] = []

    def capture(_module: torch.nn.Module, args: tuple[torch.Tensor, ...]) -> None:  # args[0]: [N,d_model]
        projection_inputs.append(args[0])

    handle = encoder.proj1.register_forward_pre_hook(capture)
    try:
        native = encoder(input_features=packed.contiguous(), feature_lens=torch.tensor(lengths)).last_hidden_state
    finally:
        handle.remove()
    return projection_inputs[0], native


@pytest.mark.parametrize("output_mode", ["native", "pre_projection"])
@pytest.mark.parametrize(
    "lengths",
    [
        [17, 9],  # one short chunk per clip
        [100, 1, 250],  # a full chunk, a one-frame clip, and full chunks plus a tail
        [399, 100, 101, 7],  # several attention windows in one clip
        [850],  # several convolution splits and two full attention windows
    ],
)
def test_encoder_matches_stock_transformers_forward(output_mode: str, lengths: list[int]) -> None:
    """Outputs, attention windows and gradients equal those of the stock forward exactly."""
    torch.manual_seed(2027)
    config = _get_tiny_encoder_config()
    config.n_window_infer = 400  # attention windows of four 100-frame chunks
    wrapper = Qwen3OmniThinkingAudioEncoder(config, output_mode=output_mode).train()
    encoder = wrapper.encoder
    features = torch.randn(len(lengths), max(lengths) + 3, 128)  # [B,T,128]
    expected_input = features.clone().requires_grad_(True)  # [B,T,128]
    actual_input = features.clone().requires_grad_(True)  # [B,T,128]
    windows: list[torch.Tensor] = []

    def capture_windows(_module: torch.nn.Module, args: tuple[torch.Tensor, ...]) -> None:  # args[1]: [S+1]
        windows.append(args[1])

    handle = encoder.layers[0].register_forward_pre_hook(capture_windows)
    projection_input, native = _stock_encode(encoder, expected_input, lengths)  # [N,d_model], [N,output_dim]
    clip_tokens = get_qwen3_omni_audio_output_lengths(torch.tensor(lengths))  # [B]
    expected = torch.nn.utils.rnn.pad_sequence(
        list((projection_input if output_mode == "pre_projection" else native).split(clip_tokens.tolist())),
        batch_first=True,
    )  # [B,T',D]
    weights = torch.randn_like(expected)  # [B,T',D]
    (expected * weights).sum().backward()
    expected_grads = {name: param.grad.clone() for name, param in encoder.named_parameters() if param.grad is not None}
    encoder.zero_grad(set_to_none=True)

    with patch.object(encoder.proj1, "forward", wraps=encoder.proj1.forward) as projection:
        actual, output_lengths = wrapper(actual_input, torch.tensor(lengths))  # [B,T',D], [B]
    (actual * weights).sum().backward()
    handle.remove()

    assert projection.call_count == (0 if output_mode == "pre_projection" else 1)
    assert torch.equal(output_lengths, clip_tokens)
    assert torch.equal(actual, expected)
    assert len(windows) == 2 and torch.equal(windows[1], windows[0])
    assert actual_input.grad is not None and expected_input.grad is not None
    assert torch.equal(actual_input.grad, expected_input.grad)
    actual_grads = {name: param.grad for name, param in encoder.named_parameters() if param.grad is not None}
    assert actual_grads.keys() == expected_grads.keys()
    for name, grad in expected_grads.items():
        assert torch.equal(actual_grads[name], grad), name


@pytest.mark.parametrize("lengths", [[17, 0], [18, 9], [17]])
def test_encoder_rejects_lengths_outside_the_padded_input(lengths: list[int]) -> None:
    encoder = Qwen3OmniThinkingAudioEncoder(_get_tiny_encoder_config())

    with pytest.raises(ValueError, match="audio lengths"):
        encoder(torch.randn(2, 17, 128), torch.tensor(lengths))


def test_composed_audio_model_rejects_mismatched_token_lengths_before_encoding() -> None:
    model = Qwen3OmniAudioModel(_get_tiny_audio_config())

    with patch.object(model.encoder, "forward") as encoder_forward:
        with pytest.raises(ValueError, match=r"processor=\[3, 3\], encoder=\[3, 2\]"):
            model(torch.randn(2, 17, 128), torch.tensor([17, 9]), torch.tensor([3, 3]))
    encoder_forward.assert_not_called()
