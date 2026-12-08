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

"""Tests for the Qwen3-Omni Thinking audio frontend."""

import copy
from contextlib import nullcontext
from types import MethodType
from unittest.mock import patch

import pytest
import torch
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import (
    Qwen3OmniMoeAudioEncoderConfig,
)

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


def test_pre_projection_skips_unused_projection_and_preserves_gradients() -> None:
    """Compare the bypass against the original Linear forward with matched weights."""
    torch.manual_seed(731)
    config = Qwen3OmniAudioConfig(
        encoder_config=_get_tiny_encoder_config(),
        encoder_output_mode="pre_projection",
        projection_hidden_size=24,
        out_hidden_size=10,
    )
    candidate = Qwen3OmniAudioModel(config).train()
    candidate.configure_encoder_trainability(train_encoder=True)
    baseline = copy.deepcopy(candidate)
    native = Qwen3OmniAudioModel(_get_tiny_audio_config())
    state_dict = candidate.state_dict()
    assert "encoder.encoder.proj2.weight" in state_dict
    assert "encoder.encoder.proj2.bias" in state_dict
    assert state_dict.keys() == native.state_dict().keys()
    candidate.load_state_dict(baseline.state_dict(), strict=True)

    input_a = torch.randn(2, 17, 128, requires_grad=True)  # [2,17,128]
    input_b = input_a.detach().clone().requires_grad_(True)  # [2,17,128]
    feature_lengths = torch.tensor([17, 9])  # [2]
    token_lengths = torch.tensor([3, 2])  # [2]
    outputs: list[torch.Tensor] = []
    feature_inputs: list[torch.Tensor] = []
    losses: list[torch.Tensor] = []
    rng_states: list[torch.Tensor] = []
    projection_calls: list[int] = []

    def capture_features(_module: torch.nn.Module, args: tuple[torch.Tensor, ...]) -> None:  # args[0]: [B,T,D]
        feature_inputs.append(args[0].detach().clone())  # [2,3,8]

    for model, features in [(baseline, input_a), (candidate, input_b)]:
        handle = model.projector.register_forward_pre_hook(capture_features)
        projection = model.encoder.encoder.proj2
        assert not any(parameter.requires_grad for parameter in projection.parameters())
        assert not list(projection.buffers())
        torch.manual_seed(991)
        native_projection = (
            patch(
                "cosmos_framework.model.reasoner.qwen3_omni_audio.qwen3_omni_audio."
                "_bypass_unused_native_projection",
                torch.nn.Linear.forward,
            )
            if model is baseline
            else nullcontext()
        )
        with native_projection, patch("torch.nn.functional.linear", wraps=torch.nn.functional.linear) as linear:
            projected, actual_lengths = model(features, feature_lengths, token_lengths)  # [2,3,10], [2]
            loss = projected.square().sum()  # []
            loss.backward()
        handle.remove()
        assert torch.equal(actual_lengths, token_lengths)
        outputs.append(projected.detach().clone())  # [2,3,10]
        losses.append(loss.detach().clone())  # []
        rng_states.append(torch.get_rng_state().clone())  # [rng_state_bytes]
        projection_calls.append(sum(call.args[1] is projection.weight for call in linear.call_args_list))
    assert projection_calls == [1, 0]
    assert torch.equal(feature_inputs[0], feature_inputs[1])
    assert torch.equal(outputs[0], outputs[1])
    assert torch.equal(losses[0], losses[1])
    assert input_a.grad is not None and input_b.grad is not None
    assert torch.equal(input_a.grad, input_b.grad)
    assert torch.equal(rng_states[0], rng_states[1])
    baseline_parameters = dict(baseline.named_parameters())
    candidate_parameters = dict(candidate.named_parameters())
    assert baseline_parameters.keys() == candidate_parameters.keys()
    gradient_count = 0
    for name, parameter in baseline_parameters.items():
        other = candidate_parameters[name]
        assert parameter.requires_grad == other.requires_grad
        actual_grad, expected_grad = other.grad, parameter.grad  # parameter-shaped tensors or None
        if expected_grad is None:
            assert actual_grad is None, name
        else:
            assert actual_grad is not None, name
            assert torch.equal(expected_grad, actual_grad), name
            gradient_count += 1
    assert gradient_count > 0


@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("has_forward_override", [False, True])
def test_pre_projection_restores_shared_encoder_after_call(fail: bool, has_forward_override: bool) -> None:
    encoder = Qwen3OmniThinkingAudioEncoder(_get_tiny_encoder_config(), output_mode="pre_projection").eval()
    if has_forward_override:
        encoder.encoder.proj2.forward = MethodType(torch.nn.Linear.forward, encoder.encoder.proj2)
    native = Qwen3OmniThinkingAudioEncoder(encoder.config, encoder=encoder.encoder).eval()
    features = torch.randn(2, 17, 128)  # [2,17,128]
    feature_lengths = torch.tensor([17, 9])  # [2]
    expected, _ = native(features, feature_lengths)  # [2,3,12], [2]
    original_forward = encoder.encoder.proj2.forward
    original_projection_attributes = vars(encoder.encoder.proj2).copy()
    original_hook_count = len(encoder.encoder.proj1._forward_pre_hooks)

    if fail:
        with patch.object(encoder.encoder.proj1, "forward", side_effect=RuntimeError("projection failed")):
            with pytest.raises(RuntimeError, match="projection failed"):
                encoder(features, feature_lengths)
    else:
        actual, _ = encoder(features, feature_lengths)  # [2,3,8], [2]
        assert actual.shape == (2, 3, 8)

    assert encoder.encoder.proj2.forward == original_forward
    assert vars(encoder.encoder.proj2) == original_projection_attributes
    assert len(encoder.encoder.proj1._forward_pre_hooks) == original_hook_count
    actual_native, _ = native(features, feature_lengths)  # [2,3,12], [2]
    assert torch.equal(actual_native, expected)
    encoder.output_mode = "native"
    switched, _ = encoder(features, feature_lengths)  # [2,3,12], [2]
    assert torch.equal(switched, expected)
