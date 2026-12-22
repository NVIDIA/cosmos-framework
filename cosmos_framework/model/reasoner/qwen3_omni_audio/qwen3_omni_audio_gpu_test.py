# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""GPU checks for the Qwen3-Omni Thinking audio frontend with the training attention path."""

from types import MethodType

import pytest
import torch
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeAudioEncoderConfig
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeAudioEncoder

from cosmos_framework.model.reasoner.parallelize import _qwen3_omni_audio_attention_forward
from cosmos_framework.model.reasoner.qwen3_omni_audio.configuration_qwen3_omni_audio import (
    get_qwen3_omni_thinking_audio_encoder_config,
)
from cosmos_framework.model.reasoner.qwen3_omni_audio.qwen3_omni_audio import (
    Qwen3OmniThinkingAudioEncoder,
    get_qwen3_omni_audio_output_lengths,
)

pytestmark = [
    pytest.mark.L1,
    pytest.mark.GPU,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device"),
]

# Rank 0's audio in a traced 16-node step was one 427-chunk clip; the others add a tail and a one-chunk clip.
_LENGTHS = [42650, 1600, 37]


def _released_config(encoder_layers: int) -> Qwen3OmniMoeAudioEncoderConfig:
    """The released audio tower's geometry, with fewer layers."""
    config = get_qwen3_omni_thinking_audio_encoder_config()
    config.encoder_layers = encoder_layers
    return config


def _training_encoder(encoder_layers: int) -> Qwen3OmniThinkingAudioEncoder:
    """Build the pre-projection tower with the FlashAttention forward training installs on compiled layers."""
    pytest.importorskip("flash_attn")
    wrapper = Qwen3OmniThinkingAudioEncoder(_released_config(encoder_layers), output_mode="pre_projection")
    wrapper = wrapper.cuda().train()
    chunk_size = wrapper.config.n_window * 2
    tokens_per_chunk = int(get_qwen3_omni_audio_output_lengths(torch.tensor([chunk_size]))[0])
    for layer in wrapper.encoder.layers:
        attention = layer.self_attn
        attention._cosmos_compile_max_seqlen = tokens_per_chunk * (wrapper.config.n_window_infer // chunk_size)
        attention.forward = MethodType(_qwen3_omni_audio_attention_forward, attention)
    return wrapper


def _stock_pre_projection(
    encoder: Qwen3OmniMoeAudioEncoder,
    features: torch.Tensor,  # [B,T,128]
    lengths: list[int],
) -> torch.Tensor:  # [B,T',d_model]
    """Run the stock transformers forward as the wrapper called it before and repad its projection input."""
    packed = torch.cat([features[index, :length].transpose(0, 1) for index, length in enumerate(lengths)], dim=1)
    projection_inputs: list[torch.Tensor] = []

    def capture(_module: torch.nn.Module, args: tuple[torch.Tensor, ...]) -> None:  # args[0]: [N,d_model]
        projection_inputs.append(args[0])

    handle = encoder.proj1.register_forward_pre_hook(capture)
    try:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            encoder(input_features=packed.contiguous(), feature_lens=torch.tensor(lengths, device=features.device))
    finally:
        handle.remove()
    clip_tokens = get_qwen3_omni_audio_output_lengths(torch.tensor(lengths)).tolist()
    return torch.nn.utils.rnn.pad_sequence(list(projection_inputs[0].split(clip_tokens)), batch_first=True)


def test_encoder_matches_stock_forward_with_flash_attention() -> None:
    """Outputs and gradients equal those of the stock forward exactly under bf16 autocast and FlashAttention."""
    torch.manual_seed(7)
    wrapper = _training_encoder(encoder_layers=2)
    features = torch.randn(len(_LENGTHS), max(_LENGTHS), 128, device="cuda")  # [B,T,128]

    expected = _stock_pre_projection(wrapper.encoder, features, _LENGTHS)  # [B,T',d_model]
    weights = torch.randn_like(expected)  # [B,T',d_model]
    (expected.float() * weights).sum().backward()
    expected_grads = {name: p.grad.clone() for name, p in wrapper.named_parameters() if p.grad is not None}
    wrapper.zero_grad(set_to_none=True)

    actual, _ = wrapper(features, torch.tensor(_LENGTHS, device="cuda"))  # [B,T',d_model], [B]
    (actual.float() * weights).sum().backward()

    assert torch.equal(actual, expected)
    actual_grads = {name: p.grad for name, p in wrapper.named_parameters() if p.grad is not None}
    assert actual_grads.keys() == expected_grads.keys() and expected_grads
    for name, grad in expected_grads.items():
        assert torch.equal(actual_grads[name], grad), name


def test_encoder_with_host_lengths_never_waits_for_the_device() -> None:
    """Forward and backward run without a host synchronization once the caller holds the lengths."""
    torch.manual_seed(7)
    wrapper = _training_encoder(encoder_layers=1)
    features = torch.randn(len(_LENGTHS), max(_LENGTHS), 128, device="cuda")  # [B,T,128]
    lengths = torch.tensor(_LENGTHS, device="cuda")  # [B]
    torch.cuda.synchronize()

    torch.cuda.set_sync_debug_mode("error")
    try:
        encoded, _ = wrapper(features, lengths, host_input_lengths=_LENGTHS)  # [B,T',d_model], [B]
        encoded.float().square().sum().backward()
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()

    assert all(p.grad is not None for p in wrapper.encoder.layers.parameters())
