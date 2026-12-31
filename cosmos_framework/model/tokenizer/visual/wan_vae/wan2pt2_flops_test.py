# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""The VAE FLOP estimators and the chunk hooks, checked against a real (tiny) Wan 2.2 VAE on CPU.

Ground truth is ``torch.utils.flop_counter`` run over the real ``WanVAE_.encode``/``decode``. The counter
does not see CPU attention, so ``scaled_dot_product_attention`` is replaced by explicit matmuls with the same
math; norm and activation FLOPs are not counted by the counter, so the estimators are called without norm.
"""

from collections.abc import Iterator
from decimal import Decimal

import pytest
import torch
from torch.utils.flop_counter import FlopCounterMode

from cosmos_framework.model.tokenizer.visual.wan_vae import wan2pt2
from cosmos_framework.model.tokenizer.visual.wan_vae.wan2pt2 import WanVAE_
from cosmos_framework.runtime.profiling.flops.omni_mot import get_omni_mot_model_descriptor
from cosmos_framework.runtime.profiling.flops.omni_mot_inference import (
    GenerationFlopStats,
    generation_flop_scope,
)
from cosmos_framework.runtime.profiling.flops.wan_vae import (
    compute_wan_vae_decoder_chunk_flops,
    compute_wan_vae_encoder_flops,
)

DIM, DEC_DIM, Z_DIM, WINDOW = 8, 16, 4, 8
HEIGHT = WIDTH = 64


def _explicit_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return (q @ k.transpose(-2, -1) * q.shape[-1] ** -0.5).softmax(-1) @ v


@pytest.fixture
def vae(monkeypatch: pytest.MonkeyPatch) -> Iterator[WanVAE_]:
    monkeypatch.setattr(wan2pt2.F, "scaled_dot_product_attention", _explicit_attention)
    torch.manual_seed(0)
    yield WanVAE_(dim=DIM, dec_dim=DEC_DIM, z_dim=Z_DIM, temporal_window=WINDOW).eval()


def _scale() -> tuple[torch.Tensor, torch.Tensor]:
    return torch.zeros(Z_DIM), torch.ones(Z_DIM)


def _encoder_estimate(frames: int, include_norm: bool) -> Decimal:
    """Sum the estimator over the chunk schedule ``WanVAE_.encode`` runs: the prime, then padded windows."""
    padded = 1 + ((frames - 1 + WINDOW - 1) // WINDOW) * WINDOW
    total = compute_wan_vae_encoder_flops(
        1, 1, HEIGHT, WIDTH, dim=DIM, z_dim=Z_DIM, prime_chunk=True, include_norm=include_norm
    )
    for _ in range((padded - 1) // WINDOW):
        total += compute_wan_vae_encoder_flops(
            1, WINDOW, HEIGHT, WIDTH, dim=DIM, z_dim=Z_DIM, include_norm=include_norm
        )
    return total


def _decoder_estimate(latent_frames: int, include_norm: bool) -> Decimal:
    kwargs = dict(dim=DEC_DIM, z_dim=Z_DIM, include_norm=include_norm)
    first = compute_wan_vae_decoder_chunk_flops(1, HEIGHT // 16, WIDTH // 16, first_chunk=True, **kwargs)
    later = compute_wan_vae_decoder_chunk_flops(1, HEIGHT // 16, WIDTH // 16, first_chunk=False, **kwargs)
    return first + (latent_frames - 1) * later


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("frames", [1, 9, 13])
def test_encoder_estimate_equals_the_flop_counter_on_the_real_encoder(vae: WanVAE_, frames: int) -> None:
    video = torch.randn(1, 3, frames, HEIGHT, WIDTH)
    with torch.no_grad(), FlopCounterMode(display=False) as counter:
        vae.encode(video, _scale())
    assert _encoder_estimate(frames, include_norm=False) == counter.get_total_flops()


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("latent_frames", [1, 2, 4])
def test_decoder_estimate_equals_the_flop_counter_on_the_real_decoder(vae: WanVAE_, latent_frames: int) -> None:
    latent = torch.randn(1, Z_DIM, latent_frames, HEIGHT // 16, WIDTH // 16)
    with torch.no_grad(), FlopCounterMode(display=False) as counter:
        decoded = vae.decode(latent, _scale(), True)
    assert decoded.shape[2] == 1 + 4 * (latent_frames - 1)
    assert _decoder_estimate(latent_frames, include_norm=False) == counter.get_total_flops()


def _stats() -> GenerationFlopStats:
    descriptor = get_omni_mot_model_descriptor(
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=4,
        intermediate_size=16,
        vocab_size=32,
        use_moe=False,
        num_experts=0,
        num_experts_per_tok=0,
        moe_intermediate_size=0,
        decoder_sparse_step=1,
        latent_patch_size=2,
        latent_channel_size=4,
        action_dim=8,
        sound_dim=8,
        frequency_embedding_size=8,
        predict_text_tokens=False,
    )
    return GenerationFlopStats(descriptor, use_cuda_events=False)


@pytest.mark.L0
@pytest.mark.CPU
def test_the_chunk_hooks_record_what_the_real_encode_and_decode_executed(vae: WanVAE_) -> None:
    stats = _stats()
    video = torch.randn(1, 3, 13, HEIGHT, WIDTH)  # padded to 17: a prime and two windows
    with torch.no_grad(), generation_flop_scope(stats):
        latent = vae.encode(video, _scale())
        vae.decode(latent, _scale(), True)
    assert stats.vae_encoder_chunks == 3
    assert stats.vae_decoder_chunks == latent.shape[2] == 4
    assert stats.vae_encoder_flops == _encoder_estimate(13, include_norm=True)
    assert stats.vae_decoder_flops == _decoder_estimate(4, include_norm=True)
    assert stats.generation_span_seconds() is not None


@pytest.mark.L0
@pytest.mark.CPU
def test_the_chunk_hooks_do_nothing_without_a_recorder(vae: WanVAE_) -> None:
    with torch.no_grad():
        latent = vae.encode(torch.randn(1, 3, 5, HEIGHT, WIDTH), _scale())
        decoded = vae.decode(latent, _scale(), True)
    assert decoded.shape[2] == 5


@pytest.mark.L0
@pytest.mark.CPU
def test_the_first_decoded_frame_costs_less_than_a_later_one() -> None:
    kwargs = dict(dim=DEC_DIM, z_dim=Z_DIM)
    first = compute_wan_vae_decoder_chunk_flops(1, 4, 4, first_chunk=True, **kwargs)
    later = compute_wan_vae_decoder_chunk_flops(1, 4, 4, first_chunk=False, **kwargs)
    assert first < later
