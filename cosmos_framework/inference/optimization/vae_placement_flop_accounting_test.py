# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""CPU checks that the spare-GPU placement tells the FLOP recorder where the VAE work actually runs."""

from __future__ import annotations

import contextlib
from typing import Any

import pytest
import torch

from cosmos_framework.inference.optimization.vae_placement import place_vision_codec_on_spare_gpu
from cosmos_framework.runtime.profiling.flops.omni_mot import get_omni_mot_model_descriptor
from cosmos_framework.runtime.profiling.flops.omni_mot_inference import (
    GenerationFlopStats,
    generation_flop_scope,
    note_vae_codec_device,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

SPARE = torch.device("cuda", 1)
OWN = torch.device("cuda", 0)


class _Tensor:
    """What the placement wrappers do with a tensor: read ``device`` and move it."""

    def __init__(self, device: torch.device) -> None:
        self.device = device

    def to(self, *, device: torch.device, non_blocking: bool = False) -> _Tensor:
        return _Tensor(device)


class _Stream:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def wait_event(self, event: Any) -> None:
        pass

    def wait_stream(self, stream: Any) -> None:
        pass

    def record_event(self, event: Any) -> None:
        pass


class _Codec:
    """A codec of any tokenizer family: it records no VAE chunk itself."""

    def __init__(self, fail_encode: bool = False) -> None:
        self.fail_encode = fail_encode

    def to(self, device: Any) -> _Codec:
        return self

    def encode(self, video: _Tensor) -> _Tensor:
        if self.fail_encode:
            raise RuntimeError("encode failed")
        return _Tensor(video.device)

    def decode(self, latent: _Tensor) -> _Tensor:
        return _Tensor(latent.device)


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
    stats = GenerationFlopStats(descriptor, use_cuda_events=False)
    stats._denoiser_device_index = 0  # the inference device, as the recorder reads it where it is created
    return stats


@pytest.fixture
def placed(monkeypatch: pytest.MonkeyPatch):  # noqa: ANN201
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 3)
    monkeypatch.setattr(torch.cuda, "Stream", _Stream)
    monkeypatch.setattr(torch.cuda, "Event", _Stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: _Stream())
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())

    def place(codec: _Codec) -> _Codec:
        assert place_vision_codec_on_spare_gpu(codec, rank=0, cp_size=1, cfgp_size=1, inference_device=OWN)
        return codec

    return place


def test_an_encode_on_the_spare_gpu_is_seen_for_a_tokenizer_that_records_no_chunk(placed: Any) -> None:
    stats = _stats()
    codec = placed(_Codec())

    with generation_flop_scope(stats):
        latent = codec.encode(_Tensor(OWN))

    assert latent.device == OWN  # the wrapper hides the spare device from the caller
    payload = stats.to_dict()
    assert payload["spare_vae_gpus"] == [1]
    assert "vae_encoder_separate_gpu" in payload["unsupported_reasons"]


def test_a_decode_on_the_spare_gpu_is_seen(placed: Any) -> None:
    stats = _stats()
    codec = placed(_Codec())

    with generation_flop_scope(stats):
        codec.decode(_Tensor(OWN))

    payload = stats.to_dict()
    assert payload["spare_vae_gpus"] == [1]
    assert "vae_decoder_separate_gpu" in payload["unsupported_reasons"]


def test_an_encode_that_fails_before_any_decode_still_counts_the_spare_gpu(placed: Any) -> None:
    stats = _stats()
    codec = placed(_Codec(fail_encode=True))

    with generation_flop_scope(stats), pytest.raises(RuntimeError):
        codec.encode(_Tensor(OWN))

    assert stats.to_dict()["spare_vae_gpus"] == [1]


def test_encode_decode_and_wan_chunks_on_one_spare_gpu_count_it_once(placed: Any) -> None:
    stats = _stats()
    codec = placed(_Codec())

    with generation_flop_scope(stats):
        codec.encode(_Tensor(OWN))
        stats.mark_vae_start("vae_encoder", SPARE)  # a Wan 2.2 chunk reports the same device itself
        stats.mark_vae_end("vae_encoder", SPARE)
        codec.decode(_Tensor(OWN))

    assert stats.to_dict()["spare_vae_gpus"] == [1]


def test_a_vae_on_the_denoiser_gpu_is_not_a_spare_gpu_and_without_a_recorder_nothing_happens() -> None:
    stats = _stats()
    with generation_flop_scope(stats):
        note_vae_codec_device("vae_encoder", OWN)
        note_vae_codec_device("vae_decoder", OWN)
    payload = stats.to_dict()
    assert payload["spare_vae_gpus"] == [] and payload["unsupported_reasons"] == {}

    note_vae_codec_device("vae_decoder", SPARE)  # no recorder installed: no-op
