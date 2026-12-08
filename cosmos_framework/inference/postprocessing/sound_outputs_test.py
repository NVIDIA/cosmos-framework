# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Decode, the V2VS prefix restore and the dump payload of sound outputs."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from cosmos_framework.inference.postprocessing import sound_outputs
from cosmos_framework.inference.preprocessing.omni_requests import ModelMode
from cosmos_framework.inference.preprocessing.sound import (
    SoundSampleInputs,
    restore_conditioned_audio_prefix,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

HOP, SAMPLE_RATE = 4, 400


class _Pipeline:
    def __init__(self) -> None:
        self.tokenizer_sound_gen = SimpleNamespace(temporal_compression_factor=HOP, sample_rate=SAMPLE_RATE)
        self.decoded: list[torch.Tensor] = []

    def decode_sound(self, latent: torch.Tensor) -> torch.Tensor:  # [C,T] -> [2,T*HOP]
        self.decoded.append(latent)
        return latent[:2].repeat_interleave(HOP, dim=-1)


def test_sound_latents_come_from_the_dict_shape_only() -> None:
    assert sound_outputs.sound_latents([torch.zeros(1)]) is None
    assert sound_outputs.sound_latents({"vision": [torch.zeros(1)]}) is None
    (latent,) = sound_outputs.sound_latents({"vision": [torch.zeros(1)], "sound": [torch.ones(2, 3)]})
    assert torch.equal(latent, torch.ones(2, 3))


def test_decoded_sounds_decode_every_sample_and_restore_the_v2vs_prefix() -> None:
    pipeline = _Pipeline()
    latent = torch.arange(16, dtype=torch.float32).reshape(2, 8) / 16  # [C,T]
    prefix_audio = torch.full((2, 8 * HOP), 0.5)
    inputs = [
        SoundSampleInputs(audio=torch.zeros(2, 8 * HOP), condition_frame_indexes_sound=[]),
        SoundSampleInputs(audio=prefix_audio, condition_frame_indexes_sound=[0, 1]),
    ]
    result = {"vision": [torch.zeros(1), torch.zeros(1)], "sound": [latent, latent]}
    t2vs, v2vs = sound_outputs.decoded_sounds(pipeline, result, inputs, [ModelMode.TEXT2VIDEO, ModelMode.VIDEO2VIDEO])
    decoded = pipeline.decode_sound(latent)
    assert torch.equal(t2vs, decoded) and len(pipeline.decoded) == 3
    expected = restore_conditioned_audio_prefix(
        decoded,
        prefix_audio,
        condition_frame_indexes_sound=[0, 1],
        temporal_compression_factor=HOP,
        sample_rate=SAMPLE_RATE,
    )
    assert torch.equal(v2vs, expected) and not torch.equal(v2vs, decoded)
    # A video2video sample without a sound prefix (silent conditioning clip -> placeholder) is not restored.
    (fallback,) = sound_outputs.decoded_sounds(
        pipeline, {"vision": [0], "sound": [latent]}, inputs[:1], [ModelMode.VIDEO2VIDEO]
    )
    assert torch.equal(fallback, decoded)


def test_decoded_sounds_without_sound_and_the_contract_errors() -> None:
    pipeline = _Pipeline()
    assert sound_outputs.decoded_sounds(pipeline, [torch.zeros(1)], [None, None], [ModelMode.TEXT2VIDEO] * 2) == [
        None,
        None,
    ]
    with pytest.raises(ValueError, match="unexpected number of sound latents"):
        sound_outputs.decoded_sounds(
            pipeline, {"vision": [0], "sound": [torch.zeros(2, 2)]}, [None, None], [ModelMode.TEXT2VIDEO] * 2
        )
    with pytest.raises(ValueError, match="without a sound input"):
        sound_outputs.decoded_sounds(
            pipeline, {"vision": [0], "sound": [torch.zeros(2, 2)]}, [None], [ModelMode.TEXT2VIDEO]
        )


def test_output_payload_carries_the_waveform_under_sound() -> None:
    waveform = torch.zeros(2, 8)
    assert sound_outputs.output_payload(waveform) == {"sound": waveform}
    assert sound_outputs.output_payload(None) == {}
