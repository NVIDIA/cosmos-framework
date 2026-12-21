# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Output side of sound on the standalone route: decode, the V2VS prefix restore and the ``--debug`` dump key.

Legacy ``packages/cosmos3/cosmos3/inference.py`` (T ``f29a23915ed``): ``:4348-4350`` decodes every sample's sound latent with
``model.decode_sound`` right after generation, ``:4367-4377`` + ``_restore_vs2vs_sound_output`` (``:495-510``) restore the supplied
waveform prefix of a video2video sample whose plan carries sound conditioning, ``:4404-4409`` dumps the decoded (restored) waveform
as ``output.safetensors["sound"]``, ``:4419-4426`` muxes it into ``vision.mp4`` (``postprocessing/audio_mux.py``).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from cosmos_framework.inference.preprocessing.omni_requests import ModelMode
from cosmos_framework.inference.preprocessing.sound import (
    SoundSampleInputs,
    restore_conditioned_audio_prefix,
)


def sound_latents(generated: list[torch.Tensor] | dict[str, list[torch.Tensor]]) -> list[torch.Tensor] | None:
    """The executor's sound latents (``[C, T]`` per sample) when the result dict carries them."""
    if isinstance(generated, dict) and "sound" in generated:
        return list(generated["sound"])
    return None


def decoded_sounds(
    pipeline: Any,
    generated: list[torch.Tensor] | dict[str, list[torch.Tensor]],
    inputs: Sequence[SoundSampleInputs | None],
    modes: Sequence[ModelMode],
) -> list[torch.Tensor | None]:
    """One decoded waveform ``[C, N]`` per sample (``None`` for samples without sound), prefix restored for V2VS.

    ``:4348-4350``: ``outputs["sound"] = [self.model.decode_sound(sound) for sound in outputs.pop("sound")]``;
    ``:4367-4377``: the restore applies to a VIDEO2VIDEO sample whose plan has sound conditioning, with the sample's
    conditioned waveform, the tokenizer's hop and sample rate.
    """
    latents = sound_latents(generated)
    if latents is None:
        return [None] * len(inputs)
    if len(latents) != len(inputs) or len(modes) != len(inputs):
        raise ValueError("Inference executor returned an unexpected number of sound latents.")
    tokenizer = pipeline.tokenizer_sound_gen
    waveforms: list[torch.Tensor | None] = []
    for latent, sample_inputs, mode in zip(latents, inputs, modes, strict=True):
        if sample_inputs is None:
            raise ValueError("The executor returned sound for a sample without a sound input.")
        if mode == ModelMode.AUDIO_IMAGE2VIDEO:
            # Preserve the input track instead of replacing it with a lossy codec reconstruction.
            waveforms.append(sample_inputs.audio)
            continue
        decoded = pipeline.decode_sound(latent).squeeze(0)  # [C,N]
        if mode == ModelMode.VIDEO2VIDEO and sample_inputs.condition_frame_indexes_sound:
            decoded = restore_conditioned_audio_prefix(
                decoded,
                sample_inputs.audio,
                condition_frame_indexes_sound=list(sample_inputs.condition_frame_indexes_sound),
                temporal_compression_factor=int(tokenizer.temporal_compression_factor),
                sample_rate=int(tokenizer.sample_rate),
            )
        waveforms.append(decoded)
    return waveforms


def output_payload(sound: torch.Tensor | None) -> dict[str, torch.Tensor]:
    """The ``sound`` entry of the ``--debug`` ``output.*`` dump: the decoded (restored) waveform, as the original dumped it."""
    return {} if sound is None else {"sound": sound}
