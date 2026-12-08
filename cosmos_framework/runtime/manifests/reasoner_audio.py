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

"""Audio encoder backends supported by Cosmos Reasoner models."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Any

from cosmos_framework.data.reasoner.processors.audio_builders import (
    _build_parakeet_processor,
    _build_qwen3_omni_thinking_processor,
)


@dataclass(frozen=True)
class AudioEncoderBackend:
    """Factories shared by Reasoner model and data construction."""

    build_model: Callable[[int, int], Any]
    build_processor: Callable[[], Any]


def _build_parakeet_model(projection_hidden_size: int, out_hidden_size: int) -> Any:
    from cosmos_framework.model.reasoner.parakeet.configuration_parakeet import ParakeetAudioConfig
    from cosmos_framework.model.reasoner.parakeet.parakeet import ParakeetAudioModel

    return ParakeetAudioModel(
        ParakeetAudioConfig(
            projection_hidden_size=projection_hidden_size,
            out_hidden_size=out_hidden_size,
        )
    )


def _build_qwen3_omni_thinking_model(projection_hidden_size: int, out_hidden_size: int) -> Any:
    return _build_qwen3_omni_thinking_variant(
        projection_hidden_size,
        out_hidden_size,
        encoder_output_mode="native",
    )


def _build_qwen3_omni_thinking_pre_projection_model(projection_hidden_size: int, out_hidden_size: int) -> Any:
    return _build_qwen3_omni_thinking_variant(
        projection_hidden_size,
        out_hidden_size,
        encoder_output_mode="pre_projection",
    )


def _build_qwen3_omni_thinking_variant(
    projection_hidden_size: int,
    out_hidden_size: int,
    *,
    encoder_output_mode: str,
) -> Any:
    from cosmos_framework.model.reasoner.qwen3_omni_audio.configuration_qwen3_omni_audio import (
        Qwen3OmniAudioConfig,
    )
    from cosmos_framework.model.reasoner.qwen3_omni_audio.qwen3_omni_audio import Qwen3OmniAudioModel

    return Qwen3OmniAudioModel(
        Qwen3OmniAudioConfig(
            projection_hidden_size=projection_hidden_size,
            out_hidden_size=out_hidden_size,
            encoder_output_mode=encoder_output_mode,
        )
    )


_AUDIO_ENCODER_BACKENDS = {
    "parakeet": AudioEncoderBackend(
        build_model=_build_parakeet_model,
        build_processor=_build_parakeet_processor,
    ),
    "qwen3_omni_thinking": AudioEncoderBackend(
        build_model=_build_qwen3_omni_thinking_model,
        build_processor=_build_qwen3_omni_thinking_processor,
    ),
    "qwen3_omni_thinking_pre_projection": AudioEncoderBackend(
        build_model=_build_qwen3_omni_thinking_pre_projection_model,
        build_processor=_build_qwen3_omni_thinking_processor,
    ),
}


def get_audio_encoder_backend(audio_encoder_type: str) -> AudioEncoderBackend:
    """Return the model and processor factories for an audio encoder type."""
    backend = _AUDIO_ENCODER_BACKENDS.get(audio_encoder_type)
    if backend is None:
        raise ValueError(f"Unsupported audio encoder type: {audio_encoder_type!r}")
    return backend


def build_audio_processor(audio_encoder_type: str) -> Any:
    """Build the raw-audio frontend selected by the Reasoner config."""
    from cosmos_framework.runtime.manifests.reasoner_audio import get_audio_encoder_backend

    return get_audio_encoder_backend(audio_encoder_type).build_processor()


_AUDIO_LAYOUTS = (
    "separate_no_timestamps",
    "separate_with_timestamps",
    "interleaved_av",
)


def validate_sound_understanding_config(config: Any, *, sound_und: bool) -> None:
    """Validate the optional standalone Reasoner audio configuration."""
    if not isinstance(sound_und, bool):
        raise TypeError(f"sound_und must be a bool, got {type(sound_und).__name__}")
    if sound_und:
        from cosmos_framework.runtime.manifests.reasoner_audio import get_audio_encoder_backend

        get_audio_encoder_backend(config.audio_encoder_type)
    audio_tokens = (config.audio_start_token, config.audio_pad_token, config.audio_end_token)
    if sound_und and any(not isinstance(token, str) or not token for token in audio_tokens):
        raise ValueError("Audio start, pad, and end tokens must be non-empty strings")
    if sound_und and len(set(audio_tokens)) != 3:
        raise ValueError("Audio start, pad, and end tokens must be distinct")
    if (
        isinstance(config.projection_hidden_size, bool)
        or not isinstance(config.projection_hidden_size, Integral)
        or config.projection_hidden_size <= 0
    ):
        raise ValueError("sound_und_config.projection_hidden_size must be positive")
    if (
        isinstance(config.audio_timestamp_fps, bool)
        or not isinstance(config.audio_timestamp_fps, Real)
        or not math.isfinite(float(config.audio_timestamp_fps))
        or config.audio_timestamp_fps <= 0
    ):
        raise ValueError("sound_und_config.audio_timestamp_fps must be positive and finite")
    if config.audio_layout not in _AUDIO_LAYOUTS:
        raise ValueError(f"sound_und_config.audio_layout must be one of {_AUDIO_LAYOUTS}, got {config.audio_layout!r}")
    for name, value in (
        ("extract_audio_from_video", config.extract_audio_from_video),
        ("freeze_encoder", config.freeze_encoder),
        ("freeze_projector", config.freeze_projector),
        ("train_boundary_token_embeddings_only", config.train_boundary_token_embeddings_only),
        ("encoder_checkpoint_enabled", config.encoder_checkpoint_enabled),
        ("exclude_frozen_encoder_from_training_checkpoint", config.exclude_frozen_encoder_from_training_checkpoint),
    ):
        if not isinstance(value, bool):
            raise TypeError(f"sound_und_config.{name} must be a bool, got {type(value).__name__}")
    if sound_und and not config.encoder_checkpoint_enabled:
        raise ValueError("Audio understanding requires an enabled standalone encoder checkpoint")
    if config.encoder_checkpoint_enabled and not config.encoder_checkpoint_path.strip():
        raise ValueError("An enabled audio encoder checkpoint requires a non-empty path")
    if config.exclude_frozen_encoder_from_training_checkpoint and not config.encoder_checkpoint_enabled:
        raise ValueError("Excluding the frozen audio encoder from training checkpoints requires checkpoint loading")
    if config.exclude_frozen_encoder_from_training_checkpoint and not config.freeze_encoder:
        raise ValueError("A trainable audio encoder must be included in training checkpoints")
