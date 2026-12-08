# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Hugging Face processor for separate audio and native Qwen3-VL media."""

from typing import Any

import numpy as np
from transformers import BatchFeature, Qwen3VLProcessor

from cosmos_framework.tools.reasoner.audio_export import extract_audio_features


class CosmosQwen3VLMoeAudioProcessor(Qwen3VLProcessor):
    def __call__(
        self,
        images: Any = None,
        text: str | list[str] | None = None,
        videos: Any = None,
        audio: list[np.ndarray] | np.ndarray | None = None,
        sampling_rate: int = 16000,
        **kwargs: Any,
    ) -> BatchFeature:
        if audio is None:
            return super().__call__(images=images, text=text, videos=videos, **kwargs)
        if sampling_rate != 16000:
            raise ValueError("Audio must be decoded/resampled to16000Hz before processing")
        audios = [audio] if isinstance(audio, np.ndarray) and audio.ndim == 1 else list(audio)
        features = extract_audio_features(audios)
        lengths = iter(features["audio_token_lengths"].tolist())  # A token counts
        prompts = [text] if isinstance(text, str) else list(text or [])
        if sum(prompt.count("<audio_pad>") for prompt in prompts) != len(audios):
            raise ValueError("Each audio requires exactly one <audio_pad> placeholder")
        expanded: list[str] = []
        for prompt in prompts:
            pieces = prompt.split("<audio_pad>")
            expanded.append(pieces[0] + "".join("<audio_pad>" * next(lengths) + part for part in pieces[1:]))
        result = super().__call__(images=images, text=expanded, videos=videos, **kwargs)
        result.update(features)
        return result

    @property
    def model_input_names(self) -> list[str]:
        return [*super().model_input_names, "audio_features", "audio_feature_lengths", "audio_token_lengths"]
