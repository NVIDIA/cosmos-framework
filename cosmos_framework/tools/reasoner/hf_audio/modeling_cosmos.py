# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Transformers generation with the trained Cosmos audio encoder/projector."""

import inspect
from typing import Any, ClassVar

import torch
from transformers import Qwen3VLMoeForConditionalGeneration
from transformers.cache_utils import Cache

from cosmos_framework.model.reasoner.qwen3_omni_audio.configuration_qwen3_omni_audio import (
    Qwen3OmniAudioConfig,
)
from cosmos_framework.model.reasoner.qwen3_omni_audio.qwen3_omni_audio import Qwen3OmniAudioModel
from cosmos_framework.tools.reasoner.hf_audio.configuration_cosmos import CosmosQwen3VLMoeAudioConfig


class CosmosQwen3VLMoeAudioForConditionalGeneration(Qwen3VLMoeForConditionalGeneration):
    config_class: ClassVar[type[CosmosQwen3VLMoeAudioConfig]] = CosmosQwen3VLMoeAudioConfig
    sound_und_model: Qwen3OmniAudioModel
    audio_token_id: int

    def __init__(self, config: CosmosQwen3VLMoeAudioConfig) -> None:
        if config.cosmos_audio is None:
            raise ValueError("The model requires its trained cosmos_audio configuration")
        super().__init__(config)
        self.audio_token_id = int(config.cosmos_audio["token_ids"][1])
        audio_config = Qwen3OmniAudioConfig(**config.cosmos_audio["config"])
        audio_config.encoder_config._attn_implementation = "sdpa"
        self.sound_und_model = Qwen3OmniAudioModel(audio_config)

    def forward(
        self,
        input_ids: torch.Tensor | None = None,  # [B,T]
        audio_features: torch.Tensor | None = None,  # [A,F,128]
        audio_feature_lengths: torch.Tensor | None = None,  # [A]
        audio_token_lengths: torch.Tensor | None = None,  # [A]
        attention_mask: torch.Tensor | None = None,  # [B,T]
        inputs_embeds: torch.Tensor | None = None,  # [B,T,H]
        position_ids: torch.Tensor | None = None,  # [3,B,T]
        past_key_values: Cache | None = None,
        pixel_values: torch.Tensor | None = None,  # [P,D]
        pixel_values_videos: torch.Tensor | None = None,  # [P,D]
        image_grid_thw: torch.Tensor | None = None,  # [I,3]
        video_grid_thw: torch.Tensor | None = None,  # [V,3]
        mm_token_type_ids: torch.Tensor | None = None,  # [B,T]
        labels: torch.Tensor | None = None,  # [B,T]
        **kwargs: Any,
    ) -> Any:
        kwargs.update(
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            past_key_values=past_key_values,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            labels=labels,
        )
        if mm_token_type_ids is not None:
            kwargs["mm_token_type_ids"] = mm_token_type_ids  # [B,T]
        if audio_features is not None:
            if input_ids is None or audio_feature_lengths is None or audio_token_lengths is None:
                raise ValueError("Audio prefill requires input_ids and both audio length tensors")
            if kwargs.get("inputs_embeds") is not None:
                raise ValueError("Pass input_ids rather than inputs_embeds for audio prefill")
            embeddings = self.get_input_embeddings()(input_ids)  # [B,T,H]
            parameter = self.sound_und_model.projector.linear_fc1.weight  # [P,D]
            projected, lengths = self.sound_und_model(
                audio_features.to(parameter.device, parameter.dtype),
                audio_feature_lengths.to(parameter.device),
                audio_token_lengths.to(parameter.device),
            )  # [A,T',H], [A]
            audio = torch.cat([item[: int(n)] for item, n in zip(projected, lengths)])  # [N,H]
            mask = input_ids == self.audio_token_id  # [B,T]
            if int(mask.sum()) != audio.shape[0]:
                raise ValueError("Audio embeddings and expanded placeholder counts differ")
            kwargs["inputs_embeds"] = embeddings.masked_scatter(
                mask.unsqueeze(-1), audio.to(embeddings.device, embeddings.dtype)
            )  # [B,T,H]
            if kwargs.get("position_ids") is None:
                rope_kwargs = {key: kwargs.get(key) for key in ("image_grid_thw", "video_grid_thw", "attention_mask")}
                # Transformers5 requires modality IDs; audio uses ordinary text positions.
                if "mm_token_type_ids" in inspect.signature(self.model.get_rope_index).parameters:
                    modality_ids = kwargs.get("mm_token_type_ids")
                    if modality_ids is None:
                        modality_ids = torch.zeros_like(input_ids, dtype=torch.int)  # [B,T]
                        modality_ids[input_ids == self.config.image_token_id] = 1  # [B,T]
                        modality_ids[input_ids == self.config.video_token_id] = 2  # [B,T]
                    rope_kwargs["mm_token_type_ids"] = modality_ids  # [B,T]
                positions, deltas = self.model.get_rope_index(input_ids, **rope_kwargs)  # [3,B,T], [B,1]
                kwargs["position_ids"] = positions  # [3,B,T]
                self.model.rope_deltas = deltas  # [B,1]
            input_ids = None
        return super().forward(input_ids=input_ids, **kwargs)

    def prepare_inputs_for_generation(
        self,
        input_ids: torch.Tensor,
        **kwargs: Any,  # [B,T]
    ) -> dict[str, Any]:
        audio = {
            key: kwargs.pop(key, None) for key in ("audio_features", "audio_feature_lengths", "audio_token_lengths")
        }
        inputs = super().prepare_inputs_for_generation(input_ids, **kwargs)
        cache = kwargs.get("past_key_values")
        if cache is None or cache.get_seq_length() == 0:
            inputs.update(audio)
        return inputs
