# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Run5 audio understanding on vLLM 0.31's Qwen3-VL MoE implementation.

Audio is supplied as OpenAI input_audio/audio_url content or extracted from video
by vLLM. Both use Run5's separate audio spans; timestamp-interleaved AV is outside its ABI.
"""

from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Any

import numpy as np
import torch
from transformers import BatchFeature
from vllm.config import VllmConfig
from vllm.config.multimodal import MultiModalDummyOptions
from vllm.inputs import MultiModalDataDict
from vllm.model_executor.models.module_mapping import MultiModelKeys
from vllm.model_executor.models.qwen3_vl import (
    Qwen3VLDummyInputsBuilder,
    Qwen3VLMultiModalDataParser,
    Qwen3VLMultiModalProcessor,
)
from vllm.model_executor.models.qwen3_vl_moe import (
    Qwen3VLMoeForConditionalGeneration,
    Qwen3VLMoeProcessingInfo,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFeatureSpec, MultiModalFieldConfig, MultiModalKwargsItems
from vllm.multimodal.parse import AudioProcessorItems, MultiModalDataItems
from vllm.multimodal.processing import PromptReplacement, PromptUpdate
from vllm.multimodal.processing.processor import MultiModalProcessingResult, PlaceholderFeaturesInfo

from cosmos_framework.model.reasoner.qwen3_omni_audio.configuration_qwen3_omni_audio import (
    Qwen3OmniAudioConfig,
)
from cosmos_framework.model.reasoner.qwen3_omni_audio.qwen3_omni_audio import Qwen3OmniAudioModel
from cosmos_framework.tools.reasoner.audio_export import extract_audio_features


class AudioProcessingInfo(Qwen3VLMoeProcessingInfo):
    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {**super().get_supported_mm_limits(), "audio": None}

    def get_data_parser(self) -> Qwen3VLMultiModalDataParser:
        return Qwen3VLMultiModalDataParser(
            self.get_hf_config().vision_config.spatial_merge_size,
            target_sr=16000,
            target_channels=1,
            video_needs_metadata=True,
            expected_hidden_size=self._get_expected_hidden_size(),
            allow_missing_mm_embeddings=self.allow_missing_mm_embeddings,
        )

    def get_mm_max_tokens_per_item(self, seq_len: int, mm_counts: Mapping[str, int]) -> Mapping[str, int]:
        # The training frontend retains complete clips up to its 300-second window.
        return {**super().get_mm_max_tokens_per_item(seq_len, mm_counts), "audio": 3900}


class AudioDummyInputs(Qwen3VLDummyInputsBuilder):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        return super().get_dummy_text(mm_counts) + "<audio_start><audio_pad><audio_end>" * mm_counts.get("audio", 0)

    def get_dummy_mm_data(
        self, seq_len: int, mm_counts: Mapping[str, int], mm_options: MultiModalDummyOptions
    ) -> MultiModalDataDict:
        data = super().get_dummy_mm_data(seq_len, mm_counts, mm_options)
        data["audio"] = [np.zeros(16000 * 300, dtype=np.float32) for _ in range(mm_counts.get("audio", 0))]
        return data


class AudioMultiModalProcessor(Qwen3VLMultiModalProcessor):
    def _apply_hf_processor_main(self, mm_items: MultiModalDataItems, hf_kwargs: Mapping[str, object]) -> BatchFeature:
        # Stock Qwen3-VL continues to own image/video processing and prompt expansion.
        vision = MultiModalDataItems({key: value for key, value in mm_items.items() if key != "audio"})
        result = super()._apply_hf_processor_main(vision, hf_kwargs)
        if mm_items.get_count("audio", strict=False):
            audios = mm_items.get_items("audio", AudioProcessorItems).get_all()
            audio = extract_audio_features(audios)
            lengths = audio["audio_feature_lengths"]  # [A]
            result["audio_features"] = [
                features[: int(length)] for features, length in zip(audio["audio_features"], lengths)
            ]  # A x [T,128]
            result["audio_feature_lengths"] = lengths  # [A]
            result["audio_token_lengths"] = audio["audio_token_lengths"]  # [A]
        return result

    def _get_mm_fields_config(
        self, hf_inputs: BatchFeature, hf_processor_mm_kwargs: Mapping[str, object]
    ) -> Mapping[str, MultiModalFieldConfig]:
        return {
            **super()._get_mm_fields_config(hf_inputs, hf_processor_mm_kwargs),
            **{
                name: MultiModalFieldConfig.batched("audio")
                for name in ("audio_features", "audio_feature_lengths", "audio_token_lengths")
            },
        }

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, Any],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        audio_pad = self.info.get_hf_config().cosmos_audio["token_ids"][1]

        def replacement(item_idx: int) -> list[int]:
            length = int(out_mm_kwargs["audio"][item_idx]["audio_token_lengths"].data)
            return [audio_pad] * length

        return [
            *super()._get_prompt_updates(mm_items, hf_processor_mm_kwargs, out_mm_kwargs),
            PromptReplacement(modality="audio", target=[audio_pad], replacement=replacement),
        ]

    def _maybe_apply_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        mm_res: MultiModalProcessingResult,
    ) -> tuple[list[int], Mapping[str, list[PlaceholderFeaturesInfo]]]:
        config = self.info.get_hf_config()
        audio_tokens = config.cosmos_audio["token_ids"]
        video_count = mm_items.get_count("video", strict=False)
        missing_audio = mm_items.get_count("audio", strict=False) - mm_res.prompt_ids.count(audio_tokens[1])
        # vLLM extracts video audio, but its OpenAI-format content contains only
        # the video item. Add one separate audio span after each video so the
        # ordinary audio replacement can find those extracted features.
        if (
            video_count > 0
            and missing_audio == video_count
            and mm_res.prompt_ids.count(config.video_token_id) == video_count
        ):
            prompt_ids: list[int] = []
            in_video = False
            for token in mm_res.prompt_ids:
                prompt_ids.append(token)
                if token == config.video_token_id:
                    in_video = True
                elif token == config.vision_end_token_id and in_video:
                    prompt_ids.extend(audio_tokens)
                    in_video = False
            mm_res = mm_res._replace(prompt_ids=prompt_ids)
        return super()._maybe_apply_prompt_updates(mm_items, mm_res)


@MULTIMODAL_REGISTRY.register_processor(
    AudioMultiModalProcessor, info=AudioProcessingInfo, dummy_inputs=AudioDummyInputs
)
class CosmosQwen3VLMoeAudioForConditionalGeneration(Qwen3VLMoeForConditionalGeneration):
    sound_und_model: Qwen3OmniAudioModel

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        config = Qwen3OmniAudioConfig(**self.config.cosmos_audio["config"])
        # The HF audio tower uses SDPA; the decoder retains vLLM's configured backend.
        config.encoder_config._attn_implementation = "sdpa"
        with self._mark_tower_model(vllm_config, {"audio"}):
            self.sound_und_model = Qwen3OmniAudioModel(config)

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        if modality.startswith("audio"):
            return "<audio_start><audio_pad><audio_end>"
        return super().get_placeholder_str(modality, i)

    def get_mrope_input_positions(
        self, input_tokens: list[int], mm_features: list[MultiModalFeatureSpec]
    ) -> tuple[torch.Tensor, int]:  # returns positions: [3,T], delta
        # Training assigns audio spans ordinary sequential positions on all three
        # axes. Keep their tokens in place, but only pass spatial grids to VL RoPE.
        return super().get_mrope_input_positions(
            input_tokens, [feature for feature in mm_features if feature.modality != "audio"]
        )

    def embed_multimodal(self, **kwargs: object) -> tuple[torch.Tensor, ...] | None:
        embeddings: list[torch.Tensor] = []
        seen: set[str] = set()
        # vLLM supplies modality fields in placeholder order; preserve that order.
        for key in kwargs:
            if key == "audio_features" and "audio" not in seen:
                seen.add("audio")
                features = kwargs["audio_features"]  # [A,T,128] or A x [T,128]
                if not isinstance(features, torch.Tensor):
                    features = torch.nn.utils.rnn.pad_sequence(list(features), batch_first=True)  # [A,T,128]
                parameter = self.sound_und_model.projector.linear_fc1.weight  # [P,1280]
                features = features.to(device=parameter.device, dtype=parameter.dtype)  # [A,T,128]
                lengths = torch.as_tensor(kwargs["audio_feature_lengths"], device=parameter.device).reshape(-1)  # [A]
                tokens = torch.as_tensor(kwargs["audio_token_lengths"], device=parameter.device).reshape(-1)  # [A]
                projected, counts = self.sound_und_model(features, lengths, tokens)  # [A,T',H], [A]
                for item, count in zip(projected, counts):
                    valid = item[: int(count)]  # [T',H]
                    # Audio has no vision deepstack contributions. Zero those channels.
                    if self.use_deepstack:
                        valid = torch.nn.functional.pad(valid, (0, self.multiscale_dim))  # [T',H*(1+L)]
                    embeddings.append(valid)
            elif key in ("pixel_values", "image_embeds", "pixel_values_videos", "video_embeds"):
                modality = "video" if key in ("pixel_values_videos", "video_embeds") else "image"
                if modality in seen:
                    continue
                seen.add(modality)
                fields = (
                    ("pixel_values", "image_embeds", "image_grid_thw")
                    if modality == "image"
                    else ("pixel_values_videos", "video_embeds", "video_grid_thw", "timestamps")
                )
                embeddings.extend(
                    super().embed_multimodal(**{name: kwargs[name] for name in fields if name in kwargs}) or ()
                )
        return tuple(embeddings) if embeddings else None

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        audio: dict[str, torch.Tensor] = {}

        def backbone() -> Iterator[tuple[str, torch.Tensor]]:
            for name, tensor in weights:  # tensor: [*]
                if name.startswith("sound_und_model."):
                    audio[name.removeprefix("sound_und_model.")] = tensor  # [*]
                else:
                    yield name, tensor  # [*]

        loaded = super().load_weights(backbone())
        # Reject missing or unexpected audio tensors, including projector ABI mismatches.
        self.sound_und_model.load_state_dict(audio, strict=True)
        return loaded | {"sound_und_model." + name for name in audio}

    def get_mm_mapping(self) -> MultiModelKeys:
        return MultiModelKeys.from_string_field(
            language_model="language_model",
            connector=["visual.merger", "visual.deepstack_merger_list", "sound_und_model.projector"],
            tower_model=["visual.", "sound_und_model.encoder"],
        )
