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

"""Caption/answer generation orchestration for the UniAE text decoder (RF-021 U2 inference blocks)."""

from typing import Any  # noqa: I001

import torch
from cosmos_framework.data.tokenizer.visual.text_prompt import (
    VQA_REASONING_SUFFIX,
    VQA_THINKING_MODE_OFF,
    VQA_THINKING_MODE_ON,
    _append_vqa_reasoning_suffix,
    _get_required_token_id,
    normalize_vqa_thinking_mode,
)
from cosmos_framework.model.tokenizer.visual.uniae.models.text_decoder import (
    NEMOTRON_2B_IM_END_TOKEN,
    NEMOTRON_2B_IM_START_TOKEN,
    NEMOTRON_2B_SPEC,
    NEMOTRON_2B_THINK_END_TOKEN,
    NEMOTRON_2B_THINK_START_TOKEN,
    QWEN3_IM_END_TOKEN_ID,
    QWEN3_IM_START_TOKEN_ID,
    QWEN3_SPEC,
    QWEN3_THINK_END_TOKEN_ID,
    QWEN3_THINK_START_TOKEN_ID,
    TEXT_DECODER_POSITION_EMBEDDING_MROPE,
)
from cosmos_framework.model.tokenizer.visual.uniae.models.text_decoder_mrope import (
    build_multimodal_rope_position_ids,
)


# Preserve the original method docstring literals during relocation.
# fmt: off
def _decode_generation_result(
    self,
    generated_ids: torch.Tensor,
    input_len: int,
    tokenizer: Any,
    max_new_tokens: int,
    eos_token_ids: tuple[int, ...],
    skip_special_tokens: bool = True,
    decode_prefix_ids: list[int] | None = None,
) -> tuple[str, dict[str, bool | int]]:
    """Decode generated token IDs and expose basic generation metadata."""
    generated_only = generated_ids[0, input_len:]  # [T_gen]
    generated_token_count = int(generated_only.shape[0])
    finished_with_eos = generated_token_count > 0 and int(generated_only[-1].item()) in eos_token_ids
    truncated = generated_token_count >= max_new_tokens and not finished_with_eos
    decode_ids: torch.Tensor | list[int] = generated_only
    if decode_prefix_ids is not None:
        decode_ids = list(decode_prefix_ids) + generated_only.tolist()
    text = tokenizer.decode(decode_ids, skip_special_tokens=skip_special_tokens)
    metadata: dict[str, bool | int] = {
        "generated_tokens": generated_token_count,
        "finished_with_eos": finished_with_eos,
        "truncated": truncated,
    }
    return text, metadata


def generate_caption(
    self,
    image_feats_tensor: torch.Tensor,
    image_coords: torch.Tensor,
    max_new_tokens: int = 256,
    do_sample: bool = True,
    temperature: float = 0.7,
    return_metadata: bool = False,
) -> str | tuple[str, dict[str, bool | int]]:
    """Generate a caption from a single image's encoder features.

        Args:
            image_feats_tensor: [N, encoder_dim] features for ONE image.
            image_coords: [N, 4 or 5] coordinates.
            max_new_tokens: Maximum tokens to generate.
            do_sample: Whether to sample (False = greedy for deterministic vis).
            temperature: Sampling temperature if do_sample=True.
            return_metadata: Whether to also return generation metadata.

        Returns:
            Generated caption string, or ``(caption, metadata)`` when requested.
        """
    # Spatial merge + position embeddings
    if self.spatial_merger is not None:
        image_features, coords, _ = self.spatial_merger(image_feats_tensor, image_coords)
    elif self.image_proj is not None:
        image_features = self.image_proj(image_feats_tensor)
        coords = image_coords
    else:
        image_features = image_feats_tensor
        coords = image_coords

    image_features = self._add_image_position_embeddings(image_features, coords)  # [N',D]

    num_image_tokens = len(image_features)

    # Build input: [<|vision_start|>, <|image_pad|>×N, <|vision_end|>]
    device = image_features.device
    input_ids = torch.tensor(
        [self.spec.vision_start_token_id]
        + [self.image_token_id] * num_image_tokens
        + [self.spec.vision_end_token_id],
        dtype=torch.long,
        device=device,
    ).unsqueeze(0)

    # Embed and inject image features
    text_embeds = self._embed_input_ids(input_ids)
    vision_mask = (~self._get_visual_placeholder_mask(input_ids)).to(dtype=text_embeds.dtype)  # [B,S]
    text_embeds = text_embeds * vision_mask[:, :, None]  # [B,S,D]
    text_embeds[0, 1 : 1 + num_image_tokens] = image_features.to(text_embeds.dtype)  # [N,D]
    generation_position_ids: torch.Tensor | None = None
    if self.position_embedding_mode == TEXT_DECODER_POSITION_EMBEDDING_MROPE:
        image_patch_indices = torch.arange(
            1,
            1 + num_image_tokens,
            device=device,
            dtype=torch.long,
        )  # [N]
        generation_position_ids = build_multimodal_rope_position_ids(
            input_ids=input_ids,
            image_patch_indices=image_patch_indices,
            image_coords=coords,
            segment_ids=None,
            pad_token_id=self.lm_config.pad_token_id,
            vision_token_id=self.visual_token_ids,
        )  # [3,B,S]

    input_len = input_ids.shape[1]
    eos_token_ids = self._get_eos_token_ids()
    generated_ids = self._generate_from_prefix_embeddings(
        input_ids=input_ids,
        text_embeds=text_embeds,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        temperature=temperature,
        eos_token_ids=eos_token_ids,
        position_ids=generation_position_ids,
    )

    tokenizer = self._ensure_caption_tokenizer()
    caption, metadata = self._decode_generation_result(
        generated_ids=generated_ids,
        input_len=input_len,
        tokenizer=tokenizer,
        max_new_tokens=max_new_tokens,
        eos_token_ids=eos_token_ids,
    )
    if return_metadata:
        return caption, metadata
    return caption


def generate_answer(
    self,
    image_feats_tensor: torch.Tensor,
    image_coords: torch.Tensor,
    question: str,
    max_new_tokens: int = 512,
    do_sample: bool = True,
    temperature: float = 0.7,
    image_token_counts_by_visual: list[int] | None = None,
    image_token_block_counts_by_visual: list[list[int]] | None = None,
    image_token_block_prefixes_by_visual: list[list[str]] | None = None,
    visual_media_types: list[str] | None = None,
    thinking_mode: str = VQA_THINKING_MODE_OFF,
    reasoning_suffix: str = VQA_REASONING_SUFFIX,
    system_prompt: str = "You are a helpful assistant.",
    decode_skip_special_tokens: bool | None = None,
    return_metadata: bool = False,
    max_context_tokens: int | None = None,
) -> str | tuple[str, dict[str, bool | int]]:
    """Generate an answer to a question about an image.

        Qwen3 uses its native chat template. Nemotron uses its own native
        chat template with ``<|im_start|>``, ``<|im_end|>``, and an empty
        ``<think></think>`` no-thinking prefix.

        Args:
            image_feats_tensor: [N, encoder_dim] features for ONE image.
            image_coords: [N, 4 or 5] coordinates.
            question: Question text about the image.
            max_new_tokens: Maximum tokens to generate.
            do_sample: Whether to sample.
            temperature: Sampling temperature if do_sample=True.
            image_token_counts_by_visual: Merged visual-token counts for each visual block.
            image_token_block_counts_by_visual: Optional per-visual subdivision into
                ordered frame token blocks.
            image_token_block_prefixes_by_visual: Optional text emitted immediately
                before each corresponding visual token block.
            visual_media_types: Optional ordered ``image``/``video`` labels used
                for Dense-VL multi-visual identifiers.
            thinking_mode: ``off`` forces direct-answer mode, ``on`` requests a
                visible thinking block, and ``raw`` leaves the assistant turn unconstrained.
            reasoning_suffix: User-turn suffix appended in Qwen ``on`` mode. Nemotron
                follows Dense VL generation and uses only the assistant think prefix.
            system_prompt: System prompt included before the VQA user turn.
            decode_skip_special_tokens: Whether tokenizer special tokens are hidden
                in the returned answer text. When unset, ``off`` keeps the
                legacy skip-special decode and ``on``/``raw`` preserve tags for
                answer postprocessing.
            return_metadata: Whether to also return generation metadata.
            max_context_tokens: Optional hard limit for prompt plus requested generation.

        Returns:
            Generated answer string, or ``(answer, metadata)`` when requested.
        """
    resolved_thinking_mode = normalize_vqa_thinking_mode(thinking_mode)
    resolved_decode_skip_special_tokens = (
        resolved_thinking_mode == VQA_THINKING_MODE_OFF
        if decode_skip_special_tokens is None
        else bool(decode_skip_special_tokens)
    )
    prompt_question = question
    if resolved_thinking_mode == VQA_THINKING_MODE_ON and self.spec.family != NEMOTRON_2B_SPEC.family:
        prompt_question = _append_vqa_reasoning_suffix(question, reasoning_suffix)

    # Spatial merge + position embeddings (same as generate_caption)
    if self.spatial_merger is not None:
        image_features, coords, _ = self.spatial_merger(image_feats_tensor, image_coords)
    elif self.image_proj is not None:
        image_features = self.image_proj(image_feats_tensor)
        coords = image_coords
    else:
        image_features = image_feats_tensor
        coords = image_coords

    image_features = self._add_image_position_embeddings(image_features, coords)  # [N',D]

    num_image_tokens = len(image_features)
    if image_token_counts_by_visual is None:
        visual_token_counts = [num_image_tokens]
    else:
        visual_token_counts = [int(token_count) for token_count in image_token_counts_by_visual]
        if sum(visual_token_counts) != num_image_tokens:
            raise ValueError(
                f"Visual token counts {visual_token_counts!r} do not sum to merged feature count "
                f"{num_image_tokens}."
            )
    device = image_features.device

    # Lazy-load tokenizer
    tok = self._ensure_caption_tokenizer()

    def _encode(s: str) -> list[int]:
        return tok.encode(s, add_special_tokens=False)

    answer_decode_prefix_ids: list[int] | None = None
    answer_suppress_token_ids: tuple[int, ...] = ()
    if self.spec.family == QWEN3_SPEC.family:
        system_turn = (
            [QWEN3_IM_START_TOKEN_ID]
            + _encode("system\n" + system_prompt)
            + [QWEN3_IM_END_TOKEN_ID]
            + _encode("\n")
        )
        user_turn, user_image_pad_offsets = self._build_vqa_user_turn_with_visual_blocks(
            tokenizer=tok,
            question=prompt_question,
            image_token_counts_by_visual=visual_token_counts,
            image_token_block_counts_by_visual=image_token_block_counts_by_visual,
            image_token_block_prefixes_by_visual=image_token_block_prefixes_by_visual,
            visual_media_types=visual_media_types,
        )
        asst_prefix = [QWEN3_IM_START_TOKEN_ID] + _encode("assistant\n")
        if resolved_thinking_mode == VQA_THINKING_MODE_OFF:
            # Empty think block signals Qwen3 non-thinking mode.
            no_think = [QWEN3_THINK_START_TOKEN_ID] + _encode("\n\n") + [QWEN3_THINK_END_TOKEN_ID] + _encode("\n\n")
            asst_prefix += no_think
            answer_suppress_token_ids = self.spec.suppress_token_ids
        eos_token_ids = self._get_eos_token_ids()
    elif self.spec.family == NEMOTRON_2B_SPEC.family:
        im_start_id = _get_required_token_id(tok, NEMOTRON_2B_IM_START_TOKEN)
        im_end_id = _get_required_token_id(tok, NEMOTRON_2B_IM_END_TOKEN)
        think_id = _get_required_token_id(tok, NEMOTRON_2B_THINK_START_TOKEN)
        end_think_id = _get_required_token_id(tok, NEMOTRON_2B_THINK_END_TOKEN)
        system_turn = [im_start_id] + _encode("system\n" + system_prompt) + [im_end_id] + _encode("\n")
        user_turn, user_image_pad_offsets = self._build_vqa_user_turn_with_visual_blocks(
            tokenizer=tok,
            question=prompt_question,
            image_token_counts_by_visual=visual_token_counts,
            image_token_block_counts_by_visual=image_token_block_counts_by_visual,
            image_token_block_prefixes_by_visual=image_token_block_prefixes_by_visual,
            visual_media_types=visual_media_types,
        )
        asst_prefix = [im_start_id] + _encode("assistant\n")
        if resolved_thinking_mode == VQA_THINKING_MODE_OFF:
            asst_prefix += [think_id, end_think_id]
            answer_suppress_token_ids = (think_id, end_think_id)
        elif resolved_thinking_mode == VQA_THINKING_MODE_ON:
            answer_decode_prefix_ids = [think_id] + _encode("\n")
            asst_prefix += answer_decode_prefix_ids
        eos_token_ids = self._get_eos_token_ids()
    else:
        raise NotImplementedError(
            f"VQA generation is not implemented for text decoder family {self.spec.family!r}."
        )

    prompt_ids = system_turn + user_turn + asst_prefix
    if max_context_tokens is not None:
        if max_context_tokens <= 0:
            raise ValueError(f"max_context_tokens must be positive when set, got {max_context_tokens}.")
        required_context_tokens = len(prompt_ids) + max_new_tokens
        if required_context_tokens > max_context_tokens:
            raise ValueError(
                f"VQA prompt requires {len(prompt_ids)} prompt tokens plus max_new_tokens={max_new_tokens}, "
                f"exceeding max_context_tokens={max_context_tokens}."
            )
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    # Embed and inject image features
    text_embeds = self._embed_input_ids(input_ids)
    vision_mask = (~self._get_visual_placeholder_mask(input_ids)).to(dtype=text_embeds.dtype)  # [B,S]
    text_embeds = text_embeds * vision_mask[:, :, None]  # [B,S,D]

    if image_token_block_counts_by_visual is None:
        prompt_token_block_counts = visual_token_counts
    else:
        prompt_token_block_counts = [
            int(token_count)
            for visual_block_counts in image_token_block_counts_by_visual
            for token_count in visual_block_counts
        ]

    # Image features start inside each multimodal user-turn image_pad block.
    feature_start = 0
    generation_image_patch_indices = (
        torch.empty(num_image_tokens, device=device, dtype=torch.long)
        if self.position_embedding_mode == TEXT_DECODER_POSITION_EMBEDDING_MROPE
        else None
    )  # [N] or None
    for user_image_pad_offset, token_block_count in zip(
        user_image_pad_offsets,
        prompt_token_block_counts,
        strict=True,
    ):
        ip_start = len(system_turn) + user_image_pad_offset
        feature_end = feature_start + token_block_count
        text_embeds[0, ip_start : ip_start + token_block_count] = image_features[feature_start:feature_end].to(
            text_embeds.dtype
        )
        if generation_image_patch_indices is not None:
            generation_image_patch_indices[feature_start:feature_end] = torch.arange(
                ip_start,
                ip_start + token_block_count,
                device=device,
                dtype=torch.long,
            )  # [N_block]
        feature_start = feature_end
    generation_position_ids: torch.Tensor | None = None
    if generation_image_patch_indices is not None:
        generation_position_ids = build_multimodal_rope_position_ids(
            input_ids=input_ids,
            image_patch_indices=generation_image_patch_indices,
            image_coords=coords,
            segment_ids=None,
            pad_token_id=self.lm_config.pad_token_id,
            vision_token_id=self.visual_token_ids,
        )  # [3,B,S]

    # Generate
    # Qwen3 best practice: do NOT use greedy decoding — causes repetitions.
    # Nemotron reuses the same defaults for consistency with captioning.
    input_len = input_ids.shape[1]
    generated_ids = self._generate_from_prefix_embeddings(
        input_ids=input_ids,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        text_embeds=text_embeds,
        temperature=temperature,
        eos_token_ids=eos_token_ids,
        suppress_token_ids=answer_suppress_token_ids,
        position_ids=generation_position_ids,
    )

    answer, metadata = self._decode_generation_result(
        generated_ids=generated_ids,
        input_len=input_len,
        tokenizer=tok,
        max_new_tokens=max_new_tokens,
        eos_token_ids=eos_token_ids,
        skip_special_tokens=resolved_decode_skip_special_tokens,
        decode_prefix_ids=answer_decode_prefix_ids,
    )
    if return_metadata:
        return answer, metadata
    return answer
# fmt: on
