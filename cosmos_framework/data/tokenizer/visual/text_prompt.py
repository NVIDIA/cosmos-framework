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

"""VQA prompt construction for the UniAE text decoder (RF-021 U2 data blocks of ``models/text_decoder.py``)."""

from typing import Any

from cosmos_framework.data.tokenizer.visual.vlm_prompt_format import densevl_add_vision_id_text
from cosmos_framework.model.tokenizer.visual.uniae.models.text_decoder import (
    NEMOTRON_2B_IM_END_TOKEN,
    NEMOTRON_2B_IM_START_TOKEN,
    NEMOTRON_2B_SPEC,
    QWEN3_IM_END_TOKEN_ID,
    QWEN3_IM_START_TOKEN_ID,
    QWEN3_SPEC,
    QWEN3_VISION_END_TOKEN_ID,
    QWEN3_VISION_START_TOKEN_ID,
)

VQA_THINKING_MODE_OFF = "off"
VQA_THINKING_MODE_ON = "on"
VQA_THINKING_MODE_RAW = "raw"
VQA_THINKING_MODES = frozenset({VQA_THINKING_MODE_OFF, VQA_THINKING_MODE_ON, VQA_THINKING_MODE_RAW})
VQA_REASONING_SUFFIX = (
    "\nAnswer the question using the following format:\n\n"
    "<think>\nYour reasoning.\n</think>\n\n"
    "Write your final answer immediately after the </think> tag."
)


def normalize_vqa_thinking_mode(thinking_mode: str | None) -> str:
    """Normalize the VQA generation thinking-mode knob."""
    normalized = VQA_THINKING_MODE_OFF if thinking_mode is None else str(thinking_mode).strip().lower()
    if normalized not in VQA_THINKING_MODES:
        raise ValueError(
            f"Unsupported VQA thinking_mode={thinking_mode!r}; expected one of {sorted(VQA_THINKING_MODES)}."
        )
    return normalized


def _append_vqa_reasoning_suffix(question: str, reasoning_suffix: str) -> str:
    """Append the training-compatible reasoning-format suffix once."""
    if not reasoning_suffix:
        return question
    if reasoning_suffix.strip() in question:
        return question
    return f"{question.rstrip()}{reasoning_suffix}"


def _get_required_token_id(tokenizer: Any, token: str) -> int:
    """Resolve one tokenizer token name into an ID and fail fast if missing."""
    token_id = tokenizer.convert_tokens_to_ids(token)
    if token_id is None:
        raise ValueError(f"Tokenizer does not define required token {token!r}.")
    unk_token_id = getattr(tokenizer, "unk_token_id", None)
    if unk_token_id is not None and int(token_id) == int(unk_token_id):
        token_string = getattr(tokenizer, "unk_token", None)
        raise ValueError(f"Tokenizer maps required token {token!r} to unknown token {token_string!r}.")
    return int(token_id)


# Preserve the original method docstring literals during relocation.
# fmt: off
def _build_vqa_user_turn_with_visual_blocks(
    self,
    tokenizer: Any,
    question: str,
    image_token_counts_by_visual: list[int],
    image_token_block_counts_by_visual: list[list[int]] | None = None,
    image_token_block_prefixes_by_visual: list[list[str]] | None = None,
    visual_media_types: list[str] | None = None,
) -> tuple[list[int], list[int]]:
    """Build one multimodal user turn and return image-pad offsets per visual."""
    if not image_token_counts_by_visual:
        raise ValueError("VQA prompt construction requires at least one visual token block.")
    if any(int(token_count) <= 0 for token_count in image_token_counts_by_visual):
        raise ValueError(f"Visual token counts must be positive, got {image_token_counts_by_visual!r}.")
    if visual_media_types is None:
        normalized_visual_media_types = ["image"] * len(image_token_counts_by_visual)
    else:
        normalized_visual_media_types = [str(media_type).lower() for media_type in visual_media_types]
        if len(normalized_visual_media_types) != len(image_token_counts_by_visual):
            raise ValueError(
                "Visual media types do not match visual-token counts: "
                f"{len(normalized_visual_media_types)} != {len(image_token_counts_by_visual)}."
            )
        invalid_media_types = sorted(set(normalized_visual_media_types) - {"image", "video"})
        if invalid_media_types:
            raise ValueError(f"Unsupported visual media types: {invalid_media_types!r}.")

    if image_token_block_counts_by_visual is None:
        token_block_counts_by_visual = [[int(token_count)] for token_count in image_token_counts_by_visual]
    else:
        token_block_counts_by_visual = [
            [int(token_count) for token_count in block_counts]
            for block_counts in image_token_block_counts_by_visual
        ]
        if len(token_block_counts_by_visual) != len(image_token_counts_by_visual):
            raise ValueError(
                "Visual token-block groups do not match visual-token counts: "
                f"{len(token_block_counts_by_visual)} != {len(image_token_counts_by_visual)}."
            )
        for visual_index, (visual_token_count, block_counts) in enumerate(
            zip(image_token_counts_by_visual, token_block_counts_by_visual)
        ):
            if not block_counts or any(token_count <= 0 for token_count in block_counts):
                raise ValueError(f"Visual {visual_index} has invalid token-block counts {block_counts!r}.")
            if sum(block_counts) != int(visual_token_count):
                raise ValueError(
                    f"Visual {visual_index} token blocks {block_counts!r} do not sum to "
                    f"its total {visual_token_count}."
                )

    if image_token_block_prefixes_by_visual is None:
        token_block_prefixes_by_visual = [[""] * len(block_counts) for block_counts in token_block_counts_by_visual]
    else:
        token_block_prefixes_by_visual = [
            [str(prefix) for prefix in block_prefixes] for block_prefixes in image_token_block_prefixes_by_visual
        ]
        if len(token_block_prefixes_by_visual) != len(token_block_counts_by_visual):
            raise ValueError(
                "Visual token-block prefix groups do not match token-block groups: "
                f"{len(token_block_prefixes_by_visual)} != {len(token_block_counts_by_visual)}."
            )
        for visual_index, (block_counts, block_prefixes) in enumerate(
            zip(token_block_counts_by_visual, token_block_prefixes_by_visual)
        ):
            if len(block_prefixes) != len(block_counts):
                raise ValueError(
                    f"Visual {visual_index} has {len(block_prefixes)} token-block prefixes for "
                    f"{len(block_counts)} token blocks."
                )

    def _encode(text: str) -> list[int]:
        return tokenizer.encode(text, add_special_tokens=False)

    image_placeholder = "<image>"
    num_visuals = len(image_token_counts_by_visual)
    normalized_question = str(question).strip()
    placeholder_count = normalized_question.count(image_placeholder)
    if num_visuals == 1:
        if placeholder_count > 1:
            raise ValueError(f"VQA prompt has {placeholder_count} image placeholders for one visual input.")
    else:
        if placeholder_count == 0:
            visual_placeholders = "\n".join(image_placeholder for _ in image_token_counts_by_visual)
            normalized_question = f"{visual_placeholders}\n{normalized_question}".strip()
        elif placeholder_count != num_visuals:
            raise ValueError(
                f"VQA prompt has {placeholder_count} image placeholders for {num_visuals} visual inputs."
            )

    if self.spec.family == QWEN3_SPEC.family:
        im_start_id = QWEN3_IM_START_TOKEN_ID
        im_end_id = QWEN3_IM_END_TOKEN_ID
        vision_start_id = QWEN3_VISION_START_TOKEN_ID
        vision_end_id = QWEN3_VISION_END_TOKEN_ID
    elif self.spec.family == NEMOTRON_2B_SPEC.family:
        im_start_id = _get_required_token_id(tokenizer, NEMOTRON_2B_IM_START_TOKEN)
        im_end_id = _get_required_token_id(tokenizer, NEMOTRON_2B_IM_END_TOKEN)
        vision_start_id = self.spec.vision_start_token_id
        vision_end_id = self.spec.vision_end_token_id
    else:
        raise NotImplementedError(
            f"VQA prompt construction is not implemented for text decoder family {self.spec.family!r}."
        )

    user_turn = [im_start_id] + _encode("user\n")
    image_pad_offsets: list[int] = []
    remaining_text = normalized_question
    visual_index = 0
    visual_type_counts = {
        media_type: normalized_visual_media_types.count(media_type) for media_type in {"image", "video"}
    }
    add_vision_id = any(visual_count > 1 for visual_count in visual_type_counts.values())
    visual_ordinal_by_type = {"image": 0, "video": 0}
    while image_placeholder in remaining_text:
        placeholder_index = remaining_text.find(image_placeholder)
        before_text = remaining_text[:placeholder_index]
        remaining_text = remaining_text[placeholder_index + len(image_placeholder) :]
        user_turn.extend(_encode(before_text))
        visual_media_type = normalized_visual_media_types[visual_index]
        visual_pad_id = self.video_token_id if visual_media_type == "video" else self.image_token_id
        visual_ordinal_by_type[visual_media_type] += 1
        if add_vision_id:
            user_turn.extend(
                _encode(
                    densevl_add_vision_id_text(
                        visual_media_type,
                        visual_ordinal_by_type[visual_media_type],
                    )
                )
            )
        for block_token_count, block_prefix in zip(
            token_block_counts_by_visual[visual_index],
            token_block_prefixes_by_visual[visual_index],
        ):
            user_turn.extend(_encode(block_prefix))
            image_pad_offsets.append(len(user_turn) + 1)
            user_turn.extend([vision_start_id])
            user_turn.extend([visual_pad_id] * block_token_count)
            user_turn.extend([vision_end_id])
        visual_index += 1
    if image_pad_offsets:
        user_turn.extend(_encode(remaining_text))
    else:
        visual_pad_id = self.video_token_id if normalized_visual_media_types[0] == "video" else self.image_token_id
        for block_token_count, block_prefix in zip(
            token_block_counts_by_visual[0],
            token_block_prefixes_by_visual[0],
        ):
            user_turn.extend(_encode(block_prefix))
            image_pad_offsets.append(len(user_turn) + 1)
            user_turn.extend([vision_start_id])
            user_turn.extend([visual_pad_id] * block_token_count)
            user_turn.extend([vision_end_id])
        user_turn.extend(_encode("\n"))
        user_turn.extend(_encode(normalized_question))

    user_turn.extend([im_end_id])
    user_turn.extend(_encode("\n"))
    return user_turn, image_pad_offsets
# fmt: on
