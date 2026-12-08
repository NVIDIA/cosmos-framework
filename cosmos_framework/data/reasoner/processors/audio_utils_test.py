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

import pytest
import torch

from cosmos_framework.data.reasoner.processors.audio_utils import (
    AUDIO_END_TOKEN,
    AUDIO_PAD_TOKEN,
    AUDIO_START_TOKEN,
    add_audio_special_tokens,
    build_audio_timeline_text,
    expand_audio_placeholders_in_text,
    get_audio_only_timestamps,
    get_audio_segment_token_lengths,
    get_qwen_video_timestamps,
    splice_audio_segments_after_video_chunks,
)
from cosmos_framework.data.reasoner.processors.parakeet_audio_processor import ParakeetAudioProcessor


class _FakeTokenizer:
    unk_token_id: int = 0

    def __init__(self, vocabulary: dict[str, int] | None = None) -> None:
        self.vocabulary = vocabulary or {
            AUDIO_START_TOKEN: 41,
            AUDIO_PAD_TOKEN: 73,
            AUDIO_END_TOKEN: 109,
        }

    def get_vocab(self) -> dict[str, int]:
        return self.vocabulary.copy()

    def convert_tokens_to_ids(self, tokens: str) -> int:
        return self.vocabulary.get(tokens, self.unk_token_id)

    def add_tokens(self, new_tokens: list[str]) -> int:
        for token in new_tokens:
            self.vocabulary[token] = max(self.vocabulary.values(), default=-1) + 1
        return len(new_tokens)


@pytest.mark.L0
@pytest.mark.CPU
def test_add_audio_special_tokens_registers_dedicated_tokens_idempotently() -> None:
    tokenizer = _FakeTokenizer({"ordinary": 7})

    registered_tokens = add_audio_special_tokens(tokenizer)
    repeated_tokens = add_audio_special_tokens(tokenizer)

    assert registered_tokens.tokens == (AUDIO_START_TOKEN, AUDIO_PAD_TOKEN, AUDIO_END_TOKEN)
    assert registered_tokens.token_ids == (8, 9, 10)
    assert repeated_tokens == registered_tokens
    assert tokenizer.get_vocab() == {
        "ordinary": 7,
        AUDIO_START_TOKEN: 8,
        AUDIO_PAD_TOKEN: 9,
        AUDIO_END_TOKEN: 10,
    }


@pytest.mark.L0
@pytest.mark.CPU
def test_add_audio_special_tokens_reuses_explicit_reserved_slots_without_expanding_vocab() -> None:
    reserved_tokens = ("<RESERVED_AUDIO_START>", "<RESERVED_AUDIO_PAD>", "<RESERVED_AUDIO_END>")
    reserved_token_ids = (101, 203, 307)
    tokenizer = _FakeTokenizer(
        {
            "ordinary": 7,
            reserved_tokens[0]: reserved_token_ids[0],
            reserved_tokens[1]: reserved_token_ids[1],
            reserved_tokens[2]: reserved_token_ids[2],
        }
    )
    vocabulary_before = tokenizer.get_vocab()

    registered_tokens = add_audio_special_tokens(tokenizer, reserved_tokens=reserved_tokens)

    assert registered_tokens.tokens == reserved_tokens
    assert registered_tokens.token_ids == reserved_token_ids
    assert tokenizer.get_vocab() == vocabulary_before


@pytest.mark.L0
@pytest.mark.CPU
def test_expand_audio_placeholders_in_text_preserves_clip_order() -> None:
    text = f"first={AUDIO_PAD_TOKEN}; second={AUDIO_PAD_TOKEN}"

    expanded = expand_audio_placeholders_in_text(
        text,
        torch.tensor([1, 3]),
        audio_timestamps=[[0.125], [0.125]],
    )

    assert expanded == (
        f"first={AUDIO_START_TOKEN}<0.1 seconds>{AUDIO_PAD_TOKEN}{AUDIO_END_TOKEN}; "
        f"second={AUDIO_START_TOKEN}<0.1 seconds>{AUDIO_PAD_TOKEN * 3}{AUDIO_END_TOKEN}"
    )


@pytest.mark.L0
@pytest.mark.CPU
def test_expand_audio_placeholders_in_text_requires_one_marker_per_clip() -> None:
    with pytest.raises(ValueError, match="placeholder count"):
        expand_audio_placeholders_in_text("no marker", [2], audio_timestamps=[[0.125]])


@pytest.mark.L0
@pytest.mark.CPU
def test_audio_timeline_uses_qwen_timestamps_and_keeps_the_tail() -> None:
    timestamps = get_qwen_video_timestamps(num_frames=8, fps=4.0, temporal_patch_size=2)

    timeline = build_audio_timeline_text(26, timestamps)

    assert timestamps == [0.125, 0.625, 1.125, 1.625]
    assert timeline == (
        f"{AUDIO_START_TOKEN}<0.1 seconds>{AUDIO_PAD_TOKEN * 5}"
        f"<0.6 seconds>{AUDIO_PAD_TOKEN * 6}"
        f"<1.1 seconds>{AUDIO_PAD_TOKEN * 7}"
        f"<1.6 seconds>{AUDIO_PAD_TOKEN * 8}{AUDIO_END_TOKEN}"
    )
    assert timeline.count(AUDIO_PAD_TOKEN) == 26

    segment_lengths = [5, 6, 7, 8]
    cursor = 0
    for timestamp_index, segment_length in enumerate(segment_lengths):
        for token_index in range(cursor, cursor + segment_length):
            token_time = token_index * 0.08
            closest_timestamp_index = min(
                range(len(timestamps)),
                key=lambda index: abs(token_time - timestamps[index]),
            )
            assert closest_timestamp_index == timestamp_index
        cursor += segment_length

    assert get_qwen_video_timestamps(num_frames=3, fps=4.0, temporal_patch_size=2) == [0.125, 0.5]
    assert get_qwen_video_timestamps(num_frames=4, fps=4.0, temporal_patch_size=1) == [0.0, 0.25, 0.5, 0.75]
    assert get_audio_only_timestamps(num_audio_tokens=10, temporal_patch_size=2) == [0.125, 0.5]
    assert build_audio_timeline_text(4, [0.16]) == (
        f"{AUDIO_START_TOKEN}<0.2 seconds>{AUDIO_PAD_TOKEN * 4}{AUDIO_END_TOKEN}"
    )

    parakeet_token_timestamps = ParakeetAudioProcessor.get_token_timestamps(320)
    assert len(parakeet_token_timestamps) == 41
    assert get_audio_segment_token_lengths(
        41,
        get_qwen_video_timestamps(num_frames=20, fps=6.25, temporal_patch_size=2),
        audio_token_timestamps=parakeet_token_timestamps,
    ) == [4, 4, 4, 4, 4, 4, 4, 4, 4, 5]


@pytest.mark.L0
@pytest.mark.CPU
def test_audio_segments_splice_after_their_ordered_video_chunks() -> None:
    timestamp_id = 10
    vision_start_id = 11
    video_pad_id = 12
    image_pad_id = 13
    vision_end_id = 14
    audio_token_ids = (20, 21, 22)
    native_input_ids = torch.tensor(
        [
            1,
            vision_start_id,
            image_pad_id,
            vision_end_id,
            timestamp_id,
            vision_start_id,
            video_pad_id,
            vision_end_id,
            timestamp_id,
            vision_start_id,
            video_pad_id,
            vision_end_id,
            timestamp_id,
            vision_start_id,
            video_pad_id,
            vision_end_id,
            2,
        ]
    )

    output = splice_audio_segments_after_video_chunks(
        native_input_ids,
        [1, 2],
        [None, [2, 0]],
        audio_token_ids=audio_token_ids,
        video_pad_token_id=video_pad_id,
        vision_end_token_id=vision_end_id,
    )

    assert output.tolist() == [
        1,
        vision_start_id,
        image_pad_id,
        vision_end_id,
        timestamp_id,
        vision_start_id,
        video_pad_id,
        vision_end_id,
        timestamp_id,
        vision_start_id,
        video_pad_id,
        vision_end_id,
        audio_token_ids[0],
        audio_token_ids[1],
        audio_token_ids[1],
        audio_token_ids[2],
        timestamp_id,
        vision_start_id,
        video_pad_id,
        vision_end_id,
        audio_token_ids[0],
        audio_token_ids[2],
        2,
    ]
    restored = output.tolist()
    while audio_token_ids[0] in restored:
        start = restored.index(audio_token_ids[0])
        end = restored.index(audio_token_ids[2], start)
        del restored[start : end + 1]
    assert restored == native_input_ids.tolist()
    assert get_audio_segment_token_lengths(26, [0.125, 0.625, 1.125, 1.625]) == [5, 6, 7, 8]
    assert get_audio_segment_token_lengths(4, []) == [4]
    assert build_audio_timeline_text(4, []) == f"{AUDIO_START_TOKEN}{AUDIO_PAD_TOKEN * 4}{AUDIO_END_TOKEN}"

    with pytest.raises(ValueError):
        splice_audio_segments_after_video_chunks(
            native_input_ids,
            [1, 2],
            [None, [2]],
            audio_token_ids=audio_token_ids,
            video_pad_token_id=video_pad_id,
            vision_end_token_id=vision_end_id,
        )
