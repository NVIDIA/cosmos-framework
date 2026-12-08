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
# isort: skip_file

"""Tests for tokenizer text-decoder multimodal RoPE helpers."""

from __future__ import annotations

import pytest
import torch

from cosmos_framework.model.tokenizer.visual.uniae.models.text_decoder_mrope import (
    build_multimodal_rope_position_ids,
    build_nemotron_mrope_rotary_embeddings,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_multimodal_positions_match_edge_image_layout() -> None:
    """One 2x2 visual block must use the canonical Edge cursor semantics."""
    input_ids = torch.tensor([[10, 20, 22, 22, 22, 22, 21, 30, 0]], dtype=torch.long)  # [B,S]
    segment_ids = torch.tensor([[0, 0, 0, 0, 0, 0, 0, 0, -1]], dtype=torch.long)  # [B,S]
    image_patch_indices = torch.tensor([2, 3, 4, 5], dtype=torch.long)  # [N]
    image_coords = torch.tensor(
        [
            [7, 4, 8, 0],
            [7, 4, 9, 0],
            [7, 5, 8, 0],
            [7, 5, 9, 0],
        ],
        dtype=torch.int32,
    )  # [N,4]

    position_ids = build_multimodal_rope_position_ids(
        input_ids=input_ids,
        image_patch_indices=image_patch_indices,
        image_coords=image_coords,
        segment_ids=segment_ids,
        pad_token_id=0,
        vision_token_id=22,
    )  # [3,B,S]
    expected = torch.tensor(
        [
            [[0, 1, 2, 2, 2, 2, 4, 5, 1]],
            [[0, 1, 2, 2, 3, 3, 4, 5, 1]],
            [[0, 1, 2, 3, 2, 3, 4, 5, 1]],
        ],
        dtype=torch.long,
    )  # [3,B,S]

    torch.testing.assert_close(position_ids, expected)


def test_multimodal_positions_accept_distinct_image_and_video_tokens() -> None:
    """The shared mRoPE builder must validate the union of Edge placeholder IDs."""
    input_ids = torch.tensor([[20, 19, 21, 30, 20, 18, 21]], dtype=torch.long)  # [B,S]
    image_patch_indices = torch.tensor([1, 5], dtype=torch.long)  # [N]
    image_coords = torch.tensor([[0, 0, 0, 0], [1, 0, 0, 0]], dtype=torch.int32)  # [N,4]

    position_ids = build_multimodal_rope_position_ids(
        input_ids=input_ids,
        image_patch_indices=image_patch_indices,
        image_coords=image_coords,
        segment_ids=None,
        pad_token_id=0,
        vision_token_id=(18, 19),
    )  # [3,B,S]

    assert position_ids.shape == (3, 1, 7)


def test_multimodal_positions_reset_each_packed_segment() -> None:
    """Independent packed samples must each restart their mRoPE cursor at zero."""
    input_ids = torch.tensor([[10, 22, 22, 22, 22, 11, 12, 10, 22, 11, 12, 0]], dtype=torch.long)  # [B,S]
    segment_ids = torch.tensor([[0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, -1]], dtype=torch.long)  # [B,S]
    image_patch_indices = torch.tensor([1, 2, 3, 4, 8], dtype=torch.long)  # [N]
    image_coords = torch.tensor(
        [
            [0, 3, 0, 0, 0],
            [0, 3, 0, 1, 0],
            [0, 3, 1, 0, 0],
            [0, 3, 1, 1, 0],
            [1, 9, 5, 7, 0],
        ],
        dtype=torch.int32,
    )  # [N,5]

    position_ids = build_multimodal_rope_position_ids(
        input_ids=input_ids,
        image_patch_indices=image_patch_indices,
        image_coords=image_coords,
        segment_ids=segment_ids,
        pad_token_id=0,
        vision_token_id=22,
    )  # [3,B,S]

    assert torch.equal(position_ids[:, 0, 0], torch.tensor([0, 0, 0], dtype=torch.long))
    assert torch.equal(position_ids[:, 0, 5], torch.tensor([3, 3, 3], dtype=torch.long))
    assert torch.equal(position_ids[:, 0, 7], torch.tensor([0, 0, 0], dtype=torch.long))
    assert torch.equal(position_ids[:, 0, 8], torch.tensor([1, 1, 1], dtype=torch.long))
    assert torch.equal(position_ids[:, 0, 9], torch.tensor([2, 2, 2], dtype=torch.long))
    assert torch.equal(position_ids[:, 0, 11], torch.tensor([1, 1, 1], dtype=torch.long))


def test_multimodal_positions_preserve_separate_timestamped_visual_blocks() -> None:
    """Separated frame blocks must advance through their intervening timestamp text."""
    input_ids = torch.tensor([[10, 22, 22, 30, 31, 22, 22, 11]], dtype=torch.long)  # [B,S]
    segment_ids = torch.zeros_like(input_ids)  # [B,S]
    image_patch_indices = torch.tensor([1, 2, 5, 6], dtype=torch.long)  # [N]
    image_coords = torch.tensor(
        [
            [4, 0, 0, 0],
            [4, 0, 1, 0],
            [9, 5, 7, 0],
            [9, 5, 8, 0],
        ],
        dtype=torch.int32,
    )  # [N,4]

    position_ids = build_multimodal_rope_position_ids(
        input_ids=input_ids,
        image_patch_indices=image_patch_indices,
        image_coords=image_coords,
        segment_ids=segment_ids,
        pad_token_id=0,
        vision_token_id=22,
    )  # [3,B,S]

    assert torch.equal(position_ids[:, 0, 3], torch.tensor([3, 3, 3], dtype=torch.long))
    assert torch.equal(position_ids[:, 0, 4], torch.tensor([4, 4, 4], dtype=torch.long))
    assert torch.equal(position_ids[:, 0, 5], torch.tensor([5, 5, 5], dtype=torch.long))
    assert torch.equal(position_ids[:, 0, 6], torch.tensor([5, 5, 6], dtype=torch.long))
    assert torch.equal(position_ids[:, 0, 7], torch.tensor([7, 7, 7], dtype=torch.long))


def test_multimodal_positions_reject_incomplete_visual_grid() -> None:
    """A malformed visual block must fail instead of silently assigning ambiguous positions."""
    input_ids = torch.tensor([[10, 22, 22, 22, 11]], dtype=torch.long)  # [B,S]
    image_patch_indices = torch.tensor([1, 2, 3], dtype=torch.long)  # [N]
    image_coords = torch.tensor(
        [
            [0, 0, 0, 0],
            [0, 0, 1, 0],
            [0, 1, 0, 0],
        ],
        dtype=torch.int32,
    )  # [N,4]

    with pytest.raises(ValueError, match="dense rectangular"):
        build_multimodal_rope_position_ids(
            input_ids=input_ids,
            image_patch_indices=image_patch_indices,
            image_coords=image_coords,
            segment_ids=None,
            pad_token_id=0,
            vision_token_id=22,
        )


def test_mrope_rotary_matches_one_dimensional_rope_for_text_positions() -> None:
    """Broadcast text positions must reproduce ordinary one-dimensional RoPE exactly."""
    inv_freq = torch.tensor([1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125], dtype=torch.float32)  # [D/2]
    text_positions = torch.tensor([[0, 1, 2]], dtype=torch.long)  # [B,T]
    position_ids = text_positions.unsqueeze(0).expand(3, -1, -1).contiguous()  # [3,B,T]
    reference = torch.empty(1, 1, 0, 12, dtype=torch.float32)  # [B,H,0,D]

    cosine, sine = build_nemotron_mrope_rotary_embeddings(
        inv_freq=inv_freq,
        position_ids=position_ids,
        reference=reference,
        mrope_section=(2, 2, 2),
    )  # each [B,1,T,D]
    frequencies = text_positions.to(dtype=torch.float32).unsqueeze(-1) * inv_freq  # [B,T,D/2]
    doubled_frequencies = torch.cat([frequencies, frequencies], dim=-1).unsqueeze(1)  # [B,1,T,D]

    torch.testing.assert_close(cosine, doubled_frequencies.cos())
    torch.testing.assert_close(sine, doubled_frequencies.sin())


def test_mrope_rotary_interleaves_temporal_height_and_width_channels() -> None:
    """Frequency channels must follow Edge's T/H/W interleaving contract."""
    inv_freq = torch.tensor([1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125], dtype=torch.float32)  # [D/2]
    position_ids = torch.tensor([[[1]], [[2]], [[3]]], dtype=torch.long)  # [3,B,T]
    reference = torch.empty(1, 1, 0, 12, dtype=torch.float32)  # [B,H,0,D]

    cosine, sine = build_nemotron_mrope_rotary_embeddings(
        inv_freq=inv_freq,
        position_ids=position_ids,
        reference=reference,
        mrope_section=(2, 2, 2),
    )  # each [B,1,T,D]
    interleaved_frequencies = torch.tensor(
        [1.0, 1.0, 0.75, 0.125, 0.125, 0.09375],
        dtype=torch.float32,
    ).reshape(1, 1, 1, 6)  # [B,1,T,D/2]
    doubled_frequencies = torch.cat(
        [interleaved_frequencies, interleaved_frequencies],
        dim=-1,
    )  # [B,1,T,D]

    torch.testing.assert_close(cosine, doubled_frequencies.cos())
    torch.testing.assert_close(sine, doubled_frequencies.sin())


def test_mrope_rotary_disables_autocast_for_frequency_precision() -> None:
    """Rotary frequency math must retain Edge's FP32 behavior under training autocast."""
    inv_freq = torch.tensor([1.0, 0.1, 0.01, 0.001, 0.0001, 0.00001], dtype=torch.float32)  # [D/2]
    position_ids = torch.tensor(
        [
            [[8191, 8192]],
            [[4095, 4096]],
            [[2047, 2048]],
        ],
        dtype=torch.long,
    )  # [3,B,T]
    reference = torch.empty(1, 1, 0, 12, dtype=torch.float32)  # [B,H,0,D]

    expected_cosine, expected_sine = build_nemotron_mrope_rotary_embeddings(
        inv_freq=inv_freq,
        position_ids=position_ids,
        reference=reference,
        mrope_section=(2, 2, 2),
    )  # each [B,1,T,D]
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        actual_cosine, actual_sine = build_nemotron_mrope_rotary_embeddings(
            inv_freq=inv_freq,
            position_ids=position_ids,
            reference=reference,
            mrope_section=(2, 2, 2),
        )  # each [B,1,T,D]

    torch.testing.assert_close(actual_cosine, expected_cosine)
    torch.testing.assert_close(actual_sine, expected_sine)
