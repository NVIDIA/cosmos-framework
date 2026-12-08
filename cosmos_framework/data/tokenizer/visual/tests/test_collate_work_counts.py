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

"""Tests for cluster-aggregated tokenizer performance telemetry."""

from __future__ import annotations

import pytest
import torch

pytestmark = [pytest.mark.CPU, pytest.mark.L1]


def test_packed_collate_emits_compact_host_work_counts_without_padding() -> None:
    """Packed collation should reduce realized segment lengths to four host integers."""
    from cosmos_framework.data.tokenizer.visual.collate import (
        PACKED_TEXT_WORK_COUNTS_KEY,
        get_sparse_pack_collate_fn,
    )

    def _sample(sequence_length: int) -> dict[str, torch.Tensor]:
        return {
            "feats": torch.zeros(1, 4),  # [N,D]
            "coords": torch.zeros(1, 4, dtype=torch.long),  # [N,4]
            "text_inputs": torch.arange(sequence_length, dtype=torch.long),  # [S]
            "text_targets": torch.arange(sequence_length, dtype=torch.long),  # [S]
            "image_patch_indices": torch.empty(0, dtype=torch.long),  # [0]
        }

    collate_fn = get_sparse_pack_collate_fn(
        max_seq_len=5,
        packed_batch_size=2,
        output_segment_ids=True,
        pad_to_max_seq_len=False,
    )
    result = collate_fn([_sample(3), _sample(2), _sample(4)])

    assert result[PACKED_TEXT_WORK_COUNTS_KEY] == {
        "natten_compute_tokens": 9,
        "natten_attention_pairs": 19,
        "sdpa_compute_tokens": 10,
        "sdpa_attention_pairs": 22,
    }


def test_unsegmented_collate_counts_standard_decoder_tail_trim() -> None:
    """Unsegmented work should match the common non-padding length forwarded by the decoder."""
    from cosmos_framework.data.tokenizer.visual.collate import (
        PACKED_TEXT_WORK_COUNTS_KEY,
        get_sparse_pack_collate_fn,
    )

    def _sample() -> dict[str, torch.Tensor]:
        return {
            "feats": torch.zeros(1, 4),  # [N,D]
            "coords": torch.zeros(1, 4, dtype=torch.long),  # [N,4]
            "text_inputs": torch.tensor([1, 2, 3, 4, 5, 0, 0, 0]),  # [S]
            "text_targets": torch.tensor([1, 2, 3, 4, 5, -100, -100, -100]),  # [S]
            "image_patch_indices": torch.empty(0, dtype=torch.long),  # [0]
        }

    collate_fn = get_sparse_pack_collate_fn(
        max_seq_len=8,
        packed_batch_size=2,
        pad_token_id=0,
        output_segment_ids=False,
    )
    result = collate_fn([_sample(), _sample()])

    assert result[PACKED_TEXT_WORK_COUNTS_KEY] == {
        "natten_compute_tokens": 10,
        "natten_attention_pairs": 30,
        "sdpa_compute_tokens": 10,
        "sdpa_attention_pairs": 30,
    }
