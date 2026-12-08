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
"""Focused tests for the canonical reasoner true-packing helper."""

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from cosmos_framework.data.sequence_packing.reasoner.true_packing import (
    TRUE_PACKING_CPU_PREPARED_KEY,
    assert_packing_temporal_inputs_supported,
    build_packed_position_ids,
    prepare_true_packing_batch_on_cpu,
)

from cosmos_framework.model.reasoner.qwen3_vl.utils import get_rope_index

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _qwen_config(*, model_type: str = "qwen3_vl") -> SimpleNamespace:
    return SimpleNamespace(
        model_type=model_type,
        vision_config=SimpleNamespace(spatial_merge_size=2),
        image_token_id=101,
        video_token_id=102,
        vision_start_token_id=100,
    )


def test_build_packed_position_ids_resets_each_text_sample_and_zeroes_tail() -> None:
    input_ids = torch.tensor([[11, 12, 13, 21, 22, 0, 0, 0]], dtype=torch.long)  # [1,S_pad]

    position_ids = build_packed_position_ids(_qwen_config(), input_ids, [3, 2])  # [3,1,S_pad]

    expected_row = torch.tensor([0, 1, 2, 0, 1, 0, 0, 0], dtype=torch.long)  # [S_pad]
    expected = expected_row.view(1, 1, -1).expand(3, -1, -1)  # [3,1,S_pad]
    assert torch.equal(position_ids, expected)


@pytest.mark.parametrize("model_type", ["qwen3_vl"])
@pytest.mark.parametrize("tokens", [[100, 42877, 12], [11, 12, 100], [100, 101, 101], [100, 102, 102]])
def test_packed_text_media_tokens_match_unpacked_positions(model_type: str, tokens: list[int]) -> None:
    """Generated vision delimiters and placeholder IDs do not imply actual media."""
    config = _qwen_config(model_type=model_type)
    input_ids = torch.tensor([tokens + [21, 22] + [0, 0, 0]], dtype=torch.long)  # [1,S_pad]
    batch: dict[str, Any] = {
        "true_packing": True,
        "input_ids": input_ids,
        "packed_cu_seq_lens": torch.tensor([0, 3, 5, 8], dtype=torch.int32),  # [K+2]
        "seq_lens": [3, 2],
    }

    prepare_true_packing_batch_on_cpu(batch, config)

    reference = torch.zeros(3, 1, 8, dtype=torch.long)  # [3,1,S_pad]
    for start, end in ((0, 3), (3, 5)):
        positions, _ = get_rope_index(SimpleNamespace(config=config), input_ids[:, start:end])  # [3,1,L_i], [1,1]
        reference[:, :, start:end] = positions  # [3,1,L_i]
    torch.testing.assert_close(batch["position_ids"], reference, rtol=0, atol=0)
    assert batch[TRUE_PACKING_CPU_PREPARED_KEY] is True


@pytest.mark.parametrize("model_type", ["qwen3_vl"])
def test_prepare_true_packing_batch_adds_positions_mask_and_prepared_marker(model_type: str) -> None:
    batch: dict[str, Any] = {
        "true_packing": True,
        "input_ids": torch.tensor([[11, 12, 13, 21, 22, 0, 0, 0]], dtype=torch.long),  # [1,S_pad]
        "packed_cu_seq_lens": torch.tensor([0, 3, 5, 8], dtype=torch.int32),  # [K+2]
        "seq_lens": [3, 2],
    }
    original_keys = set(batch)

    prepare_true_packing_batch_on_cpu(batch, _qwen_config(model_type=model_type))

    assert set(batch) == original_keys | {"position_ids", "attention_mask", TRUE_PACKING_CPU_PREPARED_KEY}
    assert batch["position_ids"].shape == (3, 1, 8)  # [3,1,S_pad]
    assert torch.equal(batch["attention_mask"], torch.tensor([[True, True, True, True, True, False, False, False]]))
    assert batch[TRUE_PACKING_CPU_PREPARED_KEY] is True


@pytest.mark.parametrize("key", ["video_fps", "fps", "audio_grid_thw", "action_grid_thw"])
def test_packing_temporal_guard_rejects_unproved_inputs(key: str) -> None:
    with pytest.raises(NotImplementedError, match="True-packing position parity is unproven"):
        assert_packing_temporal_inputs_supported({key: torch.ones(1)})  # [1]


def test_packing_temporal_guard_allows_qwen_second_per_grid_ts() -> None:
    assert_packing_temporal_inputs_supported({"second_per_grid_ts": torch.ones(3)})  # [N]


@pytest.mark.parametrize("model_type", ["qwen2_5_vl", "nemotron_vl"])
def test_build_packed_position_ids_rejects_unsupported_reasoner(model_type: str) -> None:
    input_ids = torch.zeros(1, 16, dtype=torch.long)  # [1,S_pad]

    with pytest.raises(NotImplementedError, match="True-packing position ids support"):
        build_packed_position_ids(_qwen_config(model_type=model_type), input_ids, [16])


def test_prepare_true_packing_rejects_missing_video_placeholders() -> None:
    batch = {
        "true_packing": True,
        "input_ids": torch.zeros(1, 16, dtype=torch.long),  # [1,S_pad]
        "packed_cu_seq_lens": torch.tensor([0, 16], dtype=torch.int32),  # [K+1]
        "seq_lens": [16],
        "video_grid_thw": torch.tensor([[2, 4, 4]], dtype=torch.long),  # [num_videos,3]
    }

    with pytest.raises(ValueError, match="visual injection mismatch"):
        prepare_true_packing_batch_on_cpu(batch, _qwen_config())


