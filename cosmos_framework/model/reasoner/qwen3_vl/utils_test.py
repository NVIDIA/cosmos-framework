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

"""Native Qwen3-VL causal-mask helpers."""

from types import SimpleNamespace

import pytest
import torch

from cosmos_framework.model.reasoner.qwen3_vl.utils import (
    create_causal_mask,
    create_sliding_window_causal_mask,
)


def _additive_mask(lengths: tuple[int, ...], length: int, dtype: torch.dtype, window: int | None) -> torch.Tensor:
    """0 where key ``k`` is visible from query ``q`` of a row with ``size`` valid tokens, else ``finfo.min``."""
    minimum = torch.finfo(dtype).min

    def visible(query: int, key: int, size: int) -> bool:
        return key <= query and key < size and (window is None or key > query - window)

    return torch.tensor(
        [
            [[[0.0 if visible(query, key, size) else minimum for key in range(length)] for query in range(length)]]
            for size in lengths
        ],
        dtype=dtype,
    )  # [B,1,T,T]


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("mask_dtype", [torch.int64, torch.bool], ids=["int64", "bool"])
def test_eager_masks_apply_a_right_padded_attention_mask(mask_dtype: torch.dtype) -> None:
    lengths, length = (3, 5), 5
    attention_mask = torch.tensor([[1] * size + [0] * (length - size) for size in lengths], dtype=mask_dtype)  # [B,T]
    input_embeds = torch.zeros(len(lengths), length, 4, dtype=torch.bfloat16)  # [B,T,D]
    cache_position = torch.arange(length)  # [T]
    config = SimpleNamespace(_attn_implementation="eager", sliding_window=2)

    causal = create_causal_mask(config, input_embeds, attention_mask, cache_position, None)  # [B,1,T,T]
    sliding = create_sliding_window_causal_mask(config, input_embeds, attention_mask, cache_position, None)

    torch.testing.assert_close(causal, _additive_mask(lengths, length, input_embeds.dtype, None), rtol=0, atol=0)
    torch.testing.assert_close(sliding, _additive_mask(lengths, length, input_embeds.dtype, 2), rtol=0, atol=0)
