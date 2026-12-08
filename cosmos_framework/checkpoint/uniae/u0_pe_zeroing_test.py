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

"""Tests for the promoted Unified encoder-and-decoder APE-zero transform."""

import pytest
import torch

from cosmos_framework.checkpoint.uniae.u0_pe_zeroing import (
    DECODER_PE_EMA_KEY,
    DECODER_PE_REGULAR_KEY,
    ENCODER_PE_EMA_KEY,
    ENCODER_PE_REGULAR_KEY,
    zero_unified_encoder_decoder_ape_state,
)

pytestmark = [pytest.mark.L0]


def _synchronized_state() -> dict[str, torch.Tensor]:
    """Return a compact U0-like state with synchronized trainable and EMA APE."""
    encoder_regular = torch.arange(12, dtype=torch.float32).reshape(4, 3).to(torch.bfloat16)  # [H*W,C]
    decoder_regular = (torch.arange(12, dtype=torch.float32) + 20).reshape(4, 3).to(torch.bfloat16)  # [H*W,C]
    return {
        ENCODER_PE_REGULAR_KEY: encoder_regular,
        ENCODER_PE_EMA_KEY: encoder_regular.to(torch.float32),  # [H*W,C]
        DECODER_PE_REGULAR_KEY: decoder_regular,
        DECODER_PE_EMA_KEY: decoder_regular.to(torch.float32),  # [H*W,C]
        "network.proj.weight": torch.tensor([7.0]),  # [1]
    }


def test_unified_encoder_decoder_ape_zeroing_changes_exactly_four_tensors() -> None:
    """The production transform must zero both APE tables and EMA copies without other drift."""
    original_state = _synchronized_state()

    transformed_state, report = zero_unified_encoder_decoder_ape_state(original_state)

    assert report.entry_count == 4
    assert report.channel_count == 3
    assert transformed_state["network.proj.weight"] is original_state["network.proj.weight"]
    changed_keys = {
        key for key, original_value in original_state.items() if not torch.equal(transformed_state[key], original_value)
    }
    assert changed_keys == {
        ENCODER_PE_REGULAR_KEY,
        ENCODER_PE_EMA_KEY,
        DECODER_PE_REGULAR_KEY,
        DECODER_PE_EMA_KEY,
    }
    for key in changed_keys:
        assert torch.count_nonzero(transformed_state[key]).item() == 0
        assert transformed_state[key].dtype == original_state[key].dtype
        assert transformed_state[key].shape == original_state[key].shape


def test_unified_encoder_decoder_ape_zeroing_rejects_unsynchronized_ema() -> None:
    """Malformed regular/EMA state must fail before a derived checkpoint can be published."""
    state = _synchronized_state()
    state[DECODER_PE_EMA_KEY] = torch.ones(4, 3, dtype=torch.float32)  # [H*W,C]

    with pytest.raises(ValueError, match="decoder learned-PE regular and EMA values are not exactly synchronized"):
        zero_unified_encoder_decoder_ape_state(state)


def test_unified_encoder_decoder_ape_zeroing_rejects_schema_drift() -> None:
    """Encoder and decoder APE tables must retain the shared production schema."""
    state = _synchronized_state()
    decoder_regular = torch.zeros(5, 3, dtype=torch.bfloat16)  # [H*W,C]
    state[DECODER_PE_REGULAR_KEY] = decoder_regular
    state[DECODER_PE_EMA_KEY] = decoder_regular.to(torch.float32)  # [H*W,C]

    with pytest.raises(ValueError, match="schemas differ"):
        zero_unified_encoder_decoder_ape_state(state)


def test_unified_encoder_decoder_ape_zeroing_rejects_non_matrix_ape() -> None:
    """Only flattened learned-APE matrices can be transformed."""
    state = _synchronized_state()
    encoder_regular = torch.zeros(4, dtype=torch.bfloat16)  # [H*W]
    state[ENCODER_PE_REGULAR_KEY] = encoder_regular
    state[ENCODER_PE_EMA_KEY] = encoder_regular.to(torch.float32)  # [H*W]

    with pytest.raises(ValueError, match=r"shape \[H\*W,C\]"):
        zero_unified_encoder_decoder_ape_state(state)
