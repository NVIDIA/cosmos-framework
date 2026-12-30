# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import pytest
import torch
from triton.runtime.interpreter import InterpretedFunction

from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts import native_kernels
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.native_kernels import (
    _padded_token_count,
    _permute,
    _unpermute,
)

pytestmark = pytest.mark.L1


def _ceil_to_alignment(value: int, alignment: int) -> int:
    """Clamp to at least ``alignment`` then round up to the next multiple (matches ``_generate_permute_indices``)."""
    return ((max(value, alignment) + alignment - 1) // alignment) * alignment


# ---------------------------------------------------------------------------
# Tests for the token-group permutation helpers merged in from moe_utils.py.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("num_tokens", "num_experts_per_ep_rank", "alignment", "expected"),
    [
        (10, 2, 8, 32),  # 10 + 2*8 = 26 -> ceil to next multiple of 8 = 32
        (16, 4, 8, 48),  # 16 + 4*8 = 48 -> already aligned
        (10, 2, 16, 48),  # 10 + 2*16 = 42 -> ceil to next multiple of 16 = 48
        (0, 1, 8, 8),  # 0 + 1*8 = 8
    ],
)
@pytest.mark.CPU
def test_padded_token_count(num_tokens: int, num_experts_per_ep_rank: int, alignment: int, expected: int) -> None:
    result = _padded_token_count(num_tokens, num_experts_per_ep_rank, alignment)
    assert result == expected


@pytest.mark.parametrize(
    ("token_counts", "expert_rows"),
    [
        # Single rank; a group spans more than one Triton block.
        ([131, 0, 5, 2], [list(range(131)), [], list(range(131, 136)), [136, 137]]),
        # Empty expert and source rank.
        (
            [131, 0, 5, 0, 0, 0, 0, 7, 2, 0, 1, 0, 0, 0, 0, 0],
            [list(range(131)) + [143, 144], [], list(range(131, 136)) + [145], list(range(136, 143))],
        ),
        ([0] * 8, [[], [], [], []]),  # All padding across two ranks.
    ],
)
@pytest.mark.parametrize("alignment", [8, 16])
@pytest.mark.parametrize(
    "device", [pytest.param("cpu", marks=pytest.mark.CPU), pytest.param("cuda", marks=pytest.mark.GPU)]
)
def test_permute_groups_and_restores_tokens(
    monkeypatch: pytest.MonkeyPatch,
    token_counts: list[int],
    expert_rows: list[list[int]],
    alignment: int,
    device: str,
) -> None:
    """Group rows from each source rank, zero-pad experts, then restore the original tokens."""
    if device == "cpu":
        monkeypatch.setattr(
            native_kernels, "_fill_indices_kernel", InterpretedFunction(native_kernels._fill_indices_kernel.fn)
        )
    elif not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    experts_per_rank = 4
    ep_size = len(token_counts) // experts_per_rank
    # Rank-major blocks of per-expert counts: | rank0: E0..E3 | rank1: E0..E3 |
    tokens = torch.tensor(token_counts, dtype=torch.int32, device=device)  # [ep_size*E]
    max_len = _padded_token_count(sum(token_counts), experts_per_rank, alignment)
    inputs = torch.arange(sum(token_counts) * 3, device=device, dtype=torch.float32).reshape(-1, 3)  # [T,3]
    input_shape, permuted, indices, m_sizes = _permute(
        inputs, tokens, experts_per_rank, alignment, ep_size=ep_size
    )  # shape, [max_len,3], [max_len], [E]

    expected_sizes = [_ceil_to_alignment(len(rows), alignment) for rows in expert_rows]
    expected_indices = [
        index
        for rows, size in zip(expert_rows, expected_sizes, strict=True)
        for index in rows + [-1] * (size - len(rows))
    ]
    expected_indices += [-1] * (max_len - len(expected_indices))
    torch.testing.assert_close(indices, torch.tensor(expected_indices, dtype=torch.int32, device=device))  # 2x[max_len]
    torch.testing.assert_close(m_sizes, torch.tensor(expected_sizes, dtype=torch.int32, device=device))  # 2x[E]

    assert torch.count_nonzero(permuted[indices < 0]) == 0  # scalar
    restored = _unpermute(permuted, input_shape, indices)  # [T,3]
    torch.testing.assert_close(restored, inputs)
