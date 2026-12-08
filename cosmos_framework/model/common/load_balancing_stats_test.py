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

from cosmos_framework.model.common.load_balancing_stats import compute_sample_lbl_stats


@pytest.mark.L0
@pytest.mark.CPU
def test_compute_sample_lbl_stats_preserves_packed_boundaries() -> None:
    routing_probabilities = torch.tensor(
        [
            [0.7, 0.2, 0.1],
            [0.1, 0.8, 0.1],
            [0.6, 0.1, 0.3],
            [0.1, 0.2, 0.7],
        ]
    )  # [N,E]
    expert_indices = torch.tensor(
        [
            [0, 1],
            [1, 1],
            [2, 0],
            [2, 2],
        ]
    )  # [N,K]
    sample_ids = torch.tensor([0, 1, 1, 1])  # [N]

    counts, num_tokens, probability_sums = compute_sample_lbl_stats(
        routing_probabilities,
        expert_indices,
        sample_ids,
        num_samples=2,
    )

    torch.testing.assert_close(counts, torch.tensor([[1, 1, 0], [1, 2, 3]]))  # [B,E]
    torch.testing.assert_close(num_tokens, torch.tensor([[1], [3]]))  # [B,1]
    torch.testing.assert_close(
        probability_sums,
        torch.tensor([[0.7, 0.2, 0.1], [0.8, 1.1, 1.1]]),  # [B,E]
    )


@pytest.mark.L0
@pytest.mark.CPU
def test_compute_sample_lbl_stats_ignores_cp_padding_and_noncontiguous_samples() -> None:
    routing_probabilities = torch.tensor(
        [
            [0.9, 0.1],
            [0.2, 0.8],
            [0.4, 0.6],
            [0.7, 0.3],
            [0.5, 0.5],
        ]
    )  # [N,E]
    expert_indices = torch.tensor([[0], [1], [1], [0], [0]])  # [N,K]
    sample_ids = torch.tensor([1, 0, 2, 1, 2])  # [N], sample ID 2 is the padding sentinel

    counts, num_tokens, probability_sums = compute_sample_lbl_stats(
        routing_probabilities,
        expert_indices,
        sample_ids,
        num_samples=2,
    )

    torch.testing.assert_close(counts, torch.tensor([[0, 1], [2, 0]]))  # [B,E]
    torch.testing.assert_close(num_tokens, torch.tensor([[1], [2]]))  # [B,1]
    torch.testing.assert_close(probability_sums, torch.tensor([[0.2, 0.8], [1.6, 0.4]]))  # [B,E]


@pytest.mark.L0
@pytest.mark.CPU
def test_cp_shard_sample_stats_sum_to_unsharded_stats() -> None:
    routing_probabilities = torch.tensor(
        [
            [0.8, 0.2],
            [0.7, 0.3],
            [0.1, 0.9],
            [0.4, 0.6],
        ]
    )  # [N,E]
    expert_indices = torch.tensor([[0], [1], [1], [0]])  # [N,K]
    sample_ids = torch.tensor([0, 0, 0, 1])  # [N], sample 0 crosses the CP shard boundary
    expected_stats = compute_sample_lbl_stats(
        routing_probabilities,
        expert_indices,
        sample_ids,
        num_samples=2,
    )

    rank0_stats = compute_sample_lbl_stats(
        routing_probabilities[:2],
        expert_indices[:2],
        sample_ids[:2],
        num_samples=2,
    )
    rank1_stats = compute_sample_lbl_stats(
        routing_probabilities[2:],
        expert_indices[2:],
        sample_ids[2:],
        num_samples=2,
    )

    for expected, rank0, rank1 in zip(expected_stats, rank0_stats, rank1_stats):
        torch.testing.assert_close(rank0 + rank1, expected)
