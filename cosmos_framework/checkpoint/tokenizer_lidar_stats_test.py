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

from cosmos_framework.checkpoint.tokenizer_lidar import parse_lidar_checkpoint_stats, parse_lidar_stats

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_lidar_stats_preserve_bounds_and_accept_legacy_payloads() -> None:
    mean, std, min_range, max_range = parse_lidar_stats(
        {"mean": torch.zeros(2), "std": torch.ones(2), "min_range": 1.0, "max_range": 105.0}
    )
    assert mean.shape == std.shape == (2,)
    assert (min_range, max_range) == (1.0, 105.0)

    _, _, legacy_min, legacy_max = parse_lidar_stats((torch.zeros(2), torch.ones(2)))
    assert legacy_min is legacy_max is None


def test_lidar_stats_can_be_read_from_training_checkpoint() -> None:
    mean, std, min_range, max_range = parse_lidar_checkpoint_stats(
        {
            "model": {
                "latent_mean": torch.tensor([1.0, 2.0]),
                "latent_std": torch.tensor([3.0, 4.0]),
                "min_range": torch.tensor(1.0),
                "max_range": torch.tensor(105.0),
            }
        }
    )

    torch.testing.assert_close(mean, torch.tensor([1.0, 2.0]))
    torch.testing.assert_close(std, torch.tensor([3.0, 4.0]))
    assert (min_range, max_range) == (1.0, 105.0)

    _, _, min_range, max_range = parse_lidar_checkpoint_stats(
        {
            "model": {
                "latent_mean": torch.tensor([1.0, 2.0]),
                "latent_std": torch.tensor([3.0, 4.0]),
            }
        }
    )
    assert min_range is max_range is None
