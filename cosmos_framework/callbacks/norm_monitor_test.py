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


from __future__ import annotations

from typing import Any

import pytest
import torch
from torch import nn

import cosmos_framework.callbacks.norm_monitor as norm_monitor_module
from cosmos_framework.callbacks.norm_monitor import NormMonitor


@pytest.mark.L0
def test_compute_l2_stats_handles_empty_local_shard() -> None:
    monitor = NormMonitor()
    data = torch.empty((0, 16), dtype=torch.bfloat16)  # [0,16]

    stats = monitor._compute_l2_stats(data)

    assert stats["sq_sum"].shape == torch.Size([])
    assert stats["sq_sum"].dtype is torch.float32
    assert stats["sq_sum"].item() == 0.0
    assert stats["max"].shape == torch.Size([])
    assert stats["max"].dtype is torch.bfloat16
    assert stats["max"].item() == 0.0


@pytest.mark.L0
def test_compute_l2_stats_keeps_non_empty_behavior() -> None:
    monitor = NormMonitor()
    data = torch.tensor([-3.0, 4.0], dtype=torch.float32)  # [2]

    stats = monitor._compute_l2_stats(data)

    assert stats["sq_sum"].item() == 25.0
    assert stats["max"].item() == 4.0


@pytest.mark.L0
def test_compute_l2_stats_can_skip_max() -> None:
    monitor = NormMonitor()
    data = torch.tensor([-3.0, 4.0], dtype=torch.float32)  # [2]

    stats = monitor._compute_l2_stats(data, include_max=False)

    assert stats["sq_sum"].item() == 25.0
    assert "max" not in stats


@pytest.mark.L0
@pytest.mark.parametrize(("detailed_stats_enabled", "expected_all_reduce_calls"), [(False, 2), (True, 10)])
def test_compute_and_log_stats_skips_unused_per_parameter_collectives(
    monkeypatch: pytest.MonkeyPatch,
    detailed_stats_enabled: bool,
    expected_all_reduce_calls: int,
) -> None:
    monitor = NormMonitor(log_stat_wandb=detailed_stats_enabled)
    model = nn.Module()
    moe_gen = nn.Linear(2, 2)
    model.add_module("moe_gen", moe_gen)
    moe_gen.weight.grad = torch.ones_like(moe_gen.weight)  # [2,2]
    moe_gen.bias.grad = torch.ones_like(moe_gen.bias)  # [2]

    original_tensor = torch.tensor

    def tensor_on_cpu(*args: Any, **kwargs: Any) -> torch.Tensor:
        kwargs.pop("device", None)
        return original_tensor(*args, **kwargs)  # []

    monkeypatch.setattr(norm_monitor_module.torch, "tensor", tensor_on_cpu)
    all_reduce_calls: list[torch.Tensor] = []
    monkeypatch.setattr(
        norm_monitor_module.dist, "all_reduce", lambda tensor, **kwargs: all_reduce_calls.append(tensor)
    )
    monkeypatch.setattr(norm_monitor_module.distributed, "is_rank0", lambda: False)

    monitor._compute_and_log_stats(model)

    assert len(all_reduce_calls) == expected_all_reduce_calls
