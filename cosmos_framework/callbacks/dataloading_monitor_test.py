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

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch

from cosmos_framework.callbacks import dataloading_monitor
from cosmos_framework.callbacks.dataloading_monitor import DetailedDataLoadingSpeedMonitor
from cosmos_framework.callbacks.packing_budget_monitor import PackingBudgetMonitor
from cosmos_framework.callbacks.packing_stats_monitor import PackingStatsMonitor

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_detailed_and_packing_callbacks_log_independently(monkeypatch: pytest.MonkeyPatch) -> None:
    def cpu_cuda(value: torch.Tensor) -> torch.Tensor:  # value, returns: [...]
        return value  # [...]

    def gather_tensor(value: torch.Tensor) -> list[torch.Tensor]:  # value, returns entries: [...]
        return [value]

    def gather_names(output: list[Any], local: Any) -> None:
        output[0] = local

    gather = Mock(side_effect=gather_tensor)
    name_gather = Mock(side_effect=gather_names)
    log = Mock()
    monkeypatch.setattr(torch.Tensor, "cuda", cpu_cuda)
    monkeypatch.setattr(dataloading_monitor.distributed, "all_gather_tensor", gather)
    monkeypatch.setattr(dataloading_monitor.distributed, "is_rank0", Mock(return_value=True))
    monkeypatch.setattr(dataloading_monitor.dist, "get_world_size", Mock(return_value=1))
    monkeypatch.setattr(dataloading_monitor.dist, "all_gather_object", name_gather)
    monkeypatch.setattr(dataloading_monitor, "ENABLE_STREAM_WANDB", False)
    monkeypatch.setattr(
        dataloading_monitor,
        "psutil",
        SimpleNamespace(virtual_memory=Mock(return_value=SimpleNamespace(used=1024**3, percent=12.5))),
    )
    monkeypatch.setattr(dataloading_monitor.wandb, "run", object())
    monkeypatch.setattr(dataloading_monitor.wandb, "log", log)

    detailed = DetailedDataLoadingSpeedMonitor(every_n=6)
    budget = PackingBudgetMonitor(every_n=2)
    packing = PackingStatsMonitor(every_n=3)
    batch: dict[str, Any] = {
        "dataset_name": "video",
        "_num_tokens": 475_000,
        "_num_samples": 100,
        "_packing_budget": {
            "token_limit": 500_000,
            "time_target_sec": 20.0,
            "projected_sec": 12.0,
            "stop_reason": "lookahead",
            "time_limited": True,
        },
    }
    model: Any = None
    loss = torch.tensor(0.0)  # []
    for iteration in range(6):
        detailed.on_before_dataloading(iteration=iteration)
        detailed.on_after_dataloading(iteration=iteration)
        detailed.on_training_step_batch_end(model, batch, {}, loss, iteration=iteration)
        budget.on_training_step_batch_end(model, batch, {}, loss, iteration=iteration)
        detailed.on_training_step_end(model, batch, {}, loss, iteration=iteration + 1)
        budget.on_training_step_end(model, batch, {}, loss, iteration=iteration + 1)
        packing.on_training_step_end(model, batch, {}, loss, iteration=iteration + 1)
        if iteration < 5:
            assert name_gather.call_count == (iteration + 1) // 3
            assert gather.call_count == (iteration + 1) // 2 + (iteration + 1) // 3
            assert len(detailed.time_delta_list) == iteration + 1
            assert len(detailed.memory_consumption_list) == iteration + 1

    calls = log.call_args_list
    assert [logged.kwargs["step"] for logged in calls] == [2, 3, 4, 6, 6, 6]
    for logged in (calls[0], calls[2], calls[4]):
        metrics = logged.args[0]
        assert all(key.startswith("dl_packing_budget/") for key in metrics)
        assert metrics["dl_packing_budget/time_limited_batches"] == 2
    for logged in (calls[1], calls[5]):
        metrics = logged.args[0]
        assert all(key.startswith("dl_packing_stats/") for key in metrics)
        assert metrics["dl_packing_stats/video_samples_per_batch_mean"] == 100
        assert metrics["dl_packing_stats/video_token_fraction"] == 1.0
    detailed_metrics = calls[3].args[0]
    assert f"{detailed.name}_mean/dataloading_000" in detailed_metrics
    assert not any(key.startswith(("dl_packing_budget/", "dl_packing_stats/")) for key in detailed_metrics)
    assert name_gather.call_count == 3
    assert detailed.time_delta_list == []
    assert detailed.memory_consumption_list == []
