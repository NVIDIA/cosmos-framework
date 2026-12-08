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

from cosmos_framework.callbacks import packing_budget_monitor
from cosmos_framework.callbacks.packing_budget import PackingBudgetMetrics
from cosmos_framework.callbacks.packing_budget_monitor import PackingBudgetMonitor

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.fixture
def monitor_runtime(monkeypatch: pytest.MonkeyPatch) -> tuple[Mock, Mock]:
    def cpu_cuda(value: torch.Tensor) -> torch.Tensor:  # value, returns: [...]
        return value  # [...]

    def gather_tensor(value: torch.Tensor) -> list[torch.Tensor]:  # value, returns entries: [num_metrics]
        # Two ranks consumed batches; a third rank has no budget metadata.
        return [value, value, torch.zeros_like(value)]  # list of [num_metrics]

    gather = Mock(side_effect=gather_tensor)
    log = Mock()
    monkeypatch.setattr(torch.Tensor, "cuda", cpu_cuda)
    monkeypatch.setattr(packing_budget_monitor.distributed, "all_gather_tensor", gather)
    monkeypatch.setattr(packing_budget_monitor.wandb, "run", object())
    monkeypatch.setattr(packing_budget_monitor.wandb, "log", log)
    return gather, log


def test_budget_callback_accumulates_microsteps_and_flushes_global_resumed_windows(
    monitor_runtime: tuple[Mock, Mock],
) -> None:
    gather, log = monitor_runtime
    monitor = PackingBudgetMonitor(every_n=5)
    batch: dict[str, Any] = {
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
    monitor.on_training_step_end(model, batch, {}, loss, iteration=0)
    gather.assert_not_called()

    # Resume at global iteration eight; cadence does not restart with the callback.
    monitor.on_training_step_batch_end(model, batch, {}, loss, iteration=8)
    monitor.on_training_step_end(model, batch, {}, loss, iteration=9)
    for _ in range(2):
        monitor.on_training_step_batch_end(model, batch, {}, loss, iteration=9)
        gather.assert_not_called()
        log.assert_not_called()
    monitor.on_training_step_end(model, batch, {}, loss, iteration=10)

    gather.assert_called_once()
    log.assert_called_once()
    metrics = log.call_args.args[0]
    assert log.call_args.kwargs == {"step": 10}
    assert metrics["dl_packing_budget/time_limited_batches"] == 6
    assert metrics["dl_packing_budget/token_utilization_mean"] == pytest.approx(0.95)
    assert metrics["dl_packing_budget/time_utilization_mean"] == pytest.approx(0.6)

    for iteration in range(10, 15):
        monitor.on_training_step_batch_end(model, batch, {}, loss, iteration=iteration)
        assert gather.call_count == 1
        monitor.on_training_step_end(model, batch, {}, loss, iteration=iteration + 1)
    assert gather.call_count == 2
    assert log.call_count == 2
    assert log.call_args.kwargs == {"step": 15}
    assert log.call_args.args[0]["dl_packing_budget/time_limited_batches"] == 10


def test_budget_callback_empty_metadata_still_gathers_without_logging(monitor_runtime: tuple[Mock, Mock]) -> None:
    gather, log = monitor_runtime
    monitor = PackingBudgetMonitor(every_n=5)
    model: Any = None
    loss = torch.tensor(0.0)  # []
    monitor.on_training_step_batch_end(model, {}, {}, loss, iteration=4)
    monitor.on_training_step_end(model, {}, {}, loss, iteration=5)
    gather.assert_called_once()
    log.assert_not_called()


def test_budget_callback_uses_trainer_cp_rotation_when_model_updates_are_skipped() -> None:
    monitors = [PackingBudgetMonitor(every_n=5) for _ in range(2)]
    models: list[Any] = [
        SimpleNamespace(
            parallel_dims=SimpleNamespace(cp_enabled=True, cp_rank=rank, cp_mesh=SimpleNamespace(size=lambda: 2)),
            _cp_window_slot=0,
        )
        for rank in range(2)
    ]
    batches: list[dict[str, Any]] = [
        {
            "_num_tokens": tokens,
            "_packing_budget": {
                "token_limit": 500_000,
                "time_target_sec": 20.0,
                "projected_sec": 10.0,
                "time_limited": rank == 1,
                "token_limited": rank == 0,
            },
        }
        for rank, tokens in enumerate((100_000, 400_000))
    ]
    for monitor in monitors:
        monitor.trainer = SimpleNamespace(_cp_data_window=SimpleNamespace(offset=1))
    loss = torch.tensor(0.0)  # []

    for monitor, model, batch in zip(monitors, models, batches, strict=True):
        monitor.on_training_step_batch_end(model, batch, {}, loss, iteration=0)
    partial = PackingBudgetMetrics.merge_summaries([monitor._packing_budget.summary() for monitor in monitors])
    assert partial["dl_packing_budget/tokens_mean"] == 100_000
    assert partial["dl_packing_budget/token_limited_batches"] == 1
    assert partial["dl_packing_budget/time_limited_batches"] == 0

    # The trainer wraps after the second slot; the skipped model stays at zero.
    for monitor, model, batch in zip(monitors, models, batches, strict=True):
        monitor.trainer._cp_data_window.offset = 0
        monitor.on_training_step_batch_end(model, batch, {}, loss, iteration=1)
    full = PackingBudgetMetrics.merge_summaries([monitor._packing_budget.summary() for monitor in monitors])
    assert full["dl_packing_budget/tokens_mean"] == 250_000
    assert full["dl_packing_budget/token_limited_batches"] == 1
    assert full["dl_packing_budget/time_limited_batches"] == 1
