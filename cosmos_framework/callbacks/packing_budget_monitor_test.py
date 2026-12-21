# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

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


def _bucketed_batch(bucket: str, projected: float) -> dict[str, Any]:
    return {
        "_num_tokens": 100_000,
        "_packing_budget": {
            "token_limit": 500_000,
            "time_target_sec": 32.0,
            "projected_sec": projected,
            "length_bucket": {
                "bucket": bucket,
                "rerouted_samples": 0,
                "short_pending_samples": 0,
                "long_pending_samples": 0,
                "long_queued_tokens": 0,
                "long_queued_sec": 0.0,
            },
        },
    }


def test_budget_callback_times_microsteps_per_bucket_and_skips_untimeable_ones(
    monitor_runtime: tuple[Mock, Mock], monkeypatch: pytest.MonkeyPatch
) -> None:
    _, log = monitor_runtime
    # One clock reading per microstep end.
    clock = iter([0.0, 9.0, 49.0, 100.0, 105.0, 135.0, 140.0, 143.0, 147.0])
    monkeypatch.setattr(packing_budget_monitor.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(packing_budget_monitor.time, "perf_counter", lambda: next(clock))
    monitor = PackingBudgetMonitor(every_n=7)
    model: Any = None
    loss = torch.tensor(0.0)  # []

    def step(iteration: int, *batches: dict[str, Any]) -> None:
        for batch in batches:
            monitor.on_training_step_batch_end(model, batch, {}, loss, iteration=iteration - 1)
        monitor.on_training_step_end(model, {}, {}, loss, iteration=iteration)

    monitor.on_train_start(model, iteration=0)
    # The first microstep has no previous end to time from.
    step(1, _bucketed_batch("short", 8.0))
    step(2, _bucketed_batch("short", 8.0))  # 9 s
    step(3, _bucketed_batch("long", 32.0))  # 40 s
    monitor.on_save_checkpoint_start(model, iteration=3)
    step(4, _bucketed_batch("long", 32.0))  # Contains the checkpoint save.
    # Accumulated microsteps of different buckets are each timed against their own projection.
    step(5, _bucketed_batch("short", 4.0), _bucketed_batch("long", 30.0))  # 5 s, then 30 s
    step(6, {"_num_tokens": 1, "_packing_budget": _batch_budget()})  # Not length-bucketed.
    step(7, _bucketed_batch("short", 2.0), _bucketed_batch("short", 3.0))  # 3 s, then 4 s

    metrics = log.call_args.args[0]
    assert metrics["dl_packing_budget/length_bucket/short_step_sec_mean"] == pytest.approx((9 + 5 + 3 + 4) / 4)
    assert metrics["dl_packing_budget/length_bucket/short_step_sec_max"] == pytest.approx(9.0)
    assert metrics["dl_packing_budget/length_bucket/short_actual_over_projected_mean"] == pytest.approx(
        (9 / 8 + 5 / 4 + 3 / 2 + 4 / 3) / 4
    )
    assert metrics["dl_packing_budget/length_bucket/long_step_sec_mean"] == pytest.approx((40 + 30) / 2)
    assert metrics["dl_packing_budget/length_bucket/long_actual_over_projected_max"] == pytest.approx(1.25)


def test_budget_callback_times_each_accumulated_microstep_on_its_cp_owner(monkeypatch: pytest.MonkeyPatch) -> None:
    # CP=2 with two accumulated microsteps per step: each rank owns one microstep of every step, so it
    # records that microstep's interval with its own batch's projection, never the whole step's.
    clock = iter([0.0, 0.0, 30.0, 30.0, 35.0, 35.0, 65.0, 65.0])  # Both ranks stamp each microstep end.
    monkeypatch.setattr(packing_budget_monitor.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(packing_budget_monitor.time, "perf_counter", lambda: next(clock))
    monitors = [PackingBudgetMonitor(every_n=5) for _ in range(2)]
    models: list[Any] = [
        SimpleNamespace(
            parallel_dims=SimpleNamespace(cp_enabled=True, cp_rank=rank, cp_mesh=SimpleNamespace(size=lambda: 2)),
            _cp_window_slot=0,
        )
        for rank in range(2)
    ]
    # Each rank's batch stays rank-local across the CP window: rank 0 holds a short one, rank 1 a long one.
    batches = [_bucketed_batch("short", 4.0), _bucketed_batch("long", 30.0)]
    for monitor in monitors:
        monitor.trainer = SimpleNamespace(_cp_data_window=SimpleNamespace(offset=0))
    loss = torch.tensor(0.0)  # []

    for iteration in range(2):
        # The first microstep consumes rank 0's batch (slot 1 after the fetch), the second rank 1's (slot 0).
        for offset in (1, 0):
            for monitor, model, batch in zip(monitors, models, batches, strict=True):
                monitor.trainer._cp_data_window.offset = offset
                monitor.on_training_step_batch_end(model, batch, {}, loss, iteration=iteration)

    short, long = (PackingBudgetMetrics.merge_summaries([monitor._packing_budget.summary()]) for monitor in monitors)
    # Rank 0 timed its second-step microstep (30 -> 35 s); its first had no previous end.
    assert short["dl_packing_budget/length_bucket/short_step_sec_mean"] == pytest.approx(5.0)
    assert short["dl_packing_budget/length_bucket/short_actual_over_projected_mean"] == pytest.approx(5 / 4)
    assert "dl_packing_budget/length_bucket/long_step_sec_mean" not in short
    # Rank 1 timed both of its microsteps (0 -> 30 s and 35 -> 65 s).
    assert long["dl_packing_budget/length_bucket/long_step_sec_mean"] == pytest.approx(30.0)
    assert long["dl_packing_budget/length_bucket/long_actual_over_projected_max"] == pytest.approx(1.0)
    assert "dl_packing_budget/length_bucket/short_step_sec_mean" not in long


def _batch_budget() -> dict[str, Any]:
    return {"token_limit": 500_000, "time_target_sec": 32.0, "projected_sec": 8.0}


class _FakeEvent:
    """CUDA event stand-in without ``synchronize``: timing must never wait for the device."""

    next_time_ms: float = 0.0

    def __init__(self, enable_timing: bool) -> None:
        assert enable_timing
        self.complete = False
        self.time_ms = 0.0

    def record(self) -> None:
        self.time_ms = _FakeEvent.next_time_ms

    def query(self) -> bool:
        return self.complete

    def elapsed_time(self, end: "_FakeEvent") -> float:
        assert self.complete and end.complete
        return end.time_ms - self.time_ms


def test_budget_callback_reads_step_events_only_after_they_complete(
    monitor_runtime: tuple[Mock, Mock], monkeypatch: pytest.MonkeyPatch
) -> None:
    _, log = monitor_runtime
    events: list[_FakeEvent] = []

    def make_event(enable_timing: bool) -> _FakeEvent:
        event = _FakeEvent(enable_timing)
        events.append(event)
        return event

    monkeypatch.setattr(packing_budget_monitor.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(packing_budget_monitor.torch.cuda, "Event", make_event)
    monitor = PackingBudgetMonitor(every_n=2)
    model: Any = None
    loss = torch.tensor(0.0)  # []

    for iteration, time_ms in ((1, 0.0), (2, 30_000.0)):
        _FakeEvent.next_time_ms = time_ms
        monitor.on_training_step_batch_end(model, _bucketed_batch("long", 32.0), {}, loss, iteration=iteration - 1)
        monitor.on_training_step_end(model, {}, {}, loss, iteration=iteration)
    # The device has not reached the second step's end, so its time stays pending.
    assert "dl_packing_budget/length_bucket/long_step_sec_mean" not in log.call_args.args[0]

    for event in events:
        event.complete = True
    for iteration in (3, 4):
        monitor.on_training_step_batch_end(model, _bucketed_batch("long", 32.0), {}, loss, iteration=iteration - 1)
        monitor.on_training_step_end(model, {}, {}, loss, iteration=iteration)
    # The completed step is recorded in a later window; the newest ends are still in flight.
    assert log.call_args.args[0]["dl_packing_budget/length_bucket/long_step_sec_mean"] == pytest.approx(30.0)
    assert log.call_args.args[0]["dl_packing_budget/length_bucket/long_step_sec_max"] == pytest.approx(30.0)
