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

"""TelemetryCallback reports real tokens/s and TFLOPS for pipelines that provide their work, 0 otherwise."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from cosmos_framework.callbacks.telemetry import TelemetryCallback


class _FakeIterationMetrics:
    @staticmethod
    def create(**kwargs: Any) -> dict[str, Any]:
        return kwargs


class _FakeRecorder:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    def event(self, event: dict[str, Any]) -> None:
        self.events.append(event)


def _callback(recorder: _FakeRecorder) -> TelemetryCallback:
    callback = TelemetryCallback.__new__(TelemetryCallback)
    callback.training_telemetry = SimpleNamespace(
        IterationMetrics=_FakeIterationMetrics,
        events=SimpleNamespace(
            EventName=SimpleNamespace(TRAINING_ITERATIONS="training_iterations"),
            Event=SimpleNamespace(create=lambda name, metrics: metrics),
        ),
    )
    callback.recorder = recorder
    callback.iteration_elapsed = 0.0
    callback.forward_elapsed = 0.0
    callback.backward_elapsed = 0.0
    callback.dataloader_elapsed = 0.0
    callback.window_tokens = 0
    callback.window_flops = 0.0
    callback.config = SimpleNamespace(trainer=SimpleNamespace(logging_iter=2, skip_model_update=False))
    return callback


class _WorkModel:
    def telemetry_training_work(self, data_batch: dict[str, torch.Tensor]) -> tuple[int, float]:
        return 1000, 4e12


@pytest.mark.L0
@pytest.mark.CPU
def test_reports_throughput_for_a_pipeline_with_work() -> None:
    recorder = _FakeRecorder()
    callback = _callback(recorder)
    batch = {"video": torch.zeros(1, 6, 1, 4, 4)}
    for _ in range(2):  # two micro-batches, 0.5 s of compute each
        callback._record_work(_WorkModel(), batch)  # type: ignore[arg-type]
        callback.iteration_elapsed += 0.5
    callback.on_training_step_end(_WorkModel(), batch, {}, torch.tensor(1.0), iteration=2)  # type: ignore[arg-type]
    (metrics,) = recorder.events
    assert metrics["tokens_per_second"] == pytest.approx(2000.0)  # 2000 tokens / 1 s
    assert metrics["tflops"] == pytest.approx(8.0)  # 8e12 FLOPs / 1 s
    assert (callback.window_tokens, callback.window_flops) == (0, 0.0)  # window reset


@pytest.mark.L0
@pytest.mark.CPU
def test_pipeline_without_work_still_reports_zero() -> None:
    recorder = _FakeRecorder()
    callback = _callback(recorder)
    callback.iteration_elapsed = 1.0
    callback._record_work(torch.nn.Linear(1, 1), {})  # type: ignore[arg-type]
    callback.on_training_step_end(torch.nn.Linear(1, 1), {"x": torch.zeros(1)}, {}, torch.tensor(1.0), iteration=2)  # type: ignore[arg-type]
    assert recorder.events[0]["tokens_per_second"] == 0.0
    assert recorder.events[0]["tflops"] == 0.0


@pytest.mark.L0
@pytest.mark.CPU
def test_failing_work_hook_does_not_stop_training() -> None:
    class _Broken:
        def telemetry_training_work(self, data_batch: dict[str, torch.Tensor]) -> tuple[int, float]:
            raise KeyError("video")

    callback = _callback(_FakeRecorder())
    callback._record_work(_Broken(), {})  # type: ignore[arg-type]
    assert callback.window_tokens == 0


@pytest.mark.L0
@pytest.mark.CPU
def test_work_is_counted_once_per_micro_batch_through_the_trainer_hook() -> None:
    """Two micro-batches per update (grad accumulation) both count; the window resets after the logged update."""
    recorder = _FakeRecorder()
    callback = _callback(recorder)
    callback.training_telemetry.SpanName = SimpleNamespace(ITERATION="iteration")
    callback._stop_span = lambda name: 0.25  # type: ignore[method-assign]
    batch = {"video": torch.zeros(1, 6, 1, 4, 4)}
    for _ in range(4):
        callback.on_training_step_batch_end(_WorkModel(), batch, {}, torch.tensor(1.0), iteration=2)  # type: ignore[arg-type]
    callback.on_training_step_end(_WorkModel(), batch, {}, torch.tensor(1.0), iteration=2)  # type: ignore[arg-type]
    assert recorder.events[0]["tokens_per_second"] == pytest.approx(4000.0)  # 4000 tokens / 1 s
    assert recorder.events[0]["tflops"] == pytest.approx(16.0)
    callback.on_training_step_batch_end(_WorkModel(), batch, {}, torch.tensor(1.0), iteration=3)  # type: ignore[arg-type]
    assert (callback.window_tokens, callback.window_flops) == (1000, 4e12)  # only the new window's micro-batch


@pytest.mark.L0
@pytest.mark.CPU
def test_runs_that_skip_the_model_update_report_no_work() -> None:
    callback = _callback(_FakeRecorder())
    callback.config.trainer.skip_model_update = True
    callback._record_work(_WorkModel(), {})  # type: ignore[arg-type]
    assert callback.window_tokens == 0


@pytest.mark.L0
@pytest.mark.CPU
def test_a_hook_returning_a_bad_value_does_not_stop_training() -> None:
    class _Bad:
        def telemetry_training_work(self, data_batch: dict[str, torch.Tensor]) -> tuple[Any, float]:
            return None, 1.0

    callback = _callback(_FakeRecorder())
    callback._record_work(_Bad(), {})  # type: ignore[arg-type]
    assert (callback.window_tokens, callback.window_flops) == (0, 0.0)
