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
"""Final metric publication through the real OneLogger callback and timer lifecycle."""

from types import SimpleNamespace
from typing import Any

import pytest
from omegaconf import OmegaConf

from cosmos_framework.runtime.launch.one_logger import one_logger_utils
from cosmos_framework.runtime.launch.one_logger.one_logger_utils import OneLoggerUtils


class _MetricSink:
    def __init__(self) -> None:
        self.store: dict[str, Any] = {}
        self.summary: dict[str, Any] = {}

    def store_has_key(self, key: str) -> bool:
        return key in self.store

    def store_set(self, key: str, value: Any) -> None:
        self.store[key] = value

    def store_get(self, key: str) -> Any:
        return self.store[key]

    def log_metrics(self, values: dict[str, Any]) -> None:
        self.summary.update(values)

    def log_app_tag(self, value: str) -> None:
        del value


def _logger(monkeypatch: pytest.MonkeyPatch, **kwargs: Any) -> tuple[Any, _MetricSink]:
    # The legacy callback decorators erase callable signatures; exercise their real runtime behavior.
    sink = _MetricSink()

    def connect(instance: OneLoggerUtils) -> None:
        setattr(instance, "one_logger", sink)

    monkeypatch.setattr(OneLoggerUtils, "_set_one_logger", connect)
    instance = OneLoggerUtils(
        {
            "enable_for_current_rank": True,
            "one_logger_project": "unit-test",
            "one_logger_run_name": "final-counters",
            "one_logger_async": False,
            "log_every_n_train_iterations": 50,
            "app_tag_run_name": "final-counters",
            "app_tag_run_version": "1",
            "world_size": 1,
            "global_batch_size": 8,  # Across ranks per batch; accumulation repeats the batch hooks.
            "batch_size": 8,
            "micro_batch_size": 8,
            "app_tag": "unit-test",
            "train_iterations_target": 1000,
            "train_samples_target": 8000,
            "is_baseline_run": False,
            "is_train_iterations_enabled": True,
            "is_validation_iterations_enabled": False,
            "is_test_iterations_enabled": False,
            "is_save_checkpoint_enabled": True,
            "is_log_throughput_enabled": True,
            "flops_per_sample": 100,
            "save_checkpoint_strategy": "sync",
        },
        **kwargs,
    )
    return instance, sink


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("start", "steps", "microbatches", "checkpoint"),
    [(0, 32, 1, True), (100, 2, 3, True), (0, 32, 1, False), (0, 50, 1, False), (17, 0, 1, False)],
)
def test_train_end_flushes_completed_counters(
    monkeypatch: pytest.MonkeyPatch, start: int, steps: int, microbatches: int, checkpoint: bool
) -> None:
    logger, sink = _logger(monkeypatch)
    initial_samples = start * microbatches * 8
    logger.on_train_start(train_iterations_start=start, train_samples_start=initial_samples)
    for step in range(steps):
        for _ in range(microbatches):
            logger.on_train_step_start()
            logger.on_train_batch_start()
            logger.on_train_batch_end()
        if checkpoint and step == steps - 1:
            # The native trainer saves before ending the final step timer.
            logger.on_save_checkpoint_start(global_step=start + steps)
            logger.on_save_checkpoint_end(global_step=start + steps)
        logger.on_train_step_end()
    stored_steps = sink.store["train_iterations"]
    logger.on_train_end()
    assert sink.summary["train_iterations_end"] == start + steps
    assert sink.summary["train_iterations"] == stored_steps == steps
    assert sink.store["train_iterations"] == stored_steps, "Publishing must not count another update"
    assert sink.summary["train_samples_end"] == initial_samples + steps * microbatches * 8
    assert sink.summary["train_iterations_time_total"] == sink.store["train_iterations_time_total"]
    assert sink.summary["train_batch_time_total"] == sink.store["train_batch_time_total"]
    assert sink.summary["app_train_loop_finish_time"] > 0


class _MegatronParallelState:
    """Megatron parallel state for an MCore run on 8 ranks with DP=2, TP=2, CP=2, PP=1."""

    def is_initialized(self) -> bool:
        return True

    def get_data_parallel_world_size(self) -> int:
        return 2

    def get_tensor_model_parallel_world_size(self) -> int:
        return 2

    def get_context_parallel_world_size(self) -> int:
        return 2

    def get_pipeline_model_parallel_world_size(self) -> int:
        return 1


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("model", "expected"),
    [
        # Device mesh on 8 ranks: CP and CFG parallelism overlay the FSDP ranks, leaving 2 data streams.
        (
            {"config": {"parallelism": {"context_parallel_shard_degree": 2, "cfg_parallel_shard_degree": 2}}},
            one_logger_utils.ParallelSizes(dp=2, tp=1, cp=2, pp=1),
        ),
        # LLMParallelismConfig has no context or CFG axis, so every rank is its own data stream.
        (
            {"config": {"parallelism": {"data_parallel_shard_degree": 8}}},
            one_logger_utils.ParallelSizes(dp=8, tp=1, cp=1, pp=1),
        ),
        # MCore: no model.config.parallelism, so the sizes come from Megatron.
        ({"config": {}}, one_logger_utils.ParallelSizes(dp=2, tp=2, cp=2, pp=1)),
    ],
)
def test_parallel_sizes_come_from_model_parallelism_config_when_set(
    monkeypatch: pytest.MonkeyPatch, model: dict[str, Any], expected: one_logger_utils.ParallelSizes
) -> None:
    monkeypatch.setattr(one_logger_utils, "parallel_state", _MegatronParallelState())
    monkeypatch.setattr(one_logger_utils, "get_world_size", lambda: 8)
    config = SimpleNamespace(model=OmegaConf.create(model))
    assert one_logger_utils.get_parallel_sizes(config) == expected


@pytest.mark.L0
@pytest.mark.CPU
def test_injected_clock_stamps_wall_times_and_measures_clamped_monotonic_intervals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = [(1_000.0, 50.0)]
    logger, sink = _logger(monkeypatch, clock=lambda: clock[0])
    logger.on_train_start(train_iterations_start=0, train_samples_start=0)
    logger.on_train_batch_start()
    clock[0] = (1_000.5, 50.2)  # the wall clock moved 500 ms, the monotonic clock 200 ms
    logger.on_train_batch_end()
    batch = logger.timer.get("train_batch")
    assert batch["start"] == 1_000.0 and batch["finish"] == 1_000.5
    assert batch["latest"] == pytest.approx(0.2) and "_start_monotonic" not in batch
    assert sink.store["train_batch_time_total"] == pytest.approx(0.2)

    logger.on_train_batch_start()
    clock[0] = (999.0, 49.0)  # a backwards step must not produce a negative interval
    logger.on_train_batch_end()
    batch = logger.timer.get("train_batch")
    assert batch["finish"] == 999.0 and batch["latest"] == 0.0 and batch["min"] == 0.0
    assert batch["count"] == 2 and batch["total"] == pytest.approx(0.2)
