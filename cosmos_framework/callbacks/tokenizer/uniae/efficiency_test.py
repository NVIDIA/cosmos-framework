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

"""Tests for controlled UniAE S4 efficiency instrumentation."""

from __future__ import annotations

import json

import pytest
import torch

pytestmark = [pytest.mark.CPU, pytest.mark.L0]


@pytest.mark.parametrize(
    ("kwargs", "error_match"),
    [
        ({"experiment_id": "", "arm": "control"}, "experiment_id"),
        ({"experiment_id": "S4E-B000", "arm": ""}, "arm"),
        ({"experiment_id": "S4E-B000", "arm": "control", "warmup_steps": True}, "warmup_steps"),
        ({"experiment_id": "S4E-B000", "arm": "control", "warmup_steps": -1}, "warmup_steps"),
        ({"experiment_id": "S4E-B000", "arm": "control", "window_steps": 0}, "window_steps"),
    ],
)
def test_critical_wall_timing_rejects_invalid_configuration(
    kwargs: dict[str, object],
    error_match: str,
) -> None:
    """Experiment identity and window sizes must fail closed."""
    from cosmos_framework.callbacks.tokenizer.uniae import CriticalWallTimingCallback

    with pytest.raises(ValueError, match=error_match):
        CriticalWallTimingCallback(**kwargs)  # type: ignore[arg-type]


def test_critical_wall_timing_reports_only_complete_post_warmup_windows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A resumed run must report exact complete windows relative to its start."""
    from cosmos_framework.callbacks.tokenizer.uniae import CriticalWallTimingCallback
    from cosmos_framework.callbacks.tokenizer.uniae import efficiency as efficiency_module

    messages: list[str] = []
    times = iter([1.0, 5.0])
    monkeypatch.setattr(efficiency_module.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(efficiency_module.time, "monotonic", lambda: next(times))
    monkeypatch.setattr(efficiency_module.distributed, "is_rank0", lambda: True)
    monkeypatch.setattr(efficiency_module.logging, "info", lambda message: messages.append(str(message)))

    callback = CriticalWallTimingCallback(
        experiment_id="S4E-B000",
        arm="control",
        warmup_steps=2,
        window_steps=2,
    )
    callback.on_train_start(None, iteration=10)
    loss = torch.tensor(1.0)  # []

    for start_iteration, end_iteration in ((10, 11), (11, 12)):
        callback.on_before_dataloading(iteration=start_iteration)
        callback.on_training_step_end(None, {}, {}, loss, iteration=end_iteration)
    assert messages == []

    for start_iteration, end_iteration in ((12, 13), (13, 14)):
        callback.on_before_dataloading(iteration=start_iteration)
        callback.on_training_step_end(None, {}, {}, loss, iteration=end_iteration)

    assert len(messages) == 1
    payload = json.loads(messages[0].removeprefix("S4_EFFICIENCY_WINDOW "))
    assert payload == {
        "arm": "control",
        "critical_step_time_sec": 2.0,
        "critical_wall_sec": 4.0,
        "experiment_id": "S4E-B000",
        "peak_allocated_gib": 0.0,
        "peak_reserved_gib": 0.0,
        "rank_wall_sec_max": 4.0,
        "rank_wall_sec_mean": 4.0,
        "rank_wall_sec_min": 4.0,
        "rank_wall_skew_fraction": 0.0,
        "rank_wall_skew_sec": 0.0,
        "schema_version": 2,
        "window_end_iteration": 14,
        "window_start_iteration": 12,
        "window_steps": 2,
    }
    assert callback._last_payload == payload


def test_critical_wall_timing_skips_singleton_aggregation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A singleton process group must not launch a redundant boundary collective."""
    from cosmos_framework.callbacks.tokenizer.uniae import CriticalWallTimingCallback
    from cosmos_framework.callbacks.tokenizer.uniae import efficiency as efficiency_module

    gather_calls = 0

    def _record_all_gather(output: torch.Tensor, tensor: torch.Tensor) -> None:  # output: [3], tensor: [3]
        nonlocal gather_calls
        output.copy_(tensor)
        gather_calls += 1

    times = iter([2.0, 8.0])
    monkeypatch.setattr(efficiency_module.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(efficiency_module.time, "monotonic", lambda: next(times))
    monkeypatch.setattr(efficiency_module.dist, "is_available", lambda: True)
    monkeypatch.setattr(efficiency_module.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(efficiency_module.dist, "get_world_size", lambda: 1)
    monkeypatch.setattr(efficiency_module.dist, "barrier", lambda: None)
    monkeypatch.setattr(efficiency_module.dist, "all_gather_into_tensor", _record_all_gather)
    monkeypatch.setattr(efficiency_module.distributed, "is_rank0", lambda: False)

    callback = CriticalWallTimingCallback("S4E-B001", "control", warmup_steps=0, window_steps=2)
    callback.on_train_start(None, iteration=0)
    loss = torch.tensor(1.0)  # []
    callback.on_before_dataloading(iteration=0)
    callback.on_training_step_end(None, {}, {}, loss, iteration=1)
    assert gather_calls == 0
    callback.on_before_dataloading(iteration=1)
    callback.on_training_step_end(None, {}, {}, loss, iteration=2)
    assert gather_calls == 0


def test_critical_wall_timing_reports_rank_mean_and_skew(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fixed-window payload must distinguish critical, mean, and fastest rank wall."""
    from cosmos_framework.callbacks.tokenizer.uniae import CriticalWallTimingCallback
    from cosmos_framework.callbacks.tokenizer.uniae import efficiency as efficiency_module

    times = iter([1.0, 5.0])
    monkeypatch.setattr(efficiency_module.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(efficiency_module.time, "monotonic", lambda: next(times))
    monkeypatch.setattr(efficiency_module.dist, "is_available", lambda: True)
    monkeypatch.setattr(efficiency_module.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(efficiency_module.dist, "get_world_size", lambda: 4)
    monkeypatch.setattr(efficiency_module.dist, "barrier", lambda: None)
    monkeypatch.setattr(efficiency_module.distributed, "is_rank0", lambda: False)

    def _fake_all_gather(output: torch.Tensor, tensor: torch.Tensor) -> None:
        del tensor
        output.copy_(
            torch.tensor(
                [3.0, 0.0, 0.0, 4.0, 0.0, 0.0, 5.0, 0.0, 0.0, 6.0, 0.0, 0.0],
                dtype=output.dtype,
            )
        )  # [4 * 3]

    monkeypatch.setattr(efficiency_module.dist, "all_gather_into_tensor", _fake_all_gather)
    callback = CriticalWallTimingCallback("S4E-B001", "control", warmup_steps=0, window_steps=1)
    callback.on_train_start(None, iteration=37)
    callback.on_before_dataloading(iteration=37)
    callback.on_training_step_end(None, {}, {}, torch.tensor(1.0), iteration=38)  # []

    assert callback._last_payload is not None
    assert callback._last_payload["rank_wall_sec_max"] == pytest.approx(6.0)
    assert callback._last_payload["rank_wall_sec_mean"] == pytest.approx(4.5)
    assert callback._last_payload["rank_wall_sec_min"] == pytest.approx(3.0)
    assert callback._last_payload["rank_wall_skew_sec"] == pytest.approx(3.0)
    assert callback._last_payload["rank_wall_skew_fraction"] == pytest.approx(0.5)


def test_critical_wall_alignment_occurs_after_excluded_work(monkeypatch: pytest.MonkeyPatch) -> None:
    """A completed window should align only when the next dataload is ready to start."""
    from cosmos_framework.callbacks.tokenizer.uniae import CriticalWallTimingCallback
    from cosmos_framework.callbacks.tokenizer.uniae import efficiency as efficiency_module

    events: list[str] = []
    times = iter([1.0, 2.0, 5.0])
    monkeypatch.setattr(efficiency_module.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(efficiency_module.time, "monotonic", lambda: next(times))
    monkeypatch.setattr(efficiency_module.dist, "is_available", lambda: True)
    monkeypatch.setattr(efficiency_module.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(efficiency_module.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(efficiency_module.dist, "barrier", lambda: events.append("barrier"))
    monkeypatch.setattr(
        efficiency_module.dist,
        "all_gather_into_tensor",
        lambda output, tensor: output.copy_(tensor.repeat(2)),
    )
    monkeypatch.setattr(efficiency_module.distributed, "is_rank0", lambda: False)

    callback = CriticalWallTimingCallback("S4E-B001", "control", warmup_steps=0, window_steps=1)
    callback.on_train_start(None, iteration=0)
    callback.on_before_dataloading(iteration=0)
    assert events == ["barrier"]
    callback.on_training_step_end(None, {}, {}, torch.tensor(1.0), iteration=1)  # []
    events.append("excluded-checkpoint-and-validation")
    assert callback._align_before_next_window is True

    callback.on_before_dataloading(iteration=1)

    assert events == ["barrier", "excluded-checkpoint-and-validation", "barrier"]
