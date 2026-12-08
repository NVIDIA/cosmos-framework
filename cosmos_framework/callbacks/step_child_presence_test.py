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

"""Step-presence counting: CP ownership, accumulation OR, replica reduction and windowed logging."""

from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch.distributed as dist
import torch.multiprocessing as mp

from cosmos_framework.callbacks import step_child_presence as module

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

NAMES = ["vet_550k", "vet_lidar", "vet_images", "batch_mix", "action"]


def make_callback(every_n: int = 4) -> Any:
    callback = module.StepChildPresence(NAMES, every_n=every_n)
    callback.trainer = SimpleNamespace()
    return callback


def step(callback: Any, model: Any, categories: list[str] | None, iteration: int) -> None:
    callback.on_training_step_batch_start(model, {} if categories is None else {"_exposure_categories": categories})
    callback.on_training_step_end(model, {}, {}, None, iteration=iteration)


def test_names_match_any_path_component_and_log_per_window(monkeypatch: pytest.MonkeyPatch) -> None:
    logged: list[tuple[dict[str, float], int]] = []
    monkeypatch.setattr(module.wandb, "run", object())
    monkeypatch.setattr(module.wandb, "log", lambda metrics, step: logged.append((metrics, step)))
    callback = make_callback(every_n=4)
    model = SimpleNamespace()
    step(callback, model, ["vet_550k", "vet_lidar"], 1)
    step(callback, model, ["vet_550k", "vet_images"], 2)
    step(callback, model, ["batch_mix"], 3)
    step(callback, model, ["vet_550k", "vet_lidar"], 4)
    assert len(logged) == 1
    metrics, at = logged[0]
    assert at == 4
    assert metrics["step_presence/vet_550k/steps_per_1k"] == pytest.approx(750.0)
    assert metrics["step_presence/vet_lidar/steps_per_1k"] == pytest.approx(500.0)
    assert metrics["step_presence/vet_images/steps_per_1k"] == pytest.approx(250.0)
    assert metrics["step_presence/batch_mix/steps_per_1k"] == pytest.approx(250.0)
    assert metrics["step_presence/vet_lidar/replicas_per_step"] == pytest.approx(0.5)
    assert metrics["step_presence/replica_groups_per_step"] == pytest.approx(1.0)
    # The window restarts after a log.
    for iteration in range(5, 9):
        step(callback, model, ["batch_mix"], iteration)
    metrics, at = logged[1]
    assert at == 8
    assert metrics["step_presence/batch_mix/steps_per_1k"] == pytest.approx(1000.0)
    assert metrics["step_presence/vet_550k/steps_per_1k"] == 0.0


def test_only_the_cp_window_owner_reports(monkeypatch: pytest.MonkeyPatch) -> None:
    logged: list[dict[str, float]] = []
    monkeypatch.setattr(module.wandb, "run", object())
    monkeypatch.setattr(module.wandb, "log", lambda metrics, step: logged.append(metrics))
    callback = make_callback(every_n=2)
    model = SimpleNamespace(parallel_dims=SimpleNamespace(cp_enabled=True, cp_rank=1), _cp_window_slot=0)
    callback.on_train_start(model)
    step(callback, model, ["vet_lidar"], 1)  # another rank owns slot 0
    # Framework ownership lives on the executor.
    callback.trainer.executor = SimpleNamespace(_cp_window_slot=1)
    step(callback, model, ["vet_lidar"], 2)
    assert logged[0]["step_presence/vet_lidar/steps_per_1k"] == pytest.approx(500.0)
    assert logged[0]["step_presence/replica_groups_per_step"] == pytest.approx(0.5)


def test_accumulation_microbatches_count_one_step(monkeypatch: pytest.MonkeyPatch) -> None:
    logged: list[dict[str, float]] = []
    monkeypatch.setattr(module.wandb, "run", object())
    monkeypatch.setattr(module.wandb, "log", lambda metrics, step: logged.append(metrics))
    callback = make_callback(every_n=1)
    model = SimpleNamespace()
    callback.on_training_step_batch_start(model, {"_exposure_categories": ["vet_550k", "vet_lidar"]})
    callback.on_training_step_batch_start(model, {"_exposure_categories": ["vet_550k", "vet_images"]})
    callback.on_training_step_end(model, {}, {}, None, iteration=1)
    assert logged[0]["step_presence/vet_lidar/replicas_per_step"] == 1.0
    assert logged[0]["step_presence/vet_images/replicas_per_step"] == 1.0
    assert logged[0]["step_presence/vet_550k/replicas_per_step"] == 1.0
    assert logged[0]["step_presence/replica_groups_per_step"] == 1.0


def _distributed_worker(rank: int, rendezvous: str, log_path: str) -> None:
    # Four ranks in two replica groups of CP size two; the owner of slot 0 is CP rank 0.
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4, timeout=timedelta(seconds=30))
    try:
        logged: list[dict[str, float]] = []
        module.wandb.run = object()
        module.wandb.log = lambda metrics, step: logged.append(metrics)
        callback = make_callback(every_n=3)
        cp_groups = [dist.new_group([0, 1]), dist.new_group([2, 3])]
        replica = rank // 2
        cp_mesh = SimpleNamespace(get_group=lambda: cp_groups[replica])
        dims = SimpleNamespace(cp_enabled=True, cp_rank=rank % 2, cp_mesh=cp_mesh)
        model = SimpleNamespace(parallel_dims=dims, _cp_window_slot=0)
        # Step 1: the two groups train different VET children; step 2: both train batch_mix.
        step(callback, model, ["vet_550k", "vet_lidar" if replica == 0 else "vet_images"], 1)
        step(callback, model, ["batch_mix"], 2)
        # Step 3 accumulates two microbatches with different CP owners; each group still counts once.
        for slot in (0, 1):
            model._cp_window_slot = slot
            callback.on_training_step_batch_start(model, {"_exposure_categories": ["action"]})
        callback.on_training_step_end(model, {}, {}, None, iteration=3)
        if rank == 0:
            metrics = logged[0]
            assert metrics["step_presence/replica_groups_per_step"] == pytest.approx(2.0)
            assert metrics["step_presence/vet_550k/steps_per_1k"] == pytest.approx(1000 / 3)
            assert metrics["step_presence/vet_550k/replicas_per_step"] == pytest.approx(2 / 3)
            assert metrics["step_presence/vet_lidar/steps_per_1k"] == pytest.approx(1000 / 3)
            assert metrics["step_presence/vet_lidar/replicas_per_step"] == pytest.approx(1 / 3)
            assert metrics["step_presence/vet_images/steps_per_1k"] == pytest.approx(1000 / 3)
            assert metrics["step_presence/batch_mix/replicas_per_step"] == pytest.approx(2 / 3)
            assert metrics["step_presence/action/replicas_per_step"] == pytest.approx(2 / 3)
            Path(log_path).write_text("ok")
        else:
            assert not logged
    finally:
        dist.destroy_process_group()


def test_replica_groups_are_summed_across_ranks(tmp_path: Path) -> None:
    log_path = tmp_path / "rank0.txt"
    mp.spawn(_distributed_worker, args=(f"file://{tmp_path / 'rendezvous'}", str(log_path)), nprocs=4, join=True)
    assert log_path.read_text() == "ok"
