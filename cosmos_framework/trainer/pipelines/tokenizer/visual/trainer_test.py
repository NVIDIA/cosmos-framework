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

"""Tests for training infrastructure.

Verifies that:
1. Optimizer parameter groups work correctly
2. Scheduler computes correct LR values
3. TokenizerModel can instantiate and run training_step
4. Model can save and load state dicts
"""

import random
from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

pytestmark = [pytest.mark.L1]


def test_tokenizer_trainer_updates_step_end_state_before_periodic_checkpoint() -> None:
    """Periodic DCP snapshots must observe the EMA update for the completed optimizer step."""
    from cosmos_framework.trainer.pipelines.tokenizer.visual.trainer import TokenizerTrainer

    events: list[str] = []
    model = SimpleNamespace(ema_iteration=0)

    class Callbacks:
        def on_training_step_end(self, *args: object, iteration: int) -> None:
            del args
            model.ema_iteration = iteration
            events.append(f"ema:{iteration}")

    class Checkpointer:
        def save(self, *args: object, iteration: int) -> None:
            del args
            events.append(f"save:{iteration}:ema={model.ema_iteration}")

    trainer = object.__new__(TokenizerTrainer)
    trainer.callbacks = Callbacks()
    trainer.checkpointer = Checkpointer()
    trainer.config = SimpleNamespace(checkpoint=SimpleNamespace(save_iter=10))
    loss = torch.tensor(1.0)  # []

    trainer._finish_training_iteration(
        model,
        SimpleNamespace(),
        SimpleNamespace(),
        SimpleNamespace(),
        {},
        {},
        loss,
        iteration=10,
    )

    assert events == ["ema:10", "save:10:ema=10"]


def test_tokenizer_trainer_can_disable_benchmark_checkpoint_saves() -> None:
    """Short efficiency arms should not write a multi-billion-parameter checkpoint."""
    from cosmos_framework.trainer.pipelines.tokenizer.visual.trainer import TokenizerTrainer

    events: list[str] = []

    class Callbacks:
        def on_training_step_end(self, *args: object, iteration: int) -> None:
            del args
            events.append(f"step:{iteration}")

    class Checkpointer:
        def save(self, *args: object, iteration: int) -> None:
            del args
            events.append(f"save:{iteration}")

    trainer = object.__new__(TokenizerTrainer)
    trainer.callbacks = Callbacks()
    trainer.checkpointer = Checkpointer()
    trainer.config = SimpleNamespace(checkpoint=SimpleNamespace(save_enabled=False, save_iter=10))
    loss = torch.tensor(1.0)  # []

    trainer._finish_training_iteration(
        SimpleNamespace(),
        SimpleNamespace(),
        SimpleNamespace(),
        SimpleNamespace(),
        {},
        {},
        loss,
        iteration=10,
    )

    assert events == ["step:10"]


def test_tokenizer_trainer_rejects_empty_training_pass() -> None:
    """An empty iterable should fail instead of spinning in the outer restart loop."""
    from cosmos_framework.trainer.pipelines.tokenizer.visual.trainer import TokenizerTrainer

    with pytest.raises(RuntimeError, match="produced no batches"):
        TokenizerTrainer._ensure_training_pass_progress(0)

    TokenizerTrainer._ensure_training_pass_progress(1)


def test_tokenizer_trainer_can_disable_only_nonperiodic_final_checkpoint() -> None:
    """A bounded resume gate should keep its boundary save without writing a redundant final save."""
    from cosmos_framework.trainer.pipelines.tokenizer.visual.trainer import (
        _should_save_final_checkpoint,
    )

    checkpoint = SimpleNamespace(save_enabled=True, save_at_train_end=False, save_iter=20)

    assert not _should_save_final_checkpoint(checkpoint, iteration=31)
    assert _should_save_final_checkpoint(
        SimpleNamespace(save_enabled=True, save_at_train_end=True, save_iter=20),
        iteration=31,
    )


def test_tokenizer_trainer_startup_validation_applies_after_resume() -> None:
    """Launch-time validation should depend on configuration, not checkpoint iteration zero."""
    from cosmos_framework.trainer.pipelines.tokenizer.visual.trainer import TokenizerTrainer

    trainer = object.__new__(TokenizerTrainer)
    trainer.config = SimpleNamespace(
        trainer=SimpleNamespace(
            run_validation=True,
            run_validation_on_start=True,
        )
    )

    assert trainer._should_run_startup_validation(SimpleNamespace()) is True


def test_tokenizer_trainer_restores_checkpoint_rng_at_first_model_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DataLoader startup consumption must not change the resumed model RNG trajectory."""
    from cosmos_framework.trainer.pipelines.tokenizer.visual import trainer as trainer_module

    monkeypatch.setattr(trainer_module.torch.cuda, "is_available", lambda: False)
    torch.manual_seed(17)
    np.random.seed(19)
    random.seed(23)
    resume_state = trainer_module._capture_resume_rng_state(20)
    assert resume_state is not None

    expected_torch = torch.rand(4)  # [4]
    expected_numpy = np.random.random(4)  # [4]
    expected_python = [random.random() for _ in range(4)]

    torch.rand(19)  # [19]
    np.random.random(23)  # [23]
    [random.random() for _ in range(29)]
    trainer_module._restore_training_rng_state(resume_state)

    torch.testing.assert_close(torch.rand(4), expected_torch, rtol=0.0, atol=0.0)  # [4]
    np.testing.assert_array_equal(np.random.random(4), expected_numpy)  # [4]
    assert [random.random() for _ in range(4)] == expected_python


def test_tokenizer_trainer_does_not_rewind_fresh_start_rng() -> None:
    """Iteration zero has no continued RNG boundary to restore."""
    from cosmos_framework.trainer.pipelines.tokenizer.visual.trainer import _capture_resume_rng_state

    assert _capture_resume_rng_state(0) is None
    for invalid_iteration in (True, -1, 1.5):
        with pytest.raises(ValueError, match="nonnegative integer"):
            _capture_resume_rng_state(invalid_iteration)  # type: ignore[arg-type]


def test_tokenizer_trainer_recycles_only_opted_in_train_workers_before_validation() -> None:
    """Periodic validation should recycle exactly the explicitly opted-in loader."""
    from cosmos_framework.trainer.pipelines.tokenizer.visual.trainer import (
        _recycle_train_workers_before_validation,
    )

    class TrainLoader:
        recycle_task_names_before_validation: tuple[str, ...]
        recycle_calls: list[tuple[str, ...]]

        def __init__(self, task_names: tuple[str, ...]) -> None:
            self.recycle_task_names_before_validation = task_names
            self.recycle_calls = []

        def recycle_worker_pools(self, task_names: tuple[str, ...]) -> None:
            self.recycle_calls.append(task_names)

    disabled_loader = TrainLoader(task_names=())
    enabled_loader = TrainLoader(task_names=("image_caption_p16",))

    _recycle_train_workers_before_validation(disabled_loader)
    _recycle_train_workers_before_validation(enabled_loader)

    assert disabled_loader.recycle_calls == []
    assert enabled_loader.recycle_calls == [("image_caption_p16",)]


def test_tokenizer_trainer_shuts_down_train_workers_on_exception() -> None:
    """Persistent workers must not survive either normal or failed training scope exit."""
    from cosmos_framework.trainer.pipelines.tokenizer.visual.trainer import (
        _shutdown_train_workers_on_exit,
    )

    class TrainLoader:
        shutdown_calls: int

        def __init__(self) -> None:
            self.shutdown_calls = 0

        def shutdown_worker_pools(self) -> None:
            self.shutdown_calls += 1

    train_loader = TrainLoader()

    with pytest.raises(RuntimeError, match="training failed"):
        with _shutdown_train_workers_on_exit(train_loader):
            raise RuntimeError("training failed")

    assert train_loader.shutdown_calls == 1


def test_tokenizer_trainer_keeps_resume_metadata_on_host(monkeypatch: pytest.MonkeyPatch) -> None:
    """Training transfer should not round-trip exact-resume metadata through CUDA."""
    from cosmos_framework.trainer.pipelines.tokenizer.visual import trainer as trainer_module

    host_batch: dict[str, object] = {
        "feats": torch.ones((2, 3)),  # [N,C]
        "collate_used_samples": torch.tensor(2.0),  # []
        "__key__": ["sample-a", "sample-b"],
        "__url__": ["s3://bucket/shard.tar", "s3://bucket/shard.tar"],
        "packed_dataset_names": [["source-a", "source-b"]],
        "packed_sample_keys": [["sample-a", "sample-b"]],
        "packed_source_urls": [["s3://bucket/shard.tar", "s3://bucket/shard.tar"]],
        "sample_rank": torch.tensor([0, 0]),  # [N]
        "sample_worker_id": torch.tensor([1, 1]),  # [N]
        "sample_epoch": torch.tensor([2, 2]),  # [N]
        "sample_index": torch.tensor([3, 4]),  # [N]
        "sample_resume_anchor_epoch": torch.tensor([2, 2]),  # [N]
        "sample_resume_anchor_index": torch.tensor([3, 3]),  # [N]
        "sample_resume_anchor_sample_offset": torch.tensor([0, 0]),  # [N]
        "sample_stream_name": ["stream-a", "stream-a"],
        "sample_topology_fingerprint": ["digest", "digest"],
        "_tokenizer_latent_denoising_accumulation_slot": 1,
    }
    converted_runtime_fields: dict[str, object] = {
        "feats": object(),
        "collate_used_samples": object(),
    }
    transferred_batches: list[dict[str, object]] = []

    def fake_to(value: dict[str, object], *, device: str) -> dict[str, object]:
        assert device == "cuda"
        transferred_batches.append(value)
        return converted_runtime_fields

    monkeypatch.setattr(trainer_module.device, "to", fake_to)

    data_batch = trainer_module._move_training_batch_to_cuda(host_batch)

    assert [set(batch) for batch in transferred_batches] == [{"feats", "collate_used_samples"}]
    assert data_batch["feats"] is converted_runtime_fields["feats"]
    assert data_batch["collate_used_samples"] is converted_runtime_fields["collate_used_samples"]
    for key in host_batch.keys() - converted_runtime_fields.keys():
        assert data_batch[key] is host_batch[key]
    assert list(data_batch) == list(host_batch)


def test_tokenizer_trainer_attaches_host_side_accumulation_slot() -> None:
    """Every microbatch should carry its exact optimizer-window position."""
    from cosmos_framework.trainer.pipelines.tokenizer.visual import trainer as trainer_module

    host_batch: dict[str, object] = {"feats": torch.ones((2, 3))}  # [N,C]
    trainer_module._attach_latent_denoising_accumulation_slot(host_batch, accumulation_slot=1)

    assert host_batch["_tokenizer_latent_denoising_accumulation_slot"] == 1
    with pytest.raises(ValueError, match="already contains reserved key"):
        trainer_module._attach_latent_denoising_accumulation_slot(host_batch, accumulation_slot=0)


def test_tokenizer_trainer_validation_end_observes_ema_scope(monkeypatch: pytest.MonkeyPatch) -> None:
    """Post-validation evaluators should run before validation leaves the EMA scope."""
    from cosmos_framework.trainer.pipelines.tokenizer.visual import trainer as trainer_module

    events: list[str] = []

    class ValidationModel(nn.Module):
        config: SimpleNamespace
        ema_active: bool

        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(ema=SimpleNamespace(enabled=True))
            self.ema_active = False

        def validation_step(
            self,
            data_batch: dict[str, torch.Tensor],
            iteration: int,
        ) -> tuple[dict[str, object], torch.Tensor]:
            del data_batch, iteration
            assert self.ema_active is True
            events.append("validation_step")
            return {}, torch.tensor(0.0)  # []

    model = ValidationModel()

    class Callbacks:
        def on_validation_start(self, callback_model: ValidationModel, *args: object, iteration: int) -> None:
            del args, iteration
            assert callback_model.ema_active is False
            events.append("validation_start")

        def on_validation_step_start(
            self,
            callback_model: ValidationModel,
            *args: object,
            iteration: int,
        ) -> None:
            del args, iteration
            assert callback_model.ema_active is True
            events.append("validation_step_start")

        def on_validation_step_end(
            self,
            callback_model: ValidationModel,
            *args: object,
            iteration: int,
        ) -> None:
            del args, iteration
            assert callback_model.ema_active is True
            events.append("validation_step_end")

        def on_validation_end(self, callback_model: ValidationModel, *, iteration: int) -> None:
            del iteration
            assert callback_model.ema_active is True
            assert callback_model.training is False
            events.append("validation_end")

    @contextmanager
    def fake_ema_scope(callback_model: ValidationModel, *, enabled: bool) -> Iterator[None]:
        assert enabled is True
        assert callback_model.ema_active is False
        callback_model.ema_active = True
        events.append("ema_enter")
        try:
            yield
        finally:
            events.append("ema_exit")
            callback_model.ema_active = False

    def keep_on_cpu(data_batch: dict[str, torch.Tensor], *, device: str) -> dict[str, torch.Tensor]:
        assert device == "cuda"
        return data_batch

    monkeypatch.setattr(trainer_module.ema, "ema_scope", fake_ema_scope)
    monkeypatch.setattr(trainer_module.device, "to", keep_on_cpu)
    trainer = object.__new__(trainer_module.TokenizerTrainer)
    trainer.callbacks = Callbacks()
    trainer.checkpointer = SimpleNamespace()
    trainer.config = SimpleNamespace(trainer=SimpleNamespace(max_val_iter=None))
    trainer.executor = SimpleNamespace(pipeline=model, validation_step=model.validation_step)
    trainer._startup_validation_active = False
    validation_batch = {"feats": torch.ones((1, 3))}  # [B,C]

    trainer.validate([validation_batch], iteration=7)

    assert events == [
        "validation_start",
        "ema_enter",
        "validation_step_start",
        "validation_step",
        "validation_step_end",
        "validation_end",
        "ema_exit",
    ]
    assert model.training is True
    assert model.ema_active is False
