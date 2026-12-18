# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import itertools
import random
from collections.abc import Iterator
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np
import pytest
import torch

import cosmos_framework.trainer.trainer as trainer_module
from cosmos_framework.callbacks.base import Callback, CallBackGroup
from cosmos_framework.trainer.trainer import Trainer

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


class _CountingValidationLoader:
    num_yielded: int

    def __init__(self) -> None:
        self.num_yielded = 0

    def __iter__(self) -> Iterator[dict[str, int]]:
        while True:
            self.num_yielded += 1
            yield {"batch_id": self.num_yielded}


class _FiniteValidationLoader:
    num_iterators: int
    batches_per_iterator: int

    def __init__(self, batches_per_iterator: int) -> None:
        self.num_iterators = 0
        self.batches_per_iterator = batches_per_iterator

    def __iter__(self) -> Iterator[dict[str, int]]:
        self.num_iterators += 1
        iterator_id = self.num_iterators
        return iter(
            [{"iterator_id": iterator_id, "batch_id": batch_id} for batch_id in range(1, self.batches_per_iterator + 1)]
        )


def _make_iterator_trainer(*, max_val_iter: int | None, prefetch_validation: bool) -> Trainer:
    trainer = object.__new__(Trainer)
    trainer.config = SimpleNamespace(
        trainer=SimpleNamespace(max_val_iter=max_val_iter, prefetch_validation=prefetch_validation)
    )
    trainer._validation_iterator = None
    return trainer


def _run_validation_calls(
    trainer: Trainer,
    dataloader_val: _CountingValidationLoader | _FiniteValidationLoader,
    num_calls: int,
) -> list[list[dict[str, int]]]:
    trainer.callbacks = mock.Mock()
    model = SimpleNamespace(
        config=SimpleNamespace(ema=SimpleNamespace(enabled=False)),
        eval=mock.Mock(),
        validation_step=mock.Mock(return_value=({}, object())),
    )
    trainer.executor = SimpleNamespace(pipeline=model, validation_step=model.validation_step)

    def _identity_to(batch: dict[str, int], device: str) -> dict[str, int]:
        del device
        return batch

    windows: list[list[dict[str, int]]] = []
    with mock.patch.object(trainer_module.device, "to", _identity_to):
        for call_index in range(num_calls):
            start = model.validation_step.call_count
            trainer.validate(dataloader_val, iteration=(call_index + 1) * 100)
            windows.append(
                [validation_call.args[0] for validation_call in model.validation_step.call_args_list[start:]]
            )
    return windows


def test_max_val_iter_consumes_only_scored_batches() -> None:
    trainer = _make_iterator_trainer(max_val_iter=1, prefetch_validation=False)
    dataloader_val = _CountingValidationLoader()

    windows = _run_validation_calls(trainer, dataloader_val, num_calls=2)

    assert windows == [[{"batch_id": 1}], [{"batch_id": 2}]]
    assert dataloader_val.num_yielded == 2


def test_prefetch_validation_reuses_iterator_between_calls() -> None:
    trainer = _make_iterator_trainer(max_val_iter=1, prefetch_validation=True)
    dataloader_val = _FiniteValidationLoader(batches_per_iterator=3)

    windows = _run_validation_calls(trainer, dataloader_val, num_calls=2)

    assert windows == [
        [{"iterator_id": 1, "batch_id": 1}],
        [{"iterator_id": 1, "batch_id": 2}],
    ]
    assert dataloader_val.num_iterators == 1


def test_prefetch_validation_restarts_exhausted_iterator() -> None:
    trainer = _make_iterator_trainer(max_val_iter=1, prefetch_validation=True)
    dataloader_val = _FiniteValidationLoader(batches_per_iterator=2)

    windows = _run_validation_calls(trainer, dataloader_val, num_calls=3)

    assert windows == [
        [{"iterator_id": 1, "batch_id": 1}],
        [{"iterator_id": 1, "batch_id": 2}],
        [{"iterator_id": 2, "batch_id": 1}],
    ]
    assert dataloader_val.num_iterators == 2


def test_prefetch_validation_empty_loader_stops_after_one_restart() -> None:
    trainer = _make_iterator_trainer(max_val_iter=1, prefetch_validation=True)
    dataloader_val = _FiniteValidationLoader(batches_per_iterator=0)

    windows = _run_validation_calls(trainer, dataloader_val, num_calls=1)

    assert windows == [[]]
    assert dataloader_val.num_iterators == 2
    assert trainer._validation_iterator is None


def test_prefetch_validation_does_not_mix_epochs_within_one_window() -> None:
    trainer = _make_iterator_trainer(max_val_iter=2, prefetch_validation=True)
    dataloader_val = _FiniteValidationLoader(batches_per_iterator=1)

    windows = _run_validation_calls(trainer, dataloader_val, num_calls=2)

    assert windows == [
        [{"iterator_id": 1, "batch_id": 1}],
        [{"iterator_id": 2, "batch_id": 1}],
    ]
    assert dataloader_val.num_iterators == 2


class _ScoredValidationBatches(Callback):
    """Records the batches each validation scores; the dataloader-state callback saves its cursor from the same hook."""

    def __init__(self) -> None:
        super().__init__()
        self.scored: dict[int, list[int]] = {}

    def on_validation_step_end(
        self, model: Any, data_batch: dict[str, int], output_batch: Any, loss: Any, iteration: int = 0
    ) -> None:
        del model, output_batch, loss
        self.scored.setdefault(iteration, []).append(data_batch["batch_id"])


def _train(
    monkeypatch: pytest.MonkeyPatch,
    *,
    start: int,
    validation_cursor: int,
    max_iter: int,
    steps_per_epoch: int | None,
    last_validation_iteration: int | None = None,
    save_iter: int = 1,
    saved_validation_iterations: dict[int, int | None] | None = None,
    **trainer_overrides: Any,
) -> tuple[dict[int, list[int]], dict[int, int]]:
    """Run the real train loop from iteration ``start``, with the validation stream resumed after its first
    ``validation_cursor`` batches.

    Returns the batches each validation scored, by iteration, and the validation cursor (the number of batches scored
    so far) that the checkpoint saved at each iteration holds.
    """
    for name in (
        "maybe_enable_allocator_stats",
        "maybe_enable_cpu_memory_profiling",
        "maybe_enable_profiling",
        "maybe_enable_memory_snapshot",
        "maybe_enable_nsys_profiling",
    ):
        monkeypatch.setattr(trainer_module, name, lambda *args, **kwargs: nullcontext())
    for name in (
        "one_logger_train_step_timer_start",
        "one_logger_train_step_timer_end",
        "validate_lr_schedule_horizon",
    ):
        monkeypatch.setattr(trainer_module, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(trainer_module.signal, "alarm", lambda seconds: None)
    monkeypatch.setattr(trainer_module.device, "to", lambda value, **kwargs: value)
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)

    trainer = object.__new__(Trainer)
    trainer.config = SimpleNamespace(
        trainer=SimpleNamespace(
            **{
                "run_validation": True,
                "run_validation_on_start": False,
                "prefetch_validation": True,
                "max_val_iter": 2,
                "validation_iter": 2,
                "validation_freq_in_epoch": 0,
                "save_zero_checkpoint": False,
                "skip_model_update": False,
                "sample_only": False,
                "timeout_period": 0,
                "straggler_detection": SimpleNamespace(analyze_dataloading=False),
                **trainer_overrides,
            }
        ),
        checkpoint=SimpleNamespace(save_iter=save_iter, save_freq_in_epoch=0, save_on_train_end=True),
    )
    trainer.max_iterations = max_iter
    trainer.steps_per_epoch = steps_per_epoch
    trainer.iteration = start
    trainer.last_validation_iteration = last_validation_iteration
    trainer.grad_accum_iter = 0
    trainer._validation_iterator = None
    trainer._sm_carveout = 0
    trainer.optimizer = trainer.scheduler = trainer.grad_scaler = None
    recorder = _ScoredValidationBatches()
    trainer.callbacks = object.__new__(CallBackGroup)
    trainer.callbacks._callbacks = [recorder]
    pipeline = SimpleNamespace(
        training=True, config=SimpleNamespace(ema=SimpleNamespace(enabled=False)), eval=lambda: None
    )
    trainer.model_ddp = SimpleNamespace(training=True)
    trainer.executor = SimpleNamespace(pipeline=pipeline, validation_step=lambda data_batch, iteration: ({}, None))
    trainer.training_timer = lambda name: nullcontext()
    trainer.straggler_detector = SimpleNamespace(
        profile_section=lambda *args, **kwargs: nullcontext(), generate_report=lambda iteration: None
    )
    step_batch = SimpleNamespace(training={}, callback_pre_step={}, callback_post_step={}, finalize=lambda: None)

    def run_microbatch(data: Any, *, iteration: int) -> SimpleNamespace:
        del data, iteration
        trainer.iteration += 1
        return SimpleNamespace(output={}, loss=torch.zeros(()))  # []

    saved_cursors: dict[int, int] = {}

    def save(*args: Any, iteration: int, **kwargs: Any) -> None:
        del args, kwargs
        saved_cursors[iteration] = validation_cursor + sum(len(batches) for batches in recorder.scored.values())
        if saved_validation_iterations is not None:
            saved_validation_iterations[iteration] = trainer.last_validation_iteration

    trainer.initialize = lambda pipeline, dataloader_train: start  # type: ignore[method-assign]
    trainer._next_step_batch = lambda dataloader_iter: (step_batch, False)  # type: ignore[method-assign]
    trainer.run_microbatch = run_microbatch  # type: ignore[method-assign]
    trainer.finalize = lambda: None  # type: ignore[method-assign]
    trainer.checkpointer = SimpleNamespace(save=save)

    class _ResumedValidationStream:
        def __iter__(self) -> Iterator[dict[str, int]]:
            return ({"batch_id": batch_id} for batch_id in itertools.count(validation_cursor))

    trainer.train(pipeline, [], _ResumedValidationStream())  # type: ignore[arg-type]
    return recorder.scored, saved_cursors


@pytest.mark.parametrize(
    ("steps_per_epoch", "trainer_overrides"),
    [
        (None, {}),
        (None, {"run_validation_on_start": True}),
        (3, {"validation_freq_in_epoch": 1}),
    ],
)
def test_resume_from_a_validation_step_scores_the_windows_of_an_uninterrupted_run(
    monkeypatch: pytest.MonkeyPatch, steps_per_epoch: int | None, trainer_overrides: dict[str, Any]
) -> None:
    """A checkpoint is written before the validation of its own iteration, so its validation cursor stops one window
    short. A run resumed from it must still score, at each validation step, the window an uninterrupted run scores
    there, not repeat the checkpoint step's window at the next validation."""
    max_iter = 6
    uninterrupted, saved_cursors = _train(
        monkeypatch,
        start=0,
        validation_cursor=0,
        max_iter=max_iter,
        steps_per_epoch=steps_per_epoch,
        **trainer_overrides,
    )
    assert [step for step in uninterrupted if step > 0] == ([3, 6] if steps_per_epoch else [2, 4, 6])
    for resume_at in range(1, max_iter):
        resumed, _ = _train(
            monkeypatch,
            start=resume_at,
            validation_cursor=saved_cursors[resume_at],
            max_iter=max_iter,
            steps_per_epoch=steps_per_epoch,
            **trainer_overrides,
        )
        expected = {step: batches for step, batches in uninterrupted.items() if step >= resume_at}
        assert resumed == expected, f"resumed from the checkpoint at iteration {resume_at}"


def test_resume_from_final_save_does_not_repeat_completed_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    completed: dict[int, int | None] = {}
    _, final_cursors = _train(
        monkeypatch,
        start=0,
        validation_cursor=0,
        max_iter=3,
        steps_per_epoch=None,
        validation_iter=3,
        save_iter=2,
        saved_validation_iterations=completed,
    )
    assert completed[3] == 3
    resumed, _ = _train(
        monkeypatch,
        start=3,
        validation_cursor=final_cursors[3],
        max_iter=6,
        steps_per_epoch=None,
        validation_iter=3,
        save_iter=2,
        last_validation_iteration=completed[3],
    )
    uninterrupted, _ = _train(
        monkeypatch,
        start=0,
        validation_cursor=0,
        max_iter=6,
        steps_per_epoch=None,
        validation_iter=3,
        save_iter=2,
    )
    assert resumed == {6: uninterrupted[6]}


def _draw() -> tuple[float, float, float]:
    return random.random(), float(np.random.rand()), torch.rand(1).item()


def _run_seeded_validation(validation_seed: int | None) -> tuple[list[list[tuple[float, float, float]]], list[Any]]:
    """Two validations with training draws around them; returns the draws seen in each validation and the training draws."""
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    trainer = object.__new__(Trainer)
    trainer.config = SimpleNamespace(
        trainer=SimpleNamespace(max_val_iter=2, prefetch_validation=False, validation_seed=validation_seed)
    )
    trainer._validation_iterator = None
    trainer.callbacks = mock.Mock()
    seen: list[tuple[float, float, float]] = []

    def _validation_step(data_batch: dict[str, int], iteration: int) -> tuple[dict[str, Any], torch.Tensor]:
        seen.append(_draw())
        return {}, torch.zeros(())

    model = SimpleNamespace(config=SimpleNamespace(ema=SimpleNamespace(enabled=False)), eval=mock.Mock())
    trainer.executor = SimpleNamespace(pipeline=model, validation_step=_validation_step)
    windows, training_draws = [], [_draw()]
    with mock.patch.object(trainer_module.device, "to", lambda batch, device: batch):
        for iteration in (100, 200):
            seen.clear()
            trainer.validate(_CountingValidationLoader(), iteration=iteration)
            windows.append(list(seen))
            training_draws.append(_draw())
    return windows, training_draws


def test_validation_seed_scores_the_same_draws_and_restores_the_training_rng() -> None:
    windows, training_draws = _run_seeded_validation(validation_seed=7)
    assert windows[0] == windows[1]
    assert windows[0][0] != windows[0][1]
    # The training RNG continues as if validation had not run.
    _, unvalidated = _run_seeded_validation(validation_seed=7)
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    assert training_draws == unvalidated == [_draw() for _ in range(3)]


def test_validation_seed_none_keeps_drawing_from_the_training_rng() -> None:
    windows, training_draws = _run_seeded_validation(validation_seed=None)
    assert windows[0] != windows[1]
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    straight = [_draw() for _ in range(7)]
    assert training_draws == [straight[0], straight[3], straight[6]]
