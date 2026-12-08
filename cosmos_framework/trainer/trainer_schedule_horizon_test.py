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

"""Before the first training step, the Trainer warns about a cycle-based LR schedule that ends before the run does.

By default the run starts and the schedule's own error stops it at the first step past its end; with
``trainer.strict_lr_schedule_horizon`` the Trainer refuses to start. The check runs on the schedulers after the checkpoint load, so a resumed or a deliberately reset scheduler is judged
by the steps it will actually take.
"""

from types import SimpleNamespace

import pytest
import torch
from hydra.core.config_store import ConfigStore

from cosmos_framework.configs.base.config import Cosmos3Config, apply_training_root_defaults
from cosmos_framework.configs.base.defaults.optimizer import LAMBDACOSINE_KWARGS, register_schedulers
from cosmos_framework.trainer import trainer as trainer_module
from cosmos_framework.trainer.optimization.lr_scheduler import (
    ConstantScheduler,
    LambdaLinearScheduler,
    WSDScheduler,
)
from cosmos_framework.trainer.optimization.optimizer_factory import LRSchedulersContainer
from cosmos_framework.trainer.pipelines.tokenizer.visual import trainer as tokenizer_trainer_module
from cosmos_framework.trainer.trainer import Trainer, validate_lr_schedule_horizon

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _lambda_lr(schedule: object, last_epoch: int = 0) -> torch.optim.lr_scheduler.LambdaLR:
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule.schedule)  # type: ignore[attr-defined]
    lr_scheduler.last_epoch = last_epoch  # as LambdaLR.load_state_dict restores it
    return lr_scheduler


def _container(cycle_lengths: list[int], last_epoch: int = 0, **kwargs: object) -> SimpleNamespace:
    """An ``LRSchedulersContainer``-shaped object: one ``LambdaLR`` per optimizer mesh in ``schedulers``."""
    cycles = len(cycle_lengths)
    schedule = LambdaLinearScheduler(
        warm_up_steps=[10] * cycles,
        f_min=[0.1] * cycles,
        f_max=[1.0] * cycles,
        f_start=[0.0] * cycles,
        cycle_lengths=cycle_lengths,
        **kwargs,
    )
    return SimpleNamespace(schedulers=[_lambda_lr(schedule, last_epoch), _lambda_lr(schedule, last_epoch)])


def test_a_fresh_run_past_the_schedule_is_refused_when_strict() -> None:
    with pytest.raises(
        ValueError, match=r"ends at step 1000 .* steps it to 1001 \(1001 iterations from scheduler step 0\)"
    ):
        validate_lr_schedule_horizon(_container([600, 400]), remaining_steps=1001, strict=True)


def test_a_resumed_run_past_the_schedule_is_refused_when_strict() -> None:
    with pytest.raises(ValueError, match=r"steps it to 1100 \(200 iterations from scheduler step 900\)"):
        validate_lr_schedule_horizon(_container([1000], last_epoch=900), remaining_steps=200, strict=True)


def test_by_default_a_run_past_the_schedule_warns_and_still_starts(monkeypatch: pytest.MonkeyPatch) -> None:
    warnings: list[str] = []
    monkeypatch.setattr(trainer_module.log, "warning", warnings.append)
    # Default is not strict: the check returns and the run starts, as it did before the check existed.
    validate_lr_schedule_horizon(_container([600, 400]), remaining_steps=1001)
    # One line however many optimizer meshes share the schedule (the container holds two), with the numbers and the
    # step where the run will stop.
    assert len(warnings) == 1
    assert "ends at step 1000" in warnings[0]
    assert "steps it to 1001 (1001 iterations from scheduler step 0)" in warnings[0]
    assert "Otherwise the run stops with an error at scheduler step 1001" in warnings[0]
    # The hold remedy states what it holds: f_min of the last cycle (0.1 here; 0.0 on the default lambdacosine SKU).
    assert "extend scheduler.cycle_lengths to cover the run (preferred)" in warnings[0]
    assert "last cycle's end value f_min=0.1" in warnings[0]


def test_the_root_defaults_case_warns_by_default_and_is_refused_when_strict(monkeypatch: pytest.MonkeyPatch) -> None:
    # Root defaults: trainer.max_iter = 400_000 (apply_training_root_defaults) with the lambdacosine default
    # cycle_lengths = [100000]; the default of strict_lr_schedule_horizon must let such a run start.
    config = Cosmos3Config(model=None, optimizer=None, scheduler=None, dataloader_train=None, dataloader_val=None)
    apply_training_root_defaults(config)
    assert config.trainer.max_iter == 400_000
    assert config.trainer.strict_lr_schedule_horizon is False
    warnings: list[str] = []
    monkeypatch.setattr(trainer_module.log, "warning", warnings.append)
    container = _container([100_000])
    validate_lr_schedule_horizon(container, config.trainer.max_iter, strict=config.trainer.strict_lr_schedule_horizon)
    assert warnings and "ends at step 100000" in warnings[0] and "steps it to 400000" in warnings[0]
    config.trainer.strict_lr_schedule_horizon = True
    with pytest.raises(ValueError, match="ends at step 100000"):
        validate_lr_schedule_horizon(
            container, config.trainer.max_iter, strict=config.trainer.strict_lr_schedule_horizon
        )


@pytest.mark.parametrize(
    ("cycle_lengths", "last_epoch", "remaining_steps"),
    [
        ([600, 400], 0, 1000),  # a fresh run that ends exactly at the end of the schedule
        ([100_000], 95_000, 5_000),  # resumed with the scheduler state
        ([5_000], 0, 5_000),  # continued from iteration 95k with a reset scheduler (keys_not_to_resume=["scheduler"])
        ([1000], 0, 0),  # nothing left to run
    ],
)
def test_covering_schedules_pass(cycle_lengths: list[int], last_epoch: int, remaining_steps: int) -> None:
    validate_lr_schedule_horizon(_container(cycle_lengths, last_epoch), remaining_steps=remaining_steps)


def test_hold_after_last_cycle_and_other_schedulers_are_not_checked() -> None:
    validate_lr_schedule_horizon(_container([1000], hold_after_last_cycle=True), remaining_steps=5000)
    wsd = WSDScheduler(warm_up_steps=10, total_steps=1000, decay_steps=100, f_start=0.0, f_max=1.0, f_min=0.1)
    validate_lr_schedule_horizon(SimpleNamespace(schedulers=[_lambda_lr(wsd)]), remaining_steps=5000)
    validate_lr_schedule_horizon(SimpleNamespace(schedulers=[_lambda_lr(ConstantScheduler())]), remaining_steps=5000)
    # A container that steps one phase's scheduler per iteration (distillation PhaseScheduler) is not a LambdaLR list.
    validate_lr_schedule_horizon(SimpleNamespace(schedulers={"student": object()}), remaining_steps=5000)


def test_a_bare_lambda_lr_is_checked() -> None:
    schedule = LambdaLinearScheduler(warm_up_steps=[1], f_min=[0.1], f_max=[1.0], f_start=[0.0], cycle_lengths=[10])
    with pytest.raises(ValueError, match="ends at step 10"):
        validate_lr_schedule_horizon(_lambda_lr(schedule), remaining_steps=11, strict=True)


def test_a_scheduler_passed_as_its_own_callable_is_checked() -> None:
    schedule = LambdaLinearScheduler(warm_up_steps=[1], f_min=[0.1], f_max=[1.0], f_start=[0.0], cycle_lengths=[10])
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    with pytest.raises(ValueError, match="ends at step 10"):
        validate_lr_schedule_horizon(
            torch.optim.lr_scheduler.LambdaLR(optimizer, schedule), remaining_steps=11, strict=True
        )


def test_the_real_container_is_checked_after_a_state_dict_restore() -> None:
    # The Trainer's scheduler: one LambdaLR per optimizer in an LRSchedulersContainer; the checkpoint restores its
    # step count through load_state_dict before the check runs.
    def container() -> LRSchedulersContainer:
        optimizers = [torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0) for _ in range(2)]
        return LRSchedulersContainer(
            optimizers,  # type: ignore[arg-type]
            "lambdalinear",
            warm_up_steps=[10],
            f_min=[0.1],
            f_max=[1.0],
            f_start=[0.0],
            cycle_lengths=[100],
        )

    trained = container()
    for _ in range(90):
        trained.step()
    resumed = container()
    resumed.load_state_dict(trained.state_dict())
    validate_lr_schedule_horizon(resumed, remaining_steps=10)
    with pytest.raises(ValueError, match=r"steps it to 101 \(11 iterations from scheduler step 90\)"):
        validate_lr_schedule_horizon(resumed, remaining_steps=11, strict=True)
    validate_lr_schedule_horizon(container(), remaining_steps=100)  # a reset scheduler starts from step 0


def _epoch_config(**scheduler: object) -> SimpleNamespace:
    return SimpleNamespace(
        trainer=SimpleNamespace(max_iter=0, steps_per_epoch=100, num_epochs=20),
        scheduler=SimpleNamespace(cycle_lengths=[1000], **scheduler),
        checkpoint=SimpleNamespace(),
    )


class _Constructed(Exception):
    """Raised by the first service built after the horizon checks, so a test can tell they passed."""


def test_the_epoch_mode_config_check_honours_the_hold_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="must cover trainer.num_epochs"):
        Trainer(_epoch_config())

    def constructed(*args: object, **kwargs: object) -> None:
        raise _Constructed

    monkeypatch.setattr("cosmos_framework.callbacks.base.CallBackGroup", constructed)
    with pytest.raises(_Constructed):
        Trainer(_epoch_config(hold_after_last_cycle=True))


def _train_until_first_save(
    monkeypatch: pytest.MonkeyPatch,
    scheduler: object,
    *,
    iteration: int = 0,
    max_iter: int = 1001,
    **trainer_flags: object,
) -> None:
    """Run ``Trainer.train`` with a stubbed ``initialize``; it ends at the first checkpoint save, after the check."""
    trainer = object.__new__(Trainer)
    flags: dict[str, object] = {
        "skip_model_update": False,
        "strict_lr_schedule_horizon": False,
        "run_validation": False,
        "save_zero_checkpoint": True,
    }
    flags.update(trainer_flags)
    trainer.config = SimpleNamespace(trainer=SimpleNamespace(**flags))
    trainer.max_iterations = max_iter
    trainer.scheduler = scheduler
    trainer.optimizer = trainer.grad_scaler = None

    def save(*args: object, **kwargs: object) -> None:
        raise _Constructed

    trainer.checkpointer = SimpleNamespace(save=save)
    monkeypatch.setattr(Trainer, "initialize", lambda self, pipeline, **kwargs: iteration)
    with pytest.raises(_Constructed):
        trainer.train(torch.nn.Identity(), None, None)  # type: ignore[arg-type]


def test_train_warns_by_default_and_refuses_when_strict(monkeypatch: pytest.MonkeyPatch) -> None:
    warnings: list[str] = []
    monkeypatch.setattr(trainer_module.log, "warning", warnings.append)
    _train_until_first_save(monkeypatch, _container([1000]))  # reaches the first save: the run started
    assert len(warnings) == 1 and "steps it to 1001" in warnings[0]
    with pytest.raises(ValueError, match="ends at step 1000"):
        _train_until_first_save(monkeypatch, _container([1000]), strict_lr_schedule_horizon=True)


def test_train_does_not_check_a_dataloading_only_run(monkeypatch: pytest.MonkeyPatch) -> None:
    warnings: list[str] = []
    monkeypatch.setattr(trainer_module.log, "warning", warnings.append)
    _train_until_first_save(monkeypatch, _container([1000]), skip_model_update=True, strict_lr_schedule_horizon=True)
    assert warnings == []


def test_train_does_not_check_a_sample_only_run(monkeypatch: pytest.MonkeyPatch) -> None:
    # A re-sample of a run's last checkpoint: the restored scheduler is already at the end of its schedule
    # (last_epoch == sum(cycle_lengths)) and the draws still need iterations; sample_only never steps the scheduler,
    # so the run must reach its first draw, under strict_lr_schedule_horizon too.
    warnings: list[str] = []
    monkeypatch.setattr(trainer_module.log, "warning", warnings.append)
    monkeypatch.setattr(Trainer, "_check_sample_only", lambda self, iteration: None)
    # The run is stopped at its first checkpoint save (the zero checkpoint); sample_only would skip that save.
    monkeypatch.setattr(Trainer, "_freeze_state_for_sample_only", lambda self, pipeline: None)
    at_the_end = {"max_iter": 8, "strict_lr_schedule_horizon": True}
    _train_until_first_save(monkeypatch, _container([1000], last_epoch=1000), sample_only=True, **at_the_end)
    assert warnings == []
    # The same state without sample_only is a run that would step past the end of its schedule.
    with pytest.raises(ValueError, match=r"steps it to 1008 \(8 iterations from scheduler step 1000\)"):
        _train_until_first_save(monkeypatch, _container([1000], last_epoch=1000), sample_only=False, **at_the_end)


def _tokenizer_train_until_horizon_check(
    monkeypatch: pytest.MonkeyPatch, scheduler: object, **trainer_flags: object
) -> None:
    """Run ``TokenizerTrainer.train`` with stubbed collaborators; it ends right after the check (RNG capture)."""
    trainer = object.__new__(tokenizer_trainer_module.TokenizerTrainer)
    flags: dict[str, object] = {"max_iter": 1001, "strict_lr_schedule_horizon": False, "grad_scaler_args": {}}
    flags.update(trainer_flags)
    trainer.config = SimpleNamespace(
        trainer=SimpleNamespace(memory_format=torch.contiguous_format, **flags),
        optimizer=None,
        scheduler=None,
        executor=None,
    )
    executor = SimpleNamespace(
        on_train_start=lambda memory_format: None,
        init_optimizer_scheduler=lambda optimizer, scheduler_config: (None, scheduler),
    )
    trainer.callbacks = SimpleNamespace(on_optimizer_init_start=lambda: None, on_optimizer_init_end=lambda: None)
    trainer.checkpointer = SimpleNamespace(load=lambda *args: 0)
    monkeypatch.setattr(tokenizer_trainer_module, "instantiate", lambda *args, **kwargs: executor)
    monkeypatch.setattr(tokenizer_trainer_module.torch.amp, "GradScaler", lambda *args, **kwargs: None)

    def stop(iteration: int) -> None:
        raise _Constructed

    monkeypatch.setattr(tokenizer_trainer_module, "_capture_resume_rng_state", stop)
    pipeline = SimpleNamespace(to=lambda *args, **kwargs: pipeline)
    with pytest.raises(_Constructed):
        trainer.train(pipeline, None, None)  # type: ignore[arg-type]


def test_the_tokenizer_trainer_warns_by_default_and_refuses_when_strict(monkeypatch: pytest.MonkeyPatch) -> None:
    warnings: list[str] = []
    monkeypatch.setattr(trainer_module.log, "warning", warnings.append)
    _tokenizer_train_until_horizon_check(monkeypatch, _container([1000]))  # passed the check: the run started
    assert len(warnings) == 1 and "steps it to 1001" in warnings[0]
    with pytest.raises(ValueError, match="ends at step 1000"):
        _tokenizer_train_until_horizon_check(monkeypatch, _container([1000]), strict_lr_schedule_horizon=True)
    warnings.clear()
    _tokenizer_train_until_horizon_check(monkeypatch, _container([1000], hold_after_last_cycle=True))
    assert warnings == []


@pytest.mark.parametrize("name", ["lambdalinear", "lambdacosine"])
def test_the_registered_schedulers_accept_the_hold_override_without_a_plus_prefix(name: str) -> None:
    # The warning tells the user to set scheduler.hold_after_last_cycle=True; Hydra only accepts that override
    # without ``+`` when the registered node already has the key.
    register_schedulers(LAMBDACOSINE_KWARGS)
    node = ConfigStore.instance().repo["scheduler"][f"{name}.yaml"].node
    assert node["hold_after_last_cycle"] is False
