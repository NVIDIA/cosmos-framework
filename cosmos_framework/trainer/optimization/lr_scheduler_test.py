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

"""Cycle-based LR schedulers past their last cycle: a clear error by default, the final value with the opt-in hold."""

import pytest
import torch

from cosmos_framework.trainer.optimization.lr_scheduler import (
    LambdaLinearScheduler,
    LambdaWarmUpCosineScheduler,
)
from cosmos_framework.trainer.optimization.optimizer_factory import _lr_scheduler_cls

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

SCHEDULERS = (LambdaLinearScheduler, LambdaWarmUpCosineScheduler)


def _scheduler(cls: type, **kwargs: object) -> LambdaWarmUpCosineScheduler:
    # Two cycles: 10 steps (2 warm-up) then 20 steps (5 warm-up); the run ends at step 30.
    return cls(
        warm_up_steps=[2, 5], f_min=[0.5, 0.1], f_max=[1.0, 0.8], f_start=[0.0, 0.2], cycle_lengths=[10, 20], **kwargs
    )


# Hand-computed multipliers inside the two cycles: warm-up, mid-decay, cycle boundary, second warm-up, second
# mid-decay and the end of the run.
EXPECTED = {
    LambdaLinearScheduler: {1: 0.5, 6: 0.75, 10: 0.5, 11: 0.32, 20: 0.1 + 0.7 * 10 / 15, 30: 0.1},
    LambdaWarmUpCosineScheduler: {1: 0.5, 6: 0.75, 10: 0.5, 11: 0.32, 20: 0.625, 30: 0.1},
}


@pytest.mark.parametrize("cls", SCHEDULERS)
@pytest.mark.parametrize("hold", [False, True])
def test_multipliers_inside_the_cycles(cls: type, hold: bool) -> None:
    scheduler = _scheduler(cls, hold_after_last_cycle=hold)
    for step, expected in EXPECTED[cls].items():
        assert scheduler(step) == pytest.approx(expected), step


@pytest.mark.parametrize("cls", SCHEDULERS)
def test_steps_up_to_the_last_cycle_end_are_unchanged_by_the_hold_option(cls: type) -> None:
    plain, holding = _scheduler(cls), _scheduler(cls, hold_after_last_cycle=True)
    values = [plain(step) for step in range(31)]
    assert values == [holding(step) for step in range(31)]
    assert values[30] == pytest.approx(0.1)  # the end of the last cycle is its f_min


@pytest.mark.parametrize("cls", SCHEDULERS)
def test_a_step_past_the_last_cycle_raises_a_clear_error_by_default(cls: type) -> None:
    scheduler = _scheduler(cls)
    with pytest.raises(ValueError, match=r"step 31 is past the end of the last cycle \(sum\(cycle_lengths\)=30\)"):
        scheduler(31)


@pytest.mark.parametrize("cls", SCHEDULERS)
def test_hold_after_last_cycle_keeps_the_final_value(cls: type) -> None:
    scheduler = _scheduler(cls, hold_after_last_cycle=True)
    final = scheduler(30)
    assert [scheduler(step) for step in (31, 100, 10_000)] == [final] * 3
    assert scheduler.last_f == final


@pytest.mark.parametrize("hold", [False, True])
def test_lambda_lr_driven_like_the_trainer(hold: bool) -> None:
    # The Trainer's LambdaLR evaluates the multiplier at construction (step 0) and once per scheduler.step(); the
    # factory forwards hold_after_last_cycle like every other scheduler keyword.
    scheduler = _lr_scheduler_cls(
        "lambdalinear",
        warm_up_steps=[2],
        f_min=[0.5],
        f_max=[1.0],
        f_start=[0.0],
        cycle_lengths=[10],
        hold_after_last_cycle=hold,
    )
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, scheduler.schedule)
    for _ in range(10):
        optimizer.step()
        lr_scheduler.step()
    assert lr_scheduler.get_last_lr() == [pytest.approx(0.5)]
    optimizer.step()
    if hold:
        lr_scheduler.step()
        assert lr_scheduler.get_last_lr() == [pytest.approx(0.5)]
    else:
        with pytest.raises(ValueError, match="past the end of the last cycle"):
            lr_scheduler.step()
