# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from pathlib import Path

import pytest
import torch
import torch.distributed.checkpoint as dcp
from torch import nn

from cosmos_framework.model.mot.action_stream_projector import (
    ActionStreamProjectorConfig,
    SharedSlotActionLinear,
)
from cosmos_framework.trainer.optimization.action_ramp_scheduler import (
    ActionRampLRSchedulers,
    build_action_ramp_lr_scheduler,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

BASE_LR = 1e-4


class _Optimizers(list):
    """Stands for ``OptimizersContainer``: a sequence of torch optimizers."""


def _optimizers(multipliers: tuple[float, ...] = (1.0, 5.0)) -> _Optimizers:
    params = [nn.Parameter(torch.zeros(1)) for _ in multipliers]
    groups = [{"params": [param], "lr": BASE_LR * multiplier} for param, multiplier in zip(params, multipliers)]
    return _Optimizers([torch.optim.SGD(groups, lr=BASE_LR)])


def _lrs(container: ActionRampLRSchedulers) -> list[float]:
    return [group["lr"] for group in container.schedulers[0].optimizer.param_groups]


def _ramp(**overrides: object) -> ActionRampLRSchedulers:
    kwargs = dict(
        lr_scheduler_type="constant",
        action_lr_multiplier=5.0,
        action_warm_up_steps=4,
        action_warm_up_start_iteration=10,
        action_warm_up_f_start=0.0001,
    )
    return build_action_ramp_lr_scheduler(_optimizers(), **(kwargs | overrides))


def test_the_action_group_ramps_over_the_base_schedule() -> None:
    container = _ramp()
    scheduler = container.schedulers[0]
    for iteration, factor in ((0, 0.0001), (10, 0.0001), (12, 0.0001 + 0.9999 * 0.5), (14, 1.0), (30, 1.0)):
        scheduler.last_epoch = iteration - 1
        scheduler.step()
        base, action = _lrs(container)
        assert base == pytest.approx(BASE_LR)
        assert action == pytest.approx(5 * BASE_LR * factor)


def test_unscheduled_groups_and_a_missing_action_group_are_refused() -> None:
    with pytest.raises(ValueError, match="only the base"):
        build_action_ramp_lr_scheduler(
            _optimizers((1.0, 5.0, 2.0)), "constant", action_lr_multiplier=5.0, action_warm_up_steps=4
        )
    with pytest.raises(ValueError, match="no optimizer param group"):
        build_action_ramp_lr_scheduler(
            _optimizers((1.0,)), "constant", action_lr_multiplier=5.0, action_warm_up_steps=4
        )
    with pytest.raises(ValueError, match="base group"):
        _ramp(action_lr_multiplier=1.0)
    with pytest.raises(ValueError, match="action warm-up"):
        _ramp(action_warm_up_steps=0)


def test_the_state_keeps_only_the_schedule_progress() -> None:
    container = _ramp()
    state = container.state_dict()
    for entry in (state, *state.get("schedulers", [])):
        assert not {"base_lrs", "_last_lr", "lr_lambdas"} & set(entry)


def test_resume_restores_trained_projector_adam_moments_and_completed_ramp(tmp_path: Path) -> None:
    def build() -> tuple[nn.Module, torch.optim.AdamW, ActionRampLRSchedulers]:
        model = nn.ModuleDict(
            {
                "base": nn.Linear(2, 2),
                "action2llm": SharedSlotActionLinear(ActionStreamProjectorConfig(), 2, 9, to_hidden=True),
            }
        )
        optimizer = torch.optim.AdamW(
            [
                {"params": model["base"].parameters()},
                {"params": model["action2llm"].parameters(), "lr": 5 * BASE_LR},
            ],
            lr=BASE_LR,
        )
        scheduler = build_action_ramp_lr_scheduler(
            _Optimizers([optimizer]), "constant", action_lr_multiplier=5, action_warm_up_steps=2
        )
        return model, optimizer, scheduler

    def step(model: nn.Module, optimizer: torch.optim.AdamW, sched: ActionRampLRSchedulers) -> None:
        optimizer.zero_grad()
        sum(p.square().sum() for p in model.parameters()).backward()
        optimizer.step()
        sched.step()

    model, opt, sched = build()
    for _ in range(4):
        step(model, opt, sched)
    dcp.save({"model": model, "optimizer": opt.state_dict(), "scheduler": sched}, checkpoint_id=tmp_path)
    restored, opt2, sched2 = build()
    step(restored, opt2, sched2)  # allocate Adam's load template, with different values
    states = opt2.state_dict()
    dcp.load({"model": restored, "optimizer": states, "scheduler": sched2}, checkpoint_id=tmp_path)
    opt2.load_state_dict(states)
    assert sched2.schedulers[0].last_epoch == sched.schedulers[0].last_epoch == 4
    assert _lrs(sched2) == pytest.approx([BASE_LR, 5 * BASE_LR])
    for left, right in zip(model.parameters(), restored.parameters(), strict=True):
        torch.testing.assert_close(left, right)
        torch.testing.assert_close(opt.state[left], opt2.state[right])
    step(model, opt, sched)
    step(restored, opt2, sched2)
    for left, right in zip(model.parameters(), restored.parameters(), strict=True):
        torch.testing.assert_close(left, right)
