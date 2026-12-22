# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Ramp a fresh action-projector parameter group in on top of a resumed run's schedule.

A midtraining branch point resumes a base schedule that is already past its own warm-up. Projectors created fresh there
(e.g. CAM UVA's per-stream action projectors at ``optimizer.lr_multipliers`` x 5) would otherwise take their full learning
rate from their first update. :class:`ActionRampLRSchedulers` keeps the base schedule for every group and ramps only the
action group: ``base(t) * ramp(t)``, ``ramp`` linear from ``action_warm_up_f_start`` at ``action_warm_up_start_iteration`` to 1
over ``action_warm_up_steps`` updates, 1 after.

Groups are told apart by their lr multiplier (lr over the optimizer's base lr: ``lr_multipliers`` collapse the parameters
into (lr, weight decay) groups, so names are gone by then): 1.0 is the base, ``action_lr_multiplier`` the action group, and
any other group is refused (a silent fall-back to the base schedule is exactly what this guards against).
"""

import math
from typing import Any

from torch.optim.lr_scheduler import LambdaLR

from cosmos_framework.runtime.logging import log
from cosmos_framework.trainer.optimization.optimizer_factory import (
    LRSchedulersContainer,
    OptimizersContainer,
    _lr_scheduler_cls,
)


class ActionRampLRSchedulers(LRSchedulersContainer):
    """The scheduler container on ONE base schedule (any framework scheduler kind and kwargs, e.g. Ultra midtraining's
    ``wsfd``), with the action group's multiplier function additionally ramped (module docstring)."""

    def __init__(
        self,
        optimizers: OptimizersContainer,
        lr_scheduler_type: str,
        action_lr_multiplier: float,
        action_warm_up_steps: int,
        action_warm_up_start_iteration: int = 0,
        action_warm_up_f_start: float = 1e-6,
        **lr_scheduler_kwargs: Any,
    ) -> None:
        if len(optimizers) == 0:
            raise ValueError("Must have at least one optimizer to create LRScheduler")
        multiplier = float(action_lr_multiplier)
        if math.isclose(multiplier, 1.0, rel_tol=1e-6):
            raise ValueError(
                "action_lr_multiplier 1.0 is the base group: the action group is told apart by its multiplier"
            )
        if action_warm_up_steps < 1 or action_warm_up_start_iteration < 0 or not 0.0 < action_warm_up_f_start <= 1.0:
            raise ValueError(
                f"action warm-up: steps {action_warm_up_steps} >= 1, start {action_warm_up_start_iteration} >= 0 and "
                f"f_start {action_warm_up_f_start} in (0, 1] are required"
            )
        base = _lr_scheduler_cls(lr_scheduler_type, **lr_scheduler_kwargs)
        start, steps, f_start = (
            int(action_warm_up_start_iteration),
            int(action_warm_up_steps),
            float(action_warm_up_f_start),
        )

        def ramp(iteration: int) -> float:
            done = min(max(iteration - start, 0), steps) / steps
            return f_start + (1.0 - f_start) * done

        def action_schedule(iteration: int) -> float:
            return base.schedule(iteration) * ramp(iteration)

        self.schedulers = []
        seen_action = False
        for optimizer in optimizers:
            lr_lambdas = []
            for group in optimizer.param_groups:
                group_multiplier = float(group["lr"]) / float(optimizer.defaults["lr"])
                if math.isclose(group_multiplier, multiplier, rel_tol=1e-6):
                    lr_lambdas.append(action_schedule)
                    seen_action = True
                elif math.isclose(group_multiplier, 1.0, rel_tol=1e-6):
                    lr_lambdas.append(base.schedule)
                else:
                    raise ValueError(
                        f"optimizer param group at lr {group['lr']:g} = {group_multiplier:g} x the base lr "
                        f"{optimizer.defaults['lr']:g}: only the base (1.0) and the action group ({multiplier:g}) are scheduled"
                    )
            self.schedulers.append(LambdaLR(optimizer, lr_lambdas))
        if not seen_action:
            raise ValueError(f"no optimizer param group at the action lr multiplier {multiplier:g}")
        self._configured_base_lrs = [list(scheduler.base_lrs) for scheduler in self.schedulers]
        log.info(
            f"Created {len(self.schedulers)} schedulers: {lr_scheduler_type} {lr_scheduler_kwargs} for every group, the x"
            f"{multiplier:g} action group ramped {f_start:g} -> 1 over iterations [{start}, {start + steps})"
        )

    # The schedule's progress is all this container persists: each scheduler's per-group entries follow from its optimizer's
    # groups and its lambdas, and the base container rebuilds them on load (``LRSchedulersContainer._load_scheduler_state``:
    # the configured base lrs, the scheduler's own lambdas, the lrs at the loaded step). Leaving them out of the state (and
    # so out of the load template) lets a schedule saved under another group layout -- a production checkpoint without the
    # projector group, whose function lambdas it does not store -- load under ``strict_resume``.
    _GROUP_DERIVED_KEYS = ("base_lrs", "_last_lr", "lr_lambdas")

    def state_dict(self) -> dict[str, Any]:
        state = super().state_dict()
        for entry in (state, *state.get("schedulers", [])):
            for key in self._GROUP_DERIVED_KEYS:
                entry.pop(key, None)
        return state


def build_action_ramp_lr_scheduler(
    optimizer: OptimizersContainer,
    lr_scheduler_type: str,
    action_lr_multiplier: float,
    action_warm_up_steps: int,
    action_warm_up_start_iteration: int = 0,
    action_warm_up_f_start: float = 1e-6,
    **lr_scheduler_kwargs: Any,
) -> ActionRampLRSchedulers:
    """The factory a ``scheduler`` node points at (``optimizer`` is supplied by the trainer's optimizer set-up)."""
    return ActionRampLRSchedulers(
        optimizer,
        lr_scheduler_type,
        action_lr_multiplier,
        action_warm_up_steps,
        action_warm_up_start_iteration,
        action_warm_up_f_start,
        **lr_scheduler_kwargs,
    )
