# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from __future__ import annotations

from collections.abc import ItemsView

import torch

from cosmos_framework.trainer.optimization.optimizer_factory import LRSchedulersContainer


class PhaseScheduler:
    """Scheduler container for alternating-phase distillation training.

    Mirrors PhaseOptimizer: holds a dict of LR schedulers and exposes
    step with an explicit key argument.
    """

    def __init__(
        self,
        scheduler_dict: dict[str, torch.optim.lr_scheduler.LRScheduler | LRSchedulersContainer],
    ) -> None:
        self._schedulers: dict[str, torch.optim.lr_scheduler.LRScheduler | LRSchedulersContainer] = scheduler_dict

    def step(self, key: str) -> None:
        self._schedulers[key].step()

    def get(self, key: str) -> torch.optim.lr_scheduler.LRScheduler | LRSchedulersContainer | None:
        return self._schedulers.get(key)

    def items(self) -> ItemsView[str, torch.optim.lr_scheduler.LRScheduler | LRSchedulersContainer]:
        return self._schedulers.items()
