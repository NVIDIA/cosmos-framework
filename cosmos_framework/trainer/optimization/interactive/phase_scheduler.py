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
