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


"""A legacy-shaped MODULE config for the inference loader tests.

``make_config()`` builds a tiny root config with the ``experiment`` config group the legacy
training configs compose through (``defaults = ["_self_", {"experiment": None}]``) and registers
one experiment, so the loader's native composition can be exercised without the framework's
own config store (whose ``make_config()`` registers hundreds of recipes).
"""

from __future__ import annotations

from typing import Any, List

import attrs
from hydra.core.config_store import ConfigStore


class DemoModel:
    """A locatable ``_target_`` whose constructor defaults the composition must add (``depth``)."""

    def __init__(self, width: int = 1, name: str = "base", depth: int = 2) -> None:
        self.width, self.name, self.depth = width, name, depth


_MODEL_TARGET = f"{__name__}.DemoModel"


@attrs.define(slots=False)
class DemoCuDNN:
    deterministic: bool = False
    benchmark: bool = True


@attrs.define(slots=False)
class DemoTrainer:
    cudnn: DemoCuDNN = attrs.field(factory=DemoCuDNN)


@attrs.define(slots=False)
class DemoJob:
    name: str = "demo-base"
    width: int = 3


@attrs.define(slots=False)
class DemoConfig:
    model: Any = attrs.field(factory=lambda: {"_target_": _MODEL_TARGET, "width": 1, "name": "base"})
    job: DemoJob = attrs.field(factory=DemoJob)
    trainer: DemoTrainer = attrs.field(factory=DemoTrainer)
    defaults: List[Any] = attrs.field(factory=lambda: ["_self_", {"experiment": None}])


def make_config() -> DemoConfig:
    ConfigStore.instance().store(
        group="experiment",
        package="_global_",
        name="demo",
        node={"job": {"name": "demo-experiment"}, "model": {"width": "${job.width}", "name": "demo"}},
    )
    return DemoConfig()
