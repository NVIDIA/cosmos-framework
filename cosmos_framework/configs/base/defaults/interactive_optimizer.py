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

"""
Mirrors the optimizer registration from Cosmos3 VFM configs.
"""

from hydra.core.config_store import ConfigStore  # type: ignore[import]

from cosmos_framework.configs.base.defaults.interactive_dmd2 import register_dmd2_optimizer
from cosmos_framework.configs.base.defaults.optimizer import (
    register_optimizer as register_vfm_optimizer,
)
from cosmos_framework.configs.base.defaults.optimizer import (
    register_scheduler as register_vfm_scheduler,
)
from cosmos_framework.configs.core import PLACEHOLDER
from cosmos_framework.configs.core import LazyCall as L
from cosmos_framework.trainer.optimization.optimizer_factory import build_lr_scheduler


def register_optimizer() -> None:
    register_vfm_optimizer()
    register_dmd2_optimizer()


def register_scheduler() -> None:
    register_vfm_scheduler()
    cs = ConfigStore.instance()
    cs.store(
        group="scheduler",
        package="scheduler",
        name="constant",
        node=L(build_lr_scheduler)(
            optimizer=PLACEHOLDER,
            lr_scheduler_type="LambdaLinear",
            warm_up_steps=[0],
            cycle_lengths=[10_000_000_000_000],
            f_start=[1.0],
            f_max=[1.0],
            f_min=[1.0],
        ),
    )
