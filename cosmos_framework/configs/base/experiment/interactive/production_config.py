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

"""Explicit production discovery without walking research or test packages."""

from typing import Literal

from cosmos_framework.configs.base.config import Cosmos3Config as Config
from cosmos_framework.configs.base.config import make_config as make_core_config
from cosmos_framework.configs.base.experiment.interactive.config import (
    make_config as make_simulation_config,
)

ProductionFamily = Literal["sim-bimanual", "sim-transfer", "sim-auto", "transfer-auto"]
_PREFIX = "cosmos_framework.configs.base.experiment.interactive.production"
PRODUCTION_REGISTRIES: dict[ProductionFamily, tuple[str, ...]] = {
    "sim-transfer": tuple(f"{_PREFIX}.transfer.{stage}" for stage in ("stage1_tf", "stage2_tfdcm", "stage3_sfdmd")),
    # The released copy: the repository-maintained local-bundle Sim-Auto stages and Transfer-Auto curriculum.
    "sim-auto": tuple(f"{_PREFIX}.auto.{stage}" for stage in ("stage1_tf", "stage2_tfdcm", "stage3_sfdmd")),
    "transfer-auto": (f"{_PREFIX}.auto.transfer_auto",),
    "sim-bimanual": (f"{_PREFIX}.bimanual.stages",),
}


def make_config(model_family: ProductionFamily | None = None, experiment_module: str | None = None) -> Config:
    """Keep each family's native root defaults and register only its production profiles."""
    if model_family is None:
        # The native training launcher passes only experiment_module. Infer its
        # exact production family before selecting that family's native root.
        model_family = next(
            (family for family, modules in PRODUCTION_REGISTRIES.items() if experiment_module in modules),
            "sim-transfer",
        )
    registries = PRODUCTION_REGISTRIES[model_family]
    if experiment_module is not None:
        if experiment_module not in registries:
            raise ValueError(f"{experiment_module} is not a production registry for {model_family}")
        registries = (experiment_module,)
    focused_registries: dict[str, str] = {}
    registries = tuple(focused_registries.get(registry, registry) for registry in registries)
    return make_simulation_config(experiment_registries=registries)
