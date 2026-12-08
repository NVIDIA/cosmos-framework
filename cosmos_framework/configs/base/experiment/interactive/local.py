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

"""Standalone opt-in config entry point for the local simulation bundles.

Use ``--config=cosmos_framework/configs/base/experiment/interactive/local.py`` and select
``experiment=sim_local_transfer``.
The regular simulation config and its production experiment names are unchanged.
"""

from hydra.core.config_store import ConfigStore

from cosmos_framework.configs.base.config import Cosmos3Config
from cosmos_framework.configs.base.experiment.interactive.shared.transfer_profiles import (
    make_transfer_teacher_forcing_dcm_experiment,
    make_transfer_teacher_forcing_experiment,
)
from cosmos_framework.configs.base.experiment.interactive.shared.transfer_stage3_profiles import (
    make_transfer_self_forcing_dmd_experiment,
)
from cosmos_framework.datasets.generator.local_simulation.config import make_local_experiment_config


def register_local_experiments() -> None:
    """Register new local experiments without replacing any production entry."""
    sources = {
        "transfer": make_transfer_self_forcing_dmd_experiment(),
    }
    for model, source in sources.items():
        ConfigStore.instance().store(
            group="experiment",
            package="_global_",
            name=f"sim_local_{model}",
            node=make_local_experiment_config(source, model),
        )
    # Sim-Transfer Stage 1 (teacher forcing) and Stage 2 (TF-dCM) on the same Transfer bundle as
    # Stage 3 (``sim_local_transfer``). Both stages train with 10% caption dropout.
    for name, source in (
        ("sim_local_transfer_stage1_tf", make_transfer_teacher_forcing_experiment()),
        ("sim_local_transfer_stage2_tfdcm", make_transfer_teacher_forcing_dcm_experiment()),
    ):
        ConfigStore.instance().store(
            group="experiment",
            package="_global_",
            name=name,
            node=make_local_experiment_config(
                source, "transfer", name=name, transform_overrides={"cfg_dropout_rate": 0.1}
            ),
        )


def make_config() -> Cosmos3Config:
    """Compose local recipes with the standard simulation model defaults."""
    # Loader config construction does not require the training-only model
    # imports performed by the full simulation entry point.
    from cosmos_framework.configs.base.experiment.interactive.config import (
        make_config as make_simulation_config,
    )

    # The transfer production registry rides along: its modules register the public stage recipes, and the
    # repository-maintained Stage 0 teacher registers its local variant from there as well. The released copy also
    # imports the auto and bimanual registries, where the repository maintains the local-bundle Sim-Auto / Transfer-Auto /
    # Sim-Bimanual recipes.
    config = make_simulation_config(
        experiment_registries=(
            "cosmos_framework.configs.base.experiment.interactive.production.transfer",
            "cosmos_framework.configs.base.experiment.interactive.production.auto",
            "cosmos_framework.configs.base.experiment.interactive.production.bimanual",
        )
    )
    register_local_experiments()
    return config
