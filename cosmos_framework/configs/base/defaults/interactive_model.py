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

"""Interactive causal model presets of the Interactive config root (M-2.40)."""

from hydra.core.config_store import ConfigStore

from cosmos_framework.configs.base.defaults.interactive_dmd2 import DMD2RFConfig
from cosmos_framework.configs.base.defaults.parallelism import ParallelismConfig
from cosmos_framework.configs.core import LazyCall as L
from cosmos_framework.trainer.pipelines.interactive.config import (
    DiscreteConsistencyConfig,
    OmniMoTCausalModelConfig,
    TeacherForcingDCMModelConfig,
)
from cosmos_framework.trainer.pipelines.interactive.discrete_consistency_model import (
    DiscreteConsistencyExecutor,
    DiscreteConsistencyPipeline,
)
from cosmos_framework.trainer.pipelines.interactive.dmd2_rf import DMD2RFExecutor
from cosmos_framework.trainer.pipelines.interactive.executor import InteractiveMoTExecutor
from cosmos_framework.trainer.pipelines.interactive.pipeline import InteractiveMoTPipeline
from cosmos_framework.trainer.pipelines.interactive.tf_dcm import (
    TeacherForcingDCMExecutor,
    TeacherForcingDCMPipeline,
)
from cosmos_framework.trainer.pipelines.mot.config import make_executor_config


def _register_causal_model() -> None:
    """Register the ``mot_fsdp_causal`` model preset in the Hydra ConfigStore."""
    cs = ConfigStore.instance()
    cs.store(
        group="model",
        package="_global_",
        name="mot_fsdp_causal",
        node=dict(
            trainer=dict(
                distributed_parallelism="fsdp",
            ),
            model=L(InteractiveMoTPipeline)(
                executor_config="${executor.config}",
                config=OmniMoTCausalModelConfig(
                    parallelism=ParallelismConfig(
                        data_parallel_shard_degree=8,
                    ),
                ),
                _recursive_=False,
            ),
            executor=L(InteractiveMoTExecutor)(config=make_executor_config(), _recursive_=False),
        ),
    )


def _register_causal_distill_model() -> None:
    """Register the ``mot_fsdp_tf_dcm`` model preset in the Hydra ConfigStore."""
    cs = ConfigStore.instance()
    cs.store(
        group="model",
        package="_global_",
        name="mot_fsdp_tf_dcm",
        node=dict(
            trainer=dict(
                distributed_parallelism="fsdp",
            ),
            model=L(TeacherForcingDCMPipeline)(
                executor_config="${executor.config}",
                config=TeacherForcingDCMModelConfig(
                    parallelism=ParallelismConfig(
                        data_parallel_shard_degree=8,
                    ),
                ),
                _recursive_=False,
            ),
            executor=L(TeacherForcingDCMExecutor)(config=make_executor_config(), _recursive_=False),
        ),
    )
    # T's second store, the mot_fsdp_sf_dmd preset, is registered by the landed Self-Forcing receiver
    # (configs/base/defaults/interactive_sfdmd.py, tracked change), which the Interactive config root calls.


"""
Cosmos3: DMD distillation using rectified flow parameterization.
"""
from cosmos_framework.trainer.pipelines.interactive.dmd2_rf import DMD2RFPipeline
FSDP_DMD2_RF_MODEL = dict(
    trainer=dict(
        distributed_parallelism="fsdp",
    ),
    model=L(DMD2RFPipeline)(
        executor_config="${executor.config}",
        config=DMD2RFConfig(
            parallelism=ParallelismConfig(
                data_parallel_shard_degree=8,
            ),
        ),
        _recursive_=False,
    ),
    executor=L(DMD2RFExecutor)(config=make_executor_config(), _recursive_=False),
)

FSDP_DISCRETE_CONSISTENCY_RF_MODEL = dict(
    trainer=dict(
        distributed_parallelism="fsdp",
    ),
    model=L(DiscreteConsistencyPipeline)(
        executor_config="${executor.config}",
        config=DiscreteConsistencyConfig(
            parallelism=ParallelismConfig(
                data_parallel_shard_degree=8,
            ),
        ),
        _recursive_=False,
    ),
    executor=L(DiscreteConsistencyExecutor)(config=make_executor_config(), _recursive_=False),
)
FSDP_DMD2_DCM_RF_MODEL = FSDP_DISCRETE_CONSISTENCY_RF_MODEL


def register_distill_model() -> None:
    cs = ConfigStore.instance()
    cs.store(
        group="model",
        package="_global_",
        name="fsdp_dmd2_model_rf",
        node=FSDP_DMD2_RF_MODEL,
    )
    cs.store(
        group="model",
        package="_global_",
        name="fsdp_discrete_consistency_model_rf",
        node=FSDP_DISCRETE_CONSISTENCY_RF_MODEL,
    )
    cs.store(
        group="model",
        package="_global_",
        name="fsdp_dmd2_dcm_model_rf",
        node=FSDP_DMD2_DCM_RF_MODEL,
    )
