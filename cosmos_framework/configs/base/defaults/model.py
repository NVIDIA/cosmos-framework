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

from hydra.core.config_store import ConfigStore

from cosmos_framework.configs.base.defaults.parallelism import ParallelismConfig
from cosmos_framework.configs.core import LazyCall as L
from cosmos_framework.trainer.pipelines.mot.config import MoTPipelineConfig, make_executor_config
from cosmos_framework.trainer.pipelines.mot.executor import MoTPipelineExecutor
from cosmos_framework.trainer.pipelines.mot.pipeline import MoTPipeline

MOT_FSDP_CONFIG = dict(
    trainer=dict(
        distributed_parallelism="fsdp",
    ),
    model=L(MoTPipeline)(
        executor_config="${executor.config}",
        config=MoTPipelineConfig(
            parallelism=ParallelismConfig(
                data_parallel_shard_degree=8,
                fsdp_master_dtype="float32",
                fsdp_reduce_dtype="bfloat16",
            ),
        ),
        _recursive_=False,
    ),
    executor=L(MoTPipelineExecutor)(config=make_executor_config(), _recursive_=False),
)


def register_model():
    cs = ConfigStore.instance()
    cs.store(group="model", package="_global_", name="mot_fsdp", node=MOT_FSDP_CONFIG)
