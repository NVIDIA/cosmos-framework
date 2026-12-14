# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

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
