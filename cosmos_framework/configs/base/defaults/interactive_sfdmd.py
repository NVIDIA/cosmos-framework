# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1


from hydra.core.config_store import ConfigStore
from omegaconf import OmegaConf

from cosmos_framework.checkpoint.interactive.distill import DistributedCheckpointer
from cosmos_framework.configs.base.defaults.interactive_distill_callbacks import (
    register_self_forcing_callbacks,
)
from cosmos_framework.configs.base.defaults.interactive_dmd2 import register_dmd2_optimizer
from cosmos_framework.configs.base.defaults.parallelism import ParallelismConfig
from cosmos_framework.configs.core import LazyCall as L
from cosmos_framework.trainer.interactive import DistillationTrainer
from cosmos_framework.trainer.pipelines.interactive.self_forcing_dmd import SelfForcingDMDExecutor
from cosmos_framework.trainer.pipelines.interactive.self_forcing_dmd_config import (
    SelfForcingDMDExecutorConfig,
    SelfForcingDMDPipelineConfig,
)
from cosmos_framework.trainer.pipelines.interactive.self_forcing_dmd_pipeline import (
    SelfForcingDMDPipeline,
)
from cosmos_framework.trainer.pipelines.mot.config import make_executor_config


def register_self_forcing_dmd_model() -> None:
    cs = ConfigStore.instance()
    cs.store(
        group="model",
        package="_global_",
        name="mot_fsdp_sf_dmd",
        node=OmegaConf.create(
            dict(
                trainer=dict(type=DistillationTrainer, distributed_parallelism="fsdp"),
                model=L(SelfForcingDMDPipeline)(
                    config=SelfForcingDMDPipelineConfig(parallelism=ParallelismConfig(data_parallel_shard_degree=8)),
                    executor_config="${executor.config}",
                    _recursive_=False,
                ),
                executor=L(SelfForcingDMDExecutor)(
                    config=make_executor_config(SelfForcingDMDExecutorConfig), _recursive_=False
                ),
            ),
            flags={"allow_objects": True},
        ),
    )
    register_dmd2_optimizer()
    register_self_forcing_callbacks()
    cs.store(
        group="ckpt_type", package="checkpoint.type", name="dcp_distill_cosmos3", node=L(DistributedCheckpointer)()
    )
