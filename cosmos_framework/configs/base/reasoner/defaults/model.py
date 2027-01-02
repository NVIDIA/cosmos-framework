# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from hydra.core.config_store import ConfigStore

from cosmos_framework.configs.base.defaults.compile import CompileConfig
from cosmos_framework.configs.base.defaults.moe import MoEConfig
from cosmos_framework.configs.base.defaults.parallelism import ParallelismConfig
from cosmos_framework.configs.core import LazyCall as L
from cosmos_framework.runtime.compile_indexing import supports_avoid_32bit_indexing_guards
from cosmos_framework.trainer.pipelines.reasoner.config import (
    ReasonerPipelineConfig,
    make_executor_config,
)
from cosmos_framework.trainer.pipelines.reasoner.executor import ReasonerExecutor
from cosmos_framework.trainer.pipelines.reasoner.pipeline import ReasonerPipeline

VLM_FSDP_CONFIG = dict(
    trainer=dict(
        distributed_parallelism="fsdp",
    ),
    model=L(ReasonerPipeline)(
        config=ReasonerPipelineConfig(
            compile=CompileConfig(avoid_32bit_indexing_guards=supports_avoid_32bit_indexing_guards()),
            parallelism=ParallelismConfig(
                data_parallel_shard_degree=8,
            ),
            # quack's dynamically scheduled grouped GEMM for the routed experts (Vivek Goel, 55d857fb567): bitwise
            # equal to torch._grouped_mm at the in-tree reasoner expert shapes on SM100, and faster while FSDP's
            # collectives hold SMs. Not SM100 or no quack-kernels: torch._grouped_mm with a warning; a dense model
            # has no routed experts and ignores it (routed_experts/interface.py configure_moe_grouped_gemm).
            moe=MoEConfig(grouped_gemm="quack_dynamic"),
        ),
        executor_config="${executor.config}",
        checkpoint="${checkpoint}",
        _recursive_=False,
    ),
    executor=L(ReasonerExecutor)(config=make_executor_config(), _recursive_=False),
)


def register_model():
    cs = ConfigStore.instance()
    cs.store(group="model", package="_global_", name="vlm_fsdp", node=VLM_FSDP_CONFIG)
