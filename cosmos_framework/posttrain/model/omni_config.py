# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Native Omni diffusion placement shared by single- and multi-GPU model instances."""

from cosmos_framework.posttrain.config.model import ServingTopology


def diffusion_stage_configuration(engine_args: dict, topology: ServingTopology) -> dict:
    """Validate the model's own parallel strategy before StagePool partitions its GPU pool."""
    from vllm_omni.diffusion.data import DiffusionParallelConfig

    parallel = DiffusionParallelConfig.from_dict(engine_args.get("parallel_config", {}))
    if parallel.world_size != topology.gpus_per_replica:
        raise ValueError(
            f"Omni parallel world_size={parallel.world_size} does not match "
            f"gpus_per_replica={topology.gpus_per_replica}"
        )
    if "num_gpus" in engine_args and engine_args["num_gpus"] != topology.gpus_per_replica:
        raise ValueError("Omni num_gpus must equal gpus_per_replica, not the total pool size")
    return {
        "stage_args": [
            {
                "stage_id": 0,
                "stage_type": "diffusion",
                "runtime": {
                    "devices": ",".join(map(str, range(topology.gpus))),
                    "num_replicas": topology.replicas,
                },
                "engine_args": {**engine_args, "num_gpus": topology.gpus_per_replica},
                "final_output": True,
                "final_output_type": "image",
            }
        ]
    }


def diffusion_deploy_configuration(
    engine_args: dict, topology: ServingTopology, *, pipeline: str, dtype: str = "bfloat16"
) -> dict:
    """Build Omni 0.34's flat stages with the same GPU/parallelism contract as 0.24."""
    stage = diffusion_stage_configuration(engine_args, topology)["stage_args"][0]
    return {
        "pipeline": pipeline,
        "async_chunk": False,
        "dtype": dtype,
        "distributed_executor_backend": "mp",
        "stages": [{"stage_id": stage["stage_id"], **stage["runtime"], **stage["engine_args"]}],
    }
