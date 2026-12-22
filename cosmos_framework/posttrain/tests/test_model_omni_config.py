# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""The two supported Omni configuration schemas must use the same GPU topology."""

import sys
from types import SimpleNamespace

import pytest

from cosmos_framework.posttrain.config.model import ServingTopology
from cosmos_framework.posttrain.model.omni_config import diffusion_deploy_configuration, diffusion_stage_configuration

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.fixture
def parallel_config(monkeypatch):
    # Model only the external parser here; real Omni startup is tested on GPUs.
    parser = SimpleNamespace(from_dict=lambda value: SimpleNamespace(world_size=value["tensor_parallel_size"]))
    monkeypatch.setitem(sys.modules, "vllm_omni.diffusion.data", SimpleNamespace(DiffusionParallelConfig=parser))


def test_omni_schemas_share_placement_without_mutating_engine_args(parallel_config):
    args = {
        "parallel_config": {"tensor_parallel_size": 8},
        "model": "checkpoint",
        "custom_pipeline_args": {"mode": "policy"},
    }
    topology = ServingTopology(replicas=2, gpus_per_replica=8)
    old = diffusion_stage_configuration(args, topology)["stage_args"][0]
    new = diffusion_deploy_configuration(args, topology, pipeline="ExampleOmniPipeline")["stages"][0]
    assert new == {"stage_id": 0, **old["runtime"], **old["engine_args"]}
    assert new["devices"] == ",".join(map(str, range(16)))
    assert new["num_replicas"] == 2 and new["num_gpus"] == 8
    assert "num_gpus" not in args


@pytest.mark.parametrize("builder", [diffusion_stage_configuration, diffusion_deploy_configuration])
def test_omni_schemas_reject_mismatched_gpu_count(parallel_config, builder):
    kwargs = {"pipeline": "ExampleOmniPipeline"} if builder is diffusion_deploy_configuration else {}
    with pytest.raises(ValueError, match="world_size"):
        builder({"parallel_config": {"tensor_parallel_size": 4}}, ServingTopology(gpus_per_replica=8), **kwargs)
    with pytest.raises(ValueError, match="num_gpus"):
        builder(
            {"parallel_config": {"tensor_parallel_size": 8}, "num_gpus": 16},
            ServingTopology(gpus_per_replica=8),
            **kwargs,
        )
