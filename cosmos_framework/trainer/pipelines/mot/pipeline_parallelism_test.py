# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""``MoTPipeline.set_up_parallelism`` on configs saved before the expert data-parallel degrees existed."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import attrs
import pytest
from omegaconf import OmegaConf

from cosmos_framework.configs.base.defaults.parallelism import ParallelismConfig
from cosmos_framework.trainer.pipelines.mot.pipeline import MoTPipeline

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_EXPERT_DATA_PARALLEL = ("expert_data_parallel_shard_degree", "expert_data_parallel_replicate_degree")


@pytest.mark.parametrize(
    ("saved_degrees", "expected"),
    [({}, (4, 1)), ({"expert_data_parallel_shard_degree": 2, "expert_data_parallel_replicate_degree": 2}, (2, 2))],
    ids=["saved_before_the_fields", "explicit"],
)
def test_set_up_parallelism_defaults_missing_expert_degrees_and_keeps_explicit_ones(
    saved_degrees: dict[str, int], expected: tuple[int, int]
) -> None:
    """A struct config saved before the fields existed raises on them; the setup falls back to their defaults."""
    saved = attrs.asdict(ParallelismConfig(expert_parallel_shard_degree=2))
    for key in _EXPERT_DATA_PARALLEL:
        del saved[key]
    parallelism = OmegaConf.create({**saved, **saved_degrees})
    OmegaConf.set_struct(parallelism, True)
    pipeline = cast(Any, SimpleNamespace(config=SimpleNamespace(parallelism=parallelism)))

    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=8),
        patch("cosmos_framework.trainer.pipelines.mot.pipeline.ParallelDims.build_meshes"),
        patch("cosmos_framework.trainer.pipelines.mot.pipeline.ReplicaPartitioner.from_parallel_dims"),
    ):
        MoTPipeline.set_up_parallelism(pipeline)

    assert (pipeline.parallel_dims.dp_shard_with_ep, pipeline.parallel_dims.dp_replicate_with_ep) == expected
