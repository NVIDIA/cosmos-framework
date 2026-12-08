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

"""CPU two-rank test: a separate reasoner MLP works inside compiled decoder blocks.

``parallelize_unified_mot`` compiles each block before FSDP wraps it, so the reasoner MLP unit
is nested inside the compiled region. Its FSDP hooks are skipped functions: the compile must not
use ``fullgraph=True`` then.
"""

import tempfile
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from cosmos_framework.configs.base.defaults.activation_checkpointing import (
    ActivationCheckpointingConfig,
)
from cosmos_framework.configs.base.defaults.compile import CompileConfig
from cosmos_framework.model.mot.fsdp_separate_reasoner_mlp_test import _HIDDEN, _WORLD_SIZE, _Model
from cosmos_framework.parallelism.mesh import ParallelDims
from cosmos_framework.runtime.mot_execution_bindings_test import parallelize_unified_mot

pytestmark = [pytest.mark.L1, pytest.mark.CPU]


def _worker(rank: int, rendezvous: str) -> None:
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=_WORLD_SIZE, timeout=timedelta(seconds=300)
    )
    try:
        torch.manual_seed(0)
        model = _Model()
        for parameter in model.parameters():
            torch.nn.init.normal_(parameter)
        x = torch.ones(2, _HIDDEN)
        with torch.no_grad():
            expected = {gen_only: model(x, gen_only=gen_only) for gen_only in (False, True)}
        dims = ParallelDims(
            world_size=_WORLD_SIZE,
            dp_shard=_WORLD_SIZE,
            dp_replicate=1,
            enable_inference_mode=True,
            fsdp_separate_reasoner_mlp=True,
        )
        dims.build_meshes(device_type="cpu")
        parallelize_unified_mot(
            model,
            dims,
            CompileConfig(enabled=True, compile_dynamic=False),
            ActivationCheckpointingConfig(mode="none"),
        )
        with torch.no_grad():
            for gen_only in (False, True):
                torch.testing.assert_close(model(x, gen_only=gen_only), expected[gen_only])
    finally:
        dist.destroy_process_group()


def test_separate_reasoner_mlp_runs_in_compiled_blocks() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        mp.spawn(_worker, args=((Path(tmp) / "rendezvous").as_uri(),), nprocs=_WORLD_SIZE)
