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

"""CPU two-rank test: a separate reasoner MLP is not gathered by generator-only forwards.

Counts the elements FSDP2 all-gathers, so the check does not depend on timing.
"""

import tempfile
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from cosmos_framework.model.mot.parallelize import apply_fsdp
from cosmos_framework.parallelism.mesh import ParallelDims

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_HIDDEN = 8
_LAYERS = 3
_WORLD_SIZE = 2


class _Block(nn.Module):
    """Tiny decoder block: shared attention weight, reasoner ``mlp``, generator ``mlp_moe_gen``."""

    def __init__(self) -> None:
        super().__init__()
        self.attn = nn.Linear(_HIDDEN, _HIDDEN, bias=False)
        self.mlp = nn.Linear(_HIDDEN, _HIDDEN, bias=False)
        self.mlp_moe_gen = nn.Linear(_HIDDEN, _HIDDEN, bias=False)

    def forward(self, x: torch.Tensor, gen_only: bool = False) -> torch.Tensor:  # x: [B,D]
        x = x + self.attn(x)
        x = x + self.mlp_moe_gen(x)
        return x if gen_only else x + self.mlp(x)

    def reasoner_forward(self, x: torch.Tensor) -> torch.Tensor:  # x: [B,D]
        return self.mlp(x)


class _Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_Block() for _ in range(_LAYERS)])

    def forward(self, x: torch.Tensor, gen_only: bool = False) -> torch.Tensor:  # x: [B,D]
        for layer in self.model.layers:
            x = layer(x, gen_only=gen_only)
        return x


def _gathered_elements(separate: bool, gen_only: bool) -> int:
    torch.manual_seed(0)
    model = _Model()
    dims = ParallelDims(
        world_size=_WORLD_SIZE,
        dp_shard=_WORLD_SIZE,
        dp_replicate=1,
        enable_inference_mode=True,
        fsdp_separate_reasoner_mlp=separate,
    )
    dims.build_meshes(device_type="cpu")
    apply_fsdp(model, dims)
    gathered = 0
    original = dist.all_gather_into_tensor

    def counting(output: torch.Tensor, *args: object, **kwargs: object) -> object:
        nonlocal gathered
        gathered += output.numel()
        return original(output, *args, **kwargs)

    dist.all_gather_into_tensor = counting  # type: ignore[assignment]
    try:
        with torch.no_grad():
            model(torch.ones(2, _HIDDEN), gen_only=gen_only)
    finally:
        dist.all_gather_into_tensor = original  # type: ignore[assignment]
    return gathered


def _worker(rank: int, rendezvous: str) -> None:
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=_WORLD_SIZE, timeout=timedelta(seconds=60)
    )
    try:
        per_linear = _HIDDEN * _HIDDEN
        # Whole block in one unit: every forward gathers attn + mlp + mlp_moe_gen.
        assert _gathered_elements(separate=False, gen_only=True) == _LAYERS * 3 * per_linear
        # Split: a generator-only forward skips the reasoner MLP.
        assert _gathered_elements(separate=True, gen_only=True) == _LAYERS * 2 * per_linear
        # A forward that uses the reasoner MLP still gathers everything.
        assert _gathered_elements(separate=True, gen_only=False) == _LAYERS * 3 * per_linear
    finally:
        dist.destroy_process_group()


def test_separate_reasoner_mlp_skips_gather_in_generator_only_forward() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        mp.spawn(_worker, args=((Path(tmp) / "rendezvous").as_uri(),), nprocs=_WORLD_SIZE)


def test_separate_reasoner_mlp_rejects_training_mode() -> None:
    with pytest.raises(ValueError, match="only in inference mode"):
        ParallelDims(world_size=1, fsdp_separate_reasoner_mlp=True)


def test_separate_reasoner_mlp_rejects_cpu_offload() -> None:
    with pytest.raises(ValueError, match="does not support fsdp_cpu_offload"):
        ParallelDims(world_size=1, enable_inference_mode=True, fsdp_cpu_offload=True, fsdp_separate_reasoner_mlp=True)
