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
"""Whole encoder units (``fsdp_whole_encoders``) train exactly like the per-layer HSDP layout.

Run with ``torchrun --nproc_per_node=4``. A small VLM-shaped model (a vision tower, a sound encoder and projector,
decoder layers) is wrapped twice by the real ``apply_fsdp`` on a 2 x 2 HSDP layout, once per layout, and trained for
a few steps on different data per rank with the framework's ``FusedAdam`` and the gradient-clipping norm. Both
layouts shard every parameter the same way and only group them differently, so the global gradient norms and the
trained weights must be identical. The whole encoders stay gathered from a training forward to its backward, and a
forward without grad reshards them.
"""

import copy
import os
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor, Replicate, Shard

from cosmos_framework.callbacks.grad_clip import _group_params_by_mesh, _total_norm_by_mesh
from cosmos_framework.configs.base.defaults.parallelism import ParallelismConfig
from cosmos_framework.model.reasoner.parallelize import apply_fsdp
from cosmos_framework.parallelism.mesh import ParallelDims
from cosmos_framework.trainer.optimization.fused_adam import FusedAdam

pytestmark = [pytest.mark.L1, pytest.mark.GPU]

WIDTH = 64


class _Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)
        self.proj = nn.Linear(WIDTH, WIDTH)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [N,W] -> [N,W]
        return x + torch.nn.functional.gelu(self.proj(self.norm(x)))


class _Tower(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_Block() for _ in range(3)])
        self.head = nn.Linear(WIDTH, WIDTH)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [N,W] -> [N,W]
        for block in self.blocks:
            x = block(x)
        return self.head(x)


class _SoundModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = _Tower()
        self.projector = nn.Linear(WIDTH, WIDTH)


class _VLM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.visual = _Tower()
        self.model.layers = nn.ModuleList([_Block() for _ in range(2)])
        self.sound_und_model = _SoundModel()
        self.lm_head = nn.Linear(WIDTH, WIDTH)

    def forward(self, image: torch.Tensor, audio: torch.Tensor, text: torch.Tensor) -> torch.Tensor:  # returns []
        # Like the reasoner path: the encoder and projector are called directly, the tower through its forward.
        visual = self.model.visual(image)  # [Ni,W]
        sound = self.sound_und_model.projector(self.sound_und_model.encoder(audio))  # [Na,W]
        hidden = text + visual.mean(0) + sound.mean(0)  # [Nt,W]
        for layer in self.model.layers:
            hidden = layer(hidden)
        return self.lm_head(hidden).float().square().mean()


def _wrap(template: _VLM, parallel_dims: ParallelDims, whole_encoders: bool) -> _VLM:
    inner = copy.deepcopy(template).cuda()
    towers = (inner.model.visual, inner.sound_und_model.encoder)
    slots = [(inner.model.layers, str(i), block) for i, block in enumerate(inner.model.layers)]
    slots += [(tower.blocks, str(i), block) for tower in towers for i, block in enumerate(tower.blocks)]
    model = SimpleNamespace(model=inner, sound_und=True, hf_config=SimpleNamespace(model_type="qwen3_vl"))
    apply_fsdp(model, slots, parallel_dims, ParallelismConfig(fsdp_whole_encoders=whole_encoders), "bfloat16")
    return inner


def _train(inner: _VLM, steps: int) -> list[float]:
    optimizer = FusedAdam(inner.parameters(), lr=1e-2, betas=(0.9, 0.95), eps=1e-6, weight_decay=0.05)
    generator = torch.Generator(device="cuda").manual_seed(1000 + dist.get_rank())  # different data per rank
    norms = []
    for _ in range(steps):
        image, audio, text = (torch.randn(n, WIDTH, device="cuda", generator=generator) for n in (5, 7, 9))
        inner(image, audio, text).backward()
        params = [p for p in inner.parameters() if p.grad is not None]
        total, _ = _total_norm_by_mesh(_group_params_by_mesh(params))
        norms.append(float(total))
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return norms


def test_whole_encoders_train_exactly_like_per_layer_hsdp() -> None:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size != 4:
        pytest.skip("Requires torchrun with four GPUs")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", timeout=timedelta(minutes=5))
    try:
        parallel_dims = ParallelDims(world_size=world_size, dp_shard=2, dp_replicate=2)
        parallel_dims.build_meshes("cuda")
        torch.manual_seed(0)
        template = _VLM()

        per_layer = _wrap(template, parallel_dims, whole_encoders=False)
        whole = _wrap(template, parallel_dims, whole_encoders=True)

        # The towers are units on the HSDP mesh like every other unit; their blocks are not wrapped on their own,
        # and the sound projector stays in the root unit.
        for tower in (whole.model.visual, whole.sound_und_model.encoder):
            assert isinstance(tower, FSDPModule)
            assert not any(isinstance(block, FSDPModule) for block in tower.blocks)
        assert not isinstance(whole.sound_und_model.projector, FSDPModule)
        assert all(isinstance(layer, FSDPModule) for layer in whole.model.layers)
        for parameter in whole.parameters():
            assert isinstance(parameter, DTensor)
            assert parameter.device_mesh.mesh_dim_names == ("dp_replicate", "dp_shard")
            assert parameter.placements == (Replicate(), Shard(0))

        norms_per_layer = _train(per_layer, steps=3)
        norms_whole = _train(whole, steps=3)
        assert norms_whole == norms_per_layer

        for (name, a), (_, b) in zip(per_layer.named_parameters(), whole.named_parameters(), strict=True):
            torch.testing.assert_close(b.to_local(), a.to_local(), rtol=0, atol=0, msg=name)

        # FSDP2 swaps a unit's sharded DTensor parameters for plain full tensors while it is gathered.
        encoders = (whole.model.visual, whole.sound_und_model.encoder)
        generator = torch.Generator(device="cuda").manual_seed(7)
        inputs = [torch.randn(n, WIDTH, device="cuda", generator=generator) for n in (5, 7, 9)]
        loss = whole(*inputs)
        assert not any(isinstance(p, DTensor) for encoder in encoders for p in encoder.parameters())
        loss.backward()
        assert all(isinstance(p, DTensor) for p in whole.parameters())
        with torch.no_grad():
            whole(*inputs)
        assert all(isinstance(p, DTensor) for encoder in encoders for p in encoder.parameters())
    finally:
        dist.destroy_process_group()
