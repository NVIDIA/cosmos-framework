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
"""The gradient-clipping norm of sharded DTensor gradients is the norm of the full gradients, on four real ranks.

Gradients are laid out as HSDP shards on a 2 x 2 (replicate, shard) mesh, as FSDP2 leaves them, plus a group on a
second mesh sharded over both dimensions. ``_total_norm_by_mesh`` reduces the local shards itself instead of going
through DTensor; its per-mesh and global norms must match the norms of the gathered gradients on every rank, for the
2-norm and the inf-norm. Row counts that do not divide by the shard count give uneven and empty shards, as FSDP2
does. Each test starts its own four processes: with gloo on CPU (L0, so every merge request runs it) and with NCCL on
four GPUs (L1).
"""

from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.tensor import DTensor, Partial, Placement, Replicate, Shard

from cosmos_framework.callbacks.grad_clip import _total_norm_by_mesh

_WORLD_SIZE = 4


def _sharded_param(full: torch.Tensor, mesh: DeviceMesh, placements: tuple[Placement, ...]) -> torch.nn.Parameter:
    """A parameter whose gradient is ``full`` distributed with ``placements`` (identical ``full`` on every rank)."""
    grad = DTensor.from_local(full, mesh, [Replicate()] * len(placements)).redistribute(mesh, placements)
    param = torch.nn.Parameter(torch.zeros_like(grad))
    param.grad = grad
    return param


def _check_sharded_norm(rank: int, rendezvous_uri: str, backend: str) -> None:
    """One rank of the check; ``backend`` is ``gloo`` (CPU meshes) or ``nccl`` (one GPU per rank)."""
    device = "cuda" if backend == "nccl" else "cpu"
    if device == "cuda":
        torch.cuda.set_device(rank)
    dist.init_process_group(
        backend, init_method=rendezvous_uri, rank=rank, world_size=_WORLD_SIZE, timeout=timedelta(minutes=5)
    )
    try:
        hsdp = init_device_mesh(device, (2, 2), mesh_dim_names=("dp_replicate", "dp_shard"))
        flat = init_device_mesh(device, (2, 2), mesh_dim_names=("ep", "ep_shard"))
        generator = torch.Generator(device=device).manual_seed(0)  # same values on every rank
        hsdp_full = [torch.randn(rows, 6, device=device, generator=generator) for rows in (5, 1, 8, 3)]
        flat_full = [torch.randn(rows, 4, device=device, generator=generator) * 10 for rows in (7, 2)]
        groups = {
            "dp_replicate-dp_shard": [_sharded_param(g, hsdp, (Replicate(), Shard(0))) for g in hsdp_full],
            "ep-ep_shard": [_sharded_param(g, flat, (Shard(0), Shard(1))) for g in flat_full],
        }
        for norm_type in (2.0, float("inf")):
            total, per_mesh = _total_norm_by_mesh(groups, norm_type=norm_type, foreach=True)
            expected_hsdp = torch.linalg.vector_norm(torch.cat([g.flatten() for g in hsdp_full]), norm_type)
            expected_flat = torch.linalg.vector_norm(torch.cat([g.flatten() for g in flat_full]), norm_type)
            expected_total = torch.linalg.vector_norm(torch.stack([expected_hsdp, expected_flat]), norm_type)
            torch.testing.assert_close(per_mesh["dp_replicate-dp_shard"], expected_hsdp)
            torch.testing.assert_close(per_mesh["ep-ep_shard"], expected_flat)
            torch.testing.assert_close(total, expected_total)
            assert not isinstance(total, DTensor) and total.shape == torch.Size([])

        partial = torch.nn.Parameter(torch.zeros(4, device=device))
        partial.grad = DTensor.from_local(torch.ones(4, device=device), hsdp, (Replicate(), Partial()))
        with pytest.raises(ValueError, match="is partial"):
            _total_norm_by_mesh({"dp_replicate-dp_shard": [partial]}, foreach=True)
    finally:
        dist.destroy_process_group()


@pytest.mark.L0
@pytest.mark.CPU
def test_sharded_norm_matches_the_norm_of_the_full_gradients_on_four_cpu_ranks(tmp_path: Path) -> None:
    mp.spawn(_check_sharded_norm, args=((tmp_path / "rendezvous").as_uri(), "gloo"), nprocs=_WORLD_SIZE, join=True)


@pytest.mark.L1
@pytest.mark.GPU
@pytest.mark.serial
def test_sharded_norm_matches_the_norm_of_the_full_gradients_on_four_gpus(tmp_path: Path) -> None:
    if not torch.cuda.is_available() or torch.cuda.device_count() < _WORLD_SIZE:
        pytest.skip(f"requires {_WORLD_SIZE} CUDA devices")
    mp.spawn(_check_sharded_norm, args=((tmp_path / "rendezvous").as_uri(), "nccl"), nprocs=_WORLD_SIZE, join=True)
