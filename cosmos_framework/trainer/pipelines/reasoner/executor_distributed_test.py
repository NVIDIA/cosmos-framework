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
"""The weighted-CE window rescale of sharded gradients equals one ``mul_`` per gradient, on four real ranks.

Compare the local-shard rescale with per-gradient DTensor ``mul_`` for the tensor scale of ``microbatch_mean``
and the Python-float scale of ``objective_weight``. Both must match exactly for BF16 and FP32 HSDP gradients
(2 x 2 replicate x shard mesh, with uneven and empty shards) and a plain BF16 gradient.
Each test starts four processes: gloo on CPU (L0) or NCCL on four GPUs (L1).
"""

from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard

from cosmos_framework.trainer.pipelines.reasoner.executor import ReasonerExecutor
from cosmos_framework.trainer.pipelines.reasoner.pipeline import ReasonerPipeline

_WORLD_SIZE = 4
_MICROBATCHES = 3
# Not a power of two, so the scale (3 / 7 or 4 / 7) is inexact in every dtype and rounding differences show.
_DENOMINATOR = 7.0


def _hsdp_param(full: torch.Tensor, mesh: DeviceMesh) -> torch.nn.Parameter:
    """A parameter whose gradient is ``full`` as an FSDP2 shard on ``mesh`` (identical ``full`` on every rank)."""
    grad = DTensor.from_local(full, mesh, [Replicate(), Replicate()]).redistribute(mesh, [Replicate(), Shard(0)])
    param = torch.nn.Parameter(torch.zeros_like(grad))
    param.grad = grad
    return param


def _optimizer(device: str, mesh: DeviceMesh) -> torch.optim.Optimizer:
    """Two parameter groups of BF16 and FP32 sharded gradients, a plain BF16 gradient and a parameter without one."""
    generator = torch.Generator(device=device).manual_seed(0)  # same values on every rank
    bf16 = [
        _hsdp_param(torch.randn(rows, 6, device=device, generator=generator).bfloat16(), mesh) for rows in (5, 1, 8)
    ]
    fp32 = [_hsdp_param(torch.randn(rows, 4, device=device, generator=generator), mesh) for rows in (3, 2)]
    plain = torch.nn.Parameter(torch.zeros(4, 3, device=device, dtype=torch.bfloat16))
    plain.grad = torch.randn(4, 3, device=device, generator=generator).bfloat16()
    without_grad = torch.nn.Parameter(torch.zeros(2, device=device))
    return torch.optim.SGD(
        [{"params": [bf16[0], fp32[0], plain]}, {"params": [*bf16[1:], *fp32[1:], without_grad]}], lr=0.1
    )


def _executor(device: str, weighting: str) -> ReasonerExecutor:
    """An executor holding a finished accumulation window, as ``training_step`` leaves it before the optimizer step.

    ``objective_weight`` carries a window plan, so the hook scales by the data-parallel degree (the world size without
    parallel dims) over the denominator, as a Python float; ``microbatch_mean`` has no plan and scales by the
    microbatch count over the denominator, as a tensor. The hook reads only this window state and the pipeline's
    parallel dims, so the executor is built without the model it would normally train.
    """
    executor = ReasonerExecutor.__new__(ReasonerExecutor)
    executor.pipeline = cast(ReasonerPipeline, SimpleNamespace(parallel_dims=None))
    executor.auxiliary_weighting = weighting
    executor._weighted_ce_window_denominator = torch.tensor(_DENOMINATOR, device=device)
    executor._weighted_ce_window_microbatches = _MICROBATCHES
    executor._weighted_ce_window_plan = (
        torch.full((_MICROBATCHES,), _DENOMINATOR / _MICROBATCHES) if weighting == "objective_weight" else None
    )
    executor._weighted_ce_window_metrics = None
    return executor


def _per_gradient_rescale(optimizer: torch.optim.Optimizer, scale: torch.Tensor | float) -> None:
    """The rescale before the foreach change: one DTensor ``mul_`` per gradient."""
    for group in optimizer.param_groups:
        for parameter in group["params"]:
            if parameter.grad is not None:
                parameter.grad.mul_(scale)


def _local(grad: torch.Tensor) -> torch.Tensor:
    return grad.to_local() if isinstance(grad, DTensor) else grad


def _check_rescale(rank: int, rendezvous_uri: str, backend: str) -> None:
    """One rank of the check; ``backend`` is ``gloo`` (CPU meshes) or ``nccl`` (one GPU per rank)."""
    device = "cuda" if backend == "nccl" else "cpu"
    if device == "cuda":
        torch.cuda.set_device(rank)
    dist.init_process_group(
        backend, init_method=rendezvous_uri, rank=rank, world_size=_WORLD_SIZE, timeout=timedelta(minutes=5)
    )
    try:
        mesh = init_device_mesh(device, (2, 2), mesh_dim_names=("dp_replicate", "dp_shard"))
        denominator = torch.tensor(_DENOMINATOR, device=device)
        old_scales: dict[str, torch.Tensor | float] = {
            "microbatch_mean": _MICROBATCHES / denominator.clamp(min=1),
            "objective_weight": float(_WORLD_SIZE / denominator.clamp(min=1)),
        }
        for weighting, old_scale in old_scales.items():
            optimizer = _optimizer(device, mesh)
            reference = _optimizer(device, mesh)
            _per_gradient_rescale(reference, old_scale)
            executor = _executor(device, weighting)
            executor.on_before_optimizer_step(optimizer, cast(torch.optim.lr_scheduler.LRScheduler, None), 0)
            assert executor._weighted_ce_window_denominator is None

            pairs = [
                (parameter.grad, expected.grad)
                for group, expected_group in zip(optimizer.param_groups, reference.param_groups, strict=True)
                for parameter, expected in zip(group["params"], expected_group["params"], strict=True)
            ]
            # A parameter without a gradient keeps none; every other gradient was scaled.
            assert sum(grad is None for grad, _ in pairs) == 1
            for grad, expected in pairs:
                if grad is None or expected is None:
                    assert grad is None and expected is None
                    continue
                assert type(grad) is type(expected) and grad.dtype == expected.dtype
                if isinstance(grad, DTensor):
                    assert isinstance(expected, DTensor) and grad.placements == expected.placements
                actual_local, expected_local = _local(grad), _local(expected)
                assert torch.equal(actual_local, expected_local), (weighting, grad.dtype, tuple(grad.shape))
    finally:
        dist.destroy_process_group()


@pytest.mark.L0
@pytest.mark.CPU
def test_rescale_matches_per_gradient_multiply_on_four_cpu_ranks(tmp_path: Path) -> None:
    mp.spawn(_check_rescale, args=((tmp_path / "rendezvous").as_uri(), "gloo"), nprocs=_WORLD_SIZE, join=True)


@pytest.mark.L1
@pytest.mark.GPU
@pytest.mark.serial
def test_rescale_matches_per_gradient_multiply_bitwise_on_four_gpus(tmp_path: Path) -> None:
    if not torch.cuda.is_available() or torch.cuda.device_count() < _WORLD_SIZE:
        pytest.skip(f"requires {_WORLD_SIZE} CUDA devices")
    mp.spawn(_check_rescale, args=((tmp_path / "rendezvous").as_uri(), "nccl"), nprocs=_WORLD_SIZE, join=True)
