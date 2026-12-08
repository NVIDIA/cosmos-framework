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

import copy
from datetime import timedelta
from pathlib import Path
from typing import cast

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor
from torch.distributed.tensor.device_mesh import DeviceMesh
from torch.nn.parallel import DistributedDataParallel

from cosmos_framework.model.common.load_balancing_stats import LBLMetadata, compute_sample_lbl_stats
from cosmos_framework.parallelism.mesh import ParallelDims, fsdp_mesh
from cosmos_framework.trainer.pipelines.reasoner.load_balancing import (
    _scale_rank_sample_mean,
    compute_load_balancing_loss,
)


@pytest.mark.L0
@pytest.mark.CPU
def test_sample_load_balancing_averages_packed_samples_equally() -> None:
    sample_router_prob_sum_per_expert = torch.tensor(
        [[[0.9, 0.1], [0.6, 2.4]]],
        requires_grad=True,
    )  # [num_layers,num_samples,num_experts]
    metadata = LBLMetadata(
        num_tokens_per_expert=torch.tensor([[1, 3]]),  # [num_layers,num_experts]
        num_tokens=torch.tensor([[4]]),  # [num_layers,1]
        mean_router_prob_per_expert=torch.tensor([[0.375, 0.625]]),  # [num_layers,num_experts]
        top_k=torch.tensor([[1]]),  # [num_layers,1]
        sample_num_tokens_per_expert=torch.tensor([[[1, 0], [0, 3]]]),  # [num_layers,num_samples,num_experts]
        sample_num_tokens=torch.tensor([[[1], [3]]]),  # [num_layers,num_samples,1]
        sample_router_prob_sum_per_expert=sample_router_prob_sum_per_expert,
    )

    loss = compute_load_balancing_loss(
        metadata,
        coeff=1.0,
        method="sample",
        device_mesh=None,
    )

    assert loss is not None
    torch.testing.assert_close(loss, torch.tensor(1.7))
    loss.backward()
    torch.testing.assert_close(
        sample_router_prob_sum_per_expert.grad,
        torch.tensor([[[1.0, 0.0], [0.0, 1.0 / 3.0]]]),  # [num_layers,num_samples,num_experts]
    )


def _distributed_metadata(routing_probabilities: torch.Tensor) -> LBLMetadata:
    """Build one-layer, one-sample router statistics from a local token shard."""
    expert_indices = routing_probabilities.argmax(dim=-1, keepdim=True)  # [N,1]
    sample_ids = torch.zeros(
        routing_probabilities.shape[0],
        dtype=torch.long,
        device=routing_probabilities.device,
    )  # [N]
    sample_counts, sample_tokens, sample_probability_sums = compute_sample_lbl_stats(
        routing_probabilities,
        expert_indices,
        sample_ids,
        num_samples=1,
    )
    return LBLMetadata(
        num_tokens_per_expert=sample_counts.sum(dim=0, keepdim=True),  # [1,E]
        num_tokens=sample_tokens.sum(dim=0, keepdim=True),  # [1,1]
        mean_router_prob_per_expert=routing_probabilities.mean(dim=0, keepdim=True),  # [1,E]
        top_k=torch.ones((1, 1), dtype=torch.long, device=routing_probabilities.device),  # [1,1]
        sample_num_tokens_per_expert=sample_counts.unsqueeze(0),  # [1,1,E]
        sample_num_tokens=sample_tokens.unsqueeze(0),  # [1,1,1]
        sample_router_prob_sum_per_expert=sample_probability_sums.unsqueeze(0),  # [1,1,E]
    )


class _DistributedRouter(torch.nn.Module):
    weight: torch.nn.Parameter

    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.tensor(
                [
                    [0.8, -0.3, 0.2],
                    [-0.4, 0.6, 0.1],
                ],
                dtype=torch.float64,
            )
        )

    def forward(self, features: torch.Tensor) -> LBLMetadata:
        return _distributed_metadata(torch.softmax(features @ self.weight, dim=-1))  # [N,E]


def _distributed_cp_gradient_worker(rank: int, rendezvous: str, world_size: int, cp_size: int) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=90),
    )
    try:
        parallel_dims = ParallelDims(world_size=world_size, dp_shard=world_size, cp=cp_size)
        parallel_dims.build_meshes("cpu")
        dp_mesh = parallel_dims.dp_mesh
        cp_mesh = parallel_dims.cp_mesh
        assert dp_mesh is not None and dp_mesh.size() == world_size
        assert cp_mesh is not None and cp_mesh.size() == cp_size
        sample_count = world_size // cp_size
        logical_features = [
            torch.tensor([[1.0, 0.2], [0.5, -0.7], [-0.2, 0.8], [0.9, -0.4]], dtype=torch.float64),
            torch.tensor([[-0.6, 0.3], [0.2, 1.1], [0.7, 0.4], [-0.8, -0.5]], dtype=torch.float64),
        ][:sample_count]
        sample_rank = rank // cp_size
        cp_rank = rank % cp_size
        local_features = logical_features[sample_rank].chunk(cp_size)[cp_rank]  # [N/CP,D]

        router = _DistributedRouter()
        reference = copy.deepcopy(router)
        distributed_router = DistributedDataParallel(router)

        distributed_router.zero_grad(set_to_none=True)
        local_loss = compute_load_balancing_loss(
            distributed_router(local_features),
            coeff=1.0,
            method="sample",
            device_mesh=dp_mesh,
            context_parallel_mesh=cp_mesh,
        )  # []
        assert local_loss is not None
        local_loss.backward()

        reference.zero_grad(set_to_none=True)
        reference_losses: list[torch.Tensor] = []
        for features in logical_features:
            reference_loss = compute_load_balancing_loss(
                reference(features),
                coeff=1.0,
                method="sample",
                device_mesh=None,
            )  # []
            assert reference_loss is not None
            reference_losses.append(reference_loss)
        expected_loss = torch.stack(reference_losses).mean()  # []
        expected_loss.backward()

        torch.testing.assert_close(local_loss, reference_losses[sample_rank])
        expected_gradient = reference.weight.grad  # [D,E] or None
        assert router.weight.grad is not None and expected_gradient is not None
        torch.testing.assert_close(router.weight.grad, expected_gradient)
    finally:
        dist.destroy_process_group()


@pytest.mark.L0
@pytest.mark.CPU
def test_sample_load_balancing_corrects_cp_gradients_without_changing_loss(tmp_path: Path) -> None:
    mp.spawn(
        _distributed_cp_gradient_worker,
        args=((tmp_path / "two_rank_rendezvous").as_uri(), 2, 2),
        nprocs=2,
        join=True,
    )


@pytest.mark.L0
@pytest.mark.CPU
def test_sample_load_balancing_cp_correction_with_separate_dp_and_cp_meshes(tmp_path: Path) -> None:
    mp.spawn(
        _distributed_cp_gradient_worker,
        args=((tmp_path / "separate_mesh_rendezvous").as_uri(), 4, 2),
        nprocs=4,
        join=True,
    )


def _fsdp_cp_gradient_worker(rank: int, rendezvous: str) -> None:
    world_size = 4
    cp_size = 2
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method=rendezvous,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=90),
    )
    try:
        parallel_dims = ParallelDims(world_size=world_size, dp_shard=world_size, cp=cp_size)
        parallel_dims.build_meshes("cuda")
        dp_mesh = parallel_dims.dp_mesh
        cp_mesh = parallel_dims.cp_mesh
        shard_mesh = fsdp_mesh(parallel_dims)
        assert dp_mesh is not None and dp_mesh.size() == world_size
        assert cp_mesh is not None and cp_mesh.size() == cp_size
        assert shard_mesh is not None and shard_mesh.size() == world_size

        device = torch.device("cuda", rank)
        logical_features = [
            torch.tensor([[1.0, 0.2], [0.5, -0.7], [-0.2, 0.8], [0.9, -0.4]], dtype=torch.float64, device=device),
            torch.tensor(
                [[-0.6, 0.3], [0.2, 1.1], [0.7, 0.4], [-0.8, -0.5]],
                dtype=torch.float64,
                device=device,
            ),
        ]
        sample_rank = rank // cp_size
        cp_rank = rank % cp_size
        local_features = logical_features[sample_rank].chunk(cp_size)[cp_rank]  # [N/CP,D]

        router = _DistributedRouter().to(device)
        reference = copy.deepcopy(router)
        fully_shard(router, mesh=shard_mesh)

        router.zero_grad(set_to_none=True)
        local_loss = compute_load_balancing_loss(
            router(local_features),
            coeff=1.0,
            method="sample",
            device_mesh=dp_mesh,
            context_parallel_mesh=cp_mesh,
        )  # []
        assert local_loss is not None
        local_loss.backward()

        reference.zero_grad(set_to_none=True)
        reference_losses: list[torch.Tensor] = []
        for features in logical_features:
            reference_loss = compute_load_balancing_loss(
                reference(features),
                coeff=1.0,
                method="sample",
                device_mesh=None,
            )  # []
            assert reference_loss is not None
            reference_losses.append(reference_loss)
        expected_loss = torch.stack(reference_losses).mean()  # []
        expected_loss.backward()

        torch.testing.assert_close(local_loss, reference_losses[sample_rank])
        distributed_gradient = router.weight.grad  # DTensor[D,E] or None
        expected_gradient = reference.weight.grad  # [D,E] or None
        assert isinstance(distributed_gradient, DTensor) and expected_gradient is not None
        full_distributed_gradient = distributed_gradient.full_tensor()  # [D,E]
        torch.testing.assert_close(full_distributed_gradient, expected_gradient)
    finally:
        dist.destroy_process_group()


@pytest.mark.L1
@pytest.mark.GPU
def test_sample_load_balancing_cp_correction_matches_reference_after_fsdp_reduce_scatter(tmp_path: Path) -> None:
    required_gpus = 4
    if torch.cuda.device_count() < required_gpus:
        pytest.skip(f"requires {required_gpus} visible GPUs")

    mp.spawn(
        _fsdp_cp_gradient_worker,
        args=((tmp_path / "fsdp_rendezvous").as_uri(),),
        nprocs=required_gpus,
        join=True,
    )


@pytest.mark.L0
@pytest.mark.CPU
def test_sample_load_balancing_scales_rank_means_for_fsdp_average(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeDeviceMesh:
        def size(self) -> int:
            return 2

    device_mesh = cast(DeviceMesh, _FakeDeviceMesh())

    def _fake_sum_over_mesh(local_tensor: torch.Tensor, mesh: DeviceMesh) -> torch.Tensor:
        assert mesh is device_mesh
        return local_tensor.new_tensor([4.0])  # [num_layers]

    monkeypatch.setattr(
        "cosmos_framework.trainer.pipelines.reasoner.load_balancing._sum_over_mesh",
        _fake_sum_over_mesh,
    )

    equal_count_mean = torch.tensor([0.75])  # [num_layers]
    equal_count_scaled_mean = _scale_rank_sample_mean(
        equal_count_mean,
        torch.tensor([2.0]),  # [num_layers]
        device_mesh,
    )  # [num_layers]
    torch.testing.assert_close(equal_count_scaled_mean, equal_count_mean)

    empty_rank_scaled_mean = _scale_rank_sample_mean(
        torch.tensor([0.0]),  # [num_layers]
        torch.tensor([0.0]),  # [num_layers]
        device_mesh,
    )  # [num_layers]
    torch.testing.assert_close(empty_rank_scaled_mean, torch.tensor([0.0]))

    rank0_local_mean = torch.tensor([0.5], requires_grad=True)  # [num_layers]
    rank1_local_mean = torch.tensor([1.5], requires_grad=True)  # [num_layers]
    rank0_scaled_mean = _scale_rank_sample_mean(
        rank0_local_mean,
        torch.tensor([1.0]),  # [num_layers]
        device_mesh,
    )  # [num_layers]
    rank1_scaled_mean = _scale_rank_sample_mean(
        rank1_local_mean,
        torch.tensor([3.0]),  # [num_layers]
        device_mesh,
    )  # [num_layers]

    # Simulate FSDP's gradient average across the two ranks. The result is the
    # global sample mean: (1 * 0.5 + 3 * 1.5) / 4 = 1.25.
    fsdp_averaged_loss = (rank0_scaled_mean + rank1_scaled_mean).mean() / device_mesh.size()  # []
    torch.testing.assert_close(fsdp_averaged_loss, torch.tensor(1.25))
    fsdp_averaged_loss.backward()
    torch.testing.assert_close(rank0_local_mean.grad, torch.tensor([0.25]))  # [num_layers]
    torch.testing.assert_close(rank1_local_mean.grad, torch.tensor([0.75]))  # [num_layers]


@pytest.mark.L0
@pytest.mark.CPU
def test_sample_load_balancing_requires_sample_metadata() -> None:
    metadata = LBLMetadata(
        num_tokens_per_expert=torch.tensor([[1, 1]]),  # [num_layers,num_experts]
        num_tokens=torch.tensor([[2]]),  # [num_layers,1]
        mean_router_prob_per_expert=torch.tensor([[0.5, 0.5]]),  # [num_layers,num_experts]
        top_k=torch.tensor([[1]]),  # [num_layers,1]
    )

    with pytest.raises(ValueError, match="requires per-sample router metadata"):
        compute_load_balancing_loss(
            metadata,
            coeff=1.0,
            method="sample",
            device_mesh=None,
        )


@pytest.mark.L0
@pytest.mark.CPU
def test_sample_load_balancing_returns_zero_without_valid_samples() -> None:
    sample_router_prob_sum_per_expert = torch.zeros((1, 2, 2), requires_grad=True)  # [num_layers,num_samples,E]
    metadata = LBLMetadata(
        num_tokens_per_expert=torch.zeros((1, 2), dtype=torch.int64),  # [num_layers,E]
        num_tokens=torch.zeros((1, 1), dtype=torch.int64),  # [num_layers,1]
        mean_router_prob_per_expert=torch.zeros((1, 2)),  # [num_layers,E]
        top_k=torch.tensor([[1]]),  # [num_layers,1]
        sample_num_tokens_per_expert=torch.zeros((1, 2, 2), dtype=torch.int64),  # [num_layers,num_samples,E]
        sample_num_tokens=torch.zeros((1, 2, 1), dtype=torch.int64),  # [num_layers,num_samples,1]
        sample_router_prob_sum_per_expert=sample_router_prob_sum_per_expert,
    )

    loss = compute_load_balancing_loss(
        metadata,
        coeff=1.0,
        method="sample",
        device_mesh=None,
    )

    assert loss is not None
    torch.testing.assert_close(loss, torch.tensor(0.0))
    loss.backward()
    torch.testing.assert_close(
        sample_router_prob_sum_per_expert.grad, torch.zeros_like(sample_router_prob_sum_per_expert)
    )


@pytest.mark.L0
@pytest.mark.CPU
def test_sample_load_balancing_matches_local_global_top_k_scaling() -> None:
    top_k = torch.tensor([[2]])  # [num_layers,1]
    metadata = LBLMetadata(
        num_tokens_per_expert=torch.tensor([[2, 2, 0, 0]]),  # [num_layers,num_experts]
        num_tokens=torch.tensor([[2]]),  # [num_layers,1]
        mean_router_prob_per_expert=torch.tensor([[0.4, 0.3, 0.2, 0.1]]),  # [num_layers,num_experts]
        top_k=top_k,
        sample_num_tokens_per_expert=torch.tensor([[[2, 2, 0, 0]]]),  # [num_layers,num_samples,num_experts]
        sample_num_tokens=torch.tensor([[[2]]]),  # [num_layers,num_samples,1]
        sample_router_prob_sum_per_expert=torch.tensor(
            [[[0.8, 0.6, 0.4, 0.2]]]
        ),  # [num_layers,num_samples,num_experts]
    )

    sample_loss = compute_load_balancing_loss(
        metadata,
        coeff=1.0,
        method="sample",
        device_mesh=None,
    )
    local_loss = compute_load_balancing_loss(
        metadata,
        coeff=1.0,
        method="local",
        device_mesh=None,
    )

    assert sample_loss is not None
    assert local_loss is not None
    # Without / top_k the balanced assignment mass would sum to 2 and the loss would be 2.8.
    torch.testing.assert_close(sample_loss, torch.tensor(1.4))
    torch.testing.assert_close(sample_loss, local_loss)
