# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""CP1/2/4 and HSDP checks against an independent full-logits objective.

Run with four visible GPUs using pytest. Each case repeats forward/backward
through the same FSDP root so saved head weights must survive re-gather.
"""

import socket
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

from cosmos_framework.contracts.loss_statistics import LossStatistics
from cosmos_framework.model.reasoner.qwen35_caption.losses import fused_weighted_cross_entropy_loss
from cosmos_framework.trainer.pipelines.reasoner.losses import weighted_cross_entropy_loss

pytestmark = [pytest.mark.L1, pytest.mark.GPU, pytest.mark.serial]


def _worker(rank: int, port: int) -> None:
    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl", rank=rank, world_size=4, init_method=f"tcp://127.0.0.1:{port}", timeout=timedelta(minutes=5)
    )
    rank, world = dist.get_rank(), dist.get_world_size()
    assert world == 4
    mesh = init_device_mesh("cuda", (2, 2), mesh_dim_names=("dp_replicate", "dp_shard"))
    for cp in [1, 2, 4]:
        groups = [dist.new_group(list(range(i, i + cp))) for i in range(0, world, cp)]
        group = groups[rank // cp]
        for ignored in [False, True]:
            torch.manual_seed(812)
            weight = torch.randn(257, 32, device="cuda", dtype=torch.bfloat16) * 0.1
            hidden_batches, label_batches = [], []
            for index in range(world // cp):
                torch.manual_seed(900 + index)
                hidden_batches.append(torch.randn(1, 128, 32, device="cuda", dtype=torch.bfloat16))
                labels = torch.randint(0, 257, (1, 128), device="cuda")
                labels[:, :8] = -100
                labels[:, [31, 69]] = -100
                if ignored:
                    labels.fill_(-100)
                label_batches.append(labels)
            full_hidden = torch.cat(hidden_batches, dim=1).detach().requires_grad_(True)
            full_labels = torch.cat(label_batches, dim=1)
            reference_weight = weight.detach().clone().requires_grad_(True)
            all_boundaries = [0]
            for index in range(world // cp):
                all_boundaries.extend(index * 128 + x for x in [31, 69, 128])
            # Each independent logical sample starts with an ignored label.
            full_labels[:, [i * 128 for i in range(world // cp)]] = -100
            reference, reference_stats = weighted_cross_entropy_loss(
                F.linear(full_hidden, reference_weight),
                full_labels,
                0.5,
                cu_seq_lens=torch.tensor(all_boundaries),
                return_stats=True,
            )
            reference.backward()
            source = hidden_batches[rank // cp]
            labels = label_batches[rank // cp]
            if cp > 1:
                labels = torch.cat([labels[:, 1:], torch.full_like(labels[:, :1], -100)], dim=1)
            shard = slice((rank % cp) * (128 // cp), (rank % cp + 1) * (128 // cp))
            local_hidden = source[:, shard].detach().requires_grad_(True)
            local_labels = labels[:, shard]
            for backend in ["segmented", "chunked"]:

                class Head(nn.Module):
                    def __init__(self) -> None:
                        super().__init__()
                        self.weight: nn.Parameter = nn.Parameter(weight.float().clone())
                        self.last_stats: LossStatistics | None = None

                    def forward(self, hidden: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
                        loss, self.last_stats = fused_weighted_cross_entropy_loss(
                            hidden,
                            labels,
                            self.weight,
                            exponent=0.5,
                            cu_seq_lens=torch.tensor([0, 31, 69, 128]),
                            context_parallel_group=group if cp > 1 else None,
                            backend=backend,
                            chunk_size=17,
                            recompute=True,
                            accumulate_head_grad_fp32=True,
                        )
                        return loss

                model = Head()
                fully_shard(
                    model,
                    mesh=mesh,
                    mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16),
                )
                for _ in range(2):
                    model.zero_grad(set_to_none=True)
                    local_hidden.grad = None
                    loss = model(local_hidden, local_labels)
                    loss.backward()
                    assert model.last_stats is not None
                    for key in ["objective_numerator", "objective_denominator", "token_ce_sum", "valid_token_count"]:
                        aggregate = getattr(model.last_stats, key).float().clone()
                        dist.all_reduce(aggregate)
                        torch.testing.assert_close(
                            aggregate, getattr(reference_stats, key).float(), atol=0.03, rtol=0.01
                        )
                    torch.testing.assert_close(
                        model.last_stats.global_objective_denominator,
                        reference_stats.global_objective_denominator / world,
                        atol=0.03,
                        rtol=0.01,
                    )
                    first_conversation = (rank // cp) * 3
                    for key in [
                        "per_sample_objective_numerator",
                        "per_sample_objective_denominator",
                        "per_sample_token_ce_sum",
                        "per_sample_valid_token_count",
                    ]:
                        aggregate = getattr(model.last_stats, key).float().clone()
                        if cp > 1:
                            dist.all_reduce(aggregate, group=group)
                        expected = getattr(reference_stats, key)[first_conversation : first_conversation + 3].float()
                        torch.testing.assert_close(aggregate, expected, atol=0.03, rtol=0.01)
                    reduced_loss = loss.detach().clone() / world
                    dist.all_reduce(reduced_loss)
                    torch.testing.assert_close(reduced_loss, reference, atol=0.02, rtol=0.01)
                    gradient = model.weight.grad.full_tensor()
                    torch.testing.assert_close(gradient, reference_weight.grad.float(), atol=0.005, rtol=0.05)
                    first = (rank // cp) * 128 + (rank % cp) * (128 // cp)
                    torch.testing.assert_close(
                        local_hidden.grad / world,
                        full_hidden.grad[:, first : first + 128 // cp],
                        atol=0.005,
                        rtol=0.05,
                    )
                del model
    dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="Four CUDA devices are required for CP4 and HSDP")
def test_cp_statistics_gradients_and_fsdp_regather() -> None:
    pytest.importorskip("liger_kernel")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    mp.spawn(_worker, args=(port,), nprocs=4, join=True)
