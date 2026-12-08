# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""CP noise replay preserves source values and rank-local RNG advancement."""

from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from torch.multiprocessing import spawn

from cosmos_framework.trainer.pipelines.mot.parallel_noise import ParallelNoise


def _noise_replay_check(rank: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=90))
    try:
        group = dist.group.WORLD
        assert group is not None
        for deterministic in (False, True):
            torch.use_deterministic_algorithms(deterministic)
            torch.manual_seed(101 + rank)
            expected_local = torch.Generator().manual_seed(101 + rank)
            expected_root = torch.Generator().manual_seed(7 * 65536 + 32768 if deterministic else 101)
            noise = ParallelNoise("cpu", group, iteration=7)
            for shape in ((2, 3), (0,), (1234,), (1,), (3, 5)):
                if not deterministic:
                    torch.randn(shape, generator=expected_local)  # [*shape], original rank-local RNG advancement
                actual = noise.randn_like(torch.empty(shape))  # [*shape]
                expected = torch.randn(shape, generator=expected_root)  # [*shape]
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            # The seeded path replays historical per-item draws. The unseeded path batches them.
            shapes = ((2, 3), (0,), (1234,), (3, 5))
            total = sum(torch.Size(shape).numel() for shape in shapes)
            if not deterministic:
                torch.randn(total, generator=expected_local)  # [N]
            many = noise.randn_like_many([torch.empty(shape) for shape in shapes])  # list[[*shape]]
            assert [value.shape for value in many] == [torch.Size(shape) for shape in shapes]
            expected_many = (
                torch.cat([torch.randn(shape, generator=expected_root).reshape(-1) for shape in shapes])
                if deterministic
                else torch.randn(total, generator=expected_root)
            )
            torch.testing.assert_close(
                torch.cat([value.reshape(-1) for value in many]),
                expected_many,
                rtol=0,
                atol=0,
            )  # [N]
            assert noise.randn_like_many([]) == []
            torch.testing.assert_close(torch.rand(8), torch.rand(8, generator=expected_local), rtol=0, atol=0)
        # A subgroup's CP0 need not be global rank zero.
        subgroup = dist.new_group([1])
        if rank == 1:
            torch.use_deterministic_algorithms(True)
            noise = ParallelNoise("cpu", subgroup, iteration=11)
            expected = torch.randn(7, generator=torch.Generator().manual_seed(11 * 65536 + 1 + 32768))  # [7]
            torch.testing.assert_close(noise.randn_like(torch.empty(7)), expected, rtol=0, atol=0)  # [7]
    finally:
        torch.use_deterministic_algorithms(False)
        dist.destroy_process_group()


@pytest.mark.L1
@pytest.mark.CPU
def test_rng_replay(tmp_path: Path) -> None:
    spawn(_noise_replay_check, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2, join=True)


def _cuda_noise_replay_check(rank: int, rendezvous: str) -> None:
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=90))
    try:
        group = dist.group.WORLD
        assert group is not None
        torch.cuda.manual_seed(301 + rank)
        expected_local = torch.Generator(device=device).manual_seed(301 + rank)
        expected_root = torch.Generator(device=device).manual_seed(301)
        noise = ParallelNoise(device, group, iteration=7)
        for shape in ((1,), (0,), (2, 3), (1234,), (1, 8, 3, 17, 13)):
            torch.randn(shape, device=device, generator=expected_local)  # [*shape]
            actual = noise.randn_like(torch.empty(shape, device=device))  # [*shape]
            expected = torch.randn(shape, device=device, generator=expected_root)  # [*shape]
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        shapes = ((1,), (0,), (2, 3), (1234,), (1, 8, 3, 17, 13))
        total = sum(torch.Size(shape).numel() for shape in shapes)
        torch.randn(total, device=device, generator=expected_local)  # [N]
        many = noise.randn_like_many([torch.empty(shape, device=device) for shape in shapes])  # list[[*shape]]
        assert [value.shape for value in many] == [torch.Size(shape) for shape in shapes]
        torch.testing.assert_close(
            torch.cat([value.reshape(-1) for value in many]),
            torch.randn(total, device=device, generator=expected_root),
            rtol=0,
            atol=0,
        )  # [N]
        torch.testing.assert_close(
            torch.rand(8, device=device), torch.rand(8, device=device, generator=expected_local), rtol=0, atol=0
        )  # [8]
    finally:
        dist.destroy_process_group()


@pytest.mark.L1
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Two CUDA devices required for NCCL RNG parity")
def test_cuda_rng_replay(tmp_path: Path) -> None:
    spawn(_cuda_noise_replay_check, args=((tmp_path / "nccl_rendezvous").as_uri(),), nprocs=2, join=True)
