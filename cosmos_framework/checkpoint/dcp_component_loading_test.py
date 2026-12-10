# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# The original NVIDIA source is also available under Apache-2.0.
"""Real DCP reads: replica election, CPU optimizer state and read-failure convergence."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard

from cosmos_framework.checkpoint.dcp import load_dcp_state_dict, save_dcp_state_dict


class _CountingReader(dcp.FileSystemReader):
    def __init__(self, path: str) -> None:
        super().__init__(path)
        self.items = 0

    def read_data(self, plan, planner):
        self.items += len(plan.items)
        return super().read_data(plan, planner)


class _CountingWriter(dcp.FileSystemWriter):
    def __init__(self, path: str) -> None:
        super().__init__(path)
        self.items = 0

    def write_data(self, plan, planner):
        self.items += len(plan.items)
        return super().write_data(plan, planner)


def _worker(rank: int, root: str, backend: str, corrupt: bool, dedup: bool) -> None:
    if backend == "nccl":
        torch.cuda.set_device(rank)
    dist.init_process_group(
        backend, init_method=f"file://{root}/rendezvous", rank=rank, world_size=2, timeout=timedelta(seconds=90)
    )
    try:
        device = "cuda" if backend == "nccl" else "cpu"
        mesh = init_device_mesh(device, (2, 1), mesh_dim_names=("replicate", "shard"))

        def moment(value):
            tensor = torch.full((8, 4), value, dtype=torch.float32, device=device)
            return DTensor.from_local(tensor, mesh, (Replicate(), Shard(0))).cpu()

        state = {
            "exp_avg": moment(3),
            "exp_avg_sq": moment(7),
            "step": torch.tensor(11.0),
            "param_groups": [{"lr": 1e-6, "betas": (0.9, 0.999)}],
        }
        checkpoint = str(Path(root) / "checkpoint")
        dcp.save(state, checkpoint_id=checkpoint)
        if rank == 0 and corrupt:
            for path in Path(checkpoint).glob("*.distcp"):
                path.unlink()
        dist.barrier()
        target = {
            "exp_avg": moment(-1),
            "exp_avg_sq": moment(-1),
            "step": torch.tensor(-1.0),
            "param_groups": [{"lr": 0.0, "betas": (0.0, 0.0)}],
        }
        reader = _CountingReader(checkpoint)
        if corrupt:
            with pytest.raises(RuntimeError, match="before replica broadcast") as raised:
                load_dcp_state_dict(target, storage_reader=reader, dedup=True)
            msg = str(raised.value)
            assert "rank 0:" in msg
            assert "rank 1:" not in msg
        else:
            load_dcp_state_dict(target, storage_reader=reader, dedup=dedup)
            assert torch.equal(target["exp_avg"].to_local(), torch.full((8, 4), 3.0))
            assert torch.equal(target["exp_avg_sq"].to_local(), torch.full((8, 4), 7.0))
            assert target["step"].device.type == "cpu" and target["step"].item() == 11
            assert target["param_groups"] == state["param_groups"]
            counts = [None, None]
            dist.all_gather_object(counts, reader.items)
            assert counts[0] > 0
            assert (counts[1] == 0) if dedup else (counts[1] > 0)
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("dedup", [False, True])
def test_real_dcp_replicated_optimizer(tmp_path, dedup):
    mp.spawn(_worker, args=(str(tmp_path), "gloo", False, dedup), nprocs=2)


@pytest.mark.L0
@pytest.mark.CPU
def test_reader_failure_reaches_every_rank_before_broadcast(tmp_path):
    mp.spawn(_worker, args=(str(tmp_path), "gloo", True, True), nprocs=2)


def _save_and_edge_cases_worker(rank: int, root: str) -> None:
    dist.init_process_group(
        "gloo", init_method=f"file://{root}/rendezvous_save", rank=rank, world_size=2, timeout=timedelta(seconds=90)
    )
    try:
        mesh = init_device_mesh("cpu", (2, 1), mesh_dim_names=("replicate", "shard"))

        def replicated(value: float) -> DTensor:
            return DTensor.from_local(torch.full((4, 3), value, dtype=torch.float32), mesh, (Replicate(), Shard(0)))

        state1 = {"weight": replicated(5.0), "step": torch.tensor(2.0), "lr": 1e-5}
        ckpt1 = str(Path(root) / "iter_1")
        writer1 = _CountingWriter(ckpt1)
        save_dcp_state_dict(
            state1,
            storage_writer=writer1,
            dedup_save_to_lowest_rank=True,
            enable_plan_caching=True,
            cache_plans_key=f"test_dedup_save_{root}",
        )
        write_counts_1: list[int | None] = [None, None]
        dist.all_gather_object(write_counts_1, writer1.items)
        assert write_counts_1[0] is not None and write_counts_1[0] > 0
        assert write_counts_1[1] == 0

        # A second save with identical structure reuses the cached save plan and writes updated values.
        state2 = {"weight": replicated(9.0), "step": torch.tensor(3.0), "lr": 2e-5}
        ckpt2 = str(Path(root) / "iter_2")
        writer2 = _CountingWriter(ckpt2)
        save_dcp_state_dict(
            state2,
            storage_writer=writer2,
            dedup_save_to_lowest_rank=True,
            enable_plan_caching=True,
            cache_plans_key=f"test_dedup_save_{root}",
        )
        write_counts_2: list[int | None] = [None, None]
        dist.all_gather_object(write_counts_2, writer2.items)
        assert write_counts_2[0] == write_counts_1[0]
        assert write_counts_2[1] == 0

        # Non-contiguous plain tensor (including requires_grad=True) round-trips cleanly under dedup broadcast.
        non_contig_backing = torch.full((3, 4), -1.0, dtype=torch.float32, requires_grad=True)
        nc_ckpt = str(Path(root) / "non_contig")
        nc_source = {"mat": torch.arange(12, dtype=torch.float32).reshape(4, 3), "tag": "ok"}
        save_dcp_state_dict(nc_source, storage_writer=dcp.FileSystemWriter(nc_ckpt))
        nc_target = {"mat": non_contig_backing.t(), "tag": ""}
        assert not nc_target["mat"].is_contiguous()
        load_dcp_state_dict(nc_target, storage_reader=dcp.FileSystemReader(nc_ckpt), dedup=True)
        assert torch.equal(nc_target["mat"], nc_source["mat"])
        assert nc_target["tag"] == "ok"

        restored = {"weight": replicated(-1.0), "step": torch.tensor(-1.0), "lr": 0.0}
        reader = _CountingReader(ckpt2)
        load_dcp_state_dict(restored, storage_reader=reader, dedup=True)
        assert torch.equal(restored["weight"].to_local(), torch.full((4, 3), 9.0))
        assert restored["step"].item() == 3.0
        assert restored["lr"] == 2e-5
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.L0
@pytest.mark.CPU
def test_dedup_save_plan_cache_and_non_contiguous_load(tmp_path):
    mp.spawn(_save_and_edge_cases_worker, args=(str(tmp_path),), nprocs=2)


@pytest.mark.L1
@pytest.mark.GPU
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
def test_nccl_cpu_optimizer_replica_broadcast(tmp_path):
    mp.spawn(_worker, args=(str(tmp_path), "nccl", False, True), nprocs=2)
