# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Packed staging returns CUDA memory after a real cross-process import has ended."""

import gc
import multiprocessing
from multiprocessing.connection import Connection

import torch

from cosmos_framework.posttrain.roles.rollout.serving.weights import PackedStaging


def _consume_mover(connection: Connection, release: bool) -> None:
    from cosmos_framework.posttrain.comm.transfer.movers import resolve_mover

    mover = resolve_mover(relationship="same_gpu", plane="weight", capability="tensor", release_after_sync=release)
    with connection:
        state = mover.fetch(connection.recv())
        assert state["weight"][0].item() == 13 and state["weight"][-1].item() == 17
        del state
        gc.collect()
        mover.release_staged()
        connection.send("released")
        assert connection.recv() == "finish"
        mover.close()


def release_mover_after_real_import(release: bool) -> dict[str, int]:
    from cosmos_framework.posttrain.comm.transfer.movers import resolve_mover

    torch.cuda.init()
    torch.cuda.empty_cache()
    capacity = 2 << 30
    source = torch.empty(capacity, dtype=torch.uint8, device="cuda")
    source[0], source[-1] = 13, 17
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    mover = resolve_mover(relationship="same_gpu", plane="weight", capability="tensor", release_after_sync=release)
    mover.reserve([[("weight", (capacity,), "torch.uint8")]])
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe()
    process = context.Process(target=_consume_mover, args=(child, release))
    try:
        process.start()
        child.close()
        handle = mover.stage({"weight": source})
        parent.send(handle)
        assert parent.poll(60), "IPC consumer did not acknowledge release"
        assert parent.recv() == "released"
        mover.release_staged()
        torch.cuda.synchronize()
        result = {"capacity": capacity, "live_growth_after_release": torch.cuda.memory_allocated() - baseline}
        parent.send("finish")
        process.join(timeout=60)
        assert process.exitcode == 0
        return result
    finally:
        parent.close()
        if process.is_alive():
            process.terminate()
            process.join(timeout=10)
        mover.close()
        del source
        torch.cuda.ipc_collect()
        torch.cuda.empty_cache()


def _import_staging(connection: Connection) -> None:
    from torch.multiprocessing.reductions import rebuild_cuda_tensor

    with connection:
        tensor = rebuild_cuda_tensor(*connection.recv())
        assert tensor[0].item() == 13 and tensor[-1].item() == 17
        del tensor
        gc.collect()
        torch.cuda.ipc_collect()
        connection.send("released")


def release_after_real_import(staging: PackedStaging) -> dict[str, int]:
    torch.cuda.init()
    torch.cuda.empty_cache()
    before_reserved = torch.cuda.memory_reserved()
    before_free, _ = torch.cuda.mem_get_info()
    capacity = 2 << 30
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe()
    process = context.Process(target=_import_staging, args=(child,))
    try:
        process.start()
        child.close()
        staging.export(capacity)
        staging.buffer[0] = 13
        staging.buffer[-1] = 17
        torch.cuda.synchronize()
        parent.send(staging.ipc_args)
        assert parent.poll(60), "CUDA IPC consumer did not release its import"
        assert parent.recv() == "released"
        process.join(timeout=60)
        assert process.exitcode == 0
        staging.release()
        torch.cuda.synchronize()
        after_free, _ = torch.cuda.mem_get_info()
        return {
            "capacity": capacity,
            "allocated_after": torch.cuda.memory_allocated(),
            "reserved_growth": torch.cuda.memory_reserved() - before_reserved,
            "device_free_drop": before_free - after_free,
        }
    finally:
        parent.close()
        if process.is_alive():
            process.terminate()
            process.join(timeout=10)
        staging.release()
        torch.cuda.empty_cache()
