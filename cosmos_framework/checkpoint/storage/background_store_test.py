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

"""Tests for the background checkpoint process group's rendezvous.

These use gloo and run on CPU, but the store is backend-independent: the same reservation and
fd adoption is what the nccl call sites in ``projects/cosmos3/cosmos3`` and cosmos-rl use.
"""

import datetime
import multiprocessing
import os
import socket
from unittest import mock

import pytest

from cosmos_framework.checkpoint.storage.background_store import (
    build_background_store,
    reserve_background_store_socket,
)


def _background_group_worker(rank: int, world_size: int, listen_socket, port: int, out_queue) -> None:
    """Stand in for save_checkpoint_in_background's rendezvous, without the checkpointing."""
    import torch
    import torch.distributed as dist

    from cosmos_framework.checkpoint.storage.background_store import build_background_store

    try:
        # torchrun leaves this set; the old env:// code had to override it to "False" or rank 0
        # would build a client store and nobody would serve. Passing store= bypasses rendezvous,
        # so it must no longer matter -- assert that by leaving it hostile.
        os.environ["TORCHELASTIC_USE_AGENT_STORE"] = "True"
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world_size)
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        store = build_background_store(listen_socket, port, datetime.timedelta(seconds=120))
        dist.init_process_group(backend="gloo", store=store, rank=rank, world_size=world_size)
        tensor = torch.tensor([rank + 1])
        dist.all_reduce(tensor)
        out_queue.put(("ok", int(tensor.item())))
        dist.destroy_process_group()
    except Exception as exc:  # noqa: BLE001 - surfaced to the parent as a test failure
        out_queue.put(("err", f"{type(exc).__name__}: {exc}"))


@pytest.mark.L0
@pytest.mark.CPU
def test_reserved_socket_holds_port() -> None:
    """The reservation must be exclusive while held, which requires LISTEN and not just bind."""
    sock, port = reserve_background_store_socket()
    try:
        contender = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        contender.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        with pytest.raises(OSError):
            contender.bind(("", port))
        contender.close()
    finally:
        sock.close()

    # Once released the port is bindable again, confirming the failure above was the reservation.
    released = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    released.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    released.bind(("", port))
    released.close()


@pytest.mark.L0
@pytest.mark.CPU
def test_background_process_group_adopts_parent_socket() -> None:
    """Rank 0's spawned child serves the store on the socket its parent reserved and held.

    Runs with TORCHELASTIC_USE_AGENT_STORE=True, which is what torchrun leaves in the
    environment: the store path must be immune to it, since the checkpointers no longer
    override it.
    """
    world_size = 2
    sock, port = reserve_background_store_socket()

    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    procs = [
        ctx.Process(
            target=_background_group_worker,
            args=(rank, world_size, sock if rank == 0 else None, port, queue),
        )
        for rank in range(world_size)
    ]
    for proc in procs:
        proc.start()
    try:
        results = [queue.get(timeout=180) for _ in range(world_size)]
    finally:
        for proc in procs:
            proc.join(timeout=60)
            if proc.is_alive():
                proc.terminate()
        sock.close()

    assert all(status == "ok" for status, _ in results), results
    assert all(value == world_size * (world_size + 1) // 2 for _, value in results), results


@pytest.mark.L0
@pytest.mark.CPU
def test_build_background_store_rejects_socket_on_non_zero_rank() -> None:
    """Only rank 0 may own the listening socket; anything else is a programming error."""
    sock, port = reserve_background_store_socket()
    try:
        with mock.patch.dict(os.environ, {"RANK": "1", "WORLD_SIZE": "2", "MASTER_ADDR": "127.0.0.1"}):
            with pytest.raises(ValueError, match="rank 0"):
                build_background_store(sock, port, datetime.timedelta(seconds=5))
    finally:
        sock.close()
