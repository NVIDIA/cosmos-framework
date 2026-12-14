# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""`Trainer.finalize` under an exit request: every rank waits for the others' `on_app_end` before `SystemExit` leaves.

Rank 0 drains its archive uploads in `on_app_end` and is the last to finish; with a non-zero exit status the launcher
would treat the ranks that exited first as failures and kill rank 0 mid-upload. The barrier added to `finalize` makes
the early ranks wait (on a gloo group with a long timeout), so the exit is simultaneous.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest
import torch.distributed as dist
import torch.multiprocessing as mp

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _rank(rank: int, world: int, rendezvous: str, queue) -> None:
    from cosmos_framework.trainer.trainer import Trainer

    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=world)
    try:
        drain_seconds = 1.5 if rank == 0 else 0.0

        class _Callbacks:
            def on_train_end(self, *args, **kwargs) -> None:
                pass

            def on_app_end(self) -> None:
                time.sleep(drain_seconds)  # rank 0 is still uploading
                raise SystemExit(75)

        trainer = Trainer.__new__(Trainer)
        trainer._finalized = False
        trainer._sm_carveout = 0
        trainer._embedded = False
        trainer.callbacks = _Callbacks()
        trainer.checkpointer = SimpleNamespace(finalize=lambda: None)
        trainer.executor = SimpleNamespace(pipeline=None)
        trainer.iteration = 3
        started = time.monotonic()
        try:
            trainer.finalize()
        except SystemExit as exit_request:
            queue.put((rank, exit_request.code, time.monotonic() - started, trainer._finalized))
            return
        queue.put((rank, None, time.monotonic() - started, trainer._finalized))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_every_rank_waits_for_the_slowest_app_end_before_the_exit_request_leaves(tmp_path) -> None:
    context = mp.get_context("spawn")
    queue = context.Queue()
    rendezvous = str(tmp_path / "rendezvous")
    processes = [context.Process(target=_rank, args=(rank, 2, rendezvous, queue)) for rank in range(2)]
    for process in processes:
        process.start()
    results = {}
    for _ in processes:
        rank, code, elapsed, finalized = queue.get(timeout=120)
        results[rank] = (code, elapsed, finalized)
    for process in processes:
        process.join(timeout=30)
    assert results[0][0] == 75 and results[1][0] == 75
    assert all(finalized for _, _, finalized in results.values()), "finalize still completed its own teardown"
    # Rank 1's hook returned at once, but its exit waited for rank 0's drain.
    assert results[1][1] >= 1.3, f"rank 1 left after {results[1][1]:.2f}s, before rank 0 finished draining"
