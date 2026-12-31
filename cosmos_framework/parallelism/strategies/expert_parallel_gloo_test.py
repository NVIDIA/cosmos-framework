# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The four-rank Gloo expert-parallel tests of ``expert_parallel_test.py``, run in CI.

Those tests read their ranks from the ``torchrun`` environment, which the CPU unit-test jobs do not
provide. This test spawns the four ranks itself and runs them in each rank: masked routing with and
without an empty rank, the call-tag check that rejects ranks diverging in their MoE calls, and its
agreement under ``no_grad`` whichever ranks' hidden states require grad.
"""

import os
import socket
from pathlib import Path

import pytest
import torch.multiprocessing as mp

WORLD_SIZE = 4
_REPO_ROOT = Path(__file__).resolve().parents[3]
_DISTRIBUTED_TESTS = Path(__file__).with_name("expert_parallel_test.py")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _worker(rank: int, world_size: int, port: int) -> None:
    os.environ.update(
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE=str(world_size),
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        CUDA_VISIBLE_DEVICES="",
    )
    os.chdir(_REPO_ROOT)
    exit_code = pytest.main(
        [
            str(_DISTRIBUTED_TESTS),
            "-q",
            "-p",
            "no:cacheprovider",
            # Every rank must run the same tests in the same order, or EP peers join different collectives:
            # pytest-randomly would shuffle each rank's order with its own seed.
            "-p",
            "no:randomly",
            "-m",
            "L1 and CPU",
            "-k",
            "distributed",
        ]
    )
    if exit_code != pytest.ExitCode.OK:
        raise RuntimeError(f"rank {rank}: the distributed EP tests exited with {exit_code!r}")


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.timeout(300)
def test_distributed_ep_tests_pass_on_four_gloo_ranks() -> None:
    mp.spawn(_worker, args=(WORLD_SIZE, _free_port()), nprocs=WORLD_SIZE, join=True)
