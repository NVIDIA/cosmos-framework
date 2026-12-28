# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""A context-parallel follower lane that fails after its role method returned fails the consumer of its group."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

ray = pytest.importorskip("ray")

from cosmos_framework.posttrain.comm.transfer.movers import LocalStoreMover  # noqa: E402
from cosmos_framework.posttrain.tests.helpers.ray_runtime import module_ray_runtime  # noqa: E402
from cosmos_framework.posttrain.workers.grid import GridBackend  # noqa: E402
from cosmos_framework.posttrain.workers.ray import _resolve_dispatched  # noqa: E402
from cosmos_framework.posttrain.workers.worker_group import CollectiveHandle  # noqa: E402

FAILURE = "follower lane failed while retiring its output"


@pytest.fixture(scope="module")
def ray_cluster() -> Iterator[None]:
    with module_ray_runtime(num_cpus=2):
        yield


@ray.remote
def _lane(failure: str | None) -> list[str]:
    """One producer lane's result: a role method returned, then packing or retirement failed when ``failure`` is set."""
    if failure is not None:
        raise RuntimeError(failure)
    return ["episode-0"]


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("context_parallel", [1, 2])
def test_a_failed_follower_lane_fails_the_consumer_of_its_group(ray_cluster: None, context_parallel: int) -> None:
    refs = {(0, 0): _lane.remote(None), (0, 1): _lane.remote(FAILURE)}
    handle = CollectiveHandle(
        refs,
        (1, 2),
        getter=ray.get,
        context_parallel=context_parallel,
        follower_bulk_retired=context_parallel > 1,
    )
    dispatched = GridBackend({(0, 0): ("sid0", object())}, shape=(1, 1))._align_one(
        handle,
        0,
        0,
        (1, 2),
        kind="critic",
        method="predict",
        param="trajectories",
        select_kw={},
        consumer_context_parallel=context_parallel,
    )

    # At CP=1 the failed lane is a unit the consumer reads; at CP=2 it is the leader's follower, which the
    # consumer awaits without reading its data.
    assert dispatched.refs == ([refs[(0, 0)]] if context_parallel > 1 else [refs[(0, 0)], refs[(0, 1)]])
    with pytest.raises(ray.exceptions.RayTaskError, match=FAILURE):
        _resolve_dispatched(dispatched, LocalStoreMover(), False)
