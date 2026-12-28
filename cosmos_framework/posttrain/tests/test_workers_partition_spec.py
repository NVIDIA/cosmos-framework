# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Declarative ``Partition`` spec on ``Sharded`` and the generic host ``apply_partition`` RPC."""

from __future__ import annotations

from typing import Any

import pytest

from cosmos_framework.posttrain.workers.ray import _HostImpl
from cosmos_framework.posttrain.workers.worker_group import CollectiveHandle, Partition, Sharded

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _two_slots(items: list[Any], *, dp_world: int, tag: str) -> list[list[Any]]:
    """Toy partition fn: two slots per rank, each tagged and holding every item."""
    return [[tag, *items]] * (2 * dp_world)


def test_sharded_partition_requires_select() -> None:
    with pytest.raises(ValueError, match="requires select"):
        Sharded(partition=Partition(fn="m:f", slots="m:s", slot="m:i"))


def test_collective_handle_release_clears_partition_slices() -> None:
    handle = CollectiveHandle({}, (1, 1))
    handle.partition_slices[("k",)] = [1]
    handle.release()
    assert handle.partition_slices == {}


def test_apply_partition_reduces_then_partitions() -> None:
    host = _HostImpl.__new__(_HostImpl)
    slots = host.apply_partition(
        "cosmos_framework.posttrain.tests.test_workers_partition_spec:_two_slots",
        "cosmos_framework.posttrain.workers.dispatch:concat_batches",
        2,
        {"tag": "x"},
        [1],
        [2],
    )
    assert len(slots) == 4
    assert slots[0] == ["x", 1, 2]


def test_sharded_stores_partition_spec() -> None:
    partition = Partition(fn="m:f", slots="m:s", slot="m:i", routing_params=("ahead_pass",))
    spec = Sharded(select="m:sel", partition=partition)
    assert spec.partition is partition


def test_apply_partition_single_batch_without_reduce() -> None:
    host = _HostImpl.__new__(_HostImpl)
    slots = host.apply_partition(
        "cosmos_framework.posttrain.tests.test_workers_partition_spec:_two_slots", None, 1, {"tag": "y"}, [3, 4]
    )
    assert slots == [["y", 3, 4], ["y", 3, 4]]


def test_apply_partition_rejects_several_batches_without_reduce() -> None:
    host = _HostImpl.__new__(_HostImpl)
    with pytest.raises(ValueError, match="reduce"):
        host.apply_partition(
            "cosmos_framework.posttrain.tests.test_workers_partition_spec:_two_slots", None, 1, {"tag": "y"}, [3], [4]
        )
