# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Admission is external to eval; placement consumes the resulting unequal capacities."""

from __future__ import annotations

from typing import Any

import pytest

from cosmos_framework.posttrain.control.placement.host_affinity import discover_host_capacities, host_capacities

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def nodes_for(counts: tuple[int, ...]) -> list[dict[str, Any]]:
    return [
        {"Alive": True, "Resources": {"GPU": count, slot: count, f"{slot}_pod_{pod}": 1}}
        for pod, count in enumerate(counts)
        for slot in ("policy_slot", "sim_slot")
    ]


def test_unequal_capacities_preserve_empty_pods_and_all_available_gpus() -> None:
    counts = (0, 2, 1, 0)
    assert discover_host_capacities(nodes_for(counts), len(counts)) == counts
    capacities = host_capacities(sum(counts), counts)
    assert [pod for pod, count in enumerate(capacities) for _ in range(count)] == [1, 1, 2]
    assert host_capacities(8, 4) == (4, 4)


def test_waits_for_zero_capacity_pods_and_rejects_mismatched_pairs() -> None:
    nodes = nodes_for((0, 1))
    assert discover_host_capacities(nodes[:-1], 2) is None
    nodes[-1]["Resources"].update(GPU=2, sim_slot=2)
    with pytest.raises(RuntimeError, match="capacity differs"):
        discover_host_capacities(nodes, 2)


@pytest.mark.parametrize("slots", [(0, 0), (1, 1), (3, -1), (True, 2), (), 0, True])
def test_rejects_invalid_or_incomplete_capacity(slots: Any) -> None:
    with pytest.raises(ValueError, match="gpu_slots_per_host"):
        host_capacities(3, slots)
