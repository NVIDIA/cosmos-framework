# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Capacity discovery and flat actor mapping for unequal multi-raylet pod pools."""

from __future__ import annotations

import time
from typing import Any


def host_capacities(cells: int, slots: int | tuple[int, ...]) -> tuple[int, ...]:
    if isinstance(slots, int) and not isinstance(slots, bool) and slots > 0:
        if cells % slots:
            raise ValueError(f"complete per-host GPU pools: {cells} cells not divisible by gpu_slots_per_host={slots}")
        return (slots,) * (cells // slots)
    if (
        not isinstance(slots, tuple)
        or not slots
        or any(isinstance(n, bool) or not isinstance(n, int) or n < 0 for n in slots)
        or sum(slots) != cells
        or cells < 1
    ):
        raise ValueError(f"gpu_slots_per_host must describe exactly {cells} cells, got {slots!r}")
    return slots


def discover_host_capacities(nodes: list[dict[str, Any]], pods: int) -> tuple[int, ...] | None:
    """None means formation is incomplete; zero-capacity pods still advertise membership."""
    counts = []
    for pod in range(pods):
        pair = []
        for slot in ("policy_slot", "sim_slot"):
            matches = [
                n["Resources"]
                for n in nodes
                if n.get("Alive") and n.get("Resources", {}).get(f"{slot}_pod_{pod}", 0) > 0
            ]
            if not matches:
                return None
            if len(matches) != 1:
                raise RuntimeError(f"duplicate {slot} raylets for pod {pod}")
            resources = matches[0]
            count = int(resources.get(slot, 0))
            if count < 0 or resources.get(slot, 0) != count or resources.get("GPU", 0) != count:
                raise RuntimeError(f"inconsistent GPU capacity for {slot} pod {pod}: {resources}")
            pair.append(count)
        if pair[0] != pair[1]:
            raise RuntimeError(f"policy/simulator capacity differs on pod {pod}: {pair}")
        counts.append(pair[0])
    return tuple(counts)


def wait_for_host_capacities(pods: int, timeout_s: float) -> tuple[int, ...]:
    import ray

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        counts = discover_host_capacities(ray.nodes(), pods)
        if counts is not None:
            if not sum(counts):
                raise RuntimeError("No simulator GPU passed preflight; evaluation cannot start")
            print(f"[placement] available GPU pairs per pod: {counts}", flush=True)
            return counts
        time.sleep(2)
    raise TimeoutError(f"not all {pods} policy/simulator raylet pairs joined within {timeout_s}s")
